"""Opt in with python -B tests/edit_check_cpu.py --cpu /path/to/ComfyUI.

Validate edit prompts in process, without listening on a port, queuing a job
or loading any weights. The only image is a temporary synthetic input.
"""

import argparse
import asyncio
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from colab.models import validate_models


def to_prompt(graph, info, upload):
    """Map GUI widget order and socket indices using ComfyUI's /object_info."""
    links = {key: (src, out, dst, slot, kind)
             for key, src, out, dst, slot, kind in graph["links"]}
    prompt = {}
    for node in graph["nodes"]:
        kind = node["type"]
        schema = info[kind]
        module = schema["python_module"]
        assert module == "nodes" or module.startswith("comfy_extras."), module
        assert schema["output"] == [o["type"] for o in node["outputs"]]
        assert schema["output_name"] == [o["name"] for o in node["outputs"]]
        values = iter(node["widgets_values"])
        converted = {s["widget"]["name"] for s in node["inputs"] if "widget" in s}
        inputs = {}
        slot = 0
        for group in ("required", "optional"):
            for name in schema["input_order"].get(group, []):
                field, *options = schema["input"][group][name]
                config = options[0] if options else {}
                if isinstance(field, list) or field in {"COMBO", "INT", "FLOAT", "STRING", "BOOLEAN"}:
                    value = next(values)
                    if kind == "LoadImage" and name == "image":
                        assert value == "" and config["image_upload"]
                        value = upload
                    if isinstance(field, list):
                        assert value in field, (kind, name, value)
                    if field == "COMBO":
                        assert value in config["options"], (kind, name, value)
                    if config.get("control_after_generate"):
                        assert next(values) == "randomize"
                    # A linked widget still occupies its place in widgets_values.
                    if name not in converted:
                        inputs[name] = value
                        continue
                    assert node["inputs"][slot]["widget"]["name"] == name
                socket = node["inputs"][slot]
                assert (socket["name"], socket["type"]) == (name, field), (kind, slot)
                if socket["link"] is None:
                    assert group == "optional"
                else:
                    src, out, dst, index, dtype = links.pop(socket["link"])
                    assert (dst, index, dtype) == (node["id"], slot, field)
                    inputs[name] = [str(src), out]
                slot += 1
        assert slot == len(node["inputs"]) and not list(values), kind
        prompt[str(node["id"])] = {"class_type": kind, "inputs": inputs}
    assert not links
    return prompt


def check_image_path(prompt, root):
    """Run geometry and preview on test pixels, and references on synthetic latents."""
    import nodes
    import torch
    from PIL import Image

    def node_id(kind):
        uid, = [uid for uid, n in prompt.items() if n["class_type"] == kind]
        return uid

    def inputs(kind):
        return prompt[node_id(kind)]["inputs"]

    def run(link, **overrides):
        node = prompt[link[0]]
        cls = nodes.NODE_CLASS_MAPPINGS[node["class_type"]]
        return cls.execute(**{**node["inputs"], **overrides})[link[1]]

    image = nodes.LoadImage().load_image(**inputs("LoadImage"))[0]
    resized = run(inputs("VAEEncode")["pixels"], image=image)

    # Check the decoder connection, then exercise the preview without model weights.
    assert inputs("PreviewImage")["images"] == [node_id("VAEDecode"), 0]
    assert inputs("VAEDecode")["vae"] == inputs("VAEEncode")["vae"]
    preview = nodes.PreviewImage()
    assert Path(preview.output_dir) == root / "temp"
    saved, = preview.save_images(resized)["ui"]["images"]
    assert saved["type"] == "temp"
    with Image.open(root / "temp" / saved["subfolder"] / saved["filename"]) as png:
        assert png.size == (resized.shape[2], resized.shape[1])
        png.verify()

    if any(n["class_type"] == "Flux2Scheduler" for n in prompt.values()):
        assert inputs("GetImageSize")["image"] == inputs("VAEEncode")["pixels"]
        # Give GetImageSize an empty hidden context, without a UI progress target.
        size_node = nodes.NODE_CLASS_MAPPINGS["GetImageSize"].PREPARE_CLASS_CLONE(None)
        size = size_node.execute(image=resized)
        assert (size[0], size[1], size[2]) == (832, 1264, 1)

        def at_image_size(link):
            sockets = prompt[link[0]]["inputs"]
            dimensions = {}
            for index, name in enumerate(("width", "height")):
                assert sockets[name] == [node_id("GetImageSize"), index]
                dimensions[name] = size[index]
            return run(link, **dimensions)

        sampler = inputs("SamplerCustomAdvanced")
        empty = at_image_size(sampler["latent_image"])["samples"]
        assert tuple(empty.shape) == (1, 128, 1264 // 16, 832 // 16)
        sigmas = at_image_size(sampler["sigmas"])
        assert len(sigmas) == 5 and sigmas[0] == 1 and sigmas[-1] == 0
        assert torch.all(sigmas[:-1] > sigmas[1:])

        samples = torch.ones_like(empty)
        positive = [[torch.ones(1), {}]]
        negative = nodes.ConditioningZeroOut().zero_out(positive)[0]
        for branch, cond in (("positive", positive), ("negative", negative)):
            ref = inputs("CFGGuider")[branch]
            sockets = prompt[ref[0]]["inputs"]
            text = "CLIPTextEncode" if branch == "positive" else "ConditioningZeroOut"
            assert sockets["conditioning"] == [node_id(text), 0]
            assert sockets["latent"] == [node_id("VAEEncode"), 0]
            result = run(ref, conditioning=cond, latent={"samples": samples})
            reference, = result[0][1]["reference_latents"]
            assert reference is samples
            assert result[0][0].item() == (1 if branch == "positive" else 0)
        return

    # A second 1 MP resize would give a different latent height for this input.
    assert tuple(resized.shape) == (1, 1264, 824, 3)
    sampler = inputs("KSampler")
    assert sampler["latent_image"] == [node_id("VAEEncode"), 0]
    if any(n["class_type"] == "CheckpointLoaderSimple" for n in prompt.values()):
        assert 0 < sampler["denoise"] < 1
        return
    samples = torch.zeros(1, 16, 1, 1264 // 8, 824 // 8)
    for branch in ("positive", "negative"):
        method = sampler[branch]
        ref = prompt[method[0]]["inputs"]["conditioning"]
        assert prompt[ref[0]]["inputs"]["latent"] == sampler["latent_image"]
        cond = run(ref, conditioning=[[torch.zeros(1), {}]], latent={"samples": samples})
        metadata = run(method, conditioning=cond)[0][1]
        reference, = metadata["reference_latents"]
        assert reference is samples
        assert metadata["reference_latents_method"] == "index_timestep_zero"


async def check(app, root):
    sys.path.insert(0, str(app))
    sys.argv = [sys.argv[0], "--cpu", "--base-directory", str(root), "--offline",
                "--disable-all-custom-nodes", "--disable-assets"]
    os.environ["HF_HUB_OFFLINE"] = "1"
    import comfy.options
    comfy.options.enable_args_parsing()
    import comfyui_version
    import execution
    import folder_paths
    import nodes
    import server
    from app.assets.manager import default_asset_manager
    from PIL import Image

    assert comfyui_version.__version__ == "0.49.3"
    assert version("comfyui_frontend_package") == "1.61.21"
    assert Path(folder_paths.base_path) == root
    presets = [json.loads(p.read_text(encoding="utf-8"))
               for p in sorted((ROOT / "presets" / "edit").glob("*.json"))]
    assert presets
    for preset in presets:
        for entry in validate_models(preset["files"]):
            folder = root / "models" / entry["type"]
            folder.mkdir(parents=True, exist_ok=True)
            (folder / Path(entry["file"]).name).touch()
    upload = root / "input" / "test.png"
    upload.parent.mkdir(exist_ok=True)
    Image.new("RGB", (1000, 1530)).save(upload)

    api = server.PromptServer(asyncio.get_running_loop(), default_asset_manager())
    await nodes.init_extra_nodes(init_custom_nodes=False, init_api_nodes=False)
    route = next(r for r in api.routes if r.path == "/object_info")
    info = json.loads((await route.handler(None)).body)
    assert info["PreviewImage"]["output_node"]
    for preset in presets:
        prompt = to_prompt(preset["workflow"], info, upload.name)
        valid, error, outputs, errors = await execution.validate_prompt(preset["id"], prompt, None)
        assert valid and not errors, (error, errors)
        assert [prompt[key]["class_type"] for key in outputs] == ["PreviewImage"]
        check_image_path(prompt, root)
        print(preset["id"], "·", len(prompt), "native nodes · valid prompt and synthetic preview")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        asyncio.run(check(args.cpu.resolve(), Path(temp)))
