"""Opt-in CPU check. Run python -B tests/video_check.py --cpu /path/to/ComfyUI.

Uses the installed native nodes in process, without a listener or inference.
Only --hub makes network requests (metadata and the first MiB of each file).
"""

import argparse
import asyncio
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from colab import models


def check_source(item):
    import torch
    from comfy import model_detection, sd

    url = f"https://huggingface.co/api/models/{item['repo']}/revision/{item['revision']}?blobs=true"
    with models._request("GET", url, None) as response:
        info = json.loads(response.read(3_000_000))
    assert info["private"] is False and info["gated"] is False
    file = next(f for f in info["siblings"] if f["rfilename"] == item["file"])
    expected = (item["revision"], item["size"], item["sha256"])
    assert (info["sha"], file["size"], file["lfs"]["sha256"]) == expected
    assert models._metadata(item, None) == expected
    url = models._url(item, item["revision"])
    with models._data(url, None, item["size"], "bytes=0-1048575") as (response, count, _):
        data = response.read(count)
    length = int.from_bytes(data[:8], "little")
    assert len(data) == count and 0 < length <= count - 8
    header = json.loads(data[8:8 + length])
    metadata = header.pop("__metadata__", {})
    assert max(t["data_offsets"][1] for t in header.values()) + 8 + length == item["size"]
    # Native family detection only needs keys and shapes. Meta tensors have no storage.
    state = {k: torch.empty(v["shape"], device="meta") for k, v in header.items()}
    if item["type"] == "text_encoders":
        assert sd.detect_te_model(state) == sd.TEModel.T5_XXL
        wan = item["file"].endswith("umt5_xxl_fp8_e4m3fn_scaled.safetensors")
        assert state["shared.weight"].shape == (256384 if wan else 32128, 4096)
        assert ("spiece_model" in state) == wan
        family = "UMT5 XXL" if wan else "T5 XXL"
    elif item["type"] == "vae":
        assert "decoder.upsamples.0.upsamples.0.residual.2.weight" in state
        assert state["decoder.head.2.weight"].shape == (12, 256, 3, 3, 3)
        family = "Wan 2.2 VAE"
    else:
        prefix = "model.diffusion_model." if item["type"] == "checkpoints" else ""
        config = model_detection.model_config_from_unet(state, prefix, metadata=metadata)
        family = type(config).__name__
        if not prefix:
            assert family == "WAN22_T2V" and state["patch_embedding.weight"].shape[1] == 48
        elif item["file"] == "svd_xt.safetensors":
            assert family == "SVD_img2vid" and config.clip_vision_prefix + "conv1.weight" in state
            assert "first_stage_model.decoder.conv_out.weight" in state
        else:
            assert family == "LTXV" and "vae.decoder.up_blocks.0.res_blocks.0.conv1.conv.weight" in state
    print(item["file"], family, item["size"], "bytes, anonymous HEAD and range OK")


def to_prompt(graph, info):
    """Map GUI slots and ordered widgets using the pinned /object_info schema."""
    links = {key: [str(src), slot] for key, src, slot, *_ in graph["links"]}
    prompt = {}
    for node in graph["nodes"]:
        kind = node["type"]
        spec = info[kind]
        assert spec["python_module"] == "nodes" or spec["python_module"].startswith("comfy_extras.")
        assert spec["output"] == [o["type"] for o in node["outputs"]]
        assert spec["output_name"] == [o["name"] for o in node["outputs"]]
        ports = {p["name"]: p for p in node["inputs"]}
        values = iter(node["widgets_values"])
        inputs = {}

        def consume(fields, prefix=""):
            for group in ("required", "optional"):
                for key, field in fields.get(group, {}).items():
                    name = prefix + key
                    if name in ports:
                        port = ports[name]
                        assert port["type"] == field[0]
                        if port["link"] is None:
                            assert group == "optional"
                        else:
                            inputs[name] = links[port["link"]]
                        continue
                    value = next(values)
                    options = field[1] if len(field) > 1 else {}
                    if options.get("image_upload"):
                        assert value == ""
                        value = "synthetic.png"
                    if kind == "CLIPTextEncode" and "Run" in node["title"]:
                        assert value == ""
                        value = "motion"
                    inputs[name] = value
                    if options.get("control_after_generate"):
                        assert next(values) == "randomize"
                    if field[0] == "COMFY_DYNAMICCOMBO_V3":
                        choice = next(o for o in options["options"] if o["key"] == value)
                        consume(choice["inputs"], name + ".")

        consume(spec["input"])
        assert list(values) == []
        assert list(ports) == [key for group in ("required", "optional")
                               for key in spec["input"].get(group, {}) if key in ports]
        prompt[str(node["id"])] = {"class_type": kind, "inputs": inputs}
    return prompt


async def probe(prompt, root):
    """Exercise native conditioning and output with deterministic stand-ins for weights."""
    import av
    import execution
    import nodes
    import torch

    kinds = {n["class_type"] for n in prompt.values()}
    fps, = [n["inputs"]["fps"] for n in prompt.values() if n["class_type"] == "CreateVideo"]
    svd = "SVD_img2vid_Conditioning" in kinds
    wan = "Wan22ImageToVideoLatent" in kinds
    count = 25 if svd else 49
    ramp = torch.linspace(0, 1, count).reshape(count, 1, 1, 1).expand(count, 32, 64, 3)
    encoded_shape = (1, 48, 1, 30, 52) if wan else (1, 4, 72, 128)
    vae = SimpleNamespace(encode=lambda x: x.mean().expand(encoded_shape),
                          decode=lambda _: ramp if svd else ramp[None])
    clip = SimpleNamespace(tokenize=len, encode_from_tokens_scheduled=lambda n: [[torch.tensor(n), {}]])
    vision = SimpleNamespace(encode_image=lambda x: SimpleNamespace(image_embeds=x.mean((1, 2))))
    stand_ins = {
        "CLIPLoader": [clip], "VAELoader": [vae], "UNETLoader": [None],
        "CheckpointLoaderSimple": [None, None, vae],
        "ImageOnlyCheckpointLoader": [None, vision, vae],
        "ModelSamplingSD3": [None], "VideoLinearCFGGuidance": [None],
    }

    # Resolve the actual prompt links through ComfyUI even for the synthetic run.
    cache = {}
    source = SimpleNamespace(get_cache=lambda uid, _: cache[uid])
    for uid, node in prompt.items():
        kind = node["class_type"]
        cls = nodes.NODE_CLASS_MAPPINGS[kind]
        args, missing, v3 = execution.get_input_data(node["inputs"], cls, uid, source)
        assert not missing, (kind, missing)
        ui = {}
        if kind in stand_ins:
            outputs = [[v] for v in stand_ins[kind]]
        elif kind in ("KSampler", "SamplerCustom"):
            # Inspect the sampler's real inputs and pass its latent through without denoising.
            pos, neg = args["positive"][0][0], args["negative"][0][0]
            assert pos[0].any() and not neg[0].any()
            latent = args["latent_image"][0]
            samples = latent["samples"]
            if svd:
                assert samples.shape == (count, 4, 72, 128)
                assert pos[1]["concat_latent_image"].any() and not neg[1]["concat_latent_image"].any()
                assert pos[1]["fps"] == fps
            elif wan:
                assert samples.shape == (1, 48, 13, 30, 52) and samples[:, :, 0].mean() > 0
                mask = latent["noise_mask"]
                assert not mask[:, :, 0].any() and mask[:, :, 1:].all()
            else:
                assert samples.shape == (1, 128, 7, 14, 24)
                assert pos[1]["frame_rate"] == neg[1]["frame_rate"] == fps
                sigmas = args["sigmas"][0]
                assert sigmas[0] == 1 and sigmas[-1] == 0 and (sigmas.diff() < 0).all()
            outputs = [[latent]]
        else:
            assert kind in {"LoadImage", "CLIPTextEncode", "Wan22ImageToVideoLatent", "LTXVConditioning",
                            "EmptyLTXVLatentVideo", "LTXVScheduler", "KSamplerSelect", "SVD_img2vid_Conditioning",
                            "VAEDecode", "CreateVideo", "SaveVideo"}
            outputs, ui, _, _ = await execution.get_output_data("video", uid, cls(), args, v3_data=v3)
            if kind == "VAEDecode":
                assert outputs[0][0].shape == ramp.shape
        cache[uid] = execution.CacheEntry(ui, outputs)
    assert kind == "SaveVideo"
    result, = ui["images"]
    assert ui["animated"] == [True] and result["type"] == "output"
    path = root / "output" / result["subfolder"] / result["filename"]
    with av.open(str(path)) as clip:
        stream = clip.streams.video[0]
        assert path.suffix == ".mp4" and stream.codec_context.name == "h264"
        assert stream.average_rate == fps
        means = [f.to_ndarray(format="rgb24").mean() for f in clip.decode(video=0)]
        assert len(means) == count and means[-1] - means[0] > 240
    print("Validated prompt and synthetic H.264 preview:", path.name, count, "frames at", fps, "fps")


async def check(root, hub):
    import comfy.options
    comfy.options.enable_args_parsing()
    import comfyui_version
    import nodes
    import execution
    from app.assets.manager import default_asset_manager
    from PIL import Image
    from server import PromptServer

    assert comfyui_version.__version__ == "0.49.3" and version("comfyui-frontend-package") == "1.61.21"
    presets = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((ROOT / "presets/video").glob("*.json"))]
    assert len(presets) == 3
    for preset in presets:
        for item in models.validate_models(preset["files"]):
            folder = root / "models" / item["type"]
            folder.mkdir(parents=True, exist_ok=True)
            (folder / Path(item["file"]).name).touch()
            if hub:
                check_source(item)
    (root / "input").mkdir(exist_ok=True)
    Image.new("RGB", (64, 32), "white").save(root / "input" / "synthetic.png")
    server = PromptServer(asyncio.get_running_loop(), default_asset_manager())
    await nodes.init_extra_nodes(init_custom_nodes=False, init_api_nodes=False)
    handler = next(r.handler for r in server.routes if r.path == "/object_info")
    info = json.loads((await handler(None)).body)
    for preset in presets:
        prompt = to_prompt(preset["workflow"], info)
        valid, error, outputs, errors = await execution.validate_prompt(preset["id"], prompt, None)
        assert valid and not errors, (error, errors)
        assert [prompt[uid]["class_type"] for uid in outputs] == ["SaveVideo"]
        await probe(prompt, root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", required=True, type=Path, help="ComfyUI 0.49.3 source directory")
    parser.add_argument("--hub", action="store_true", help="Check anonymous Hub access and weight headers")
    args = parser.parse_args()
    sys.path.insert(0, str(args.cpu.resolve()))
    with tempfile.TemporaryDirectory() as temp:
        os.environ.update(HOME=temp, HF_HUB_OFFLINE="1")
        sys.argv = [sys.argv[0], "--cpu", "--offline", "--base-directory", temp]
        asyncio.run(check(Path(temp), args.hub))
