"""Opt-in CPU check. Run python -B tests/create_check.py --cpu /path/to/ComfyUI."""

import argparse
import asyncio
from importlib.metadata import version
import json
from pathlib import Path
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from colab.models import validate_models


def to_prompt(graph, info):
    """Translate these flat GUI graphs using ComfyUI's input and widget order."""
    links = {key: [str(src), slot] for key, src, slot, *_ in graph["links"]}
    prompt = {}
    for node in graph["nodes"]:
        kind = node["type"]
        spec = info[kind]
        assert spec["python_module"] in {
            "nodes", "comfy_extras.nodes_sd3", "comfy_extras.nodes_model_advanced"}
        assert spec["output"] == [o["type"] for o in node["outputs"]]
        assert spec["output_name"] == [o["name"] for o in node["outputs"]]
        assert [o["slot_index"] for o in node["outputs"]] == list(range(len(spec["output"])))
        wired = {i["name"]: i for i in node["inputs"]}
        values = iter(node["widgets_values"])
        inputs = {}
        for group in ("required", "optional"):
            for name in spec["input_order"].get(group, []):
                field = spec["input"][group][name]
                if name in wired:
                    port = wired.pop(name)
                    assert port["type"] == field[0]
                    inputs[name] = links[port["link"]]
                else:
                    inputs[name] = next(values)
                    if len(field) > 1 and field[1].get("control_after_generate"):
                        assert next(values) == "randomize"
        assert not wired and not list(values), kind
        prompt[str(node["id"])] = {"class_type": kind, "inputs": inputs}
    return prompt


async def check(presets):
    import comfyui_version
    import execution
    import nodes
    import server
    from aiohttp.test_utils import TestClient, TestServer
    from app.assets.manager import default_asset_manager

    assert comfyui_version.__version__ == "0.49.3"
    assert version("comfyui-frontend-package") == "1.61.21"
    service = server.PromptServer(asyncio.get_running_loop(), default_asset_manager())
    await nodes.init_extra_nodes(init_custom_nodes=False, init_api_nodes=False)
    service.app.add_routes(service.routes)
    async with TestClient(TestServer(service.app)) as client:
        response = await client.get("/object_info")
        response.raise_for_status()
        info = await response.json()

    for preset in presets:
        prompt = to_prompt(preset["workflow"], info)
        ok, error, outputs, errors = await execution.validate_prompt(preset["id"], prompt, None)
        assert ok and not errors, (error, errors)
        assert [prompt[uid]["class_type"] for uid in outputs] == ["PreviewImage"]
        print(preset["id"], "· Native prompt valid with temporary filenames and no weights.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=Path, required=True, help="ComfyUI 0.49.3 source directory")
    args = parser.parse_args()
    paths = sorted((ROOT / "presets" / "create").glob("*.json"))
    presets = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    assert len(presets) == 3
    with tempfile.TemporaryDirectory() as temp:
        for preset in presets:
            for entry in validate_models(preset["files"]):
                folder = Path(temp) / "models" / entry["type"]
                folder.mkdir(parents=True, exist_ok=True)
                (folder / Path(entry["file"]).name).touch(exist_ok=False)

        sys.path.insert(0, str(args.cpu.resolve()))
        sys.argv = [sys.argv[0], "--cpu", "--offline", "--disable-assets",
                    "--disable-all-custom-nodes", "--base-directory", temp]
        import comfy.options

        comfy.options.enable_args_parsing()
        asyncio.run(asyncio.wait_for(check(presets), timeout=120))
