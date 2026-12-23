"""Offline checks for the three text-to-image presets."""

import json
from pathlib import Path
import re

import pytest

from colab.models import validate_models
from test_workflows import graph_nodes


CREATE = Path(__file__).resolve().parents[1] / "presets" / "create"
SDXL = "create-sdxl"
FLUX = "create-flux-schnell"
QWEN = "create-qwen-image"
SOURCES = {
    SDXL: ("stabilityai/stable-diffusion-xl-base-1.0", {
        "checkpoints": "sd_xl_base_1.0.safetensors",
    }),
    FLUX: ("Comfy-Org/Flux-1-Schnell", {
        "checkpoints": "flux1-schnell-fp8.safetensors",
    }),
    QWEN: ("Comfy-Org/Qwen-Image", {
        "diffusion_models": "split_files/diffusion_models/qwen_image_fp8_e4m3fn.safetensors",
        "text_encoders": "split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors",
        "vae": "split_files/vae/qwen_image_vae.safetensors",
    }),
}


def read_preset(key):
    path = CREATE / f"{key}.json"
    assert path.is_file(), key
    return json.loads(path.read_text(encoding="utf-8"))


def test_create_selection():
    assert {p.stem for p in CREATE.glob("*.json")} == SOURCES.keys()
    files = []
    for key, (repo, paths) in SOURCES.items():
        preset = read_preset(key)
        assert set(preset) == {"id", "task", "name", "description", "requirements", "files", "workflow"}
        assert preset["id"] == key and preset["task"] == "create"
        for field in ("name", "description", "requirements"):
            assert preset[field].strip()
        assert {f["type"]: f["file"] for f in preset["files"]} == paths
        assert len({f["revision"] for f in preset["files"]}) == 1
        for f in preset["files"]:
            assert set(f) == {"type", "repo", "revision", "file", "size", "sha256"}
            assert f["repo"] == repo
            assert re.fullmatch("[0-9a-f]{40}", f["revision"])
            assert re.fullmatch("[0-9a-f]{64}", f["sha256"])
            files.append(f)
    assert validate_models(files) == files


@pytest.mark.parametrize("key", SOURCES)
def test_create_graph(key):
    preset = read_preset(key)
    graph = preset["workflow"]
    nodes = {n["id"]: n for n in graph_nodes(graph)}
    links = {link[0]: link[1:3] for link in graph["links"]}
    names = {f["type"]: Path(f["file"]).name for f in preset["files"]}
    visited = set()

    def check(node, kind, values):
        visited.add(node["id"])
        assert node["type"] == kind
        assert node["widgets_values"] == values
        return node

    def source(node, port, slot=0):
        link, = [i["link"] for i in node["inputs"] if i["name"] == port]
        uid, index = links[link]
        assert index == slot
        return nodes[uid]

    preview, = [n for n in nodes.values() if n["type"] == "PreviewImage"]
    check(preview, "PreviewImage", [])
    decode = check(source(preview, "images"), "VAEDecode", [])
    sampler = source(decode, "samples")
    settings = {
        SDXL: [25, 6, "dpmpp_2m", "karras"],
        FLUX: [4, 1, "euler", "simple"],
        QWEN: [50, 4, "euler", "simple"],
    }
    check(sampler, "KSampler", [0, "randomize", *settings[key], 1])
    latent = "EmptyLatentImage" if key == SDXL else "EmptySD3LatentImage"
    check(source(sampler, "latent_image"), latent, [1024, 1024, 1])
    positive = check(source(sampler, "positive"), "CLIPTextEncode", [""])
    assert "Run" in positive["title"]
    negative = source(sampler, "negative")
    if key == FLUX:
        check(negative, "ConditioningZeroOut", [])
        assert source(negative, "conditioning") is positive
    else:
        check(negative, "CLIPTextEncode", [""])
        assert positive is not negative
        assert source(negative, "clip", 0 if key == QWEN else 1) is source(
            positive, "clip", 0 if key == QWEN else 1)

    model = source(sampler, "model")
    if key == QWEN:
        check(model, "ModelSamplingAuraFlow", [3.1, "flow"])
        check(source(model, "model"), "UNETLoader", [names["diffusion_models"], "default"])
        check(source(positive, "clip"), "CLIPLoader", [names["text_encoders"], "qwen_image", "default"])
        check(source(decode, "vae"), "VAELoader", [names["vae"]])
    else:
        check(model, "CheckpointLoaderSimple", [names["checkpoints"]])
        assert source(positive, "clip", 1) is source(decode, "vae", 2) is model
    assert visited == nodes.keys()
