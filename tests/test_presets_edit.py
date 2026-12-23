"""Offline invariants for the edit gallery. No ComfyUI or model files needed."""

from pathlib import Path
import re

import pytest

from colab.build_notebook import strict_json
from colab.models import validate_models


EDIT = Path(__file__).resolve().parents[1] / "presets" / "edit"
QWEN = "edit-qwen-image-edit-2509"
FLUX = "edit-flux2-klein-4b"
SDXL = "edit-sdxl"
PRESETS = (QWEN, FLUX, SDXL)
SOURCES = {
    QWEN: {
        "split_files/diffusion_models/qwen_image_edit_2509_fp8_e4m3fn.safetensors": "Comfy-Org/Qwen-Image-Edit",
        "split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors": "Comfy-Org/Qwen-Image",
        "split_files/vae/qwen_image_vae.safetensors": "Comfy-Org/Qwen-Image",
    },
    FLUX: {
        "flux-2-klein-4b-fp8.safetensors": "black-forest-labs/FLUX.2-klein-4b-fp8",
        "split_files/text_encoders/qwen_3_4b.safetensors": "Comfy-Org/Flux-2-Klein-4B",
        "split_files/vae/flux2-vae.safetensors": "Comfy-Org/Flux-2-Klein-4B",
    },
    SDXL: {"sd_xl_base_1.0.safetensors": "stabilityai/stable-diffusion-xl-base-1.0"},
}
LOADERS = {
    "CheckpointLoaderSimple": "checkpoints",
    "UNETLoader": "diffusion_models",
    "CLIPLoader": "text_encoders",
    "VAELoader": "vae",
}


def preset(key):
    path = EDIT / f"{key}.json"
    assert path.is_file(), key
    return strict_json(path.read_text(encoding="utf-8"))


def test_edit_gallery_has_three_presets_with_compatible_sources():
    assert {p.stem for p in EDIT.glob("*.json")} == set(PRESETS)
    files = []
    for key in PRESETS:
        for entry in preset(key)["files"]:
            if entry not in files:
                files.append(entry)
    assert validate_models(files) == files


@pytest.mark.parametrize("key", PRESETS)
def test_edit_manifest(key):
    item = preset(key)
    assert set(item) == {"id", "task", "name", "description", "requirements", "files", "workflow"}
    assert item["id"] == key and item["task"] == "edit"
    assert re.fullmatch("edit-[a-z0-9-]+", item["id"])
    assert item["name"].strip() and item["requirements"].strip()
    assert ("img2img" if key == SDXL else "instruction") in item["description"].lower()
    files = item["files"]
    assert validate_models(files) == files
    assert {f["file"]: f["repo"] for f in files} == SOURCES[key]
    for entry in files:
        assert set(entry) == {"type", "repo", "revision", "file", "size", "sha256"}
        assert re.fullmatch("[0-9a-f]{40}", entry["revision"])
        assert re.fullmatch("[0-9a-f]{64}", entry["sha256"])
    declared = sorted((entry["type"], Path(entry["file"]).name) for entry in files)
    loaded = sorted((LOADERS[n["type"]], n["widgets_values"][0])
                    for n in item["workflow"]["nodes"] if n["type"] in LOADERS)
    assert declared == loaded
    if key == SDXL:
        assert files[0]["type"] == "checkpoints"
        assert files[0]["file"] == "sd_xl_base_1.0.safetensors"


def graph(key):
    workflow = preset(key)["workflow"]
    assert workflow["version"] == 0.4
    nodes = {n["id"]: n for n in workflow["nodes"]}
    assert len(nodes) == len(workflow["nodes"])
    assert max(nodes) == workflow["last_node_id"]
    edges = {}
    sources = {}
    for link, origin, out, target, slot, kind in workflow["links"]:
        src, dst = nodes[origin], nodes[target]
        assert src["order"] < dst["order"]
        port, socket = src["outputs"][out], dst["inputs"][slot]
        assert port["slot_index"] == out
        assert port["type"] == socket["type"] == kind
        assert link in port["links"] and link == socket["link"]
        assert link not in edges
        edges[link] = origin, out, target, slot
        sources[target, socket["name"]] = src
    assert max(edges) == workflow["last_link_id"]
    for uid, node in nodes.items():
        assert node["mode"] == 0
        for slot, port in enumerate(node["outputs"]):
            for link in port["links"]:
                assert edges[link][:2] == (uid, slot)
        for slot, socket in enumerate(node["inputs"]):
            if socket["link"] is None:
                assert node["type"] == "TextEncodeQwenImageEditPlus"
                assert socket["name"] in {"vae", "image2", "image3"}
            else:
                assert edges[socket["link"]][2:] == (uid, slot)
        if node["type"] in {"LoadImage", "CLIPTextEncode", "TextEncodeQwenImageEditPlus"}:
            assert node["widgets_values"] == [""]

    def one(kind):
        result, = [n for n in nodes.values() if n["type"] == kind]
        return result

    def source(node, name):
        return sources[node["id"], name]

    return one, source


@pytest.mark.parametrize("key", PRESETS)
def test_uploaded_image_reaches_preview(key):
    one, source = graph(key)
    encode, decode = one("VAEEncode"), one("VAEDecode")
    sampler = one("SamplerCustomAdvanced" if key == FLUX else "KSampler")
    resize = one("ImageScaleToTotalPixels")
    assert source(resize, "image") is one("LoadImage")
    assert resize["widgets_values"] == ["area", 1, 16 if key == FLUX else 8]
    assert source(encode, "pixels") is resize
    assert source(decode, "samples") is sampler
    assert decode["inputs"][0]["link"] in sampler["outputs"][0]["links"]
    vae = one("CheckpointLoaderSimple" if key == SDXL else "VAELoader")
    assert source(encode, "vae") is source(decode, "vae") is vae
    assert source(one("PreviewImage"), "images") is decode
    if key == FLUX:
        assert source(sampler, "latent_image") is one("EmptyFlux2LatentImage")
        return
    assert source(sampler, "latent_image") is encode
    seed, control, steps, cfg, method, schedule, denoise = sampler["widgets_values"]
    assert (seed, control) == (0, "randomize")
    if key == QWEN:
        assert (steps, cfg, method, schedule, denoise) == (40, 4, "euler", "simple", 1)
        assert source(sampler, "model") is one("CFGNorm")
        assert source(one("CFGNorm"), "model") is one("UNETLoader")
    else:
        assert source(sampler, "model") is vae
        assert 0 < denoise < 1
        positive, negative = source(sampler, "positive"), source(sampler, "negative")
        assert positive["type"] == "CLIPTextEncode" and source(positive, "clip") is vae
        assert cfg > 1 and positive is not negative
        assert negative["type"] == "CLIPTextEncode" and source(negative, "clip") is vae


def test_klein_uses_one_reference_and_samples_at_the_resized_dimensions():
    one, source = graph(FLUX)
    sampler = one("SamplerCustomAdvanced")
    assert source(sampler, "noise") is one("RandomNoise")
    assert one("RandomNoise")["widgets_values"] == [0, "randomize"]
    assert source(sampler, "sampler") is one("KSamplerSelect")
    assert one("KSamplerSelect")["widgets_values"] == ["euler"]
    assert source(sampler, "sigmas") is one("Flux2Scheduler")
    assert one("Flux2Scheduler")["widgets_values"] == [4, 1024, 1024]
    assert one("EmptyFlux2LatentImage")["widgets_values"] == [1024, 1024, 1]
    size = one("GetImageSize")
    assert source(size, "image") is one("ImageScaleToTotalPixels")
    for target in (one("Flux2Scheduler"), one("EmptyFlux2LatentImage")):
        for index, name in enumerate(("width", "height")):
            socket = target["inputs"][index]
            assert socket["name"] == socket["widget"]["name"] == name
            assert source(target, name) is size
            assert socket["link"] in size["outputs"][index]["links"]

    guider = one("CFGGuider")
    assert source(sampler, "guider") is guider
    assert guider["widgets_values"] == [1]
    assert source(guider, "model") is one("UNETLoader")
    assert one("UNETLoader")["widgets_values"][1] == "default"
    instruction = one("CLIPTextEncode")
    assert source(instruction, "clip") is one("CLIPLoader")
    assert one("CLIPLoader")["widgets_values"][1:] == ["flux2", "default"]
    zero = one("ConditioningZeroOut")
    assert source(zero, "conditioning") is instruction
    for branch, conditioning in (("positive", instruction), ("negative", zero)):
        ref = source(guider, branch)
        assert ref["type"] == "ReferenceLatent"
        assert source(ref, "conditioning") is conditioning
        assert source(ref, "latent") is one("VAEEncode")


def test_qwen_uses_one_latent_grid_for_both_image_conditionings():
    one, source = graph(QWEN)
    assert one("CLIPLoader")["widgets_values"][1] == "qwen_image"
    prompts = []
    for branch in ("positive", "negative"):
        method = source(one("KSampler"), branch)
        assert method["type"] == "FluxKontextMultiReferenceLatentMethod"
        assert method["widgets_values"] == ["index_timestep_zero"]
        ref = source(method, "conditioning")
        assert ref["type"] == "ReferenceLatent"
        assert source(ref, "latent") is one("VAEEncode")
        text = source(ref, "conditioning")
        assert text["type"] == "TextEncodeQwenImageEditPlus"
        assert source(text, "clip") is one("CLIPLoader")
        assert source(text, "image1") is one("ImageScaleToTotalPixels")
        assert [i["name"] for i in text["inputs"] if i["link"] is not None] == ["clip", "image1"]
        prompts.append(text)
    assert prompts[0] is not prompts[1]
