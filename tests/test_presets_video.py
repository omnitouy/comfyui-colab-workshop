"""Offline checks for the three guided video graphs. No ComfyUI or weights needed."""

import json
from pathlib import Path
import re

import pytest

from colab.models import validate_models


DIRECTORY = Path(__file__).resolve().parents[1] / "presets" / "video"
IDS = ("video-wan-2-2-5b", "video-ltx-2b", "video-svd-xt")
LOADERS = {
    "UNETLoader": "diffusion_models",
    "CLIPLoader": "text_encoders",
    "VAELoader": "vae",
    "CheckpointLoaderSimple": "checkpoints",
    "ImageOnlyCheckpointLoader": "checkpoints",
}


def read(name):
    path = DIRECTORY / (name + ".json")
    assert path.is_file(), name
    return json.loads(path.read_text(encoding="utf-8"))


def test_video_choices():
    assert sorted(p.stem for p in DIRECTORY.glob("*.json")) == sorted(IDS)
    files = []
    for name in IDS:
        preset = read(name)
        assert set(preset) == {"id", "task", "name", "description", "requirements", "files", "workflow"}
        assert preset["id"] == name and preset["task"] == "video"
        assert all(preset[key].strip() for key in ("name", "description", "requirements"))
        for item in preset["files"]:
            assert set(item) == {"type", "repo", "revision", "file", "size", "sha256"}
            assert re.fullmatch("[0-9a-f]{40}", item["revision"])
            assert re.fullmatch("[0-9a-f]{64}", item["sha256"])
            files.append(item)
        installed = sorted((item["type"], Path(item["file"]).name) for item in preset["files"])
        loaded = sorted((LOADERS[n["type"]], n["widgets_values"][0])
                        for n in preset["workflow"]["nodes"] if n["type"] in LOADERS)
        assert installed == loaded
    assert validate_models(files) == files


def check_links(graph):
    nodes = {n["id"]: n for n in graph["nodes"]}
    assert graph["version"] == 0.4 and len(nodes) == len(graph["nodes"])
    assert graph["last_node_id"] == max(nodes)
    links = {}
    for key, src, out, dst, slot, kind in graph["links"]:
        assert key not in links and nodes[src]["order"] < nodes[dst]["order"]
        source, target = nodes[src]["outputs"][out], nodes[dst]["inputs"][slot]
        assert source["type"] == kind == target["type"]
        assert key in source["links"] and target["link"] == key
        links[key] = (src, out, dst, slot)
    assert graph["last_link_id"] == max(links)
    for uid, node in nodes.items():
        assert node["mode"] == 0 and not node["flags"].get("collapsed")
        for slot, port in enumerate(node["inputs"]):
            if port["link"] is None:
                assert (node["type"], port["name"]) == ("CreateVideo", "audio")
            else:
                assert links[port["link"]][2:] == (uid, slot)
        for slot, port in enumerate(node["outputs"]):
            assert port["slot_index"] == slot
            for key in port["links"]:
                assert links[key][:2] == (uid, slot)
    return nodes, links


@pytest.mark.parametrize("name", IDS)
def test_video_path(name):
    nodes, links = check_links(read(name)["workflow"])
    visited = set()

    def upstream(node, port, kind, slot=0):
        key, = [p["link"] for p in node["inputs"] if p["name"] == port]
        uid, index = links[key][:2]
        assert nodes[uid]["type"] == kind and index == slot
        visited.add(uid)
        return nodes[uid]

    def values(node):
        return node["widgets_values"]

    wan = name == "video-wan-2-2-5b"
    svd = name == "video-svd-xt"
    save, = [n for n in nodes.values() if n["type"] == "SaveVideo"]
    visited.add(save["id"])
    assert values(save)[1:] == ["mp4", "auto", "auto"]
    create = upstream(save, "video", "CreateVideo")
    fps, *options = values(create)
    assert options == ["auto", "sRGB", "auto", "none"]
    decode = upstream(create, "images", "VAEDecode")
    sampler = upstream(decode, "samples", "KSampler" if wan or svd else "SamplerCustom")
    if wan or svd:
        seed, control, steps, cfg, _, _, denoise = values(sampler)
        assert steps >= 15 and cfg > 1 and denoise == 1
    else:
        noise, seed, control, cfg = values(sampler)
        assert noise is True and cfg > 1
    assert isinstance(seed, int) and control == "randomize"
    if svd:
        guide = upstream(sampler, "model", "VideoLinearCFGGuidance")
        loader = upstream(guide, "model", "ImageOnlyCheckpointLoader")
        assert values(loader) == ["svd_xt.safetensors"]
        cond = upstream(sampler, "latent_image", "SVD_img2vid_Conditioning", 2)
        for slot, port in enumerate(("positive", "negative")):
            assert upstream(sampler, port, cond["type"], slot) == cond
        assert upstream(cond, "clip_vision", loader["type"], 1) == loader
        assert upstream(cond, "vae", loader["type"], 2) == loader
        assert upstream(decode, "vae", loader["type"], 2) == loader
        assert values(cond)[:3] == [1024, 576, 25] and values(cond)[4] == fps == 6
        assert values(upstream(cond, "init_image", "LoadImage")) == [""]
    else:
        if wan:
            shift = upstream(sampler, "model", "ModelSamplingSD3")
            assert values(upstream(shift, "model", "UNETLoader"))[0] == "wan2.2_ti2v_5B_fp16.safetensors"
            latent = upstream(sampler, "latent_image", "Wan22ImageToVideoLatent")
            assert values(upstream(latent, "start_image", "LoadImage")) == [""]
            vae = upstream(latent, "vae", "VAELoader")
            assert values(vae) == ["wan2.2_vae.safetensors"]
            assert upstream(decode, "vae", "VAELoader") == vae
            assert fps == 24
            cond = sampler
        else:
            loader = upstream(sampler, "model", "CheckpointLoaderSimple")
            assert values(loader) == ["ltx-video-2b-v0.9.5.safetensors"]
            assert upstream(decode, "vae", loader["type"], 2) == loader
            latent = upstream(sampler, "latent_image", "EmptyLTXVLatentVideo")
            schedule = upstream(sampler, "sigmas", "LTXVScheduler")
            assert upstream(schedule, "latent", latent["type"]) == latent
            assert values(upstream(sampler, "sampler", "KSamplerSelect")) == ["euler"]
            cond = upstream(sampler, "positive", "LTXVConditioning")
            assert upstream(sampler, "negative", "LTXVConditioning", 1) == cond
            assert values(cond) == [fps] and fps == 25
        width, height, frames, batch = values(latent)
        assert width % 32 == height % 32 == 0 and 0 < height <= width <= 832
        assert batch == 1 and 1 < frames <= 49 and (frames - 1) % (4 if wan else 8) == 0
        positive, negative = [upstream(cond, port, "CLIPTextEncode") for port in ("positive", "negative")]
        assert positive != negative and "Run" in positive["title"]
        for node in (positive, negative):
            assert values(node) == [""]
            clip = upstream(node, "clip", "CLIPLoader")
            assert values(clip)[1] == ("wan" if wan else "ltxv")
            assert values(clip)[0] == ("umt5_xxl_fp8_e4m3fn_scaled.safetensors" if wan
                                       else "t5xxl_fp8_e4m3fn_scaled.safetensors")
    assert visited == set(nodes)
