"""Check the two LiteGraph workflows without generating images."""

import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
GRAPHS = ("text-to-image.json", "image-to-image.json")


def graph_nodes(graph):
    nodes = {node["id"]: node for node in graph["nodes"]}
    assert len(nodes) == len(graph["nodes"])
    assert graph["last_node_id"] == max(nodes)
    assert graph["version"] == 0.4
    links = {}
    for key, src, out, dst, slot, kind in graph["links"]:
        assert key not in links
        links[key] = (src, out, dst, slot)
        source = nodes[src]["outputs"][out]
        target = nodes[dst]["inputs"][slot]
        assert source["type"] == target["type"] == kind
        assert key in source["links"] and key == target["link"]
        assert nodes[src]["order"] < nodes[dst]["order"]
    assert graph["last_link_id"] == max(links)
    for uid, node in nodes.items():
        assert node["mode"] == 0 and not node["flags"].get("collapsed")
        for slot, inp in enumerate(node["inputs"]):
            assert links[inp["link"]][2:] == (uid, slot)
        for out, port in enumerate(node["outputs"]):
            for key in port["links"] or []:
                assert links[key][:2] == (uid, out)
    return list(nodes.values())


@pytest.mark.parametrize("filename", GRAPHS)
def test_graph(filename):
    path = ROOT / "workflows" / filename
    assert path.is_file(), filename
    nodes = graph_nodes(json.loads(path.read_text(encoding="utf-8")))
    image = filename.startswith("image")
    kinds = ["CheckpointLoaderSimple", "CLIPTextEncode", "CLIPTextEncode",
             "KSampler", "VAEDecode", "PreviewImage"]
    kinds += ["LoadImage", "VAEEncode"] if image else ["EmptyLatentImage"]
    assert sorted(n["type"] for n in nodes) == sorted(kinds)
    for node in nodes:
        values = node["widgets_values"]
        if node["type"] in ("CLIPTextEncode", "CheckpointLoaderSimple", "LoadImage"):
            assert values == [""]
        if node["type"] == "CheckpointLoaderSimple":
            assert "all-in-one" in node["title"] and node["size"][0] >= 300
        if node["type"] == "KSampler":
            assert len(values) == 7
            assert (0 < values[-1] < 1) if image else values[-1] == 1
            assert [i["name"] for i in node["inputs"]] == [
                "model", "positive", "negative", "latent_image"]
