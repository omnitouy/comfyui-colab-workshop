"""Exercise the complete preset inventory and malformed synthetic choices."""

import ast
import json
from pathlib import Path
import re

import pytest

from colab import build_notebook as builder


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr(builder, "ROOT", tmp_path)
    tasks = ("create", "edit", "video")
    order = {task: tuple(task + "-" + slug for slug in ("example", "1", "2")) for task in tasks}
    monkeypatch.setattr(builder, "PRESET_IDS", order)
    for task in tasks:
        for slug in ("example", "1", "2"):
            write(tmp_path / "presets", example(task, slug))
    return tmp_path / "presets"


def example(task="create", slug="example"):
    return {
        "id": f"{task}-{slug}", "task": task, "name": f"Example {slug}",
        "description": "A literal 'quote', </script> and `${example}`.",
        "requirements": "Check memory first.",
        "files": [{"type": "checkpoints", "repo": "example/model", "revision": "a" * 40,
                   "file": "weights/example.safetensors", "size": 45, "sha256": "b" * 64}],
        "workflow": {
            "version": 0.4, "last_node_id": 4, "last_link_id": 1,
            "nodes": [
                {"id": 1, "type": "CheckpointLoaderSimple", "inputs": [],
                 "pos": [0, 0], "size": [250, 120], "order": 0, "flags": {}, "properties": {}, "mode": 0,
                 "outputs": [{"name": "CLIP", "type": "CLIP", "links": [1]}],
                 "widgets_values": ["example.safetensors"]},
                {"id": 2, "type": "CLIPTextEncode", "inputs": [{"name": "clip", "type": "CLIP", "link": 1}],
                 "pos": [330, 0], "size": [250, 120], "order": 1, "flags": {}, "properties": {}, "mode": 0,
                 "outputs": [], "widgets_values": [""]},
                {"id": 3, "type": "SaveVideo" if task == "video" else "PreviewImage",
                 "pos": [660, 0], "size": [250, 120], "order": 2, "flags": {}, "properties": {}, "mode": 0},
                {"id": 4, "type": "LoadImage" if task != "create" else "CLIPTextEncode",
                 "pos": [330, 200], "size": [250, 120], "order": 3, "flags": {}, "properties": {},
                 "mode": 0, "widgets_values": [""]},
            ],
            "links": [[1, 1, 0, 2, 0, "CLIP"]],
        },
    }


def write(root, data):
    path = root / data["task"] / (data["id"] + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return path


def test_all_presets_are_embedded_only_as_data(project, monkeypatch):
    original = (builder.HERE / "extension/web/models.js").read_text()
    data = [example(task, i) for task in ("create", "edit", "video") for i in ("example", "1", "2")]
    for preset in reversed(data):
        write(project, preset)
    files = builder.extension_files()
    assert files.keys() == {"web/models.js", "models.py", "__init__.py"}
    script = files["web/models.js"]
    assert script != original
    encoded = re.search(r"^const presets = JSON.parse\((.*)\);$", script, re.M)[1]
    assert json.loads(json.loads(encoded)) == data
    assert "</script>" not in script
    assert builder.extension_files() == files
    monkeypatch.setattr(builder, "ROOT", builder.HERE.parent)
    source = "".join(json.loads(builder.assemble([], files))["cells"][-1]["source"])
    assignments = {n.targets[0].id: n.value for n in ast.parse(source).body
                   if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)}
    assert ast.literal_eval(assignments["EXTENSION_FILES"]) == files
    assert ast.literal_eval(assignments["SELECTION"]) == []
    assert len(ast.literal_eval(assignments["WORKFLOWS"])) == 2


@pytest.mark.parametrize("changes", [
    {"unknown": True}, {"name": ""}, {"description": None}, {"requirements": []},
    {"task": "edit"}, {"id": "create-other"}, {"id": "edit-example"}, {"files": []},
    {"workflow": {"1": {"class_type": "Anything"}}}, {"workflow": {"nodes": [], "links": []}},
])
def test_reject_bad_choice(project, changes):
    data = example()
    path = write(project, data)
    path.write_text(json.dumps(data | changes))
    with pytest.raises(ValueError):
        builder.extension_files()


@pytest.mark.parametrize("changes", [
    {"revision": "main"}, {"revision": "A" * 40}, {"type": "checkpoint"},
    {"size": True}, {"size": 0}, {"size": 2**53}, {"sha256": "A" * 64},
    {"file": "../example.safetensors"}, {"repo": "x/y/z"}, {"url": "forbidden"},
])
def test_reject_bad_component(project, changes):
    data = example()
    data["files"][0].update(changes)
    write(project, data)
    with pytest.raises(ValueError):
        builder.extension_files()


def test_gui_version_one_links_are_checked_without_rewriting_the_workflow(project):
    data = example()
    graph = data["workflow"]
    graph["version"] = 1
    graph["state"] = {"lastNodeId": graph.pop("last_node_id"), "lastLinkId": graph.pop("last_link_id"),
                      "lastGroupId": 0, "lastRerouteId": 0}
    graph["links"] = [{"id": 1, "origin_id": 1, "origin_slot": 0, "target_id": 2,
                       "target_slot": 0, "type": "CLIP"}]
    write(project, data)
    assert next(p for p in builder.load_presets() if p["id"] == data["id"]) == data
    graph["links"][0]["origin_slot"] = 3
    write(project, data)
    with pytest.raises(ValueError):
        builder.load_presets()


@pytest.mark.parametrize("changes", [
    {"version": None}, {"version": 1}, {"last_node_id": 1}, {"last_link_id": 0},
    {"definitions": {"subgraphs": []}},
])
def test_reject_incomplete_gui_metadata(project, changes):
    data = example()
    data["workflow"].update(changes)
    write(project, data)
    with pytest.raises(ValueError):
        builder.extension_files()


@pytest.mark.parametrize("part", [".", "edit", *[
    f"{task}/{task}-{slug}.json" for task in ("create", "edit", "video")
    for slug in ("example", "1", "2")
]])
def test_missing_preset_is_fatal(project, part):
    (project / part).rename(project.parent / "removed")
    with pytest.raises(ValueError):
        builder.extension_files()


@pytest.mark.parametrize("kind", ["CLIPTextEncode", "TextEncodeQwenImageEditPlus", "LoadImage"])
@pytest.mark.parametrize("value", [[], ["private"], ["", "private"]])
def test_user_inputs_must_start_empty(project, kind, value):
    data = example()
    data["workflow"]["nodes"][1].update(type=kind, widgets_values=value)
    write(project, data)
    with pytest.raises(ValueError):
        builder.extension_files()


def test_real_choices_share_exact_destinations_and_only_blank_inputs():
    choices = builder.load_presets()
    common = {}
    for choice in choices:
        for node in choice["workflow"]["nodes"]:
            if "TextEncode" in node["type"] or node["type"] == "LoadImage":
                assert node["widgets_values"] == [""]
        for entry in choice["files"]:
            key = entry["type"], Path(entry["file"]).name.casefold()
            common.setdefault(key, []).append(entry)
    assert len(common) == 15
    assert {name for (_, name), entries in common.items() if len(entries) > 1} == {
        "sd_xl_base_1.0.safetensors", "qwen_image_vae.safetensors", "qwen_2.5_vl_7b_fp8_scaled.safetensors"}
    for entries in common.values():
        assert all(entry == entries[0] for entry in entries)


@pytest.mark.parametrize("error", ["wrong_folder", "disabled", "missing_prompt", "missing_output"])
def test_reject_incomplete_real_recipe(tmp_path, monkeypatch, error):
    import shutil
    root = tmp_path / "presets"
    shutil.copytree(builder.ROOT / "presets", root)
    monkeypatch.setattr(builder, "ROOT", tmp_path)
    path = root / "create/create-sdxl.json"
    data = json.loads(path.read_bytes())
    nodes = data["workflow"]["nodes"]
    if error == "wrong_folder":
        data["files"][0]["type"] = "vae"
    elif error == "disabled":
        nodes[0]["mode"] = 2
    elif error == "missing_prompt":
        for node in nodes:
            if node["type"] == "CLIPTextEncode":
                node["type"] = "Other"
    else:
        next(n for n in nodes if n["type"] == "PreviewImage")["type"] = "Other"
    write(root, data)
    with pytest.raises(ValueError):
        builder.extension_files()


@pytest.mark.parametrize("error", ["missing", "collision", "duplicate", "link", "widget",
                                   "slot", "input", "empty", "overflow", "extra", "symlink",
                                   "position", "prompt"])
def test_reject_incomplete_or_ambiguous_choices(project, error):
    data = example()
    graph = data["workflow"]
    if error == "missing":
        del data["files"][0]["sha256"]
    if error == "collision":
        write(project, data)
        data = example("video")
        data["files"][0]["revision"] = "c" * 40
    if error == "link":
        graph["links"][0][1] = 4
    if error == "widget":
        graph["nodes"][0]["widgets_values"] = ["other.safetensors"]
    if error == "slot":
        graph["nodes"][0]["outputs"][0]["links"] = []
    if error == "input":
        graph["nodes"][1]["inputs"][0]["link"] = 2
    if error == "empty":
        graph["links"] = []
    if error == "position":
        del graph["nodes"][0]["pos"]
    if error == "prompt":
        graph["nodes"][1]["widgets_values"] = ["Prefilled"]
    if error == "overflow":
        data["files"].append(data["files"][0] | {"file": "extra.safetensors", "size": 2**53 - 1})
        graph["nodes"][0]["widgets_values"].append("extra.safetensors")
    if error == "extra":
        for i in range(3):
            write(project, example(slug=str(i)))
    path = write(project, data)
    if error == "duplicate":
        path.write_text('{"name":"other",' + path.read_text()[1:])
    if error == "symlink":
        path.symlink_to(path.rename(project.parent / "other.json"))
    with pytest.raises(ValueError):
        builder.extension_files()
