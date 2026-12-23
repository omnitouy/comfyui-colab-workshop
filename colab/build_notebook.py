"""Build the public notebook or a local copy without executing any cells."""

import argparse
import ast
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import stat
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MANIFEST = ROOT / "models.json"
BACKUP = ROOT / "models.local.json"
PUBLIC = ROOT / "ComfyUI.ipynb"
PERSONAL = ROOT / "ComfyUI.local.ipynb"
EMPTY = b"[]\n"
CELL_SOURCES = ("runtime.py", "tunnel.py", "panel.py")
ORIGINALS = ("text-to-image.json", "image-to-image.json")
PRESET_IDS = {
    "create": ("create-sdxl", "create-flux-schnell", "create-qwen-image"),
    "edit": ("edit-flux2-klein-4b", "edit-qwen-image-edit-2509", "edit-sdxl"),
    "video": ("video-wan-2-2-5b", "video-ltx-2b", "video-svd-xt"),
}
LOADERS = {
    "CheckpointLoaderSimple": "checkpoints", "ImageOnlyCheckpointLoader": "checkpoints",
    "CLIPLoader": "text_encoders", "UNETLoader": "diffusion_models", "VAELoader": "vae",
}


class LocalConflict(Exception):
    """Report file conflicts without printing the selection."""


def strict_json(data):
    def pairs(items):
        result = dict(items)
        if len(result) != len(items):
            raise ValueError("Duplicate JSON key.")
        return result

    def reject(_):
        raise ValueError("Invalid JSON number.")

    return json.loads(data, object_pairs_hook=pairs, parse_constant=reject)


def check_source(path):
    if path.resolve() != path or not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError("Invalid notebook source file.")


def validated_models(entries):
    engine = HERE / "models.py"
    check_source(engine)
    # A package named models can shadow even a checked models.py.
    spec = importlib.util.find_spec(f"{__package__}.models" if __package__ else "models")
    if spec is None or spec.origin != str(engine):
        raise ValueError("Unexpected validation module.")
    if __package__:
        from .models import validate_models
    else:
        from models import validate_models
    return validate_models(entries)


def check_node(node):
    if (not isinstance(node, dict) or type(node.get("id")) is not int
            or not isinstance(node.get("type"), str) or not node["type"]
            or not all(isinstance(node.get(k), dict) for k in ("flags", "properties"))
            or not all(type(node.get(k)) is int for k in ("order", "mode")) or node["mode"] != 0
            or not all(isinstance(node.get(k, []), list) for k in ("widgets_values", "inputs", "outputs"))):
        raise ValueError("Invalid preset node.")
    for field in ("pos", "size"):
        pair = node.get(field)
        if isinstance(pair, dict):
            pair = [pair.get("0"), pair.get("1")]
        if not isinstance(pair, list) or len(pair) != 2 or any(type(n) not in (int, float) for n in pair):
            raise ValueError("Invalid preset layout.")
    values = node.get("widgets_values", [])
    if ("TextEncode" in node["type"] or node["type"] == "LoadImage") and values != [""]:
        raise ValueError("Expected empty user inputs.")


def check_graph(graph, filenames):
    """Check GUI wiring and on-disk names. Native node semantics are tested per preset."""
    if not isinstance(graph, dict) or "definitions" in graph or not all(
        isinstance(graph.get(key), list) and graph[key] for key in ("nodes", "links")
    ):
        raise ValueError("Incomplete preset workflow.")
    version = graph.get("version")
    if version == 0.4:
        last_node, last_link = graph.get("last_node_id"), graph.get("last_link_id")
    elif type(version) is int and version == 1 and isinstance(graph.get("state"), dict):
        last_node, last_link = graph["state"].get("lastNodeId"), graph["state"].get("lastLinkId")
    else:
        raise ValueError("Invalid preset workflow version.")
    if type(last_node) is not int or type(last_link) is not int:
        raise ValueError("Missing preset counters.")
    inputs, outputs, ids, names = {}, {}, set(), set()
    for node in graph["nodes"]:
        check_node(node)
        if node["id"] > last_node or node["id"] in ids:
            raise ValueError("Invalid preset node ID.")
        ids.add(node["id"])
        values = node.get("widgets_values", [])
        folder = LOADERS.get(node["type"])
        if folder:
            if not values or not isinstance(values[0], str):
                raise ValueError("Missing model loader value.")
            names.add((folder, values[0]))
        for value in values[1:] if folder else values:
            if isinstance(value, str) and value.lower().endswith(".safetensors"):
                raise ValueError("Unexpected model reference.")
        for side, ports in (("inputs", inputs), ("outputs", outputs)):
            for slot, port in enumerate(node.get(side, [])):
                if not isinstance(port, dict) or not all(
                    isinstance(port.get(k), str) for k in ("name", "type")
                ):
                    raise ValueError("Invalid preset port.")
                keys = [port["link"]] if side == "inputs" and port.get("link") is not None else []
                if side == "outputs" and port.get("links") is not None:
                    keys = port["links"]
                if not isinstance(keys, list):
                    raise ValueError("Invalid preset links.")
                for key in keys:
                    if type(key) is not int or key > last_link or key in ports:
                        raise ValueError("Ambiguous preset link.")
                    ports[key] = (node["id"], slot, port["type"])
    for link in graph["links"]:
        if version == 1:
            if not isinstance(link, dict):
                raise ValueError("Expected a workflow 1.0 link.")
            link = [link.get(k) for k in ("id", "origin_id", "origin_slot", "target_id", "target_slot", "type")]
        if not isinstance(link, list) or len(link) != 6 or any(type(n) is not int for n in link[:5]):
            raise ValueError("Invalid preset link.")
        key, src, out, dst, slot, kind = link
        if outputs.pop(key, None) != (src, out, kind) or inputs.pop(key, None) != (dst, slot, kind):
            raise ValueError("Broken preset link.")
    if inputs or outputs or names != filenames:
        raise ValueError("Unmatched preset links or model names.")


def preset_paths():
    # Check the whole inventory before importing the local model validator.
    root = ROOT / "presets"
    if (root.is_symlink() or not root.is_dir()
            or {p.name for p in root.iterdir()} != PRESET_IDS.keys()):
        raise ValueError("Invalid preset directory.")
    paths = {}
    for task, ids in PRESET_IDS.items():
        folder = root / task
        if (folder.is_symlink() or not folder.is_dir()
                or {p.name for p in folder.iterdir()} != {key + ".json" for key in ids}):
            raise ValueError("Incomplete preset task.")
        paths[task] = [folder / (key + ".json") for key in ids]
        for path in paths[task]:
            check_source(path)
    return paths


def load_presets():
    choices, destinations = [], {}
    for task, paths in preset_paths().items():
        labels_seen = set()
        for path in paths:
            preset = strict_json(path.read_text(encoding="utf-8"))
            labels = ("name", "description", "requirements")
            if (not isinstance(preset, dict) or set(preset) != {"id", "task", *labels, "files", "workflow"}
                    or preset["id"] != path.stem or preset["task"] != task
                    or not all(isinstance(preset[k], str) and preset[k].strip()
                               and preset[k].isprintable() for k in labels)):
                raise ValueError("Invalid preset.")
            label = preset["name"].strip().casefold()
            if label in labels_seen:
                raise ValueError("Duplicate preset label.")
            labels_seen.add(label)
            files = validated_models(preset["files"])
            if not files or files != preset["files"]:
                raise ValueError("Expected canonical model entries.")
            names = set()
            for entry in files:
                if (set(entry) != {"type", "repo", "revision", "file", "size", "sha256"}
                        or not re.fullmatch("[a-f0-9]{40}", entry["revision"])):
                    raise ValueError("Expected pinned preset files with sizes and hashes.")
                name = Path(entry["file"]).name
                key = (entry["type"], name.casefold())
                if destinations.setdefault(key, entry) != entry:
                    raise ValueError("Conflicting preset files.")
                names.add((entry["type"], name))
            if sum(entry["size"] for entry in files) > 2**53 - 1:
                raise ValueError("Inexact preset size.")
            check_graph(preset["workflow"], names)
            kinds = {node["type"] for node in preset["workflow"]["nodes"]}
            required = {"SaveVideo" if task == "video" else "PreviewImage"}
            if task == "edit" or (task == "video" and preset["id"] != "video-ltx-2b"):
                required.add("LoadImage")
            if preset["id"] != "video-svd-xt":
                required.add("TextEncodeQwenImageEditPlus" if preset["id"] == "edit-qwen-image-edit-2509"
                             else "CLIPTextEncode")
            if not required <= kinds:
                raise ValueError("Missing preset input or output.")
            choices.append(preset)
    return choices


def extension_files():
    for name in (*CELL_SOURCES, "guide.md"):
        check_source(HERE / name)
    files = {}
    for name in ("__init__.py", "web/models.js", "models.py"):
        path = (HERE if name == "models.py" else HERE / "extension") / name
        check_source(path)
        text = path.read_text(encoding="utf-8")
        if not text.strip():
            raise ValueError("Empty extension source file.")
        if path.suffix == ".py":
            ast.parse(text)
        files[name] = text
    presets = load_presets()
    marker = 'const presets = JSON.parse("[]");'
    script = files["web/models.js"]
    if script.count(marker) != 1:
        raise ValueError("Missing or ambiguous preset placeholder.")
    # Quote the JSON as a string. No preset content is interpreted as JS source.
    data = json.dumps(presets, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    files["web/models.js"] = script.replace(marker, f"const presets = JSON.parse({json.dumps(data)});")
    return files


def assemble(selection, files):
    workflows = {}
    for name in ORIGINALS:
        content = (ROOT / "workflows" / name).read_text(encoding="utf-8")
        graph = strict_json(content)
        if not isinstance(graph, dict) or not graph.get("nodes") or not graph.get("links"):
            raise ValueError("Incomplete workflow.")
        workflows[name] = content
    sources = [(HERE / name).read_text(encoding="utf-8").strip()
               for name in CELL_SOURCES]
    startup = (
        f"EXTENSION_FILES = {files!r}\n"
        f"SELECTION = {selection!r}\n"
        f"WORKFLOWS = {workflows!r}\n"
    )
    title = '# @title Show workshop controls { display-mode: "form" }'
    code = "\n\n".join([title, *sources, startup])
    build = hashlib.sha256(code.encode("utf-8")).hexdigest()
    code += (f"show_workshop(Path('/content/AtelierImages/ComfyUI'), {build!r},\n"
             "              WORKFLOWS, SELECTION, EXTENSION_FILES)\n")
    ast.parse(code)
    guide = (HERE / "guide.md").read_text(encoding="utf-8")
    if selection:
        guide = "**Custom selection · Keep this notebook private.**\n\n" + guide
    notebook = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "name": "python3", "language": "python"},
            "colab": {"provenance": [], "private_outputs": True},
        },
        "cells": [
            {"cell_type": "markdown", "id": "guide", "metadata": {"id": "guide"},
             "source": guide.splitlines(keepends=True)},
            {"cell_type": "code", "id": "atelier", "metadata": {"id": "atelier"},
             "execution_count": None, "outputs": [], "source": code.splitlines(keepends=True)},
        ],
    }
    return (json.dumps(notebook, ensure_ascii=False, allow_nan=False, indent=1) + "\n").encode()


@contextmanager
def staged(data):
    # Verify the private file on the same volume before giving it its final name.
    out = tempfile.NamedTemporaryFile(dir=ROOT, prefix=".atelier-", delete=False)
    path = Path(out.name)
    try:
        with out:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        if path.read_bytes() != data:
            raise OSError("Could not verify the write.")
        yield path
    finally:
        path.unlink(missing_ok=True)


def private_matches(path, data):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    if stat.S_ISREG(info.st_mode) and info.st_size == len(data) and path.read_bytes() == data:
        return True
    raise LocalConflict(
        f"{path.name} already exists and differs from the expected copy. "
        "Rename the previous private files using an unused number "
        "(models.local.1.json and ComfyUI.local.1.ipynb) before rerunning --local."
    )


def save_local(raw, entries, extension):
    files = {BACKUP: raw, PERSONAL: assemble(entries, extension)}
    # Check both outputs for conflicts before writing either one.
    missing = [path for path, data in files.items() if not private_matches(path, data)]
    for path in missing:
        with staged(files[path]) as source:
            try:
                # Create exclusively and atomically even if a file just appeared.
                os.link(source, path)
            except FileExistsError:
                if not private_matches(path, files[path]):
                    raise OSError("Private output unavailable.") from None
    with staged(EMPTY) as empty:
        if not all(private_matches(path, data) for path, data in files.items()):
            raise OSError("Could not verify the backup.")
        if MANIFEST.is_symlink() or MANIFEST.read_bytes() != raw:
            raise LocalConflict("The manifest changed or is a symbolic link.")
        # Reset the manifest last, only after verifying both copies.
        empty.replace(MANIFEST)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--local", action="store_true",
                      help="Save models.local.json and ComfyUI.local.ipynb, then clear models.json.")
    mode.add_argument("--check", action="store_true",
                      help="Check neutrality and reproducibility without writing files.")
    args = parser.parse_args()
    try:
        check_source(MANIFEST)
        for name in ORIGINALS:
            check_source(ROOT / "workflows" / name)
        raw = MANIFEST.read_bytes()
        entries = strict_json(raw.decode("utf-8"))
        if not isinstance(entries, list):
            raise ValueError("Expected a list of models.")
        extension = extension_files()
        if args.local:
            if not entries:
                parser.error("Fill in models.json before building a local copy.")
            save_local(raw, validated_models(entries), extension)
            print("Verified models.local.json and ComfyUI.local.ipynb. Reset models.json to [].")
            return
        if entries:
            parser.error("Private selection detected. Use --local.")
        content = assemble([], extension)
        if args.check:
            if raw != EMPTY or not PUBLIC.is_file() or PUBLIC.read_bytes() != content:
                parser.error("Manifest or public notebook differs from the expected neutral build.")
            print("Empty manifest and public notebook match the sources.")
        else:
            with staged(content) as notebook:
                notebook.replace(PUBLIC)
            print("Created ComfyUI.ipynb with no selection.")
    except LocalConflict as error:
        parser.error(f"{error} models.json was preserved.")
    except OSError:
        parser.error("Could not verify a read or write. Check files, permissions and "
                     "available space. models.json was preserved.")
    except (ValueError, SyntaxError):
        parser.error("Check the JSON, model entries and cell sources.")


if __name__ == "__main__":
    main()
