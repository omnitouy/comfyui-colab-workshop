"""Build the public notebook or a local copy without executing any cells."""

import argparse
import ast
from contextlib import contextmanager
import json
import os
from pathlib import Path
import stat
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MANIFEST = ROOT / "models.json"
BACKUP = ROOT / "models.local.json"
PUBLIC = ROOT / "ComfyUI.ipynb"
PERSONAL = ROOT / "ComfyUI.local.ipynb"
EMPTY = b"[]\n"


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


def extension_files():
    files = {}
    for name in ("__init__.py", "web/models.js", "models.py"):
        path = (HERE if name == "models.py" else HERE / "extension") / name
        if path.resolve() != path or not path.is_file() or path.stat().st_nlink != 1:
            raise ValueError("Invalid extension source file.")
        text = path.read_text(encoding="utf-8")
        if not text.strip():
            raise ValueError("Empty extension source file.")
        if path.suffix == ".py":
            ast.parse(text)
        files[name] = text
    return files


def assemble(selection, files):
    workflows = {}
    for name in ("text-to-image.json", "image-to-image.json"):
        content = (ROOT / "workflows" / name).read_text(encoding="utf-8")
        graph = strict_json(content)
        if not isinstance(graph, dict) or not graph.get("nodes") or not graph.get("links"):
            raise ValueError("Incomplete workflow.")
        workflows[name] = content
    sources = [(HERE / name).read_text(encoding="utf-8").strip()
               for name in ("runtime.py", "panel.py")]
    startup = (
        "import atexit\n"
        "from IPython.display import display\n\n"
        f"EXTENSION_FILES = {files!r}\n"
        f"SELECTION = {selection!r}\n"
        f"WORKFLOWS = {workflows!r}\n"
        "# Rerunning the cell reuses the server owned by this kernel.\n"
        "if '_atelier_server' not in globals():\n"
        "    _atelier_server = Server()\n"
        "    atexit.register(_atelier_server.stop)\n"
        "atelier = Atelier(Path('/content/AtelierImages/ComfyUI'), _atelier_server,\n"
        "                  WORKFLOWS, SELECTION, EXTENSION_FILES)\n"
        "display(atelier.view)\n"
    )
    title = '# @title Show workshop controls { display-mode: "form" }'
    code = "\n\n".join([title, *sources, startup])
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
        raw = MANIFEST.read_bytes()
        entries = strict_json(raw.decode("utf-8"))
        if not isinstance(entries, list):
            raise ValueError("Expected a list of models.")
        extension = extension_files()
        if args.local:
            if not entries:
                parser.error("Fill in models.json before building a local copy.")
            # Only private builds need the engine's validator.
            if __package__:
                from .models import validate_models
            else:
                from models import validate_models
            save_local(raw, validate_models(entries), extension)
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
