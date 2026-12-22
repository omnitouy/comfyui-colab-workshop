"""Bounded local check with an existing ComfyUI installation and no real weights."""

import argparse
import http.client
import json
from pathlib import Path
import socket
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from colab.build_notebook import extension_files
from colab.models import MODEL_TYPES
from colab.runtime import Server, copy_workflows


def get(port, endpoint, *, text=False, origin="https://other.invalid"):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("GET", endpoint, headers={"Origin": origin} if origin else {})
        with conn.getresponse() as response:
            assert response.status == 200
            expected = "https://proxy.invalid" if origin else None
            assert response.getheader("Access-Control-Allow-Origin") == expected
            return response.read().decode("utf-8") if text else json.load(response)
    finally:
        conn.close()


def check_nodes(graph, info):
    for node in graph["nodes"]:
        definition = info[node["type"]]
        assert definition["python_module"] == "nodes"
        assert definition["output"] == [o["type"] for o in node["outputs"]]
        inputs = definition["input"]["required"]
        wired = {i["name"]: i["type"] for i in node["inputs"]}
        for name, kind in wired.items():
            assert inputs[name][0] == kind
        values = iter(node["widgets_values"])
        for name, field in inputs.items():
            if name in wired:
                continue
            value = next(values)
            if isinstance(field[0], list):
                assert value in field[0] or (name in {"image", "ckpt_name"} and value == "")
            elif field[0] == "STRING":
                assert value == ""
            else:
                assert field[0] in {"INT", "FLOAT"}
                assert field[1]["min"] <= value <= field[1]["max"]
                if field[1].get("control_after_generate"):
                    assert next(values) == "randomize"
        assert list(values) == []
    assert info["PreviewImage"]["output_node"]


def check(app, root):
    files = {path.name: path.read_text(encoding="utf-8")
             for path in sorted((ROOT / "workflows").glob("*.json"))}
    assert len(files) == 2
    copy_workflows(root, files)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = Server(port)
    try:
        sources = extension_files()
        origin = "https://proxy.invalid"
        server.start(app, root, lambda _: "https://PROXY.invalid:443/", cpu=True, timeout=90,
                     extension_files=sources, selection=[])
        stats = get(port, "/system_stats")
        assert stats["devices"][0]["type"] == "cpu"
        assert stats["system"]["comfyui_version"] == "0.49.3"
        path = "/extensions/atelier_models/models.js"
        assert path in get(port, "/extensions")
        assert get(port, path, text=True, origin=origin) == sources["web/models.js"]
        assert get(port, "/atelier/models/state", origin=origin)["status"] == "idle"
        assert get(port, "/api/atelier/models/state", origin=origin)["status"] == "idle"
        entries = get(port, "/v2/userdata?path=workflows")
        assert set(files) == {row["name"] for row in entries}
        info = get(port, "/object_info")
        for content in files.values():
            check_nodes(json.loads(content), info)
        assert set(MODEL_TYPES) <= set(get(port, "/models"))
        for folder in MODEL_TYPES:
            url = "/models/" + folder
            assert not get(port, url)
            dest = root / "models" / folder / "test.safetensors"
            dest.parent.mkdir(exist_ok=True)
            dest.touch()
            assert get(port, url) == [dest.name]
        options = get(port, "/object_info/CheckpointLoaderSimple")
        assert options["CheckpointLoaderSimple"]["input"]["required"]["ckpt_name"][0] == [
            "test.safetensors"]
        assert get(port, "/atelier/models/state", origin=origin)["status"] == "idle"
        print("CPU · Verified version, CORS, extension files, live discovery, workflows and native nodes.")
    finally:
        server.stop()
    # Same volume, new configuration. A prepared selection must not trigger a transfer.
    prepared = [{"type": "checkpoints", "file": "choice.safetensors",
                 "repo": "test/example", "revision": "main"}]
    try:
        server.start(app, root, None, cpu=True, timeout=60, extension_files=sources, selection=prepared)
        assert get(port, "/atelier/models/state", origin=None)["status"] == "idle"
        assert get(port, "/models/checkpoints", origin=None) == ["test.safetensors"]
        print("Restarted locally with a prepared selection and no automatic downloads.")
    finally:
        server.stop()
    with socket.socket() as sock:
        sock.settimeout(1)
        assert sock.connect_ex(("127.0.0.1", port)) != 0
    print("Server stopped and port released.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=Path, required=True, help="ComfyUI 0.49.3 source directory")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        check(args.cpu.resolve(), Path(temp))
