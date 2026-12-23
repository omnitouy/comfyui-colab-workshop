"""Bounded local check with an existing ComfyUI installation and no real weights."""

import argparse
import asyncio
import http.client
import json
import os
from pathlib import Path
import re
import socket
import sys
import tempfile
from urllib.parse import quote

import aiohttp


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from colab.build_notebook import extension_files
from colab.models import MODEL_TYPES
from colab.runtime import Server, copy_workflows
from colab.tunnel import LOGIN_PATH, Gateway


def fetch(port, endpoint, headers):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("GET", endpoint, headers=headers)
        with conn.getresponse() as response:
            return response.status, response.headers, response.read()
    finally:
        conn.close()


def get(port, endpoint, *, text=False, origin="https://other.invalid"):
    status, headers, body = fetch(port, endpoint, {"Origin": origin} if origin else {})
    assert status == 200, (endpoint, status)
    expected = "https://proxy.invalid" if origin else None
    assert headers.get("Access-Control-Allow-Origin") == expected
    return body.decode("utf-8") if text else json.loads(body)


def check_workflows(port, files, origin):
    # Frontend 1.61.21 sends Comfy-User even in a single-user session.
    headers = {"Comfy-User": "", "Referer": origin + "/", "Sec-Fetch-Site": "same-origin"}
    status, _, body = fetch(port, "/api/users", headers)
    assert status == 200 and json.loads(body) == {"storage": "server", "migrated": True}
    listing = "/api/userdata?dir=workflows&recurse=true&split=false&full_info=true"
    status, _, body = fetch(port, listing, headers)
    assert status == 200
    names = {row["path"] for row in json.loads(body)}
    assert names == set(files)
    for prefix in ("/api", ""):
        for name in sorted(names):
            native = prefix + "/userdata/" + quote("workflows/" + name, safe="")
            # Simulate one proxy transformation only, keeping session headers identical.
            for url in (native, native.replace("%2F", "/")):
                status, response, body = fetch(port, url, headers)
                assert status == 200, (url, status)
                assert response.get_content_type() == "application/json"
                assert response["X-Content-Type-Options"] == "nosniff"
                assert response["Content-Disposition"] == "attachment"
                assert body == files[name].encode("utf-8"), url
                assert json.loads(body) == json.loads(files[name]), url
        for name, extra, expected in (
            ("text-to-image.json", {"Origin": "https://other.invalid"}, 403),
            ("image-to-image.json", {"Comfy-User": "__system"}, 403),
            ("image-to-image.new.3.json", {}, 404),
            ("other.json", {}, 404),
        ):
            url = prefix + "/userdata/workflows/" + name
            status, response, body = fetch(port, url, {**headers, **extra})
            assert status == expected and not body and "Content-Disposition" not in response, url
    print(f"Verified {len(names)} workflow files via native and decoded GETs, including /api.")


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


def check_gateway(port, origin, files):
    """The signed path an external tab uses, against real ComfyUI. No tunnel is started."""
    gateway = Gateway(port, origin, lambda: True)
    gateway.host = host = "atelier-local-check.trycloudflare.com"
    public = "https://" + host

    def send(method, path, headers=None, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", gateway.port, timeout=30)
        try:
            conn.request(method, path, body, {"Host": host, **(headers or {})})
            response = conn.getresponse()
            return response.status, response.headers, response.read()
        finally:
            conn.close()

    async def first_message(cookie):
        url = f"http://127.0.0.1:{gateway.port}/ws?clientId=check"
        async with aiohttp.ClientSession() as client:
            async with client.ws_connect(
                    url, headers={"Host": host, "Origin": public, "Cookie": cookie}) as ws:
                return await ws.receive_json(timeout=10)

    try:
        assert send("GET", "/system_stats")[0] == 401
        status, headers, _ = send("POST", LOGIN_PATH, {
            "Origin": public, "Content-Type": "application/x-www-form-urlencoded",
        }, "code=" + gateway.code)
        assert status == 303, status
        page = {"Cookie": headers["Set-Cookie"].split(";")[0], "Referer": public + "/",
                "Sec-Fetch-Site": "same-origin", "Comfy-User": ""}
        post = {**page, "Origin": public}
        status, _, body = send("GET", "/system_stats", page)
        assert status == 200 and json.loads(body)["system"]["comfyui_version"] == "0.49.3"
        status, _, index = send("GET", "/", {**page, "Accept": "text/html"})
        assert status == 200
        script = re.search(rb'<script[^>]+src="(?:\./|/)?([^"]+\.js)"', index)[1].decode()
        status, headers, body = send("GET", "/" + script, page)
        assert status == 200 and body and headers["Cache-Control"] == "private, no-store"
        for path in ("/atelier/models/state", "/api/atelier/models/state"):
            status, _, body = send("GET", path, page)
            assert status == 200 and json.loads(body)["status"] == "idle", (path, status)
        # An invalid entry reaches the extension (400). A foreign page never does (403).
        json_post = {**post, "Content-Type": "application/json"}
        assert send("POST", "/atelier/models/inspect", json_post, b"{}")[0] == 400
        assert send("POST", "/atelier/models/inspect",
                    {**json_post, "Origin": "https://other.invalid"}, b"{}")[0] == 403
        for name, content in files.items():
            url = "/api/userdata/" + quote("workflows/" + name, safe="")
            status, _, body = send("GET", url, page)
            assert status == 200 and body == content.encode("utf-8"), (url, status)
        # File → Save: the encoded slash must reach ComfyUI as the frontend sent it.
        url = "/api/userdata/" + quote("gateway-check/saved.json", safe="")
        assert send("POST", url + "?overwrite=true", json_post, b'{"saved":true}')[0] == 200
        assert send("GET", url, page)[2] == b'{"saved":true}'
        image = os.urandom(3 * 2**20)
        payload = (b'--check\r\nContent-Disposition: form-data; name="image"; filename="check.png"'
                   b"\r\nContent-Type: image/png\r\n\r\n" + image + b"\r\n--check--\r\n")
        status, _, body = send("POST", "/upload/image",
                               {**post, "Content-Type": "multipart/form-data; boundary=check"},
                               payload)
        assert status == 200, status
        view = "/view?type=input&filename=" + quote(json.loads(body)["name"])
        status, headers, body = send("GET", view, page)
        assert status == 200 and body == image and headers["Cache-Control"] == "private, no-store"
        status, _, body = send("GET", view, {**page, "Range": "bytes=10-19"})
        assert status == 206 and body == image[10:20]
        assert asyncio.run(first_message(page["Cookie"]))["type"] == "status"
    finally:
        gateway.close()
    with socket.socket() as sock:
        assert sock.connect_ex(("127.0.0.1", gateway.port)) != 0
    print(f"Gateway · Anonymous refused. Signed tab reached ComfyUI, extension, workflows, "
          f"save, upload, range and WebSocket as {origin.split('://')[0]}.")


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
        initial = get(port, "/atelier/models/state", origin=origin)
        assert initial["status"] == "idle" and initial["selection"] == []
        assert re.fullmatch("[0-9a-f]{32}", initial["session_id"])
        assert get(port, "/api/atelier/models/state", origin=origin)["status"] == "idle"
        check_gateway(port, origin, files)
        entries = get(port, "/v2/userdata?path=workflows")
        assert set(files) == {row["name"] for row in entries}
        check_workflows(port, files, origin)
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
    # Simulate saved edits. On restart both the edits and the fresh workshop copies must open.
    saved = {name: content + "\n" for name, content in files.items()}
    for name, content in saved.items():
        (root / "user/default/workflows" / name).write_text(content, encoding="utf-8")
    copies = copy_workflows(root, files)
    assert copies == [name.replace(".json", ".new.json") for name in files]
    saved.update(zip(copies, files.values()))
    # Same volume, new configuration. A prepared selection must not trigger a transfer.
    prepared = [{"type": "checkpoints", "file": "choice.safetensors",
                 "repo": "test/example", "revision": "main"}]
    try:
        server.start(app, root, None, cpu=True, timeout=60, extension_files=sources, selection=prepared)
        restarted = get(port, "/atelier/models/state", origin=None)
        assert restarted["status"] == "idle" and restarted["selection"] == prepared
        assert restarted["session_id"] != initial["session_id"]
        assert get(port, "/models/checkpoints", origin=None) == ["test.safetensors"]
        check_gateway(port, f"http://127.0.0.1:{port}", saved)
        check_workflows(port, saved, f"http://127.0.0.1:{port}")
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
