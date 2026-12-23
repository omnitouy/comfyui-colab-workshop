"""Local routes with the extension installed as in ComfyUI."""

import asyncio
import hashlib
import http.client
import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile
import threading
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient as LocalClient
from aiohttp.test_utils import TestServer as LocalServer

from colab.models import MODEL_TYPES

ROOT = Path(__file__).resolve().parents[1]
BASE = "/atelier/models/"
ORIGIN = "https://proxy.invalid"
HEADERS = {"Origin": ORIGIN}
ENTRY = {"repo": "test/example", "file": "folder/choice.safetensors",
         "type": "checkpoints", "revision": "main"}
DIRECT = {"type": "checkpoint",
          "url": "https://huggingface.co/{repo}/resolve/{revision}/{file}".format(**ENTRY)}
CONFIG = {"origin": ORIGIN, "token": None, "drive_dir": None, "save_to_drive": False, "selection": []}
REQUEST_ID = "0123456789abcdef" * 2


def download(entry, request_id=REQUEST_ID):
    return {"entry": entry, "request_id": request_id}


@pytest.fixture
def package(tmp_path, monkeypatch):
    folder = tmp_path / "custom_nodes" / "atelier_models"
    (folder / "web").mkdir(parents=True)
    for name in ("__init__.py", "web/models.js"):
        shutil.copyfile(ROOT / "colab/extension" / name, folder / name)
    shutil.copyfile(ROOT / "colab/models.py", folder / "models.py")
    directory = tmp_path / "models"
    directory.mkdir()
    server = SimpleNamespace(routes=web.RouteTableDef())
    monkeypatch.setitem(sys.modules, "server", SimpleNamespace(PromptServer=SimpleNamespace(instance=server)))
    monkeypatch.setitem(sys.modules, "folder_paths", SimpleNamespace(models_dir=str(directory)))
    monkeypatch.delenv("ATELIER_CONFIG_FD", raising=False)
    attempts = []

    def offline(*args, **kwargs):
        attempts.append(True)
        raise OSError("offline")

    monkeypatch.setattr(http.client, "HTTPSConnection", offline)
    name = str(folder).replace(".", "_x_")

    def load(raw=None, *, no_config=False, **config):
        if not no_config:
            payload = json.dumps({**CONFIG, **config}).encode() if raw is None else raw
            if len(payload) <= 4096:
                fd, writer = os.pipe()
                with os.fdopen(writer, "wb") as stream:
                    stream.write(payload)
            else:
                with tempfile.TemporaryFile() as stream:
                    stream.write(payload)
                    stream.seek(0)
                    fd = os.dup(stream.fileno())
            monkeypatch.setenv("ATELIER_CONFIG_FD", str(fd))
        spec = importlib.util.spec_from_file_location(name, folder / "__init__.py")
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        if not no_config:
            with pytest.raises(OSError):
                os.fstat(fd)
        assert "ATELIER_CONFIG_FD" not in os.environ
        return module

    try:
        yield load, server.routes
        assert not attempts, "Unexpected external connection"
    finally:
        sys.modules.pop(name + ".models", None)


@pytest.fixture
def exercise(package):
    load, routes = package

    def run(scenario, **config):
        module = load(**config)
        assert module._ready

        async def local():
            app = web.Application()
            api = web.RouteTableDef()
            for route in routes:
                api.route(route.method, "/api" + route.path)(route.handler, **route.kwargs)
            app.add_routes(api)
            app.add_routes(routes)
            async with LocalClient(LocalServer(app)) as client:
                await asyncio.wait_for(scenario(client, module), timeout=8)

        asyncio.run(local())

    return run


async def request(client, path, status=200, *, headers=HEADERS, **kwargs):
    method = "POST" if path in ("download", "inspect") else "GET"
    async with client.request(method, BASE + path, headers=headers, **kwargs) as response:
        assert response.status == status
        assert response.headers["Cache-Control"] == "no-store"
        result = await response.json()
        if status >= 400:
            assert set(result) == {"error"} and result["error"]
        return result


async def finished(client):
    while True:
        result = await request(client, "state")
        if result["status"] != "running":
            return result
        await asyncio.sleep(0.01)


def test_closed_fd_configuration_and_routes(package):
    load, routes = package
    module = load()
    assert module._ready and module.WEB_DIRECTORY == "web"
    assert module.NODE_CLASS_MAPPINGS == {}
    assert {(route.method, route.path) for route in routes} == {
        ("GET", BASE + "state"), ("GET", BASE + "catalog"),
        ("POST", BASE + "download"), ("POST", BASE + "inspect"),
        ("GET", "/userdata/workflows/{name}"),
    }


@pytest.mark.parametrize("config", [
    {"no_config": True}, {"raw": b""}, {"raw": b"{}"}, {"raw": b"null"},
    {"raw": json.dumps(CONFIG).encode() + b" " * (1024 * 1024)},
    {"raw": b'{"token": null,' + json.dumps(CONFIG).encode()[1:]},
    {"origin": "http://proxy.invalid"}, {"origin": ORIGIN + "/"}, {"origin": 42},
    {"origin": "https://a@proxy.invalid"}, {"origin": "https://proxy.invalid:99999"},
    {"token": 7}, {"token": "invalid\nvalue"}, {"save_to_drive": True},
    {"save_to_drive": 0}, {"drive_dir": 3}, {"drive_dir": "relative"},
    {"drive_dir": "/data/../elsewhere"}, {"other": True}, {"selection": {}},
    {"selection": [ENTRY, DIRECT]}, {"selection": [dict(ENTRY, file="../data.safetensors")]},
])
def test_bad_configuration_registers_nothing(package, config, caplog, capsys):
    load, routes = package
    module = load(**config)
    assert not module._ready and not list(routes)
    assert not getattr(module, "WEB_DIRECTORY", None)
    assert not caplog.records
    assert capsys.readouterr() == ("", "")


def test_redeployment_disables_old_routes(exercise, package):
    async def scenario(client, module):
        assert (await request(client, "state"))["status"] == "idle"
        duplicate = package[0](no_config=True)
        assert not duplicate._ready
        await request(client, "state", 503)

    exercise(scenario)


@pytest.mark.parametrize("selection", [[], [DIRECT, dict(ENTRY, type="vae", size=42)]])
def test_idle_state_only_exposes_normalized_selection(exercise, tmp_path, selection):
    async def scenario(client, module):
        state = await request(client, "state")
        assert set(state) == {"status", "current", "total", "speed", "message", "events",
                              "job", "request_id", "selection", "free", "types", "session_id"}
        assert len(bytes.fromhex(state["session_id"])) == 16
        assert (await request(client, "state"))["session_id"] == state["session_id"]
        assert state["request_id"] is None
        assert state["selection"] == ([ENTRY, dict(ENTRY, type="vae", size=42)] if selection else [])
        assert state["types"] == list(MODEL_TYPES)
        assert state["free"] > 0 and state["status"] == "idle" and state["events"] == []
        assert state["job"] == state["current"] == state["total"] == state["speed"] == 0
        assert not any(key in json.dumps(state) for key in ("synthetic", ORIGIN, str(tmp_path)))
        assert not list((tmp_path / "models").iterdir())

    exercise(scenario, selection=selection, token="synthetic", drive_dir=str(tmp_path / "drive"))


def test_all_routes_reject_untrusted_or_missing_origin(exercise):
    async def scenario(client, module):
        for path in ("state", "catalog", "inspect", "download"):
            for headers in ({}, {"Origin": "null"}, {"Origin": ORIGIN + ".other.invalid"},
                            {"Origin": ORIGIN, "Sec-Fetch-Site": "cross-site"},
                            {"Origin": ORIGIN, "Referer": "https://elsewhere.invalid/"},
                            {"X-Forwarded-Host": "proxy.invalid", "X-Forwarded-Proto": "https"},
                            [("Origin", ORIGIN), ("Origin", "https://other.invalid")]):
                await request(client, path, 403, headers=headers)
        browser = {"Sec-Fetch-Site": "same-origin", "Referer": ORIGIN + "/"}
        assert (await request(client, "state", headers=browser))["status"] == "idle"
        await request(client, "state", headers={"Referer": ORIGIN + "/page"})
        await request(client, "state", headers={"Host": "proxy.invalid", "Sec-Fetch-Site": "same-origin"})
        async with client.get("/api" + BASE + "state", headers=browser) as response:
            assert response.status == 200 and (await response.json())["selection"] == []
        async with client.get("/api" + BASE + "state") as response:
            assert response.status == 403
        await request(client, "state", 403, headers={"Host": "other.invalid", "Sec-Fetch-Site": "same-origin"})
        await request(client, "state", 403, headers={**browser, "Referer": ORIGIN + ".other.invalid/"})
        await request(client, "download", 403, headers=browser, json=download(ENTRY))
        assert (await request(client, "state"))["job"] == 0

    exercise(scenario)


def test_local_readiness_and_loopback_origin(exercise):
    async def scenario(client, module):
        local = {"Origin": f"http://127.0.0.1:{client.port}"}
        assert (await request(client, "state", headers={}))["status"] == "idle"
        await request(client, "state", headers=local)
        await request(client, "catalog", 403, headers={})
        await request(client, "inspect", 403, headers={})
        await request(client, "download", 403, headers={})
        await request(client, "state", 403, headers={"Host": "other.invalid", "Origin": "http://other.invalid"})
        await request(client, "state", 403, headers={"Sec-Fetch-Site": "cross-site"})
        await request(client, "state", 403, headers={"Referer": "https://other.invalid/"})
        await request(client, "state", 403, headers={"X-Forwarded-Host": "other.invalid"})

    exercise(scenario, origin=None)


def test_strict_json_and_single_entry_only(exercise):
    async def scenario(client, module):
        for path in ("inspect", "download"):
            extra = {"request_id": REQUEST_ID} if path == "download" else {}
            valid = json.dumps({"entry": ENTRY, **extra}).encode()
            await request(client, path, 415, data=valid)
            headers = dict(HEADERS, **{"Content-Type": "application/json"})
            await request(client, path, 413, headers=headers, data=valid + b" " * 16384)
            await request(client, path, 413, headers=headers, data=valid, chunked=True)
            await request(client, path, 415, headers={**headers, "Content-Encoding": "identity"}, data=valid)
            for raw in (b"[]", b"no", b"\xff", b"null", b'{"entry": null,' + valid[1:]):
                await request(client, path, 400, headers=headers, data=raw)
            for body in ({"selection": True}, {"entries": [ENTRY]}, {"entry": ENTRY, "token": "other"},
                         {"entry": dict(ENTRY, file="../sample.safetensors")},
                         {"entry": dict(DIRECT, url=DIRECT["url"] + "?key=x")},
                         {"entry": dict(DIRECT, url=DIRECT["url"] + "?download=true")},
                         {"entry": dict(DIRECT, url=DIRECT["url"].replace("/resolve/", "/blob/"))},
                         {"entry": dict(ENTRY, drive_dir="/other")}, {"entry": dict(ENTRY, type="custom_nodes")}):
                await request(client, path, 400, json={**body, **extra})
            async with client.get(BASE + path, headers=HEADERS) as response:
                assert response.status == 405
        assert (await request(client, "state"))["job"] == 0

    exercise(scenario, selection=[ENTRY])


def test_download_requires_only_a_fixed_opaque_id(exercise, monkeypatch):
    async def scenario(client, module):
        called = []
        monkeypatch.setattr(module.models, "download_model", lambda *a, **k: called.append(True))
        await request(client, "inspect", 400, json=download(ENTRY))
        for invalid in (None, 42, False, [], {}, "", REQUEST_ID[:-1], REQUEST_ID + "0",
                        REQUEST_ID.upper(), REQUEST_ID + "\n", "x" * 32, DIRECT["url"]):
            error = await request(client, "download", 400, json=download(DIRECT, invalid))
            assert DIRECT["url"] not in str(error)
        await request(client, "download", 400, json={"entry": ENTRY})
        raw = b'{"request_id":null,' + json.dumps(download(ENTRY)).encode()[1:]
        await request(client, "download", 400, data=raw, headers={**HEADERS, "Content-Type": "application/json"})
        state = await request(client, "state")
        assert state["status"] == "idle" and state["request_id"] is None and not called

    exercise(scenario)


def test_catalog_is_bounded_and_failure_does_not_block_manual_input(exercise, monkeypatch):
    started, release = threading.Event(), threading.Event()

    def unavailable():
        started.set()
        release.wait(3)
        raise OSError("unavailable")

    async def scenario(client, module):
        monkeypatch.setattr(module.models, "list_catalog", unavailable)
        monkeypatch.setattr(module.models, "inspect_model", lambda *args, **kwargs: 42)
        task = asyncio.create_task(request(client, "catalog", 502))
        try:
            assert await asyncio.to_thread(started.wait, 1)
            await request(client, "catalog", 409)
            await request(client, "download", 409, json=download(DIRECT))
            assert (await request(client, "state"))["status"] == "idle"
        finally:
            release.set()
            await task
        assert (await request(client, "inspect", json={"entry": DIRECT}))["size"] == 42

    exercise(scenario)


def test_catalog_inspect_and_individual_jobs(exercise, tmp_path, monkeypatch):
    calls = []
    second = dict(ENTRY, type="vae", size=42)

    async def scenario(client, module):
        main = threading.get_ident()

        def catalog():
            assert threading.get_ident() != main
            calls.append("catalog")
            return [ENTRY]

        def inspect(entry, *, token_provider):
            assert threading.get_ident() != main
            assert token_provider is None
            calls.append(("inspect", entry))
            return 42

        def install(entry, directory, *, drive_dir, save_to_drive, token_provider, progress):
            assert threading.get_ident() != main
            assert Path(directory) == tmp_path / "models"
            assert token_provider is None and drive_dir is None and save_to_drive is False
            calls.append(("download", entry))
            for n in range(43):
                progress(n, 42, 12)
            return Path(directory) / "private"

        monkeypatch.setattr(module.models, "list_catalog", catalog)
        monkeypatch.setattr(module.models, "inspect_model", inspect)
        monkeypatch.setattr(module.models, "download_model", install)
        selected = (await request(client, "state"))["selection"]
        assert not calls and selected == [ENTRY, second]
        assert await request(client, "catalog") == {"models": [ENTRY]}
        info = await request(client, "inspect", json={"entry": DIRECT})
        assert set(info) == {"size", "free"} and info["size"] == 42 and info["free"] > 0
        assert (await request(client, "state"))["job"] == 0
        for job, entry in enumerate([*selected, DIRECT], 1):
            request_id = f"{job:032x}"
            response = await request(client, "download", 202, json=download(entry, request_id))
            assert response == {"status": "running", "job": job, "request_id": request_id}
            result = await finished(client)
            assert result["request_id"] == request_id
            assert result["job"] == job and result["status"] == "done"
            assert result["current"] == result["total"] == 42
            assert result["speed"] == 0 and "private" not in json.dumps(result)
            assert len(result["events"]) == 32
            assert all(set(row) == {"status", "current", "total", "speed", "message"}
                       for row in result["events"])
            assert result["events"][-1]["status"] == "done"
            assert any(row["current"] == 37 and row["speed"] == 12 for row in result["events"])
            assert (await request(client, "state"))["events"] == result["events"]
        assert calls == ["catalog", ("inspect", ENTRY), ("download", ENTRY),
                         ("download", second), ("download", ENTRY)]

    exercise(scenario, selection=[DIRECT, second])


@pytest.mark.parametrize("operation", ["download", "inspect"])
def test_serial_operations_state_stays_available(exercise, monkeypatch, operation):
    started, release = threading.Event(), threading.Event()

    async def scenario(client, module):
        def block(*args, **kwargs):
            started.set()
            if not release.wait(4):
                raise TimeoutError
            return 42

        monkeypatch.setattr(module.models, operation + "_model", block)
        expected = 202 if operation == "download" else 200
        body = download(ENTRY) if operation == "download" else {"entry": ENTRY}
        task = asyncio.create_task(request(client, operation, expected, json=body))
        try:
            assert await asyncio.to_thread(started.wait, 2)
            if operation == "download":
                assert (await task)["job"] == 1
            await request(client, "catalog", 409)
            await request(client, "download", 409, json=download(DIRECT, "b" * 32))
            await request(client, "inspect", 409, json={"entry": ENTRY})
            state = await request(client, "state")
            assert state["job"] == (1 if operation == "download" else 0)
            assert state["request_id"] == body.get("request_id")
            assert "b" * 32 not in json.dumps(state)
            assert not release.is_set()
        finally:
            release.set()
            await task
        result = await finished(client)
        assert result["status"] in ("done", "idle")
        assert result["request_id"] == body.get("request_id")

    exercise(scenario)


@pytest.mark.parametrize("warning", [False, True])
def test_drive_second_phase_and_warning(exercise, monkeypatch, tmp_path, warning):
    folder = str(tmp_path / "backup")

    def install(entry, directory, *, progress, token_provider, drive_dir, save_to_drive):
        assert drive_dir == folder and save_to_drive and token_provider() == "synthetic"
        for n in (0, 4, 10, 0, 3):
            progress(n, 10, 2)
        if warning:
            warnings.warn("Drive backup failed. The verified local file is still available.",
                          RuntimeWarning)
        else:
            progress(10, 10, 2)
        return Path(directory) / "private"

    async def scenario(client, module):
        monkeypatch.setattr(module.models, "download_model", install)
        await request(client, "download", 202, json=download(ENTRY))
        state = await finished(client)
        assert state["job"] == 1 and state["status"] == "done"
        events = [row for row in state["events"] if row["status"] == "running" and row["total"]]
        assert all(row["message"] == "Downloading…" for row in events[:3])
        assert all(row["message"] == "Saving to Drive…" for row in events[3:])
        assert [row["current"] for row in events[:5]] == [0, 4, 10, 0, 3]
        assert "Drive" in state["message"] and state["current"] == state["total"] == 10
        if warning:
            assert "local" in state["message"] and "failed" in state["message"]
        assert "synthetic" not in json.dumps(state) and folder not in json.dumps(state)

    exercise(scenario, token="synthetic", drive_dir=folder, save_to_drive=True)


def test_drive_cache_conflict_is_distinct_from_failed_backup(exercise, monkeypatch, tmp_path):
    def conflict(*args, **kwargs):
        warnings.warn("Drive cache could not be verified. No Drive files were replaced.", RuntimeWarning)

    async def scenario(client, module):
        monkeypatch.setattr(module.models, "download_model", conflict)
        await request(client, "download", 202, json=download(ENTRY))
        state = await finished(client)
        assert state["status"] == "done" and "could not be verified" in state["message"]
        assert "replaced" in state["message"]

    exercise(scenario, drive_dir=str(tmp_path / "drive"), save_to_drive=True)


@pytest.mark.parametrize("drive", [False, True])
def test_cache_recovery_diagnostic_is_actionable_and_redacted(exercise, tmp_path, monkeypatch, drive):
    async def scenario(client, module):
        def install(*args, **kwargs):
            if drive:
                warnings.warn(f"Ambiguous Drive cache. {tmp_path}", RuntimeWarning)
            else:
                raise module.models.ModelError(f"Ambiguous cache. {tmp_path}")

        monkeypatch.setattr(module.models, "download_model", install)
        await request(client, "download", 202, json=download(DIRECT))
        state = await finished(client)
        assert state["status"] == ("done" if drive else "error")
        assert "Keep" in state["message"] and "session" in state["message"]
        assert ("Drive" in state["message"]) == drive
        assert str(tmp_path) not in json.dumps(state)

    exercise(scenario, drive_dir=str(tmp_path / "drive") if drive else None, save_to_drive=drive)


def test_cache_revision_conflict_is_not_a_bad_digest(exercise, monkeypatch):
    async def scenario(client, module):
        def conflict(*args, **kwargs):
            raise module.models.ModelError("Cache belongs to a different revision or hash. Internal detail.")

        monkeypatch.setattr(module.models, "download_model", conflict)
        await request(client, "download", 202, json=download(ENTRY))
        state = await finished(client)
        assert state["status"] == "error"
        assert "Cache" in state["message"] and "revision" in state["message"]
        assert "SHA-256 mismatch" not in state["message"]
        assert "Internal detail" not in str(state)

    exercise(scenario)


def test_interruption_diagnostics_are_distinct_and_redacted(exercise, monkeypatch, caplog, capsys):
    async def scenario(client, module):
        def inspect(*args, **kwargs):
            raise module.models.ModelError("Connection to Hugging Face interrupted. Internal detail.")

        def install(*args, **kwargs):
            raise module.models.ModelError("Transfer interrupted. Resume available. Internal detail.")

        monkeypatch.setattr(module.models, "inspect_model", inspect)
        monkeypatch.setattr(module.models, "download_model", install)
        error = await request(client, "inspect", 502, json={"entry": ENTRY})
        assert error["error"] == "Connection to Hugging Face interrupted. Check your network and try again."
        assert (await request(client, "state"))["job"] == 0

        await request(client, "download", 202, json=download(ENTRY))
        state = await finished(client)
        assert state["status"] == "error"
        assert state["message"] == "Transfer interrupted. Retry the same file to resume."
        assert "Internal detail" not in str(error) + str(state) + caplog.text + "".join(capsys.readouterr())

    exercise(scenario)


def test_redacted_failures_and_manual_retry(exercise, tmp_path, monkeypatch, caplog, capsys):
    marker = "synthetic"
    sensitive = f"https://other.invalid/?key={marker} {tmp_path}"

    async def scenario(client, module):
        def fail(*args, **kwargs):
            raise RuntimeError(sensitive)

        def unsafe(*args, **kwargs):
            raise module.models.ModelError(sensitive)

        monkeypatch.setattr(module.models, "list_catalog", fail)
        monkeypatch.setattr(module.models, "inspect_model", unsafe)
        monkeypatch.setattr(module.models, "download_model", fail)
        replies = [await request(client, "catalog", 502),
                   await request(client, "inspect", 502, json={"entry": DIRECT})]
        await request(client, "download", 202, json=download(DIRECT))
        state = await finished(client)
        assert state["status"] == "error" and state["speed"] == 0
        assert state["request_id"] == REQUEST_ID
        replies.append(state)
        for text, expected in (("Access denied (403).", "403"), ("SHA-256 hash mismatch.", "SHA-256"),
                               ("Insufficient disk space.", "disk"), ("Resume with aria2c.", "aria2")):
            def denied(*args, detail=text, **kwargs):
                raise module.models.ModelError(detail + sensitive)

            monkeypatch.setattr(module.models, "download_model", denied)
            await request(client, "download", 202, json=download(ENTRY, f"{len(replies):032x}"))
            state = await finished(client)
            assert state["status"] == "error" and expected in state["message"]
            replies.append(state)
        monkeypatch.setattr(module.models, "download_model", lambda *args, **kwargs: Path("ok"))
        await request(client, "download", 202, json=download(DIRECT, "c" * 32))
        state = await finished(client)
        assert state["status"] == "done" and state["job"] == 6
        assert all(row["status"] != "error" for row in state["events"])
        output = json.dumps(replies) + caplog.text + "".join(capsys.readouterr())
        for private in (marker, "other.invalid", str(tmp_path)):
            assert private not in output

    exercise(scenario, token=marker)


def test_offline_transfer_through_installed_engine(exercise, tmp_path, monkeypatch, caplog, capsys):
    header = b'{"value":{"dtype":"U8","shape":[32],"data_offsets":[0,32]}}'
    header += b" " * (-len(header) % 8)
    data = len(header).to_bytes(8, "little") + header + bytes(32)
    token = "synthetic"
    cdn = "cas-bridge.xethub.hf.co"
    hub = "huggingface.co"
    requests = []

    class Reply(io.BytesIO):
        def __init__(self, status, headers=None, body=b""):
            super().__init__(body)
            self.status = status
            self.getheader = (headers or {}).get

    class Connection:
        def __init__(self, host, timeout):
            self.host = host

        def request(self, method, path, headers):
            assert REQUEST_ID not in path and REQUEST_ID not in str(headers)
            self.method = method
            self.authorized = headers.get("Authorization") == "Bearer " + token
            requests.append((self.host, method, "Authorization" in headers))

        def getresponse(self):
            if self.host == cdn:
                return Reply(200, body=data)
            if not self.authorized:
                return Reply(403)
            if self.method == "HEAD":
                return Reply(200, {"X-Repo-Commit": "a" * 40, "Content-Length": str(len(data)),
                                   "ETag": hashlib.sha256(data).hexdigest()})
            return Reply(302, {"Location": f"https://{cdn}/data?key=temporary"})

        def close(self):
            pass

    async def scenario(client, module):
        monkeypatch.setattr(http.client, "HTTPSConnection", Connection)
        monkeypatch.setattr(module.models, "_BLOCK", 16)
        monkeypatch.setattr(shutil, "which", lambda _: None)
        selected = (await request(client, "state"))["selection"][0]
        info = await request(client, "inspect", json={"entry": selected})
        assert info["size"] == len(data) and not list((tmp_path / "models").iterdir())
        assert not (tmp_path / "backup").exists()
        async with client.post("/api" + BASE + "download", json=download(selected), headers=HEADERS) as response:
            assert response.status == 202 and (await response.json())["job"] == 1
        state = await finished(client)
        assert state["request_id"] == REQUEST_ID
        head = [(hub, "HEAD", False), (hub, "HEAD", True)]
        assert requests == head * 2 + [(hub, "GET", True), (cdn, "GET", False)]
        assert state["status"] == "done" and state["current"] == state["total"] == len(data)
        assert [row["current"] for row in state["events"] if row["speed"] > 0] == [
            16, len(data), 16, len(data)]
        assert any("Saving to Drive" in row["message"] for row in state["events"])
        for directory in ("models", "backup"):
            assert (tmp_path / directory / "checkpoints" / "choice.safetensors").read_bytes() == data
        output = json.dumps(state) + caplog.text + "".join(capsys.readouterr())
        assert all(part not in output for part in (token, cdn, "temporary", str(tmp_path)))

    exercise(scenario, selection=[DIRECT], token=token, drive_dir=str(tmp_path / "backup"), save_to_drive=True)


def test_disk_failure_does_not_log_private_paths(exercise, monkeypatch, tmp_path, caplog):
    async def scenario(client, module):
        def unavailable(*_):
            raise OSError(str(tmp_path))

        monkeypatch.setattr(shutil, "disk_usage", unavailable)
        error = await request(client, "state", 503)
        assert str(tmp_path) not in str(error) + caplog.text

    exercise(scenario)


def test_http_surface_and_click_handler_exists():
    source = (ROOT / "colab/extension/web/models.js").read_text(encoding="utf-8")
    assert "export async function handleDownload" in source
    assert "/atelier/models/download" in source
