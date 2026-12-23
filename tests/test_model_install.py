"""Exercise the installed engine through the sidebar routes with synthetic HTTPS replies."""

import ast
import errno
import hashlib
import json
import shutil
import socket
import ssl
from pathlib import Path

import pytest

from test_extension import download, exercise, finished, package, request
from test_models import CDN, COMMIT, DATA, DIGEST, ENTRY, Response, URL, hub, hub_head


DIRECT = {"type": "vae", "url": URL}


def test_all_presets_in_one_cache_reuse_the_same_pinned_files(exercise, hub):
    from colab.build_notebook import load_presets

    async def scenario(client, module):
        installed = {}
        job = 0
        for choice in load_presets():
            for entry in choice["files"]:
                # Only the payload and its size/hash are synthetic. Preserve
                # the actual source, revision, folder, path and order.
                spec = dict(entry, size=len(DATA), sha256=DIGEST)
                path = Path(module._models_dir) / spec["type"] / Path(spec["file"]).name
                hub.replies = [hub_head(**{"X-Repo-Commit": spec["revision"]})]
                if path not in installed:
                    hub.replies.append(Response(200, data=DATA))
                job += 1
                await request(client, "download", 202, json=download(spec, f"{job:032x}"))
                state = await finished(client)
                assert state["job"] == job and state["status"] == "done"
                assert not hub.replies and path.read_bytes() == DATA
                assert path.stat().st_ino == installed.setdefault(path, path.stat().st_ino)
        assert job == 18 and len(installed) == 15
        assert sum(method == "GET" for _, method, *_ in hub.requests) == 15

    exercise(scenario)


def test_gcp_redirect_installs_verified_file_without_forwarding_token(exercise, hub, caplog, capsys):
    async def scenario(client, module):
        location = "https://us.gcp.cdn.hf.co/payload?temporary=fake"
        hub.replies = [Response(401), hub_head(Location=location),
                       Response(302, {"Location": location}), Response(200, data=DATA)]
        await request(client, "download", 202, json=download(DIRECT))
        state = await finished(client)
        assert state["status"] == "done" and state["current"] == state["total"] == len(DATA)
        assert [(host, method, headers.get("Authorization")) for host, method, _, headers in hub.requests] == [
            ("huggingface.co", "HEAD", None), ("huggingface.co", "HEAD", "Bearer synthetic"),
            ("huggingface.co", "GET", "Bearer synthetic"), ("us.gcp.cdn.hf.co", "GET", None),
        ]
        assert COMMIT in hub.requests[2][2]
        dest = Path(module._models_dir) / "vae" / Path(ENTRY["file"]).name
        assert dest.read_bytes() == DATA
        receipt = json.loads(dest.with_suffix(".safetensors.source.json").read_bytes())
        assert receipt["mode"] == "complete" and receipt["sha256"] == DIGEST
        output = json.dumps([state, receipt]) + caplog.text + "".join(capsys.readouterr())
        assert all(term not in output for term in ("https:", "temporary=fake", "synthetic", "cdn.hf.co"))

    exercise(scenario, token="synthetic")


@pytest.mark.parametrize("replies, expected", [
    ([Response(401)], "HF_TOKEN"),
    ([Response(403)], "403"),
    ([Response(404)], "404"),
    ([Response(429)], "rate limit"),
    ([Response(503), Response(503)], "503"),
    ([Response(400)], "400"),
    ([Response(302, {"Location": "https://other.invalid/private"})], "redirect to an unapproved"),
    ([Response(302, {"Location": "/bad\nvalue"})], "invalid redirect"),
    ([hub_head(**{"X-Repo-Commit": None})], "revision"),
    ([hub_head(**{"X-Linked-Etag": "bad"})], "hash"),
    ([hub_head(**{"X-Linked-Size": None})], "size"),
    ([socket.gaierror(CDN)], "DNS"),
    ([ssl.SSLError(CDN)], "TLS"),
    ([TimeoutError(CDN), TimeoutError(CDN)], "timed out"),
])
def test_inspect_and_install_report_the_same_failure(exercise, hub, monkeypatch, caplog, capsys,
                                                     tmp_path, replies, expected):
    monkeypatch.setattr("time.sleep", lambda _: None)

    async def scenario(client, module):
        hub.replies = replies + [Response(r.status, r.headers) if isinstance(r, Response) else r
                                for r in replies]
        fault = await request(client, "inspect", 502, json={"entry": DIRECT})
        await request(client, "download", 202, json=download(ENTRY))
        state = await finished(client)
        assert state["status"] == "error" and state["speed"] == 0
        assert fault["error"] == state["message"] == state["events"][-1]["message"]
        assert expected in fault["error"]
        assert not hub.replies and all(r[1] == "HEAD" for r in hub.requests)
        output = json.dumps(state) + str(fault) + caplog.text + "".join(capsys.readouterr())
        assert all(part not in output for part in ("https:", "other.invalid", "temporary", str(tmp_path)))

    exercise(scenario)


@pytest.mark.parametrize("replies, expected", [
    ([Response(302, {"Location": CDN}), Response(403),
      Response(302, {"Location": CDN}), Response(403)], "temporary link"),
    ([Response(416)], "416"),
    ([Response(206, {"Content-Range": "bytes 0-1/4"})], "byte range"),
    ([Response(200, {"Content-Encoding": "gzip"})], "encoding"),
    ([Response(200, {"Content-Length": "3"})], "size"),
])
def test_failed_get_then_next_install_is_independent(exercise, hub, monkeypatch, tmp_path,
                                                    caplog, capsys, replies, expected):
    monkeypatch.setattr("time.sleep", lambda _: None)
    monkeypatch.setattr(shutil, "which", lambda _: None)

    async def scenario(client, module):
        hub.replies = [hub_head(), *replies, hub_head(), Response(200, data=DATA)]
        await request(client, "download", 202, json=download(DIRECT))
        failure = await finished(client)
        assert failure["status"] == "error" and expected in failure["message"]
        assert "HF_TOKEN" not in failure["message"]
        assert not (Path(module._models_dir) / "vae" / Path(ENTRY["file"]).name).exists()
        second = dict(ENTRY, file="another.safetensors", type="text_encoders")
        await request(client, "download", 202, json=download(second, "b" * 32))
        state = await finished(client)
        assert state["status"] == "done" and state["job"] == 2 and state["request_id"] == "b" * 32
        assert state["current"] == state["total"] == len(DATA)
        assert all(e["status"] != "error" for e in state["events"])
        dest = Path(module._models_dir) / second["type"] / second["file"]
        assert hashlib.sha256(dest.read_bytes()).hexdigest() == DIGEST
        receipt = json.loads(dest.with_suffix(".safetensors.source.json").read_bytes())
        assert receipt["mode"] == "complete" and receipt["commit"] == COMMIT
        assert all("Authorization" not in r[-1] for r in hub.requests)
        output = json.dumps([failure, state]) + caplog.text + "".join(capsys.readouterr())
        assert all(part not in output for part in ("https:", "temporary=fake", "synthetic", str(tmp_path)))

    exercise(scenario, token="synthetic")


@pytest.mark.parametrize("code, expected", [
    (errno.ENOSPC, "disk space"), (errno.EDQUOT, "quota"), (errno.EROFS, "read-only"),
    (errno.EACCES, "write permissions"), (errno.EIO, "storage"), (errno.EFBIG, "file size limit"),
])
def test_receipt_io_failure_before_get(exercise, hub, monkeypatch, tmp_path, code, expected):
    def fail(_):
        raise OSError(code, CDN, str(tmp_path))

    async def scenario(client, module):
        hub.replies = [hub_head()]
        monkeypatch.setattr(module.models.os, "fsync", fail)
        await request(client, "download", 202, json=download(DIRECT))
        state = await finished(client)
        assert state["status"] == "error" and expected in state["message"]
        assert len(hub.requests) == 1 and not list((tmp_path / "models/vae").iterdir())
        assert "temporary" not in str(state) and str(tmp_path) not in str(state)

    exercise(scenario)


def test_unexpected_cache_failure_does_not_blame_permissions(exercise, monkeypatch):
    def fail(*_):
        raise TypeError(CDN)

    async def scenario(client, module):
        monkeypatch.setattr(module.models, "_Cache", fail)
        await request(client, "download", 202, json=download(ENTRY))
        state = await finished(client)
        assert state["status"] == "error" and "local model folder" in state["message"]
        assert all(term not in str(state) for term in ("temporary", "TypeError", "permissions"))

    exercise(scenario)


def test_wrong_expected_size_is_distinct_from_missing_metadata(exercise, hub):
    async def scenario(client, module):
        hub.replies = [hub_head()]
        await request(client, "download", 202, json=download(dict(ENTRY, size=len(DATA)+1)))
        state = await finished(client)
        assert state["status"] == "error" and "expected size" in state["message"]
        assert len(hub.requests) == 1

    exercise(scenario)


def test_shared_local_and_drive_folder_stops_before_network(exercise, hub, tmp_path):
    async def scenario(client, module):
        await request(client, "download", 202, json=download(DIRECT))
        state = await finished(client)
        assert state["status"] == "error" and not hub.requests
        assert "Drive" in state["message"] and "This session only" in state["message"]
        assert str(tmp_path) not in json.dumps(state)
        assert not list((tmp_path / "models/vae").iterdir())

    exercise(scenario, drive_dir=str(tmp_path / "models"), save_to_drive=True)


def test_transfer_error_literals_have_safe_sidebar_diagnostics(package):
    module = package[0]()
    engine = module.models
    fallback = module._diagnostic(Exception())
    # Validation and catalog errors are handled separately by _post and _run.
    tree = ast.parse(Path(engine.__file__).read_text())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in (
            "_normalize", "validate_models", "_catalog_bytes", "list_catalog"
        ):
            continue
        for call in ast.walk(node):
            if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or not call.args:
                continue
            cls = getattr(engine, call.func.id, None)
            detail = call.args[0]
            if (isinstance(cls, type) and issubclass(cls, engine.ModelError)
                    and isinstance(detail, ast.Constant) and isinstance(detail.value, str)):
                message = module._diagnostic(cls(detail.value + CDN))
                assert message != fallback and "temporary=fake" not in message, detail.value


def test_cache_proof_and_redirect_diagnostics_are_redacted(package):
    module = package[0]()
    for reason, expected in [
        ("Invalid cache directory or symbolic link.", "link"),
        ("Cache reserved for a different source.", "different source"),
        ("Partial transfer without proof of origin.", "origin"),
        ("Could not verify receipt publication.", "receipt"),
        ("Partial file changed during verification.", "changed"),
        ("Too many redirects.", "redirect"),
        ("Could not read a valid HF_TOKEN.", "HF_TOKEN"),
    ]:
        message = module._diagnostic(module.models.ModelError(reason + CDN + "403"))
        assert expected in message and "temporary" not in message and "403" not in message


@pytest.mark.skipif(not shutil.which("aria2c"), reason="optional aria2c")
def test_rate_limit_survives_real_aria2_relay(exercise, hub, caplog, capsys):
    async def scenario(client, module):
        hub.replies = [hub_head(), Response(429, data=CDN.encode()), Response(429)]
        await request(client, "download", 202, json=download(ENTRY))
        state = await finished(client)
        assert state["status"] == "error" and "429" in state["message"]
        assert [r[1] for r in hub.requests] == ["HEAD", "GET"]
        assert "temporary" not in str(state) + caplog.text + "".join(capsys.readouterr())
        assert not (Path(module._models_dir) / "vae" / Path(ENTRY["file"]).name).exists()

    exercise(scenario)
