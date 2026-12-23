"""Offline download engine tests."""

import errno
import hashlib
import http.client
import io
import json
import re
import shutil
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest

from colab import models as m

ROOT = Path(__file__).resolve().parents[1]
FILE = "sample.safetensors"
ENTRY = {"type": "vae", "repo": "example/fixtures", "file": "nested/" + FILE}
URL = "https://huggingface.co/example/fixtures/resolve/main/nested/" + FILE
ROW = {"type": "VAE", "save_path": "default", "filename": FILE, "url": URL, "size": "2 GB"}


def test_empty_manifest_and_standalone_module():
    assert m.validate_models(json.loads((ROOT / "models.json").read_text())) == []
    namespace = {}
    exec((ROOT / "colab/models.py").read_text(), namespace)  # noqa: S102 - simulate the cell
    assert namespace["validate_models"]([ENTRY]) == [dict(ENTRY, revision="main")]


@pytest.mark.parametrize("alias,folder", [
    ("checkpoint", "checkpoints"), ("unet", "diffusion_models"),
    ("diffusion_model", "diffusion_models"), ("clip", "text_encoders"),
    ("clip_vision", "clip_vision"), ("lora", "loras"), ("controlnet", "controlnet"),
    ("VAE", "vae"), ("taesd", "vae_approx"), ("upscale", "upscale_models"),
    ("embedding", "embeddings"),
])
def test_same_contract(alias, folder):
    assert folder in m.MODEL_TYPES
    expected = dict(ENTRY, type=folder, revision="main", size=123, sha256="a" * 64)
    assert m.validate_models([{"type": alias, "url": URL, "size": 123, "sha256": "A" * 64}]) == [expected]
    assert m.validate_models([expected]) == [expected]


@pytest.mark.parametrize("change", [
    {"type": "custom_nodes"}, {"type": None}, {"type": "vae\n"},
    {"file": "../" + FILE}, {"file": "a/../" + FILE}, {"file": "./" + FILE},
    {"file": "a//" + FILE}, {"file": "/" + FILE}, {"file": "a\\" + FILE},
    {"file": "file.bin"}, {"file": "file.ckpt"}, {"file": "file.pt"},
    {"file": "a\n" + FILE}, {"file": FILE + "\n"}, {"file": "%2F" + FILE},
    {"revision": "../../main"}, {"repo": "a/.."}, {"repo": "org/a/b"},
    {"repo": "a/b?key"}, {"file": None}, {"revision": "main\n"},
    {"size": True}, {"size": 0}, {"size": "12"}, {"size": 1.5},
    {"sha256": "0"*63}, {"sha256": "x"*64}, {"sha256": None},
    {"url": URL}, {"token": "x"}, {"save_path": "vae"}, {"command": "x"},
])
def test_reject_unsafe_fields(change):
    with pytest.raises(m.ModelError):
        m.validate_models([dict(ENTRY, **change)])


@pytest.mark.parametrize("url", [
    URL.replace("https", "http"), URL.replace(".co/", ".co.invalid/"),
    URL.replace(".co/", ".co@host.invalid/"), URL.replace(".co/", ".co:443/"),
    URL.replace("/resolve/", "/blob/"), URL + "?download=1", URL + "?download=true", URL + "#fragment",
    URL + "\n", URL.replace("main", "%2e%2e"), URL.replace("nested", ".."),
])
def test_reject_noncanonical_urls(url):
    with pytest.raises(m.ModelError):
        m.validate_models([{"type": "vae", "url": url}])


@pytest.mark.parametrize("entries", [None, {}, [None], [{}], [ENTRY, ENTRY],
                                    [ENTRY, dict(ENTRY, file=FILE.upper().replace("SAFETENSORS", "safetensors"))]])
def test_manifest_shape_and_destination_collision(entries):
    with pytest.raises(m.ModelError):
        m.validate_models(entries)


def test_catalog_is_pinned_and_filtered(monkeypatch):
    rows = [ROW, ROW, dict(ROW, type="custom_nodes"), dict(ROW, filename="other.safetensors"),
            dict(ROW, type="checkpoint", save_path="checkpoints/sub/family"),
            dict(ROW, save_path="checkpoints"),
            dict(ROW, save_path="../vae"), dict(ROW, url=URL+"?x"), None,
            dict(ROW, type="clip", save_path="text_encoders"),
            dict(ROW, filename="sample.pt", url=URL.replace(FILE, "sample.pt"))]
    raw = json.dumps({"models": rows}).encode()
    calls = []

    def fetch(url):
        calls.append(url)
        return raw

    monkeypatch.setattr(m, "_catalog_bytes", fetch)
    with pytest.raises(m.ModelError, match="SHA-256"):
        m.list_catalog()
    monkeypatch.setattr(m, "_CATALOG_SHA256", hashlib.sha256(raw).hexdigest())
    assert m.list_catalog() == [dict(ENTRY, revision="main"),
                                dict(ENTRY, type="checkpoints", revision="main"),
                                dict(ENTRY, type="text_encoders", revision="main")]
    assert calls == [m._CATALOG_URL] * 2
    raw = json.dumps({"models": [ROW, dict(ROW, url=URL.replace("fixtures", "other"))]}).encode()
    monkeypatch.setattr(m, "_CATALOG_SHA256", hashlib.sha256(raw).hexdigest())
    assert m.list_catalog() == []


@pytest.mark.parametrize("folder", ["../vae", "vae/../../escape", "vae//x", "vae/.",
                                    "vae/custom_nodes", "vae/sub\\escape", "vae/x\ny", "loras/sub",
                                    "default/sub", "custom_nodes", "vae/%2e", None])
def test_catalog_discards_invalid_subfolders(monkeypatch, folder):
    raw = json.dumps({"models": [dict(ROW, save_path=folder)]}).encode()
    monkeypatch.setattr(m, "_catalog_bytes", lambda _: raw)
    monkeypatch.setattr(m, "_CATALOG_SHA256", hashlib.sha256(raw).hexdigest())
    assert m.list_catalog() == []


def tensor_bytes(payload):
    """Synthetic U8 tensor in safetensors format."""
    header = json.dumps({"data": {"dtype": "U8", "shape": [len(payload)],
                                  "data_offsets": [0, len(payload)]}}).encode()
    header += b" " * (-len(header) % 8)
    return len(header).to_bytes(8, "little") + header + payload


COMMIT = "a" * 40
DATA = tensor_bytes(b"sample data for transfer")
DIGEST = hashlib.sha256(DATA).hexdigest()
CDN = "https://cas-bridge.xethub.hf.co/payload?temporary=fake"
SPEC = dict(ENTRY, revision="main")


class Response(io.BytesIO):
    def __init__(self, status, headers=None, data=b""):
        super().__init__(data)
        self.status = status
        self.headers = headers or {}

    def getheader(self, name, default=None):
        return self.headers.get(name, default)


def hub_head(**changes):
    headers = {"X-Repo-Commit": COMMIT, "X-Linked-Size": str(len(DATA)),
               "X-Linked-Etag": '"' + DIGEST + '"', "Location": CDN, "Content-Length": "3"}
    headers.update(changes)
    return Response(302, headers)


@pytest.fixture
def hub(monkeypatch):
    network = SimpleNamespace(requests=[], replies=[])

    class Connection:
        def __init__(self, host, timeout):
            self.host = host

        def request(self, method, path, headers):
            network.requests.append((self.host, method, path, headers))

        def getresponse(self):
            item = network.replies.pop(0)
            if isinstance(item, Exception):
                raise item
            if callable(item):
                return item(network.requests[-1][-1])
            return item

        def close(self):
            pass

    monkeypatch.setattr(m.http.client, "HTTPSConnection", Connection)
    return network


@pytest.mark.parametrize("host", [
    "cas-bridge.xethub.hf.co", "eu.aws.cdn.hf.co",
    "aws.cdn.hf.co", "us.aws.cdn.hf.co", "us-east-1.aws.cdn.hf.co", "us-west-2.aws.cdn.hf.co",
    "eu-west-3.aws.cdn.hf.co", "ap-southeast-1.aws.cdn.hf.co",
    "us.gcp.cdn.hf.co", "us-east1.us.gcp.cdn.hf.co", "us-central1.us.gcp.cdn.hf.co",
    "us-west4.us.gcp.cdn.hf.co", "europe-west4.us.gcp.cdn.hf.co", "asia-southeast1.us.gcp.cdn.hf.co",
])
def test_metadata_and_token_boundary(hub, host):
    location = f"https://{host}/payload?temporary=fake"
    hub.replies = [hub_head(Location=location), Response(307, {"Location": "/renamed"}),
                   Response(302, {"Location": location}), Response(200, data=DATA)]
    assert m._metadata(SPEC, "synthetic") == (COMMIT, len(DATA), DIGEST)
    with m._request("GET", URL.replace("main", COMMIT), "synthetic") as response:
        assert response.read() == DATA
    assert [r[0] for r in hub.requests] == ["huggingface.co"] * 3 + [host]
    assert [r[1] for r in hub.requests] == ["HEAD", "GET", "GET", "GET"]
    assert [r[-1].get("Authorization") for r in hub.requests] == ["Bearer synthetic"] * 3 + [None]


def test_inspect_only_reads_metadata_and_requests_token_after_denial(hub):
    calls = []

    def token():
        calls.append(True)
        return "synthetic"

    hub.replies = [hub_head(), Response(401), hub_head()]
    assert m.inspect_model(ENTRY, token_provider=token) == len(DATA)
    assert not calls
    assert m.inspect_model({"url": URL, "type": "vae"}, token_provider=token) == len(DATA)
    assert calls == [True]
    assert [r[1] for r in hub.requests] == ["HEAD"] * 3
    assert ["Authorization" in r[-1] for r in hub.requests] == [False, False, True]
    with pytest.raises(m.ModelError):
        m.inspect_model(dict(ENTRY, file="../" + FILE))
    assert len(hub.requests) == 3
    hub.replies = [hub_head()]
    with pytest.raises(m.ModelError, match="Size"):
        m.inspect_model(dict(ENTRY, size=len(DATA) + 1))


def test_no_lfs_metadata(hub):
    hub.replies = [Response(200, {"X-Repo-Commit": COMMIT, "Content-Length": "23",
                                  "ETag": '"' + "f" * 40 + '"'})]
    assert m._metadata(SPEC, None) == (COMMIT, 23, None)
    assert "Authorization" not in hub.requests[0][-1]


def test_exact_size_must_be_safe_for_javascript(hub):
    largest = 2**53 - 1
    assert m.validate_models([dict(ENTRY, size=largest)])[0]["size"] == largest
    with pytest.raises(m.ModelError, match="Size"):
        m.validate_models([dict(ENTRY, size=largest + 1)])
    hub.replies = [hub_head(**{"X-Linked-Size": str(n)}) for n in (largest, largest + 1)]
    assert m.inspect_model(ENTRY) == largest
    with pytest.raises(m.ModelError, match="Size"):
        m.inspect_model(ENTRY)


@pytest.mark.parametrize("location", ["http://huggingface.co/file", "//untrusted.invalid",
                                     "https://us.aws.cdn.hf.co.invalid/", "https://x.us.aws.cdn.hf.co/",
                                     "https://us.gcp.cdn.hf.co.invalid/", "https://x.us.gcp.cdn.hf.co/",
                                     "https://evil.cdn.hf.co/", "https://us.gcp.cdn.hf.co:443/",
                                     "https://huggingface.co.invalid/", "https://u@huggingface.co/",
                                     "https://untrusted.invalid/", "/bad\nvalue", "", "file:///x"])
def test_redirect_refused(hub, location):
    hub.replies = [Response(302, {"Location": location})]
    with pytest.raises(m.ModelError, match="[Rr]edirect"), m._request("GET", URL, "synthetic"):
        pytest.fail("Redirect accepted")
    assert len(hub.requests) == 1


def test_bounded_redirects(hub):
    hub.replies = [Response(302, {"Location": "/again"}) for _ in range(7)]
    with pytest.raises(m.ModelError, match="[Rr]edirect"):
        m._metadata(SPEC, None)
    assert len(hub.requests) <= 6


def test_retry_keeps_hop_limit_and_does_not_restore_auth_on_redirect(hub, monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda _: None)
    hub.replies = [Response(502), Response(302, {"Location": CDN}),
                   Response(302, {"Location": URL})] + [
                       Response(307, {"Location": "/again"}) for _ in range(4)]
    with pytest.raises(m.ModelError, match="redirect"), m._request("GET", URL, "synthetic"):
        pytest.fail("Redirect budget exceeded")
    assert len(hub.requests) == 6
    assert all("Authorization" not in request[-1] for request in hub.requests[2:])


@pytest.mark.parametrize("change", [{"X-Repo-Commit": None}, {"X-Repo-Commit": "main"},
                                    {"X-Linked-Size": "0"}, {"X-Linked-Size": "3.5"},
                                    {"X-Linked-Size": None}, {"X-Linked-Etag": "bad"}])
def test_bad_metadata(hub, change):
    hub.replies = [hub_head(**change)]
    with pytest.raises(m.ModelError):
        m._metadata(SPEC, None)


@pytest.mark.parametrize("change", [{"size": 1}, {"sha256": "0" * 64}, {"revision": "b" * 40}])
def test_metadata_must_match_manifest(hub, change):
    hub.replies = [hub_head()]
    with pytest.raises(m.ModelError):
        m._metadata(dict(SPEC, **change), None)


@pytest.mark.parametrize("status", [401, 403])
def test_restricted_access_is_explicit(hub, status):
    hub.replies = [Response(status, data=CDN.encode())]
    with pytest.raises(m.ModelError, match=f"{status}.*HF_TOKEN") as caught:
        m._metadata(SPEC, "synthetic")
    assert "synthetic" not in str(caught.value) and CDN not in str(caught.value)


def test_redacted_network_error(hub, capsys):
    import traceback
    hub.replies = [OSError(CDN)]
    with pytest.raises(m.ModelError) as caught:
        m._metadata(SPEC, "synthetic")
    visible = "".join(traceback.format_exception(caught.value)) + str(capsys.readouterr())
    assert CDN not in visible and "temporary=fake" not in visible


@pytest.mark.parametrize("failure", [Response(503), TimeoutError(CDN), ConnectionResetError(CDN)])
def test_retry_once_before_response_without_reading_token(hub, monkeypatch, failure):
    monkeypatch.setattr(time, "sleep", lambda _: None)
    hub.replies = [failure, hub_head()]
    assert m.inspect_model(ENTRY, token_provider=lambda: pytest.fail("public")) == len(DATA)
    assert len(hub.requests) == 2 and hub.requests[0] == hub.requests[1]


@pytest.mark.parametrize("status", [429, 503])
def test_respect_retry_after_without_requesting_credentials(hub, status):
    hub.replies = [Response(status, {"Retry-After": "120"}, CDN.encode())]
    with pytest.raises(m.ModelError, match=str(status)) as failure:
        m.inspect_model(ENTRY, token_provider=lambda: pytest.fail("public"))
    assert len(hub.requests) == 1 and CDN not in str(failure.value)


def test_colab_secret_is_optional(monkeypatch):
    import sys
    from unittest.mock import Mock
    read = Mock(side_effect=KeyError)
    monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace(userdata=SimpleNamespace(get=read)))
    assert m.colab_token() is None
    read.assert_called_once_with("HF_TOKEN")
    read.side_effect = None
    read.return_value = " synthetic "
    assert m.colab_token() == "synthetic"


@pytest.fixture
def stream(hub, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda _: None)
    hub.replies = [hub_head(), Response(200, data=DATA)]
    return hub


def test_renew_refused_cdn_link_from_pinned_revision_only(stream, tmp_path, monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda _: None)
    stream.replies = [Response(401), hub_head(), Response(302, {"Location": CDN}), Response(403),
                      Response(302, {"Location": CDN + "2"}), Response(200, data=DATA)]
    assert m.download_model(ENTRY, tmp_path, token_provider=lambda: "synthetic").read_bytes() == DATA
    assert stream.requests[2] == stream.requests[4]
    assert COMMIT in stream.requests[4][2]
    assert [r[-1].get("Authorization") for r in stream.requests] == [
        None, "Bearer synthetic", "Bearer synthetic", None, "Bearer synthetic", None]


def test_large_resume_keeps_exact_bounds_and_uses_fresh_link(stream, monkeypatch):
    start = 2**33 + 3
    size = start + len(DATA)
    span = f"bytes {start}-{size-1}/{size}"
    monkeypatch.setattr(time, "sleep", lambda _: None)
    stream.replies = [Response(302, {"Location": CDN}), Response(502),
                      Response(302, {"Location": CDN + "2"}),
                      Response(206, {"Content-Range": span, "Content-Length": str(len(DATA)),
                                     "Content-Encoding": "Identity"}, DATA)]
    with m._data(URL.replace("main", COMMIT), None, size, f"bytes={start}-") as (reader, n, actual):
        assert actual == span and n == len(DATA) and reader.read(n) == DATA
    assert [r[-1]["Range"] for r in stream.requests] == [f"bytes={start}-"] * 4
    assert stream.requests[0] == stream.requests[2]


def test_local_write_failure_is_not_an_http_interruption(stream, tmp_path, monkeypatch):
    import traceback

    def full(*_):
        raise OSError(errno.ENOSPC, CDN)

    monkeypatch.setattr(m, "_copy", full)
    with pytest.raises(m.ModelError) as failure:
        m.download_model(ENTRY, tmp_path)
    assert "disk space" in str(failure.value)
    assert CDN not in "".join(traceback.format_exception(failure.value))
    assert len(stream.requests) == 2 and not (tmp_path / "vae" / FILE).exists()


def test_remote_read_timeout_preserves_verified_resume_boundary(stream, tmp_path):
    class Timeout(Response):
        def read(self, length):
            if self.tell():
                raise TimeoutError(CDN)
            return super().read(4)

    stream.replies[1] = Timeout(200, data=DATA)
    with pytest.raises(m.ModelError, match="timed out") as failure:
        m.download_model(ENTRY, tmp_path)
    assert CDN not in str(failure.value) and len(stream.requests) == 2
    assert (tmp_path / "vae" / (FILE + ".part")).read_bytes() == DATA[:4]
    stream.replies = [hub_head(), Response(206, {"Content-Range": f"bytes 4-{len(DATA)-1}/{len(DATA)}"},
                                           DATA[4:])]
    assert m.download_model(ENTRY, tmp_path).read_bytes() == DATA
    assert stream.requests[-1][-1]["Range"] == "bytes=4-"


def test_download_and_cache(stream, tmp_path, capsys):
    events = []
    installed = m.download_model(ENTRY, tmp_path, token_provider=lambda: pytest.fail("public access"),
                                 progress=lambda *args: events.append(args))
    assert installed == tmp_path / "vae" / FILE
    assert installed.read_bytes() == DATA
    assert not list(installed.parent.glob("*.part*"))
    assert [r[1] for r in stream.requests] == ["HEAD", "GET"]
    assert stream.requests[1][2].endswith("/resolve/" + COMMIT + "/" + ENTRY["file"])
    assert events[0][:2] == (0, len(DATA)) and events[-1][:2] == (len(DATA), len(DATA))
    assert events[-1][2] > 0
    assert "synthetic" not in str(capsys.readouterr())
    assert all(b"synthetic" not in f.read_bytes() for f in installed.parent.iterdir())
    stream.replies = [hub_head()]
    assert m.download_model({"type": "vae", "url": URL}, tmp_path) == installed
    assert [r[1] for r in stream.requests].count("GET") == 1
    installed.write_bytes(b"x" * len(DATA))
    stream.replies = [hub_head()]
    with pytest.raises(m.ModelError, match="SHA-256"):
        m.download_model(ENTRY, tmp_path)
    assert installed.read_bytes() == b"x" * len(DATA)


def test_same_size_without_remote_digest_is_bound_to_source(stream, tmp_path):
    def head(commit=COMMIT):
        return Response(200, {"X-Repo-Commit": commit, "Content-Length": str(len(DATA))})

    stream.replies = [head(), Response(200, data=DATA)]
    installed = m.download_model(ENTRY, tmp_path)
    for spec, commit in [(dict(ENTRY, repo="other/repo"), COMMIT),
                         (ENTRY, "b" * 40), (dict(ENTRY, file=FILE), COMMIT)]:
        stream.replies = [head(commit)]
        with pytest.raises(m.ModelError):
            m.download_model(spec, tmp_path)
    installed.write_bytes(b"X" * len(DATA))
    stream.replies = [head()]
    with pytest.raises(m.ModelError, match="SHA-256"):
        m.download_model(ENTRY, tmp_path)


def test_never_trust_unknown_same_size_file(stream, tmp_path):
    path = tmp_path / "vae" / FILE
    path.parent.mkdir()
    path.write_bytes(DATA)
    stream.replies = [Response(200, {"X-Repo-Commit": COMMIT, "Content-Length": str(len(DATA))})]
    with pytest.raises(m.ModelError):
        m.download_model(ENTRY, tmp_path)
    assert path.read_bytes() == DATA


@pytest.mark.parametrize("body", [b"\x80\x04not-a-tensor", b"PK\x03\x04" + bytes(30),
                                  b"not-json" + b"{}" + bytes(50)])
def test_reject_renamed_non_tensor_even_with_matching_hash(stream, tmp_path, body):
    stream.replies = [hub_head(**{"X-Linked-Size": str(len(body)),
                                  "X-Linked-Etag": hashlib.sha256(body).hexdigest()}),
                      Response(200, data=body)]
    with pytest.raises(m.ModelError, match="safetensors"):
        m.download_model(ENTRY, tmp_path)
    assert not (tmp_path / "vae" / FILE).exists()


def test_do_not_trust_direct_aria2_control(stream, tmp_path):
    path = tmp_path / "vae" / FILE
    path.parent.mkdir()
    path.write_bytes(DATA)
    path.with_name(FILE + ".aria2").touch()
    with pytest.raises(m.ModelError, match="aria2"):
        m.download_model(ENTRY, tmp_path)


def test_reject_collision_even_during_transfer(stream, tmp_path, monkeypatch):
    path = tmp_path / "vae" / FILE
    real_link = m.os.link

    def competing_writer(src, dest):
        if dest == path:
            path.write_bytes(b"occupied")
        real_link(src, dest)

    monkeypatch.setattr(m.os, "link", competing_writer)
    with pytest.raises(m.ModelError):
        m.download_model(ENTRY, tmp_path)
    assert path.read_bytes() == b"occupied"


def test_insufficient_space_before_get(stream, monkeypatch, tmp_path):
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=len(DATA)-1))
    with pytest.raises(m.ModelError, match="Insufficient"):
        m.download_model(ENTRY, tmp_path)
    assert len(stream.requests) == 1


def test_disk_margin_before_creating_receipt(stream, monkeypatch, tmp_path):
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=len(DATA)))
    with pytest.raises(m.ModelError, match="Insufficient"):
        m.download_model(ENTRY, tmp_path)
    assert not list((tmp_path / "vae").iterdir())
    assert len(stream.requests) == 1


def test_stream_resume_exact_range(stream, monkeypatch, tmp_path):
    stream.replies[1] = Response(200, data=DATA[:4])
    with pytest.raises(m.ModelError):
        m.download_model(ENTRY, tmp_path)
    partial = tmp_path / "vae" / (FILE + ".part")
    assert partial.read_bytes() == DATA[:4]
    free = len(DATA) - 4 + m._CACHE_RESERVE
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=free-1))
    stream.replies = [hub_head()]
    with pytest.raises(m.ModelError, match="Insufficient"):
        m.download_model(ENTRY, tmp_path)
    assert partial.read_bytes() == DATA[:4]
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=free))
    stream.replies = [hub_head(), Response(206, {"Content-Range": f"bytes 4-{len(DATA)-1}/{len(DATA)}"},
                                           DATA[4:])]
    assert m.download_model(ENTRY, tmp_path).read_bytes() == DATA
    assert stream.requests[-1][-1]["Range"] == "bytes=4-"
    assert not partial.exists()


@pytest.mark.parametrize("reply", [Response(200, data=DATA),
                                   Response(206, {"Content-Range": "bytes 0-19/24"}, DATA[4:])])
def test_bad_resume_does_not_append(stream, tmp_path, reply):
    stream.replies[1] = Response(200, data=DATA[:4])
    with pytest.raises(m.ModelError):
        m.download_model(ENTRY, tmp_path)
    stream.replies = [hub_head(), reply]
    with pytest.raises(m.ModelError):
        m.download_model(ENTRY, tmp_path)
    assert (tmp_path / "vae" / (FILE + ".part")).read_bytes() == DATA[:4]


@pytest.mark.parametrize("body", [DATA[:-1], DATA + b"x", b"x" * len(DATA)])
def test_wrong_length_or_digest_never_installed(stream, tmp_path, body):
    stream.replies[1] = Response(200, data=body)
    with pytest.raises(m.ModelError):
        m.download_model(ENTRY, tmp_path)
    assert not (tmp_path / "vae" / FILE).exists()


def test_partial_from_other_source_is_never_appended(stream, tmp_path):
    stream.replies[1] = Response(200, data=DATA[:5])
    with pytest.raises(m.ModelError):
        m.download_model(ENTRY, tmp_path)
    stream.replies = [hub_head()]
    with pytest.raises(m.ModelError):
        m.download_model(dict(ENTRY, repo="another/repo"), tmp_path)
    assert (tmp_path / "vae" / (FILE + ".part")).read_bytes() == DATA[:5]


@pytest.mark.parametrize("parallel", [False, True])
def test_corrupt_full_partial_can_restart(stream, tmp_path, monkeypatch, parallel):
    bad = DATA[:-1] + bytes(1)
    if parallel:
        monkeypatch.setattr(shutil, "which", lambda _: "aria2c")

        def faulty(cache, *_):
            cache.part.write_bytes(bad)

        monkeypatch.setattr(m, "_parallel", faulty)
    else:
        stream.replies[1] = Response(200, data=bad)
    with pytest.raises(m.ModelError, match="SHA-256"):
        m.download_model(ENTRY, tmp_path)
    folder = tmp_path / "vae"
    assert not (folder / FILE).exists()
    monkeypatch.setattr(shutil, "which", lambda _: None)
    stream.replies = [hub_head(), Response(200, data=DATA)]
    assert m.download_model(ENTRY, tmp_path).read_bytes() == DATA
    assert "Range" not in stream.requests[-1][-1]
    assert not (folder / (FILE + ".part")).exists()


def test_full_partial_without_digest_requires_new_transfer(stream, tmp_path):
    headers = {"X-Repo-Commit": COMMIT, "Content-Length": str(len(DATA))}
    stream.replies = [Response(200, headers), Response(200, data=DATA[:4])]
    with pytest.raises(m.ModelError):
        m.download_model(ENTRY, tmp_path)
    part = tmp_path / "vae" / (FILE + ".part")
    part.write_bytes(DATA[:-1] + bytes(1))
    stream.replies = [Response(200, headers), Response(200, data=DATA)]
    assert m.download_model(ENTRY, tmp_path).read_bytes() == DATA
    assert stream.requests[-1][1] == "GET" and "Range" not in stream.requests[-1][-1]


@pytest.mark.parametrize("parallel", [False, True])
def test_unverifiable_partial_never_supplies_bytes(stream, tmp_path, monkeypatch, parallel):
    headers = {"X-Repo-Commit": COMMIT, "Content-Length": str(len(DATA))}
    stream.replies = [Response(200, headers), Response(200, data=DATA[:-6])]
    folder = tmp_path / "vae"
    part = folder / (FILE + ".part")
    if parallel:
        monkeypatch.setattr(shutil, "which", lambda _: "aria2c")

        def interrupt(cache, *_):
            cache.part.write_bytes(DATA[:-6])
            cache.control.write_bytes(b"segments")
            raise m.ModelError("Transfer interrupted.")

        monkeypatch.setattr(m, "_parallel", interrupt)
    with pytest.raises(m.ModelError, match="interrupted"):
        m.download_model(ENTRY, tmp_path)
    assert part.read_bytes() == DATA[:-6]
    part.write_bytes(DATA[:-7] + bytes([DATA[-7] ^ 1]))
    before = {p.name: p.read_bytes() for p in folder.iterdir()}

    def serve(request):
        if "Range" in request:
            start = len(DATA) - 6
            assert request["Range"] == f"bytes={start}-"
            return Response(206, {"Content-Range": f"bytes {start}-{len(DATA)-1}/{len(DATA)}"}, DATA[start:])
        return Response(200, data=DATA)

    def segments(cache, *_):
        if cache.control.exists():
            cache.part.write_bytes(cache.part.read_bytes() + DATA[-6:])
            cache.control.unlink()
        else:
            assert not cache.part.exists()
            cache.part.write_bytes(DATA)

    monkeypatch.setattr(m, "_parallel", segments)
    stream.replies = [Response(200, headers), serve]
    events = []
    model = m.download_model(ENTRY, tmp_path, progress=lambda *args: events.append(args))
    assert model.read_bytes() == DATA
    assert events[0][0] == 0
    if not parallel:
        assert stream.requests[-1][1] == "GET" and "Range" not in stream.requests[-1][-1]
    archive, = folder.glob(".resume-*")
    assert {p.name: p.read_bytes() for p in archive.iterdir()} == before
    assert json.loads((folder / (FILE + ".source.json")).read_bytes())["sha256"] == DIGEST


@pytest.mark.parametrize("proof", ["manifest", "receipt"])
def test_resume_with_digest_despite_missing_remote_hash(stream, tmp_path, proof):
    headers = {"X-Repo-Commit": COMMIT, "Content-Length": str(len(DATA))}
    if proof == "manifest":
        stream.replies[0] = Response(200, headers)
    stream.replies[1] = Response(200, data=DATA[:4])
    with pytest.raises(m.ModelError, match="interrupted"):
        m.download_model(ENTRY, tmp_path)
    entry = dict(ENTRY, sha256=DIGEST) if proof == "manifest" else ENTRY
    stream.replies = [Response(200, headers),
                      Response(206, {"Content-Range": f"bytes 4-{len(DATA)-1}/{len(DATA)}"}, DATA[4:])]
    assert m.download_model(entry, tmp_path).read_bytes() == DATA
    assert stream.requests[-1][-1]["Range"] == "bytes=4-"
    assert not list((tmp_path / "vae").glob(".resume-*"))


def test_archive_never_overwrites_a_competing_file(stream, tmp_path, monkeypatch):
    headers = {"X-Repo-Commit": COMMIT, "Content-Length": str(len(DATA))}
    stream.replies = [Response(200, headers), Response(200, data=DATA[:-6])]
    with pytest.raises(m.ModelError, match="interrupted"):
        m.download_model(ENTRY, tmp_path)
    folder = tmp_path / "vae"
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    create = m.tempfile.mkdtemp

    def competing_writer(**kwargs):
        archive = Path(create(**kwargs))
        (archive / (FILE + ".source.json")).write_bytes(b"occupied")
        return archive

    monkeypatch.setattr(m.tempfile, "mkdtemp", competing_writer)
    stream.replies = [Response(200, headers), Response(200, data=DATA)]
    with pytest.raises(m.ModelError):
        m.download_model(ENTRY, tmp_path)
    assert stream.requests[-1][1] == "HEAD"
    archive, = folder.glob(".resume-*")
    assert (archive / (FILE + ".source.json")).read_bytes() == b"occupied"
    assert {p.name: p.read_bytes() for p in folder.iterdir() if p.is_file()} == before


def test_aria2_complete_without_control_is_reverified(stream, tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda _: "aria2c")

    def interrupt(cache, *_):
        cache.part.write_bytes(DATA)
        raise m.ModelError("interruption")

    monkeypatch.setattr(m, "_parallel", interrupt)
    with pytest.raises(m.ModelError, match="interruption"):
        m.download_model(ENTRY, tmp_path)
    stream.replies = [hub_head()]
    assert m.download_model(ENTRY, tmp_path).read_bytes() == DATA
    assert all(r[1] == "HEAD" for r in stream.requests)


@pytest.mark.parametrize("parallel", [False, True])
def test_moving_revision_keeps_previous_resume_together(stream, tmp_path, monkeypatch, parallel):
    folder = tmp_path / "vae"
    if parallel:
        monkeypatch.setattr(shutil, "which", lambda _: "aria2c")

        def interrupt(cache, *_):
            cache.part.write_bytes(DATA[:9])
            cache.control.write_bytes(b"segments")
            raise m.ModelError("interruption")

        monkeypatch.setattr(m, "_parallel", interrupt)
    else:
        stream.replies[1] = Response(200, data=DATA[:9])
    with pytest.raises(m.ModelError):
        m.download_model(ENTRY, tmp_path)
    previous = {p.name: p.read_bytes() for p in folder.iterdir()}
    monkeypatch.setattr(shutil, "which", lambda _: None)
    new = tensor_bytes(b"changed")
    digest = hashlib.sha256(new).hexdigest()
    headers = {"X-Repo-Commit": "b" * 40, "X-Linked-Size": str(len(new)), "X-Linked-Etag": digest}
    stream.replies = [hub_head(**headers), Response(200, data=new)]
    assert m.download_model(ENTRY, tmp_path).read_bytes() == new
    assert "Range" not in stream.requests[-1][-1] and "b" * 40 in stream.requests[-1][2]
    archives = [p for p in folder.iterdir() if p.is_dir()]
    assert len(archives) == 1
    assert {p.name: p.read_bytes() for p in archives[0].iterdir()} == previous
    assert json.loads((folder / (FILE + ".source.json")).read_bytes())["commit"] == "b" * 40


def test_moving_revision_leaves_unrelated_control_in_place(stream, tmp_path):
    stream.replies[1] = Response(200, data=DATA[:4])
    with pytest.raises(m.ModelError):
        m.download_model(ENTRY, tmp_path)
    folder = tmp_path / "vae"
    (folder / (FILE + ".part.aria2")).write_bytes(b"other")
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    stream.replies = [hub_head(**{"X-Repo-Commit": "b" * 40}), Response(200, data=DATA)]
    with pytest.raises(m.ModelError, match="aria2"):
        m.download_model(ENTRY, tmp_path)
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before


def test_complete_receipt_cannot_authorize_unrelated_partial(stream, tmp_path):
    final = m.download_model(ENTRY, tmp_path)
    final.rename(tmp_path / "saved")
    part = final.with_name(FILE + ".part")
    part.write_bytes(DATA[:4])
    stream.replies = [hub_head(), Response(206, {"Content-Range": f"bytes 4-{len(DATA)-1}/{len(DATA)}"},
                                           DATA[4:])]
    with pytest.raises(m.ModelError):
        m.download_model(ENTRY, tmp_path)
    assert stream.requests[-1][1] == "HEAD"
    assert part.read_bytes() == DATA[:4]


def test_moving_revision_cannot_reclaim_space_from_old_partial(stream, tmp_path, monkeypatch):
    stream.replies[1] = Response(200, data=DATA[:9])
    with pytest.raises(m.ModelError):
        m.download_model(ENTRY, tmp_path)
    folder = tmp_path / "vae"
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    stream.replies = [hub_head(**{"X-Repo-Commit": "b" * 40})]
    monkeypatch.setattr(shutil, "disk_usage",
                        lambda _: SimpleNamespace(free=len(DATA) - 1 + m._CACHE_RESERVE))
    with pytest.raises(m.ModelError, match="Insufficient"):
        m.download_model(ENTRY, tmp_path)
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before


def test_new_revision_preserves_a_complete_file_and_its_receipt(stream, tmp_path):
    final = m.download_model(ENTRY, tmp_path)
    before = {p.name: p.read_bytes() for p in final.parent.iterdir()}
    stream.replies = [hub_head(**{"X-Repo-Commit": "b" * 40})]
    with pytest.raises(m.ModelError, match="revision"):
        m.download_model(ENTRY, tmp_path)
    assert {p.name: p.read_bytes() for p in final.parent.iterdir()} == before


def test_partial_with_hardlink_cannot_be_appended(stream, tmp_path):
    stream.replies[1] = Response(200, data=DATA[:4])
    with pytest.raises(m.ModelError):
        m.download_model(ENTRY, tmp_path)
    part = tmp_path / "vae" / (FILE + ".part")
    other = tmp_path / "other"
    other.hardlink_to(part)
    stream.replies = [hub_head()]
    with pytest.raises(m.ModelError):
        m.download_model(ENTRY, tmp_path)
    assert part.read_bytes() == other.read_bytes() == DATA[:4]


def test_symlink_swap_after_preflight_never_writes_outside(stream, tmp_path):
    root = tmp_path / "local"
    other = tmp_path / "other"
    other.mkdir()

    def replace_parent(done, *_):
        if done == 0:
            (root / "vae").rename(root / "old")
            (root / "vae").symlink_to(other, target_is_directory=True)

    with pytest.raises(m.ModelError):
        m.download_model(ENTRY, root, progress=replace_parent)
    assert not list(other.iterdir())


def test_orphan_or_unrelated_partial_never_replaced(stream, tmp_path):
    folder = tmp_path / "vae"
    folder.mkdir()
    partial = folder / (FILE + ".part")
    partial.write_bytes(b"x" * len(DATA))
    with pytest.raises(m.ModelError):
        m.download_model(ENTRY, tmp_path)
    assert partial.read_bytes() == b"x" * len(DATA)
    assert len(stream.requests) == 1


@pytest.mark.parametrize("suffix", [".part", ".part.aria2", ".source.json", ""])
def test_retry_refuses_links_in_stale_transfer(stream, tmp_path, suffix):
    stream.replies[1] = Response(200, data=DATA[:8])
    with pytest.raises(m.ModelError):
        m.download_model(ENTRY, tmp_path)
    path = tmp_path / "vae" / (FILE + suffix)
    other = tmp_path / "foreign"
    if path.exists():
        path.rename(other)
    else:
        other.write_bytes(b"untouched")
    before = other.read_bytes()
    path.symlink_to(other)
    stream.replies = [hub_head(**{"X-Repo-Commit": "b" * 40})]
    with pytest.raises(m.ModelError):
        m.download_model(ENTRY, tmp_path)
    assert path.is_symlink() and other.read_bytes() == before


@pytest.mark.parametrize("symlink", [True, False])
def test_competing_partial_is_never_opened_for_append(stream, tmp_path, symlink):
    other = tmp_path / "foreign"
    other.write_bytes(b"untouched")
    part = tmp_path / "vae" / (FILE + ".part")

    def competing_writer(*_):
        if symlink:
            part.symlink_to(other)
        else:
            part.write_bytes(b"untouched")

    with pytest.raises(m.ModelError):
        m.download_model(ENTRY, tmp_path, progress=competing_writer)
    assert part.read_bytes() == other.read_bytes() == b"untouched"
    assert len(stream.requests) == 1
    assert not (tmp_path / "vae" / (FILE + ".source.json")).exists()


def test_first_receipt_write_is_atomic_and_retryable(stream, tmp_path, monkeypatch):
    folder = tmp_path / "vae"
    receipt = folder / (FILE + ".source.json")
    calls = []

    def full(_):
        calls.append(True)
        assert not receipt.exists()
        raise OSError("write failed")

    with monkeypatch.context() as patch:
        patch.setattr(m.os, "fsync", full)
        with pytest.raises(m.ModelError):
            m.download_model(ENTRY, tmp_path)
    assert calls and not list(folder.iterdir())
    assert len(stream.requests) == 1
    stream.replies = [hub_head(), Response(200, data=DATA)]
    assert m.download_model(ENTRY, tmp_path).read_bytes() == DATA


def test_unconfirmed_first_receipt_does_not_authorize_foreign_data(stream, tmp_path, monkeypatch):
    folder = tmp_path / "vae"
    receipt = folder / (FILE + ".source.json")
    publish = m._publish_new

    def interrupt(src, dst):
        publish(src, dst)
        if dst == receipt:
            raise OSError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(m, "_publish_new", interrupt)
        with pytest.raises(m.ModelError):
            m.download_model(ENTRY, tmp_path)
    assert not list(folder.iterdir())
    assert len(stream.requests) == 1


def test_receipt_must_not_adopt_part_created_while_staging(stream, tmp_path, monkeypatch):
    folder = tmp_path / "vae"
    part = folder / (FILE + ".part")
    sync = m.os.fsync

    def competing_writer(fd):
        part.write_bytes(b"other")
        sync(fd)

    monkeypatch.setattr(m.os, "fsync", competing_writer)
    with pytest.raises(m.ModelError):
        m.download_model(ENTRY, tmp_path)
    assert list(folder.iterdir()) == [part]
    assert part.read_bytes() == b"other"


def test_aria2_failure_before_creation_leaves_no_receipt(hub, tmp_path, monkeypatch):
    hub.replies = [hub_head()]
    monkeypatch.setattr(shutil, "which", lambda _: "aria2c")

    def fail(*_):
        raise OSError("failed")

    monkeypatch.setattr(m, "_parallel", fail)
    with pytest.raises(m.ModelError):
        m.download_model(ENTRY, tmp_path)
    assert not list((tmp_path / "vae").iterdir())


def relay_get(address):
    target = urlsplit(address)
    connection = http.client.HTTPConnection(target.hostname, target.port, timeout=3)
    try:
        connection.request("GET", target.path)
        with connection.getresponse() as response:
            response.read(len(DATA))
            return response.status
    finally:
        connection.close()


@pytest.mark.parametrize("last, issue", [(404, m.Issue.MISSING), (429, m.Issue.LIMIT)])
def test_relay_reports_latest_failure_and_stops_after_rate_limit(hub, last, issue):
    hub.replies = [Response(503, {"Retry-After": "30"}), Response(200, data=DATA), Response(last)]
    with m._relay(URL, None, len(DATA)) as (server, address):
        assert relay_get(address) == 502 and server.failure.issue == m.Issue.SERVICE
        assert relay_get(address) == 200
        assert relay_get(address) == 502 and server.failure.issue == issue
        if last == 429:
            # A different segment already in flight can finish after the rate limit.
            server.record_failure(m.ModelError(m.Issue.TIMEOUT))
            assert relay_get(address) == 429
    assert len(hub.requests) == 3 and not hub.replies


def test_aria2_closing_a_segment_does_not_signal_relay_failure(hub, monkeypatch, capsys):
    def disconnected(*args):
        raise BrokenPipeError(CDN)

    hub.replies = [Response(200, data=DATA)]
    monkeypatch.setattr(m, "_copy", disconnected)
    with m._relay(URL, None, len(DATA)) as (server, address):
        assert relay_get(address) == 200
    assert server.failure is None
    assert CDN not in str(capsys.readouterr())


def test_relay_still_reports_an_upstream_disconnect(hub):
    class Disconnected(Response):
        def read(self, length):
            raise ConnectionResetError(CDN)

    hub.replies = [Disconnected(200)]
    with m._relay(URL, None, len(DATA)) as (server, address):
        assert relay_get(address) == 200  # Headers were already sent.
    assert str(server.failure) == "Connection to Hugging Face interrupted."


@pytest.mark.parametrize("resume", [False, True])
def test_unusable_aria2_only_falls_back_on_clean_start(stream, tmp_path, monkeypatch, resume):
    cache = m._Cache(tmp_path, SPEC, True)
    if resume:
        cache.record_state(COMMIT, len(DATA), DIGEST, "aria2")
        cache.part.write_bytes(DATA[:4])
        cache.control.write_bytes(b"unfinished")
        before = {p.name: p.read_bytes() for p in cache.path.parent.iterdir()}

    def blocked(*args, **kwargs):
        raise PermissionError(errno.EACCES, CDN)

    monkeypatch.setattr(shutil, "which", lambda _: "aria2c")
    monkeypatch.setattr(subprocess, "Popen", blocked)
    if resume:
        with pytest.raises(m.ModelError, match="aria2") as failure:
            m.download_model(ENTRY, tmp_path)
        assert CDN not in str(failure.value) and len(stream.requests) == 1
        assert {p.name: p.read_bytes() for p in cache.path.parent.iterdir()} == before
    else:
        assert m.download_model(ENTRY, tmp_path).read_bytes() == DATA
        assert json.loads(cache.receipt.read_bytes())["mode"] == "complete"
        assert not cache.control.exists() and not cache.part.exists()


def test_cannot_adopt_competing_partial_during_aria2_fallback(stream, tmp_path, monkeypatch):
    part = tmp_path / "vae" / (FILE + ".part")

    def blocked(*args, **kwargs):
        part.write_bytes(b"unrelated")
        raise FileNotFoundError(CDN)

    monkeypatch.setattr(shutil, "which", lambda _: "aria2c")
    monkeypatch.setattr(subprocess, "Popen", blocked)
    with pytest.raises(m.ModelError, match="changed"):
        m.download_model(ENTRY, tmp_path)
    assert part.read_bytes() == b"unrelated" and len(stream.requests) == 1


@pytest.mark.parametrize("exit_code, expected", [
    (9, "disk space"), (10, "resume data"), (13, "already exists"), (17, "storage"),
])
def test_aria2_local_failures_are_reported_without_process_output(stream, monkeypatch, tmp_path,
                                                                exit_code, expected, capsys):
    @contextmanager
    def failed(*args, **kwargs):
        yield SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO(CDN),
                              wait=lambda: exit_code, poll=lambda: exit_code)

    monkeypatch.setattr(shutil, "which", lambda _: "aria2c")
    monkeypatch.setattr(subprocess, "Popen", failed)
    with pytest.raises(m.ModelError) as failure:
        m.download_model(ENTRY, tmp_path)
    assert expected in str(failure.value)
    assert CDN not in str(failure.value) + str(capsys.readouterr())
    assert len(stream.requests) == 1 and not list((tmp_path / "vae").iterdir())


@pytest.mark.parametrize("target", ["model", "receipt"])
@pytest.mark.parametrize("hardlink", [True, False])
def test_restart_refuses_ambiguous_publication_without_cleanup(stream, tmp_path, target, hardlink):
    # Recreate the disk state after an abrupt stop without cleanup.
    cache = m._Cache(tmp_path / "cache", SPEC, True)
    if target == "model":
        cache.record_state(COMMIT, len(DATA), DIGEST, "verified")
        cache.part.write_bytes(DATA)
        source, destination = cache.part, cache.path
    else:
        cache.record_state(COMMIT, len(DATA), DIGEST, "stream")
        source = cache.receipt.rename(cache.receipt.parent / "stage.tmp")
        destination = cache.receipt
    if hardlink:
        destination.hardlink_to(source)
    else:
        destination.touch()

    def snapshot():
        return {p.name: (p.stat().st_ino, p.stat().st_nlink, p.read_bytes())
                for p in destination.parent.iterdir()}

    before = snapshot()
    with pytest.raises(m.ModelError, match="Ambiguous cache.*[Kk]eep"):
        m.download_model(ENTRY, tmp_path / "cache")
    assert snapshot() == before and not stream.requests
    with pytest.warns(RuntimeWarning, match="Ambiguous Drive cache.*[Kk]eep"):
        local = m.download_model(ENTRY, tmp_path / "local", drive_dir=tmp_path / "cache", save_to_drive=True)
    assert snapshot() == before and local.read_bytes() == DATA


def test_failed_final_link_keeps_retryable_partial(stream, tmp_path, monkeypatch):
    path = tmp_path / "vae" / FILE
    link = m.os.link

    def fail(src, dest):
        if dest == path:
            raise OSError("failed")
        link(src, dest)

    with monkeypatch.context() as patch:
        patch.setattr(m.os, "link", fail)
        with pytest.raises(m.ModelError):
            m.download_model(ENTRY, tmp_path)
    receipt = path.with_name(FILE + ".source.json")
    assert not path.exists()
    assert json.loads(receipt.read_bytes())["mode"] != "complete"
    assert path.with_name(FILE + ".part").read_bytes() == DATA
    stream.replies = [hub_head()]
    assert m.download_model(ENTRY, tmp_path).read_bytes() == DATA
    assert json.loads(receipt.read_bytes())["mode"] == "complete"


def test_failed_receipt_replace_cleans_staging_and_keeps_proof(stream, tmp_path, monkeypatch):
    folder = tmp_path / "vae"
    receipt = folder / (FILE + ".source.json")
    replace = m.os.replace

    def fail(src, dest):
        if dest == receipt:
            raise OSError("failed")
        replace(src, dest)

    with monkeypatch.context() as patch:
        patch.setattr(m.os, "replace", fail)
        with pytest.raises(m.ModelError):
            m.download_model(ENTRY, tmp_path)
    assert json.loads(receipt.read_bytes())["mode"] == "stream"
    assert {p.name for p in folder.iterdir()} == {receipt.name, FILE + ".part"}
    stream.replies = [hub_head()]
    assert m.download_model(ENTRY, tmp_path).read_bytes() == DATA


def test_last_receipt_failure_is_recoverable_offline(stream, tmp_path, monkeypatch):
    stream.replies[0] = Response(200, {"X-Repo-Commit": COMMIT, "Content-Length": str(len(DATA))})
    folder = tmp_path / "vae"
    receipt = folder / (FILE + ".source.json")
    replace = m.os.replace

    def fail(src, dest):
        if dest == receipt and json.loads(Path(src).read_bytes())["mode"] == "complete":
            raise OSError("failed")
        replace(src, dest)

    with monkeypatch.context() as patch:
        patch.setattr(m.os, "replace", fail)
        with pytest.raises(m.ModelError):
            m.download_model(ENTRY, tmp_path)
    assert {p.name for p in folder.iterdir()} == {receipt.name, FILE}
    assert json.loads(receipt.read_bytes())["sha256"] == DIGEST
    stream.replies = [OSError("offline")]
    assert m.download_model(ENTRY, tmp_path).read_bytes() == DATA
    assert json.loads(receipt.read_bytes())["mode"] == "complete"
    assert [r[1] for r in stream.requests] == ["HEAD", "GET", "HEAD"]


@pytest.mark.parametrize("on_first", [True, False])
def test_foreign_receipt_preserved_during_transfer(stream, tmp_path, monkeypatch, on_first):
    folder = tmp_path / "vae"
    receipt = folder / (FILE + ".source.json")
    sync = m.os.fsync
    calls = []

    def conflict(fd):
        calls.append(True)
        if len(calls) == (1 if on_first else 2):
            receipt.write_bytes(b"unrelated")
        sync(fd)

    monkeypatch.setattr(m.os, "fsync", conflict)
    with pytest.raises(m.ModelError):
        m.download_model(ENTRY, tmp_path)
    assert receipt.read_bytes() == b"unrelated"
    assert not (folder / FILE).exists()
    assert not list(folder.glob("*.tmp"))


@pytest.mark.parametrize("suffix", ["", ".part", ".part.aria2", ".source.json"])
def test_symlink_refusal(stream, tmp_path, suffix):
    folder = tmp_path / "vae"
    folder.mkdir()
    outside = tmp_path / "untouched"
    (folder / (FILE + suffix)).symlink_to(outside)
    with pytest.raises(m.ModelError):
        m.download_model(ENTRY, tmp_path)
    assert not outside.exists()


def test_symlink_ancestor(stream, tmp_path):
    (tmp_path / "alias").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(m.ModelError):
        m.download_model(ENTRY, tmp_path / "alias" / "models")
    assert not (tmp_path / "models").exists()


def test_drive_backup_and_offline_restore(stream, tmp_path):
    drive = tmp_path / "AtelierImages" / "models"
    local = m.download_model(ENTRY, tmp_path / "one")
    assert not drive.exists()
    stream.replies = [hub_head()]
    assert m.download_model(ENTRY, tmp_path / "one", drive_dir=drive, save_to_drive=True) == local
    assert (drive / "vae" / FILE).read_bytes() == DATA
    stream.replies = [OSError("offline")]
    new = m.download_model(ENTRY, tmp_path / "two", drive_dir=drive)
    assert new.read_bytes() == DATA and new != local
    assert [r[1] for r in stream.requests].count("GET") == 1
    stream.replies = [OSError("offline")]
    with pytest.warns(RuntimeWarning, match="Drive"), pytest.raises(m.ModelError):
        m.download_model(dict(ENTRY, repo="other/repo"), tmp_path / "three", drive_dir=drive)


@pytest.mark.parametrize("field,bad", [("commit", 123), ("sha256", True), ("commit", ["abc"]),
                                      ("sha256", {"hash": DIGEST}), ("size", True), ("size", 2**53)])
def test_invalid_drive_receipt_cannot_break_offline_cache(stream, tmp_path, field, bad):
    drive = tmp_path / "drive"
    local = m.download_model(ENTRY, tmp_path / "one", drive_dir=drive, save_to_drive=True)
    receipt = drive / "vae" / (FILE + ".source.json")
    invalid = json.loads(receipt.read_bytes())
    invalid[field] = bad
    receipt.write_text(json.dumps(invalid))
    stream.replies = [OSError("offline")]
    with pytest.warns(RuntimeWarning, match="Drive"):
        assert m.download_model(ENTRY, tmp_path / "one", drive_dir=drive) == local
    stream.replies = [OSError("offline")]
    with pytest.warns(RuntimeWarning, match="Drive"), pytest.raises(m.ModelError, match="Connection"):
        m.download_model(ENTRY, tmp_path / "two", drive_dir=drive, save_to_drive=True)
    assert json.loads(receipt.read_bytes()) == invalid
    assert (drive / "vae" / FILE).read_bytes() == DATA


def test_read_only_drive_stale_partial_is_never_rotated(stream, tmp_path):
    drive = tmp_path / "drive"
    stream.replies[1] = Response(200, data=DATA[:5])
    with pytest.raises(m.ModelError):
        m.download_model(ENTRY, drive)
    folder = drive / "vae"
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    stream.replies = [hub_head(**{"X-Repo-Commit": "b" * 40}), Response(200, data=DATA)]
    assert m.download_model(ENTRY, tmp_path / "new", drive_dir=drive).read_bytes() == DATA
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before


def test_failed_drive_rotation_retains_old_resume_and_local_copy(stream, tmp_path, monkeypatch):
    drive = tmp_path / "drive"
    stream.replies[1] = Response(200, data=DATA[:5])
    with pytest.raises(m.ModelError):
        m.download_model(ENTRY, drive)
    folder = drive / "vae"
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    publish = m._publish_new

    def fail(src, dest):
        if src == folder / (FILE + ".source.json"):
            raise OSError("offline")
        return publish(src, dest)

    monkeypatch.setattr(m, "_publish_new", fail)
    stream.replies = [hub_head(**{"X-Repo-Commit": "b" * 40}), Response(200, data=DATA)]
    with pytest.warns(RuntimeWarning, match="Drive"):
        local = m.download_model(ENTRY, tmp_path / "local", drive_dir=drive, save_to_drive=True)
    assert local.read_bytes() == DATA
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before


def test_failed_drive_receipt_on_first_copy_leaves_no_orphan(stream, tmp_path, monkeypatch):
    drive = tmp_path / "drive"
    receipt = drive / "vae" / (FILE + ".source.json")
    link = m.os.link

    def fail(src, dest):
        if dest == receipt:
            raise OSError("unavailable")
        link(src, dest)

    monkeypatch.setattr(m.os, "link", fail)
    with pytest.warns(RuntimeWarning, match="Drive"):
        local = m.download_model(ENTRY, tmp_path / "local", drive_dir=drive, save_to_drive=True)
    assert local.read_bytes() == DATA
    assert not list(receipt.parent.iterdir())


def test_drive_conflict_preserved(stream, tmp_path):
    backup = tmp_path / "drive" / "vae" / FILE
    backup.parent.mkdir(parents=True)
    backup.write_bytes(b"x" * len(DATA))
    with pytest.warns(RuntimeWarning, match="Drive"):
        local = m.download_model(ENTRY, tmp_path / "local", drive_dir=backup.parents[1], save_to_drive=True)
    assert local.read_bytes() == DATA
    assert backup.read_bytes() == b"x" * len(DATA)


def test_explicit_drive_opt_in(stream, tmp_path):
    with pytest.raises(m.ModelError):
        m.download_model(ENTRY, tmp_path, save_to_drive=True)
    unused = tmp_path / "drive"
    m.download_model(ENTRY, tmp_path, drive_dir=unused)
    assert not unused.exists()


def test_secret_provider_errors_are_redacted(stream, tmp_path):
    def fail():
        raise ValueError("synthetic")

    for provider in [fail, lambda: "synthetic\nextra", lambda: False]:
        stream.replies = [Response(401)]
        with pytest.raises(m.ModelError) as caught:
            m.download_model(ENTRY, tmp_path, token_provider=provider)
        assert "synthetic" not in str(caught.value)
    assert len(stream.requests) == 3
    assert all("Authorization" not in r[-1] for r in stream.requests)


@pytest.mark.parametrize("status", [401, 403])
def test_secret_only_after_denial(stream, tmp_path, status):
    calls = []

    def provide():
        calls.append(len(stream.requests))
        return "synthetic"

    stream.replies = [Response(status), hub_head(), Response(302, {"Location": CDN}),
                      Response(200, data=DATA)]
    local = m.download_model(ENTRY, tmp_path, token_provider=provide)
    assert calls == [1]
    assert [r[-1].get("Authorization") for r in stream.requests] == [
        None, "Bearer synthetic", "Bearer synthetic", None]
    assert local.read_bytes() == DATA
    for path in local.parent.iterdir():
        assert b"synthetic" not in path.read_bytes() and b"temporary=fake" not in path.read_bytes()


def test_drive_backup_failure_preserves_local(stream, tmp_path, monkeypatch):
    drive = tmp_path / "drive"
    monkeypatch.setattr(shutil, "disk_usage",
                        lambda path: SimpleNamespace(free=0 if drive in path.parents else len(DATA) + m._CACHE_RESERVE))
    with pytest.warns(RuntimeWarning, match="Drive"):
        local = m.download_model(ENTRY, tmp_path / "local", drive_dir=drive, save_to_drive=True)
    assert local.read_bytes() == DATA
    assert not (drive / "vae" / FILE).exists()


def test_drive_still_needs_local_space(stream, tmp_path, monkeypatch):
    drive = tmp_path / "drive"
    m.download_model(ENTRY, tmp_path / "one", drive_dir=drive, save_to_drive=True)
    stream.replies = [hub_head()]
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    with pytest.raises(m.ModelError, match="local"):
        m.download_model(ENTRY, tmp_path / "two", drive_dir=drive)
    assert (drive / "vae" / FILE).read_bytes() == DATA


@pytest.mark.parametrize("reason", ["EPERM", "EOPNOTSUPP"])
def test_drive_without_hardlinks(stream, tmp_path, monkeypatch, reason):
    import errno

    def unsupported(*_):
        raise OSError(getattr(errno, reason), "unsupported")

    monkeypatch.setattr(m.os, "link", unsupported)
    drive = tmp_path / "drive"
    path = m.download_model(ENTRY, tmp_path / "local", drive_dir=drive, save_to_drive=True)
    assert path.read_bytes() == (drive / "vae" / FILE).read_bytes() == DATA


@pytest.mark.parametrize("concurrent", [False, True, "empty"])
def test_drive_publish_failure_does_not_leave_empty_file(stream, tmp_path, monkeypatch, concurrent):
    import errno

    drive = tmp_path / "drive"
    destination = drive / "vae" / FILE
    link, replace = m.os.link, m.os.replace

    def no_drive_link(src, dst):
        if dst == destination:
            raise OSError(errno.EPERM, "unsupported")
        link(src, dst)

    def fail_publication(src, dst):
        if dst == destination:
            if concurrent == "empty":
                m.os.utime(dst, (1, 1))
            elif concurrent:
                dst.write_bytes(b"concurrent")
            raise OSError(errno.EIO, "offline")
        replace(src, dst)

    monkeypatch.setattr(m.os, "link", no_drive_link)
    monkeypatch.setattr(m.os, "replace", fail_publication)
    with pytest.warns(RuntimeWarning, match="Drive"):
        local = m.download_model(ENTRY, tmp_path / "local", drive_dir=drive, save_to_drive=True)
    assert local.read_bytes() == DATA
    if concurrent == "empty":
        assert destination.read_bytes() == b"" and destination.stat().st_mtime == 1
    elif concurrent:
        assert destination.read_bytes() == b"concurrent"
    else:
        assert not destination.exists()
        stream.replies = [hub_head()]
        monkeypatch.setattr(m.os, "replace", replace)
        m.download_model(ENTRY, tmp_path / "local", drive_dir=drive, save_to_drive=True)
        assert destination.read_bytes() == DATA


def test_filled_reservation_is_never_replaced_or_removed(tmp_path, monkeypatch):
    source, destination = tmp_path / "source", tmp_path / "destination"
    source.write_bytes(DATA)
    fstat = m.os.fstat

    def unsupported(*_):
        raise OSError(m.errno.EPERM, "unsupported")

    def competing_writer(fd):
        destination.write_bytes(b"occupied")
        return fstat(fd)

    monkeypatch.setattr(m.os, "link", unsupported)
    monkeypatch.setattr(m.os, "fstat", competing_writer)
    with pytest.raises(m.ModelError, match="Cache reservation"):
        m._publish_new(source, destination)
    assert destination.read_bytes() == b"occupied" and source.read_bytes() == DATA


def test_disable_verbose_http_trace(stream, tmp_path, monkeypatch):
    connection = m.http.client.HTTPSConnection
    send = connection.request
    monkeypatch.setattr(connection, "debuglevel", 1, raising=False)

    def request(self, method, path, headers):
        assert self.debuglevel == 0
        send(self, method, path, headers)

    monkeypatch.setattr(connection, "request", request)
    stream.replies.insert(0, Response(401))
    result = m.download_model(ENTRY, tmp_path, token_provider=lambda: "synthetic")
    assert result.read_bytes() == DATA


def test_disjoint_control_is_not_a_complete_file(stream, tmp_path, monkeypatch):
    stream.replies[1] = Response(200, data=DATA[:4])
    with pytest.raises(m.ModelError):
        m.download_model(ENTRY, tmp_path)
    file = tmp_path / "vae" / FILE
    part = file.with_name(FILE + ".part")
    control = file.with_name(FILE + ".part.aria2")
    control.write_bytes(b"unfinished")
    part.write_bytes(DATA)
    stream.replies = [hub_head()]
    with pytest.raises(m.ModelError, match="aria2"):
        m.download_model(ENTRY, tmp_path)
    assert control.exists() and not file.exists()


def test_sparse_file_requires_real_disk_space(stream, tmp_path, monkeypatch):
    stream.replies[1] = Response(200, data=b"")
    with pytest.raises(m.ModelError):
        m.download_model(ENTRY, tmp_path)
    part = tmp_path / "vae" / (FILE + ".part")
    with part.open("wb") as file:
        file.truncate(len(DATA))
    assert part.stat().st_blocks == 0
    (part.parent / (part.name + ".aria2")).touch()
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    stream.replies = [hub_head()]
    with pytest.raises(m.ModelError, match="Insufficient"):
        m.download_model(ENTRY, tmp_path)


def test_control_after_success_prevents_install(hub, tmp_path, monkeypatch):
    hub.replies = [hub_head()]
    monkeypatch.setattr(shutil, "which", lambda _: "aria2c")

    def still_running(cache, *args):
        cache.part.write_bytes(DATA)
        cache.control.touch()

    monkeypatch.setattr(m, "_parallel", still_running, raising=False)
    with pytest.raises(m.ModelError, match="aria2"):
        m.download_model(ENTRY, tmp_path)
    assert not (tmp_path / "vae" / FILE).exists()


def test_fast_stream_reports_only_first_real_chunk_before_completion(stream, tmp_path, monkeypatch):
    monkeypatch.setattr(m, "_BLOCK", 16)
    monkeypatch.setattr(m, "time", SimpleNamespace(monotonic=lambda: 1.0))
    events = []
    m.download_model(ENTRY, tmp_path, progress=lambda *args: events.append(args))
    assert [n for n, _, _ in events] == [0, 16, len(DATA)]
    assert events[1][2] > 0


def test_single_chunk_does_not_invent_progress(stream, tmp_path):
    events = []
    m.download_model(ENTRY, tmp_path, progress=lambda *args: events.append(args))
    assert [n for n, _, _ in events] == [0, len(DATA)]


def test_stream_reports_intermediate_progress(stream, tmp_path, monkeypatch):
    monkeypatch.setattr(m, "_BLOCK", 16)
    ticks = iter(i * 0.4 for i in range(50))
    monkeypatch.setattr(m, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    events = []
    m.download_model(ENTRY, tmp_path, progress=lambda *args: events.append(args))
    assert any(0 < n < total == len(DATA) and speed > 0 for n, total, speed in events)


@pytest.mark.skipif(not shutil.which("aria2c"), reason="optional aria2c")
def test_aria2_reports_intermediate_progress(hub, tmp_path):
    data = tensor_bytes(bytes(1536 * 1024))

    class SlowResponse(Response):
        def read(self, length):
            time.sleep(0.10)
            return super().read(min(length, 65536))

    body = SlowResponse(200, data=data)
    hub.replies = [hub_head(**{"X-Linked-Size": str(len(data)),
                               "X-Linked-Etag": hashlib.sha256(data).hexdigest()}), body]
    events = []
    m.download_model(ENTRY, tmp_path, progress=lambda *args: events.append((*args, body.closed)))
    assert any(0 < n < total == len(data) and speed > 0 and not closed
               for n, total, speed, closed in events), events


@pytest.mark.skipif(not shutil.which("aria2c"), reason="optional aria2c")
@pytest.mark.parametrize("with_digest", [True, False])
def test_real_aria2_resume_and_isolation(tmp_path, monkeypatch, capsys, with_digest):
    """The real binary contacts only the loopback relay."""
    data = tensor_bytes(bytes(range(256)) * 65536)
    size = len(data)
    digest = hashlib.sha256(data).hexdigest() if with_digest else None
    ranges = []
    interrupted = threading.Event()
    entered = threading.Event()
    simultaneous = threading.Event()
    online = False
    launches = []
    popen = subprocess.Popen

    def inspect_process(args, **options):
        assert options["env"] == {}
        assert all("synthetic" not in arg and "://" not in arg for arg in args)
        launches.append(args)
        return popen(args, **options)

    @contextmanager
    def remote(method, url, token, byte_range=None):
        if method == "HEAD" and token is None:
            raise m._Restricted("Restricted access")
        assert token == "synthetic"
        if method == "HEAD":
            yield hub_head(**{"X-Linked-Size": str(size), "X-Linked-Etag": digest})
            return
        assert COMMIT in url
        if not online:
            if interrupted.is_set():
                raise m.ModelError("Simulated interruption")
            interrupted.set()
            yield Response(200, data=data[:2*1024**2])
            return
        if not byte_range:
            yield Response(200, data=data)
            return
        match = re.fullmatch(r"bytes=(\d+)-(\d*)", byte_range)
        start, end = int(match[1]), int(match[2] or size-1)
        ranges.append(start)
        if entered.is_set():
            simultaneous.set()
        entered.set()
        simultaneous.wait(3)
        yield Response(206, {"Content-Range": f"bytes {start}-{end}/{size}"}, data[start:end+1])

    monkeypatch.setenv("HF_TOKEN", "synthetic")
    monkeypatch.setattr(subprocess, "Popen", inspect_process)
    monkeypatch.setattr(m, "_request", remote)
    dest = tmp_path / "vae" / FILE
    control = dest.with_name(FILE + ".part.aria2")
    with pytest.raises(m.ModelError):
        m.download_model(ENTRY, tmp_path, token_provider=lambda: "synthetic")
    assert not dest.exists() and control.exists()
    assert b"synthetic" not in control.read_bytes()
    if not with_digest:
        part = dest.with_name(FILE + ".part")
        with part.open("r+b") as output:
            output.seek(256)
            output.write(bytes([data[256] ^ 1]))
        before = {p.name: p.read_bytes() for p in dest.parent.iterdir()}
    online = True
    events = []
    assert m.download_model(ENTRY, tmp_path, token_provider=lambda: "synthetic",
                            progress=lambda *args: events.append(args)) == dest
    assert len(launches) == 2
    if with_digest:
        assert simultaneous.is_set()
        assert len(set(ranges)) > 1 and min(ranges) > 0
    else:
        assert events[0][0] == 0
        archive, = dest.parent.glob(".resume-*")
        assert {p.name: p.read_bytes() for p in archive.iterdir()} == before
    assert dest.read_bytes() == data and not control.exists()
    assert events[-1][0] == size and events[-1][2] > 0
    assert "synthetic" not in str(capsys.readouterr())
