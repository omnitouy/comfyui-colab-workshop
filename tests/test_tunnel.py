"""The optional tab: a real gateway on loopback, a fake cloudflared and no outside traffic."""

import asyncio
import hashlib
import http.client
import io
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import aiohttp
from aiohttp import web
import pytest

from colab import runtime, tunnel


HOST = "quiet-paper-boat.trycloudflare.com"
PUBLIC = "https://" + HOST
INTERNAL = "https://colab.invalid"
FORM = {"Origin": PUBLIC, "Content-Type": "application/x-www-form-urlencoded"}


class Upstream:
    """Stand in for ComfyUI and record what actually reaches it."""

    def __init__(self, folder):
        self.seen, self.release = [], threading.Event()
        self.file = folder / "large.bin"
        self.file.write_bytes(os.urandom(5 * 2**20))
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()
        self.port = self.call(self.start())

    def call(self, coroutine):
        return asyncio.run_coroutine_threadsafe(coroutine, self.loop).result(10)

    async def start(self):
        app = web.Application(client_max_size=20 * 2**20)
        app.router.add_route("*", "/{tail:.*}", self.handle)
        self.runner = web.AppRunner(app, access_log=None, shutdown_timeout=1)
        await self.runner.setup()
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        await web.SockSite(self.runner, sock).start()
        return sock.getsockname()[1]

    async def handle(self, request):
        seen = SimpleNamespace(method=request.method, path=request.raw_path,
                               headers=request.headers.copy(), body=b"")
        self.seen.append(seen)
        if request.path == "/ws":
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            await ws.send_str("status")
            async for message in ws:
                await ws.send_str("echo " + message.data)
            return ws
        seen.body = await request.read()
        if request.path == "/file":
            return web.FileResponse(self.file)
        if request.path == "/cached.png":
            return web.Response(body=b"png", content_type="image/png", headers={
                "Cache-Control": "public, max-age=86400", "Set-Cookie": "upstream=1",
                "Access-Control-Allow-Origin": INTERNAL, "Access-Control-Allow-Credentials": "true"})
        if request.path == "/stream":
            response = web.StreamResponse()
            await response.prepare(request)
            await response.write(b"first\n")
            await asyncio.to_thread(self.release.wait, 10)
            await response.write(b"second\n")
            return response
        return web.json_response({"length": request.content_length,
                                  "sha256": hashlib.sha256(seen.body).hexdigest()})

    def close(self):
        self.release.set()
        self.call(self.runner.cleanup())
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(5)


@pytest.fixture
def upstream(tmp_path):
    server = Upstream(tmp_path)
    yield server
    server.close()


@pytest.fixture
def gateway(upstream):
    gate = tunnel.Gateway(upstream.port, INTERNAL, lambda: True)
    gate.host = HOST
    yield gate
    gate.close()


def ask(gateway, method, path, headers=None, body=None):
    connection = http.client.HTTPConnection("127.0.0.1", gateway.port, timeout=10)
    try:
        connection.request(method, path, body, {"Host": HOST, **(headers or {})})
        response = connection.getresponse()
        return response.status, response.headers, response.read()
    finally:
        connection.close()


def status_line(gateway, request):
    with socket.create_connection(("127.0.0.1", gateway.port), timeout=10) as sock:
        sock.sendall(request.replace("{host}", HOST).encode())
        data = b""
        while len(data) < 12 and (more := sock.recv(12 - len(data))):
            data += more
        return data


def sign_in(gateway):
    status, headers, _ = ask(gateway, "POST", tunnel.LOGIN_PATH, FORM, "code=" + gateway.code)
    assert status == 303 and headers["Location"] == "/"
    return {"Cookie": headers["Set-Cookie"].split(";")[0]}


@pytest.mark.parametrize(("method", "path"), [
    ("GET", "/"), ("GET", "/assets/index.js"), ("GET", "/api/queue"), ("GET", "/view?filename=a.png"),
    ("HEAD", "/system_stats"), ("POST", "/prompt"), ("PUT", "/userdata/a"), ("DELETE", "/userdata/a"),
    ("PATCH", "/settings"), ("GET", "/ws"),
])
def test_unsigned_requests_never_reach_comfyui(gateway, upstream, method, path):
    headers = {"Origin": PUBLIC}
    if path == "/ws":
        headers.update({"Upgrade": "websocket", "Connection": "Upgrade"})
    for cookie in ({}, {"Cookie": "__Host-atelier=guess"}):
        status, reply, _ = ask(gateway, method, path, {**headers, **cookie})
        assert status == 401 and reply["Cache-Control"] == "private, no-store"
        assert "Set-Cookie" not in reply
    assert upstream.seen == []


def test_sign_in_needs_the_code_and_the_tunnel_origin(gateway, upstream):
    status, reply, page = ask(gateway, "GET", "/", {"Accept": "text/html"})
    assert status == 401 and b"Access code" in page and b"<script" not in page
    assert f'action="{tunnel.LOGIN_PATH}"'.encode() in page and gateway.code.encode() not in page
    assert "frame-ancestors 'none'" in reply["Content-Security-Policy"]
    status, reply, page = ask(gateway, "POST", tunnel.LOGIN_PATH, FORM, "code=wrong")
    assert status == 401 and b"does not match" in page and "Set-Cookie" not in reply
    for headers in ({"Content-Type": FORM["Content-Type"]}, {**FORM, "Origin": "null"},
                    {**FORM, "Origin": "https://other.trycloudflare.com"},
                    {**FORM, "Content-Type": "text/plain"}):
        status, reply, _ = ask(gateway, "POST", tunnel.LOGIN_PATH, headers, "code=" + gateway.code)
        assert status == 403 and "Set-Cookie" not in reply
    assert ask(gateway, "POST", tunnel.LOGIN_PATH, FORM, "code=" + "x" * 2000)[0] == 413
    status, reply, _ = ask(gateway, "POST", tunnel.LOGIN_PATH, FORM, f"code=+{gateway.code}%0A")
    cookie = reply["Set-Cookie"]
    assert status == 303 and cookie.startswith("__Host-atelier=")
    assert {"Path=/", "Secure", "HttpOnly", "SameSite=Strict"} <= set(cookie.split("; "))
    assert "Domain" not in cookie and gateway.code not in cookie
    assert upstream.seen == []


def test_only_the_exact_tunnel_host_is_served(gateway, upstream):
    session = sign_in(gateway)
    for host in ("other.trycloudflare.com", f"127.0.0.1:{gateway.port}", HOST + ":8443"):
        assert ask(gateway, "GET", "/", {**session, "Host": host})[0] == 421
    assert ask(gateway, "GET", "/", {**session, "Host": HOST + ":443"})[0] == 200
    status, reply, _ = ask(gateway, "GET", "/?a=1", {**session, "X-Forwarded-Proto": "http"})
    assert status == 303 and reply["Location"] == PUBLIC + "/"
    gateway.host = None
    assert ask(gateway, "GET", "/", session)[0] == 503
    gateway.host, gateway.alive = HOST, lambda: False
    assert ask(gateway, "GET", "/", session)[0] == 503
    assert len(upstream.seen) == 1


def test_signed_requests_arrive_as_the_configured_origin(gateway, upstream):
    session = sign_in(gateway)
    path = "/api/userdata/workflows%2Ftext-to-image.json?overwrite=true&x=%2F"
    headers = {
        **session, "Origin": PUBLIC, "Referer": PUBLIC + "/page?q=1", "Comfy-User": "default",
        "Sec-Fetch-Site": "same-origin", "Content-Type": "application/json",
        "Authorization": "Bearer private", "Cf-Connecting-Ip": "203.0.113.9",
        "X-Forwarded-For": "203.0.113.9", "X-Forwarded-Proto": "https", "Cdn-Loop": "cloudflare",
        "Connection": "X-Listed", "X-Listed": "1",
    }
    assert ask(gateway, "POST", path, headers, b"{}")[0] == 200
    seen = upstream.seen[-1]
    assert (seen.method, seen.path, seen.body) == ("POST", path, b"{}")
    assert seen.headers["Host"] == "colab.invalid" and seen.headers["Origin"] == INTERNAL
    assert seen.headers["Referer"] == INTERNAL + "/page?q=1"
    assert seen.headers["Comfy-User"] == "default" and seen.headers["Sec-Fetch-Site"] == "same-origin"
    assert not {name.lower() for name in seen.headers} & {
        "cookie", "authorization", "cf-connecting-ip", "x-forwarded-for", "x-forwarded-proto",
        "cdn-loop", "x-listed"}
    assert session["Cookie"].split("=")[1] not in str(seen.headers)


@pytest.mark.parametrize(("method", "headers"), [
    ("POST", {}),
    ("POST", {"Origin": "https://other.trycloudflare.com"}),
    ("POST", {"Origin": INTERNAL}),
    ("POST", {"Origin": "null"}),
    ("DELETE", {"Origin": PUBLIC + ".evil.invalid"}),
    ("GET", {"Origin": "https://evil.invalid"}),
    ("GET", {"Referer": "https://evil.invalid/"}),
    ("GET", {"Referer": PUBLIC + ".evil.invalid/"}),
    ("GET", {"Sec-Fetch-Site": "cross-site"}),
    ("GET", {"Sec-Fetch-Site": "same-site", "Sec-Fetch-Mode": "no-cors", "Sec-Fetch-Dest": "image"}),
    ("GET", {"Upgrade": "websocket", "Connection": "Upgrade"}),
    ("GET", {"Upgrade": "websocket", "Connection": "Upgrade", "Origin": INTERNAL}),
])
def test_foreign_pages_are_refused_even_with_a_session(gateway, upstream, method, headers):
    path = "/ws" if "Upgrade" in headers else "/prompt"
    assert ask(gateway, method, path, {**sign_in(gateway), **headers})[0] == 403
    assert upstream.seen == []


def test_a_page_opened_by_the_user_is_not_foreign(gateway, upstream):
    headers = {**sign_in(gateway), "Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate",
               "Sec-Fetch-Dest": "document", "Referer": "https://notebook.invalid/"}
    assert ask(gateway, "GET", "/", headers)[0] == 200
    assert "Referer" not in upstream.seen[-1].headers


def test_answers_cannot_be_cached_framed_or_set_cookies(gateway):
    status, reply, body = ask(gateway, "GET", "/cached.png", sign_in(gateway))
    assert status == 200 and body == b"png"
    assert reply.get_all("Cache-Control") == ["private, no-store"]
    assert reply["CDN-Cache-Control"] == "no-store" and reply["Referrer-Policy"] == "same-origin"
    assert reply["X-Frame-Options"] == "SAMEORIGIN" and "Set-Cookie" not in reply
    assert not any(name.lower().startswith("access-control-") for name in reply)


def test_large_downloads_ranges_and_head(gateway, upstream):
    session, data = sign_in(gateway), upstream.file.read_bytes()
    status, reply, body = ask(gateway, "GET", "/file", session)
    assert status == 200 and body == data and int(reply["Content-Length"]) == len(data)
    status, reply, body = ask(gateway, "GET", "/file", {**session, "Range": "bytes=100-199"})
    assert status == 206 and body == data[100:200]
    assert reply["Content-Range"] == f"bytes 100-199/{len(data)}"
    status, reply, body = ask(gateway, "HEAD", "/file", session)
    assert status == 200 and not body and int(reply["Content-Length"]) == len(data)


@pytest.mark.parametrize("framing", ["length", "chunked"])
@pytest.mark.parametrize("size", [10, 3 * 2**20])
def test_uploads_arrive_intact(gateway, size, framing):
    data = os.urandom(size)
    body = data
    if framing == "chunked":  # http.client chunks any iterable without a length.
        body = (data[start:start + 65536] for start in range(0, size, 65536))
    headers = {**sign_in(gateway), "Origin": PUBLIC, "Content-Type": "application/octet-stream"}
    status, _, reply = ask(gateway, "POST", "/upload/image", headers, body)
    reply = json.loads(reply)
    assert status == 200 and reply["sha256"] == hashlib.sha256(data).hexdigest()
    # Small chunked uploads get a length, which the model routes require.
    assert reply["length"] == (None if framing == "chunked" and size > 2**20 else size)


def test_streamed_answers_arrive_before_they_end(gateway, upstream):
    connection = http.client.HTTPConnection("127.0.0.1", gateway.port, timeout=10)
    connection.request("GET", "/stream", headers={"Host": HOST, **sign_in(gateway)})
    response = connection.getresponse()
    assert response.read1(100) == b"first\n"
    upstream.release.set()
    assert response.read() == b"second\n"
    connection.close()


def test_closing_cuts_answers_in_progress(gateway, upstream):
    connection = http.client.HTTPConnection("127.0.0.1", gateway.port, timeout=5)
    connection.request("GET", "/stream", headers={"Host": HOST, **sign_in(gateway)})
    response = connection.getresponse()
    assert response.read1(100) == b"first\n"
    gateway.close()
    with pytest.raises(http.client.IncompleteRead):
        response.read()
    connection.close()


def test_100_continue_is_sent_only_for_accepted_uploads(gateway):
    head = ("POST /upload/image HTTP/1.1\r\nHost: {host}\r\nOrigin: " + PUBLIC + "\r\n"
            "Content-Length: 4\r\nExpect: 100-continue\r\n")
    assert status_line(gateway, head + "\r\n") == b"HTTP/1.1 401"
    cookie = sign_in(gateway)["Cookie"]
    assert status_line(gateway, head + f"Cookie: {cookie}\r\n\r\n") == b"HTTP/1.1 100"


@pytest.mark.parametrize("request_text", [
    "GET / HTTP/1.1\r\nHost: {host}\r\nbroken line\r\nCookie: x\r\n\r\n",
    "GET / HTTP/1.1\r\nHost: {host}\r\nHost: {host}\r\n\r\n",
    "GET / HTTP/1.1\r\nHost: {host}\r\n folded\r\n\r\n",
    "GET http://example.invalid/ HTTP/1.1\r\nHost: {host}\r\n\r\n",
    "POST /p HTTP/1.1\r\nHost: {host}\r\nContent-Length: 1\r\nContent-Length: 2\r\n\r\n",
    "POST /p HTTP/1.1\r\nHost: {host}\r\nContent-Length: 1\r\nTransfer-Encoding: chunked\r\n\r\n",
    "POST /p HTTP/1.1\r\nHost: {host}\r\nContent-Length: +1\r\n\r\n",
    "POST /p HTTP/1.1\r\nHost: {host}\r\nTransfer-Encoding: gzip\r\n\r\n",
])
def test_ambiguous_requests_are_refused(gateway, upstream, request_text):
    assert status_line(gateway, request_text) == b"HTTP/1.1 400"
    assert upstream.seen == []


def test_unknown_methods_are_not_forwarded(gateway, upstream):
    for method in ("OPTIONS", "TRACE", "CONNECT"):
        assert ask(gateway, method, "/", sign_in(gateway))[0] == 501
    assert upstream.seen == []


def test_websocket_needs_a_session_and_is_cut_with_access(gateway, upstream):
    session = sign_in(gateway)

    async def scenario():
        url = f"http://127.0.0.1:{gateway.port}/ws?clientId=1"
        headers = {"Host": HOST, "Origin": PUBLIC}
        async with aiohttp.ClientSession() as client:
            with pytest.raises(aiohttp.WSServerHandshakeError) as refused:
                await client.ws_connect(url, headers=headers)
            assert refused.value.status == 401 and upstream.seen == []
            ws = await client.ws_connect(url, headers={**headers, **session})
            assert await ws.receive_str(timeout=5) == "status"
            await ws.send_str("hello")
            assert await ws.receive_str(timeout=5) == "echo hello"
            await asyncio.to_thread(gateway.close)
            assert (await ws.receive(timeout=5)).type in (
                aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR)

    asyncio.run(scenario())
    seen = upstream.seen[-1]
    assert seen.path == "/ws?clientId=1" and seen.headers["Origin"] == INTERNAL
    assert "Cookie" not in seen.headers
    with pytest.raises(OSError):
        ask(gateway, "GET", "/", session)


def test_secrets_stay_out_of_output_and_change_each_time(gateway, upstream, capsys, caplog):
    caplog.set_level("DEBUG")
    session = sign_in(gateway)
    ask(gateway, "GET", "/?pasted=" + gateway.code)
    bad_chunk = ("POST /p HTTP/1.1\r\nHost: {host}\r\nOrigin: " + PUBLIC + "\r\n"
                 f"Cookie: {session['Cookie']}\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n")
    assert status_line(gateway, bad_chunk) == b""
    other = tunnel.Gateway(upstream.port, INTERNAL, lambda: True)
    other.host = HOST
    try:
        assert ask(other, "GET", "/", session)[0] == 401
        assert other.code != gateway.code and other.session != gateway.session
    finally:
        other.close()
    output = str(capsys.readouterr()) + caplog.text + repr(gateway)
    assert gateway.code not in output and session["Cookie"].split("=")[1] not in output


# A local stand-in that logs like cloudflared 2026.12.2.
FAKE = """#!{python}
import json, os, signal, sys, time
with open({record!r}, "w") as out:
    json.dump({{"args": sys.argv[1:], "env": dict(os.environ), "cwd": os.getcwd(), "pid": os.getpid(),
               "config": open(sys.argv[sys.argv.index("--config") + 1]).read()}}, out)
mode = {mode!r}
if mode == "stubborn":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)

def log(text):
    print("2026-12-23T00:00:00Z " + text, file=sys.stderr, flush=True)

log("INF Requesting new quick Tunnel on trycloudflare.com...")
if mode in ("refused", "api"):
    log('ERR Post "https://api.trycloudflare.com/tunnel": private-detail')
    if mode == "refused":
        sys.exit(1)
    log("INF |  https://api.trycloudflare.com  |")
else:
    title = "Your quick Tunnel has been created! Visit it at (it may take some time to be reachable):"
    border = "+" + "-" * (len(title) + 4) + "+"
    for text in (border, "|  " + title + "  |",
                 "|  " + "https://{host}".ljust(len(title)) + "  |", border):
        log("INF " + text)
if mode != "unregistered":
    log("INF Registered tunnel connection connIndex=0 protocol=http2")
time.sleep(60)
"""


@pytest.fixture
def opening(upstream, tmp_path, monkeypatch):
    """A running server whose tunnel child is a local script and whose check stays local."""
    server = runtime.Server(upstream.port)
    server.process = Mock()
    server.process.poll.return_value = None
    server.proxy = INTERNAL + "/"
    record = tmp_path / "child.json"

    def install(mode):
        path = tmp_path / "cloudflared"
        path.write_text(FAKE.format(python=sys.executable, record=str(record), mode=mode, host=HOST))
        path.chmod(0o700)
        monkeypatch.setattr(tunnel, "install_cloudflared", Mock(return_value=path))

    def local(host, timeout=None):
        assert host == HOST
        return http.client.HTTPConnection("127.0.0.1", server.external.gateway.port, timeout=timeout)

    monkeypatch.setattr(tunnel.http.client, "HTTPSConnection", local)
    monkeypatch.setattr(tunnel.ExternalAccess, "connect_timeout", 5)
    monkeypatch.setattr(tunnel.ExternalAccess, "check_timeout", 1)
    monkeypatch.setattr(tunnel.ExternalAccess, "check_interval", 0.05)
    install("ok")
    yield SimpleNamespace(server=server, record=record, install=install, tools=tmp_path / "tools")
    server.stop()


def gone(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def test_opening_exposes_only_the_gateway_and_closes_with_it(opening, upstream, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "private-token")
    messages = []
    access = tunnel.open_external_access(opening.server, opening.tools, progress=messages.append)
    child = json.loads(opening.record.read_text())
    args = child["args"]
    assert args[0] == "tunnel" and "--no-autoupdate" in args
    assert args[args.index("--protocol") + 1] == "http2"
    assert args[args.index("--metrics") + 1] == "127.0.0.1:0"
    assert args[args.index("--url") + 1] == f"http://127.0.0.1:{access.gateway.port}"
    assert access.gateway.port != upstream.port
    assert set(child["env"]) <= {"PATH", "HOME", "LC_CTYPE"} and child["config"] == "{}\n"
    assert Path(child["cwd"]).resolve() == Path(child["env"]["HOME"]).resolve()
    assert access.code not in json.dumps(child) and access.gateway.session not in json.dumps(child)
    assert access.url == PUBLIC + "/" and access.running() and opening.server.external is access
    assert access.code not in access.url + repr(access) + "".join(messages)
    assert upstream.seen == []  # The public check is anonymous and stops at the gateway.
    assert ask(access.gateway, "GET", "/system_stats", sign_in(access.gateway))[0] == 200
    opening.server.stop_external()
    assert opening.server.external is None and not access.running() and opening.server.running()
    assert gone(child["pid"]) and not Path(child["cwd"]).exists()
    with pytest.raises(OSError):
        ask(access.gateway, "GET", "/")


@pytest.mark.parametrize(("mode", "cue"), [
    ("refused", "stopped before connecting"), ("api", "did not connect"),
    ("unregistered", "did not connect"), ("unverified", "could not be verified"),
])
def test_failed_openings_leave_nothing_open(opening, upstream, mode, cue, monkeypatch, capsys):
    if mode == "unverified":  # Something else answers at the public name.
        monkeypatch.setattr(tunnel.http.client, "HTTPSConnection", lambda host, timeout=None:
                            http.client.HTTPConnection("127.0.0.1", upstream.port, timeout=timeout))
    else:
        opening.install(mode)
        monkeypatch.setattr(tunnel.ExternalAccess, "connect_timeout", 1)
    created, start = [], tunnel.ExternalAccess.start
    monkeypatch.setattr(tunnel.ExternalAccess, "start",
                        lambda self, progress=None: created.append(self) or start(self, progress))
    with pytest.raises(runtime.LaunchError, match=cue) as error:
        tunnel.open_external_access(opening.server, opening.tools)
    assert "private-detail" not in str(error.value) + str(capsys.readouterr())
    assert opening.server.external is None and created[0].url is None and created[0].gateway.closed
    child = json.loads(opening.record.read_text())
    assert gone(child["pid"]) and not Path(child["cwd"]).exists()


def test_a_child_ignoring_sigterm_is_killed(opening, monkeypatch):
    opening.install("stubborn")
    access = tunnel.open_external_access(opening.server, opening.tools)
    wait = access.process.wait
    monkeypatch.setattr(access.process, "wait", lambda timeout=None: wait(min(timeout, 0.3)))
    opening.server.stop()
    assert access.process.returncode == -signal.SIGKILL


@pytest.mark.parametrize("victim", ["cloudflared", "comfyui"])
def test_access_ends_when_either_process_stops(opening, victim):
    ended = threading.Event()
    access = tunnel.open_external_access(opening.server, opening.tools,
                                         on_exit=lambda _: ended.set())
    if victim == "cloudflared":
        access.process.kill()
    else:
        opening.server.process.poll.return_value = 1
    assert ended.wait(5) and access.gateway.closed and not access.running()
    assert access.process.wait(5) is not None


def test_a_new_opening_or_server_start_closes_the_previous_one(opening, tmp_path, monkeypatch):
    first = tunnel.open_external_access(opening.server, opening.tools)
    second = tunnel.open_external_access(opening.server, opening.tools)
    assert first.gateway.closed and first.process.poll() is not None and second.running()
    assert first.code != second.code
    opening.server.process.poll.return_value = 1  # ComfyUI died.
    monkeypatch.setattr(opening.server, "_check_port",
                        Mock(side_effect=runtime.LaunchError("busy")))
    with pytest.raises(runtime.LaunchError, match="busy"):
        opening.server.start(tmp_path, tmp_path, None, cpu=True, extension_files={}, selection=[])
    assert second.gateway.closed and second.process.poll() is not None


def test_server_stop_revokes_before_comfyui_goes_away():
    order = []
    server = runtime.Server()
    server.process = Mock()
    server.process.poll.return_value = None
    server.process.terminate.side_effect = lambda: order.append("comfyui")
    server.external = Mock()
    server.external.stop.side_effect = lambda: order.append("external")
    server.stop()
    assert order == ["external", "comfyui"] and server.external is None
    server.process = process = Mock()
    process.poll.return_value = None
    server.external = Mock(stop=Mock(side_effect=subprocess.TimeoutExpired("cloudflared", 5)))
    with pytest.raises(subprocess.TimeoutExpired):
        server.stop()
    process.terminate.assert_called_once()


def test_nothing_is_fetched_without_a_running_server(tmp_path, monkeypatch):
    install = Mock()
    monkeypatch.setattr(tunnel, "install_cloudflared", install)
    with pytest.raises(runtime.LaunchError, match="Start ComfyUI"):
        tunnel.open_external_access(runtime.Server(), tmp_path)
    install.assert_not_called()


class Release(io.BytesIO):
    def __init__(self, data, url="https://release-assets.githubusercontent.com/cloudflared"):
        super().__init__(data)
        self.url = url

    def geturl(self):
        return self.url


@pytest.fixture
def release(monkeypatch):
    data = b"#!/bin/sh\nexit 0\n" * 100
    monkeypatch.setattr(tunnel, "CLOUDFLARED_SIZE", len(data))
    monkeypatch.setattr(tunnel, "CLOUDFLARED_SHA256", hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(tunnel.platform, "machine", lambda: "x86_64")
    fetch = Mock(side_effect=lambda url, timeout: Release(data))
    monkeypatch.setattr(tunnel.urllib.request, "urlopen", fetch)
    return SimpleNamespace(data=data, fetch=fetch)


def test_pinned_release_is_the_verified_asset():
    assert (tunnel.CLOUDFLARED_VERSION, tunnel.CLOUDFLARED_SIZE, tunnel.CLOUDFLARED_SHA256) == (
        "2026.12.2", 40733367, "758796d8fdea3c095a6899865e50a7a80b99d12d63a6e0e881ac14dcb1da51c2")
    assert tunnel.CLOUDFLARED_URL == ("https://github.com/cloudflare/cloudflared/releases/download/"
                                      "2026.12.2/cloudflared-linux-amd64")


def test_install_downloads_once_and_replaces_a_changed_file(release, tmp_path):
    path = tunnel.install_cloudflared(tmp_path / "tools")
    assert path.read_bytes() == release.data and path.stat().st_mode & 0o777 == 0o700
    release.fetch.assert_called_once_with(tunnel.CLOUDFLARED_URL, timeout=30)
    assert tunnel.install_cloudflared(tmp_path / "tools") == path
    release.fetch.assert_called_once()
    path.write_bytes(b"x" * len(release.data))
    assert tunnel.install_cloudflared(tmp_path / "tools").read_bytes() == release.data
    other = tmp_path / "other"
    other.write_bytes(release.data)
    path.unlink()
    path.symlink_to(other)
    assert not tunnel.install_cloudflared(tmp_path / "tools").is_symlink()
    assert release.fetch.call_count == 3 and other.read_bytes() == release.data


@pytest.mark.parametrize("reply", [
    lambda data: Release(data[:-1]),
    lambda data: Release(data + b"x"),
    lambda data: Release(b"x" + data[1:]),
    lambda data: Release(data, "http://mirror.invalid/cloudflared"),
    None,
])
def test_install_keeps_nothing_but_the_pinned_bytes(release, tmp_path, reply):
    release.fetch.side_effect = ((lambda url, timeout: reply(release.data)) if reply
                                 else OSError("private-detail"))
    with pytest.raises(runtime.LaunchError) as error:
        tunnel.install_cloudflared(tmp_path)
    assert "private-detail" not in str(error.value) and not list(tmp_path.iterdir())


def test_install_needs_linux_x86_64(release, tmp_path, monkeypatch):
    monkeypatch.setattr(tunnel.platform, "machine", lambda: "aarch64")
    with pytest.raises(runtime.LaunchError, match="x86-64"):
        tunnel.install_cloudflared(tmp_path)
    release.fetch.assert_not_called()
