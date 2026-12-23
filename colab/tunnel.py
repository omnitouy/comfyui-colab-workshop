"""Optional full browser tab: a Cloudflare Quick Tunnel behind a local sign-in gateway.

Nothing here runs until the user asks for it. cloudflared only ever reaches a loopback
gateway that requires a one-off access code before anything goes to ComfyUI.
"""

import hashlib
import hmac
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import itertools
import os
from pathlib import Path
import platform
import re
import secrets
import selectors
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
from urllib.parse import parse_qs, urlsplit
import urllib.request

# The standalone cell already includes runtime.py before this module.
if __package__ == "colab":
    from .runtime import LaunchError, proxy_origin


CLOUDFLARED_VERSION = "2026.12.2"
CLOUDFLARED_URL = ("https://github.com/cloudflare/cloudflared/releases/download/"
                   f"{CLOUDFLARED_VERSION}/cloudflared-linux-amd64")
CLOUDFLARED_SIZE = 40_733_367
CLOUDFLARED_SHA256 = "758796d8fdea3c095a6899865e50a7a80b99d12d63a6e0e881ac14dcb1da51c2"
LOGIN_PATH = "/atelier-gateway/login"
SESSION_COOKIE = "__Host-atelier"

# The address line of cloudflared's startup box. api.trycloudflare.com has no hyphen.
_ADDRESS = re.compile(rb"\|\s+https://([a-z0-9]+(?:-[a-z0-9]+)+\.trycloudflare\.com)\s+\|")
_TOKEN = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+")
_TARGET = re.compile(r"/[\x21-\x7e]*")
_SINGLE = ("Content-Length", "Host", "Origin", "Referer", "Sec-Fetch-Site", "Transfer-Encoding",
           "Upgrade")
_HOP = frozenset(("connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
                  "proxy-connection", "te", "trailer", "transfer-encoding", "upgrade"))
# ComfyUI gets neither the sign-in cookie nor anything that describes the public side.
_WITHHELD = _HOP | {"authorization", "cdn-loop", "content-length", "cookie", "expect", "forwarded",
                    "host", "origin", "referer", "true-client-ip", "x-real-ip"}
# ComfyUI marks images as publicly cacheable. An edge cache would serve them without sign-in.
_REPLACED = _HOP | {"age", "cache-control", "cdn-cache-control", "cloudflare-cdn-cache-control",
                    "content-length", "expires", "pragma", "referrer-policy", "set-cookie",
                    "strict-transport-security", "x-frame-options"}
_SECURE = (("Cache-Control", "private, no-store"), ("CDN-Cache-Control", "no-store"),
           ("Referrer-Policy", "same-origin"), ("Strict-Transport-Security", "max-age=86400"))
_SIGN_IN_POLICY = ("default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; "
                   "frame-ancestors 'none'; base-uri 'none'")
_SIGN_IN = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex">
<title>Protected access</title>
<style>body{font:16px/1.5 system-ui,sans-serif;max-width:26rem;margin:15vh auto;padding:0 1rem}
input,button{font:inherit;width:100%;box-sizing:border-box;margin:.25rem 0;padding:.5rem}</style>
</head><body>
<h1>Protected ComfyUI tab</h1>
<p>Paste the access code shown in your notebook cell. Never share this address or the code.</p>
<form method="post" action="__ACTION__" autocomplete="off">
<label for="code">Access code</label>
<input id="code" name="code" type="password" autocomplete="off" required autofocus>
<button type="submit">Open ComfyUI</button>
</form>
<p role="alert">__MESSAGE__</p>
</body></html>
""".replace("__ACTION__", LOGIN_PATH)


def _read_chunked(stream):
    """Decode a chunked request body."""
    while True:
        size = stream.readline(1024).split(b";")[0].strip()
        if not re.fullmatch(rb"[0-9a-fA-F]{1,12}", size):
            raise ValueError("Invalid chunk.")
        remaining = int(size, 16)
        if not remaining:
            break
        while remaining:
            data = stream.read(min(remaining, 65536))
            if not data:
                raise ValueError("Truncated chunk.")
            remaining -= len(data)
            yield data
        if stream.readline(3) != b"\r\n":
            raise ValueError("Invalid chunk.")
    for _ in range(100):  # Trailers are ignored.
        if stream.readline(8192) in (b"\r\n", b"\n"):
            return
    raise ValueError("Too many trailers.")


class _GatewayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 120  # Longer than cloudflared keeps an idle connection.

    def setup(self):
        super().setup()
        self.server.gateway.track(self.connection)

    def finish(self):
        self.server.gateway.untrack(self.connection)
        super().finish()

    def log_message(self, *args):
        pass  # Request lines and headers never reach the notebook output.

    def handle_expect_100(self):
        return True  # Send 100 Continue only once the request is accepted.

    def do_GET(self):
        try:
            self.dispatch()
        except (OSError, ValueError, http.client.HTTPException):
            self.close_connection = True

    do_HEAD = do_POST = do_PUT = do_PATCH = do_DELETE = do_GET

    def reply(self, status, body=b"", headers=()):
        """Answer locally and close, so unread bytes are never parsed as a new request."""
        self.close_connection = True
        self.send_response_only(status)
        for name, value in (("Content-Length", str(len(body))), ("Connection", "close"),
                            ("X-Content-Type-Options", "nosniff"), ("X-Frame-Options", "DENY"),
                            ("X-Atelier-Gateway", self.server.gateway.instance),
                            *_SECURE, *headers):
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def refuse(self, message=""):
        """Answer 401 to anything unsigned. A browser opening a page gets the sign-in form."""
        if not message and "text/html" not in self.headers.get("Accept", ""):
            return self.reply(401)
        self.reply(401, _SIGN_IN.replace("__MESSAGE__", message).encode(), [
            ("Content-Type", "text/html; charset=utf-8"),
            ("Content-Security-Policy", _SIGN_IN_POLICY)])

    def signed_in(self):
        session = self.server.gateway.session.encode()
        for header in self.headers.get_all("Cookie", ()):
            for item in header.split(";"):
                name, _, value = item.strip().partition("=")
                if name == SESSION_COOKIE and hmac.compare_digest(value.encode(), session):
                    return True
        return False

    def dispatch(self):
        gateway, headers = self.server.gateway, self.headers
        length, encoding = headers.get("Content-Length"), headers.get("Transfer-Encoding")
        # Anything two parsers could read differently is refused.
        if (headers.get_payload() or not _TARGET.fullmatch(self.path)
                or any(not _TOKEN.fullmatch(k) or "\r" in v or "\n" in v for k, v in headers.items())
                or any(len(headers.get_all(name, ())) > 1 for name in _SINGLE)
                or length is not None and not re.fullmatch("[0-9]{1,15}", length)
                or encoding is not None and (length is not None or encoding.lower() != "chunked")):
            return self.reply(400)
        host = gateway.host
        if gateway.closed or host is None or not gateway.alive():
            return self.reply(503)
        if headers.get("Host", "").lower() not in (host, host + ":443"):
            return self.reply(421)
        public = "https://" + host
        if headers.get("X-Forwarded-Proto", "https").lower() != "https":
            return self.reply(303, headers=[("Location", public + "/")])
        if self.path.partition("?")[0] == LOGIN_PATH:
            return self.sign_in(public)
        if not self.signed_in():
            return self.refuse()
        origin, referer = headers.get("Origin"), headers.get("Referer")
        websocket = self.command == "GET" and headers.get("Upgrade", "").lower() == "websocket"
        navigation = (self.command in ("GET", "HEAD") and not websocket
                      and headers.get("Sec-Fetch-Mode") == "navigate"
                      and headers.get("Sec-Fetch-Dest") == "document")
        foreign = referer is not None and not referer.startswith(public + "/")
        same_site = headers.get("Sec-Fetch-Site") in (None, "same-origin", "none")
        # Apart from a page the user opens, requests must come from the tunnel's own pages.
        # Writes and WebSockets need its exact origin, which is the WebSocket check.
        if (origin not in (None, public)
                or origin is None and (websocket or self.command not in ("GET", "HEAD"))
                or not navigation and (foreign or not websocket and not same_site)):
            return self.reply(403)
        named = {t.strip().lower() for v in headers.get_all("Connection", ()) for t in v.split(",")}
        forwarded = [(k, v) for k, v in headers.items()
                     if k.lower() not in _WITHHELD | named
                     and not k.lower().startswith(("cf-", "x-forwarded-"))]
        # ComfyUI keeps its own origin checks: present this checked tab as its configured origin.
        forwarded.append(("Host", urlsplit(gateway.upstream_origin).netloc))
        if origin:
            forwarded.append(("Origin", gateway.upstream_origin))
        if referer and not foreign:
            forwarded.append(("Referer", gateway.upstream_origin + referer[len(public):]))
        if websocket:
            self.open_websocket(forwarded)
        else:
            self.forward(forwarded)

    def sign_in(self, public):
        gateway = self.server.gateway
        if self.command != "POST":
            return self.refuse()
        if (self.headers.get("Origin") != public
                or self.headers.get_content_type() != "application/x-www-form-urlencoded"):
            return self.reply(403)
        self.send_continue()
        form = b""
        for data in self.request_body():
            form += data
            if len(form) > 1024:
                return self.reply(413)
        code = parse_qs(form.decode("ascii", "replace")).get("code", [""])[0].strip()
        if not hmac.compare_digest(code.encode(), gateway.code.encode()):
            return self.refuse("That code does not match. Copy it again from the notebook cell.")
        self.reply(303, headers=[("Location", "/"), ("Set-Cookie", (
            f"{SESSION_COOKIE}={gateway.session}; Path=/; Secure; HttpOnly; SameSite=Strict"))])

    def send_continue(self):
        if self.headers.get("Expect", "").lower() == "100-continue":
            self.wfile.write(b"HTTP/1.1 100 Continue\r\n\r\n")

    def request_body(self):
        try:
            if self.headers.get("Transfer-Encoding"):
                yield from _read_chunked(self.rfile)
                return
            remaining = int(self.headers.get("Content-Length") or 0)
            while remaining:
                data = self.rfile.read(min(remaining, 65536))
                if not data:
                    raise ValueError("Request body cut short.")
                remaining -= len(data)
                yield data
        except OSError:
            raise ValueError("Request body interrupted.") from None

    def forward(self, headers):
        gateway = self.server.gateway
        length, chunked = self.headers.get("Content-Length"), False
        self.send_continue()
        body = self.request_body()
        if self.headers.get("Transfer-Encoding"):
            # Some routes require a length, so give one to small uploads.
            start, size = [], 0
            for data in body:
                start.append(data)
                size += len(data)
                if size > 1 << 20:
                    body, chunked = itertools.chain(start, body), True
                    break
            else:
                body, length = start, str(size)
        elif length is None:
            body = None
        connection = http.client.HTTPConnection("127.0.0.1", gateway.upstream_port, timeout=300)
        sock = None
        try:
            try:
                connection.connect()
            except OSError:
                return self.reply(502)
            sock = connection.sock
            gateway.track(sock)
            connection.putrequest(self.command, self.path, skip_host=True, skip_accept_encoding=True)
            for name, value in headers:
                connection.putheader(name, value)
            if chunked:
                connection.putheader("Transfer-Encoding", "chunked")
            elif length is not None:
                connection.putheader("Content-Length", length)
            try:
                connection.endheaders(body, encode_chunked=chunked)
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True  # ComfyUI refused the upload early: relay why.
            try:
                response = connection.getresponse()
            except (OSError, http.client.HTTPException):
                return self.reply(502)
            self.relay(response)
        finally:
            gateway.untrack(sock)
            connection.close()

    def relay(self, response):
        length = response.getheader("Content-Length")
        empty = self.command == "HEAD" or response.status in (204, 304)
        chunked = not empty and length is None and self.request_version >= "HTTP/1.1"
        if not empty and length is None and not chunked:
            self.close_connection = True
        self.send_response_only(response.status, response.reason)
        for name, value in response.getheaders():
            if name.lower() not in _REPLACED and not name.lower().startswith("access-control-"):
                self.send_header(name, value)
        for name, value in (*_SECURE, ("X-Frame-Options", "SAMEORIGIN")):
            self.send_header(name, value)
        if length is not None:
            self.send_header("Content-Length", length)
        elif chunked:
            self.send_header("Transfer-Encoding", "chunked")
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        if empty:
            return
        sent = 0
        # read1 returns what has arrived, so streamed answers are not held back.
        while data := response.read1(65536):
            self.wfile.write(b"%x\r\n%b\r\n" % (len(data), data) if chunked else data)
            sent += len(data)
        if chunked:
            self.wfile.write(b"0\r\n\r\n")
        elif length is not None and sent != int(length):
            self.close_connection = True  # A cut answer must not look complete.

    def open_websocket(self, headers):
        gateway = self.server.gateway
        self.close_connection = True
        request = [f"GET {self.path} HTTP/1.1", *(f"{k}: {v}" for k, v in headers),
                   "Upgrade: websocket", "Connection: Upgrade", "", ""]
        try:
            upstream = socket.create_connection(("127.0.0.1", gateway.upstream_port), timeout=30)
        except OSError:
            return self.reply(502)
        with upstream:
            gateway.track(upstream)
            try:
                upstream.sendall("\r\n".join(request).encode("latin-1"))
                head = b""
                while b"\r\n\r\n" not in head:
                    data = upstream.recv(4096)
                    if not data or len(head) > 65536:
                        return self.reply(502)
                    head += data
                head, _, rest = head.partition(b"\r\n\r\n")
                status, *fields = head.decode("latin-1").split("\r\n")
                if status.split(" ")[1:2] != ["101"]:
                    return self.reply(502)
                self.send_response_only(101, "Switching Protocols")
                for field in fields:
                    name, _, value = field.partition(":")
                    if name.lower() != "set-cookie" and not name.lower().startswith("access-control-"):
                        self.send_header(name, value.strip())
                self.end_headers()
                self.wfile.write(rest)
                self.copy_frames(upstream)
            finally:
                gateway.untrack(upstream)

    def copy_frames(self, upstream):
        """Copy WebSocket bytes both ways until one side or the external access ends."""
        gateway, client = self.server.gateway, self.connection
        client.settimeout(None)
        upstream.settimeout(None)
        with selectors.DefaultSelector() as selector:
            selector.register(client, selectors.EVENT_READ, upstream)
            selector.register(upstream, selectors.EVENT_READ, client)
            while not gateway.closed and gateway.alive():
                for key, _ in selector.select(1):
                    data = key.fileobj.recv(65536)
                    if not data:
                        return
                    key.data.sendall(data)


class _GatewayServer(ThreadingHTTPServer):
    daemon_threads, block_on_close = True, False

    def handle_error(self, request, client_address):
        pass  # A traceback could quote a request.


class Gateway:
    """The only thing cloudflared can reach: sign-in first, then a filtered path to ComfyUI."""

    def __init__(self, upstream_port, upstream_origin, alive):
        self.upstream_port, self.upstream_origin, self.alive = upstream_port, upstream_origin, alive
        self.code = secrets.token_urlsafe(24)  # Shown in the notebook cell only.
        self.session = secrets.token_urlsafe(32)  # Cookie value after sign-in.
        self.instance = secrets.token_hex(8)  # Not secret: lets the check recognise this gateway.
        self.host = None  # Nothing is served until cloudflared names the public host.
        self.closed = False
        self._sockets, self._lock = set(), threading.Lock()
        self._server = _GatewayServer(("127.0.0.1", 0), _GatewayHandler)
        self._server.gateway = self
        self.port = self._server.server_address[1]
        threading.Thread(target=self._server.serve_forever, args=(0.1,), daemon=True).start()

    def __repr__(self):
        return "Gateway()"

    def track(self, sock):
        with self._lock:
            if not self.closed:
                self._sockets.add(sock)
                return
        sock.shutdown(socket.SHUT_RDWR)

    def untrack(self, sock):
        with self._lock:
            self._sockets.discard(sock)

    def close(self):
        """Revoke access: refuse new connections and cut open ones, WebSockets included."""
        with self._lock:
            if self.closed:
                return
            self.closed = True
            sockets, self._sockets = self._sockets, set()
        self._server.shutdown()
        self._server.server_close()
        for sock in sockets:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


def _is_pinned(path):
    try:
        info = path.lstat()
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or info.st_size != CLOUDFLARED_SIZE):
            return False
        with path.open("rb") as file:
            return hashlib.file_digest(file, "sha256").hexdigest() == CLOUDFLARED_SHA256
    except OSError:
        return False


def install_cloudflared(directory):
    """Return the pinned release, downloaded on demand and verified before it can run."""
    if sys.platform != "linux" or platform.machine() != "x86_64":
        raise LaunchError("The Cloudflare tab needs a Linux x86-64 runtime.")
    target = directory / f"cloudflared-{CLOUDFLARED_VERSION}"
    if _is_pinned(target):
        return target
    partial = None
    try:
        directory.mkdir(parents=True, exist_ok=True)
        descriptor, name = tempfile.mkstemp(dir=directory, prefix=".download-")
        partial = Path(name)
        digest, size, deadline = hashlib.sha256(), 0, time.monotonic() + 300
        with os.fdopen(descriptor, "wb") as out:
            with urllib.request.urlopen(CLOUDFLARED_URL, timeout=30) as response:
                secure = urlsplit(response.geturl()).scheme == "https"
                while secure and size <= CLOUDFLARED_SIZE and (data := response.read(1 << 20)):
                    if time.monotonic() > deadline:
                        raise TimeoutError
                    size += len(data)
                    digest.update(data)
                    out.write(data)
        if size != CLOUDFLARED_SIZE or digest.hexdigest() != CLOUDFLARED_SHA256:
            raise LaunchError("The cloudflared download failed verification. Nothing was run.")
        partial.chmod(0o700)
        partial.replace(target)
    except (OSError, http.client.HTTPException):
        raise LaunchError("Could not download cloudflared. Check the connection and free disk "
                          "space.") from None
    finally:
        if partial is not None:
            partial.unlink(missing_ok=True)
    return target


def _probe_public(host, instance):
    """Ask anonymously through Cloudflare. Only this gateway's refusal proves the route."""
    connection = http.client.HTTPSConnection(host, timeout=10)
    try:
        connection.request("GET", "/system_stats",
                           headers={"Host": host, "User-Agent": "atelier-check/1.0"})
        with connection.getresponse() as response:
            return response.status == 401 and response.getheader("X-Atelier-Gateway") == instance
    except (OSError, http.client.HTTPException):
        return False
    finally:
        connection.close()


class ExternalAccess:
    """One opening of the external tab: gateway, cloudflared child and their shutdown."""

    connect_timeout, check_timeout, check_interval = 60, 90, 2

    def __init__(self, server, directory, on_exit=None):
        process = server.process
        self.directory, self.on_exit = Path(directory), on_exit
        # Access ends with this very ComfyUI process, never with whatever reuses its port.
        self._alive = lambda: server.process is process and process.poll() is None
        origin = proxy_origin(server.proxy) if server.proxy else f"http://127.0.0.1:{server.port}"
        self.gateway = Gateway(server.port, origin, self._alive)
        self.code, self.url = self.gateway.code, None
        self.process = self._home = None
        self._stopped, self._lock = threading.Event(), threading.Lock()

    def __repr__(self):
        return "ExternalAccess()"

    def running(self):
        return bool(self.url and not self._stopped.is_set() and self.process.poll() is None
                    and self._alive())

    def start(self, progress=None):
        progress = progress or (lambda message: None)
        try:
            progress(f"Downloading and verifying cloudflared {CLOUDFLARED_VERSION}…")
            binary = install_cloudflared(self.directory)
            progress("Starting the protected Cloudflare tunnel…")
            host = self.gateway.host = self._connect(binary)
            progress("Checking that the public address reaches the sign-in page…")
            self._check(host)
            self.url = f"https://{host}/"
            threading.Thread(target=self._watch, daemon=True).start()
        except BaseException:
            self.stop()
            raise

    def _connect(self, binary):
        """Start cloudflared without any outside configuration and read its public host."""
        with self._lock:
            if self._stopped.is_set():
                raise LaunchError("External access was stopped.")
            self._home = tempfile.mkdtemp(prefix="atelier-tunnel-")
            config = Path(self._home) / "config.yml"
            config.write_text("{}\n")  # Replaces the files cloudflared would look for.
            self.process = subprocess.Popen(
                [str(binary), "tunnel", "--config", str(config), "--no-autoupdate",
                 "--protocol", "http2", "--metrics", "127.0.0.1:0",
                 "--url", f"http://127.0.0.1:{self.gateway.port}"],
                cwd=self._home, env={"PATH": "/usr/bin:/bin", "HOME": self._home},
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        address, registered = [], threading.Event()

        def drain(stream):
            # Read to the end so cloudflared never blocks. Keep nothing but the address.
            with stream:
                for line in stream:
                    if not address and (match := _ADDRESS.search(line)):
                        address.append(match[1].decode("ascii"))
                    if b"Registered tunnel connection" in line:
                        registered.set()

        threading.Thread(target=drain, args=(self.process.stderr,), daemon=True).start()
        deadline = time.monotonic() + self.connect_timeout
        while not (address and registered.is_set()):
            if self.process.poll() is not None:
                raise LaunchError("cloudflared stopped before connecting. Try again later.")
            if time.monotonic() > deadline or self._stopped.wait(0.1):
                raise LaunchError("Cloudflare did not connect in time. This environment may not "
                                  "allow tunnels.")
        return address[0]

    def _check(self, host):
        deadline = time.monotonic() + self.check_timeout
        # Wait before each try: an early lookup of a new name can be cached as missing.
        while not self._stopped.wait(self.check_interval):
            if self.process.poll() is not None or not self._alive():
                break
            if _probe_public(host, self.gateway.instance):
                return
            if time.monotonic() > deadline:
                break
        raise LaunchError("The public address could not be verified, so it was closed. "
                          "Try again later.")

    def _watch(self):
        while not self._stopped.wait(1):
            if self.process.poll() is not None or not self._alive():
                self.stop()
                if self.on_exit:
                    self.on_exit(self)

    def stop(self):
        """Revoke first, then end only the process and folder this opening created."""
        with self._lock:
            self._stopped.set()
            self.gateway.close()
            if self.process is not None and self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=5)
            if self._home:
                shutil.rmtree(self._home, ignore_errors=True)


def open_external_access(server, directory, progress=None, on_exit=None):
    """Open the external tab for the running server, replacing any earlier opening."""
    if not server.running():
        raise LaunchError("Start ComfyUI first.")
    server.stop_external()
    server.external = access = ExternalAccess(server, directory, on_exit)
    try:
        access.start(progress)
    except BaseException:
        server.stop_external()
        raise
    return access
