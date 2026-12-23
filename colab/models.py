"""ComfyUI model management. Importing this module makes no network requests."""

import errno
import hashlib
import http.client
import json
import os
import re
import secrets
import shutil
import socket
import ssl
import stat
import subprocess
import tempfile
import threading
import time
import warnings
from contextlib import ExitStack, contextmanager
from enum import Enum
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urljoin, urlsplit

MODEL_TYPES = ("checkpoints", "diffusion_models", "text_encoders", "clip_vision",
               "loras", "controlnet", "vae", "vae_approx", "upscale_models", "embeddings")
_FOLDERS = {name: name for name in MODEL_TYPES}
_FOLDERS.update(checkpoint="checkpoints", diffusion_model="diffusion_models",
                unet="diffusion_models", clip="text_encoders", text_encoder="text_encoders",
                lora="loras", taesd="vae_approx", upscale="upscale_models",
                upscale_model="upscale_models", embedding="embeddings")
_CATALOG_URL = (
    "https://raw.githubusercontent.com/Comfy-Org/ComfyUI-Manager/"
    "4f43344425839148ad345f73f10f827b1f308246/comfyui_manager/model-list.json"
)
_CATALOG_SHA256 = "dd2b36bf3fb2a2719cd715cc01bcc79f20c43f80924eeb6808b9801bd4a42482"
_HUB = "https://huggingface.co/"
_SHA256 = re.compile(r"[0-9a-fA-F]{64}")
_MAX_SIZE = 2**53 - 1  # Number.MAX_SAFE_INTEGER in the ComfyUI sidebar.


class Issue(Enum):
    """Fixed messages shared by the engine and sidebar. Never include request or file data."""

    ACCESS = ("Hugging Face denied access ({status}). Check the file and repository access. "
              "For restricted files, enable HF_TOKEN in Colab and restart ComfyUI.")
    CDN_ACCESS = ("The download server rejected the temporary link ({status}). "
                  "Retry Install from the original Hugging Face file.")
    MISSING = "File not found (404). Check the repository, revision and file on Hugging Face."
    LIMIT = "Hugging Face rate limit reached (429). Wait a few minutes before retrying."
    SERVICE = "Hugging Face is temporarily unavailable ({status}). Wait a moment and retry the same file."
    REJECTED = "Hugging Face rejected the request ({status}). Check the file and revision on Hugging Face."
    NO_RANGE = "The server refused the byte range (416). Check the revision and retry in a fresh session."
    RANGE = "The server returned a different byte range. Keep the partial files together and retry."
    ENCODING = "Unexpected file encoding. Retry the original file from Hugging Face."
    LENGTH = "The download size differs from the expected size. Check the source and retry."
    TIMEOUT = "Connection to Hugging Face timed out. Retry the same file."
    DNS = "Colab could not find the Hugging Face server (DNS). Wait a moment and retry."
    TLS = "Secure connection to Hugging Face failed (TLS). Retry in a fresh session."
    SPACE = "Insufficient local disk space. Free up space in this session and retry."
    QUOTA = "The session storage quota is full. Free up space or choose a smaller file."
    SIZE_LIMIT = "The file exceeds the session's file size limit. Choose a smaller file."
    READ_ONLY = "Session storage is read-only. Save your work and start a fresh session."
    PERMISSION = "Cannot access the local model folder. Check write permissions or start a fresh session."
    CONFLICT = "A local file already exists at the destination. Check installed files before retrying."
    STORAGE = "Cannot read or write session storage. Check free space and retry in a fresh session."
    FOLDER = "Could not prepare the local model folder. Save your work and start a fresh session."
    PARALLEL = "Cannot start aria2 to resume. Keep the partial files together and retry in a fresh session."
    RESUME = "Incompatible aria2 resume data. Keep the files together and retry in a fresh session."
    RELAY = "The local aria2 relay stopped. Retry Install for the same file."
    TRANSFER = "Unexpected installation error. Restart ComfyUI and retry the same file."


class ModelError(ValueError):
    """Error safe to display in the notebook."""

    def __init__(self, detail, *, status=None):
        self.issue = detail if isinstance(detail, Issue) else None
        self.status = status if type(status) is int and 100 <= status <= 599 else None
        super().__init__(self.diagnostic() or detail)

    def diagnostic(self):
        if self.issue:
            return self.issue.value.format(status=self.status or "unknown status")


def _folder(value):
    if isinstance(value, str) and value.isascii():
        return _FOLDERS.get(value.lower())


def _component(value):
    return (isinstance(value, str) and ".." not in value and not value.endswith(".")
            and re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9._-]{0,179}", value))


def _normalize(entry):
    if not isinstance(entry, dict) or not _folder(entry.get("type")):
        raise ModelError("Missing or unsupported model type.")
    keys = entry.keys() - {"type", "size", "sha256"}
    if keys == {"url"} and isinstance(entry["url"], str):
        match = re.fullmatch(re.escape(_HUB) + r"([^/]+/[^/]+)/resolve/([^/]+)/(.+)", entry["url"])
        if not match:
            raise ModelError("Invalid Hugging Face /resolve/ URL.")
        repo, revision, file = match.groups()
    elif keys in ({"repo", "file"}, {"repo", "file", "revision"}):
        repo, revision, file = entry["repo"], entry.get("revision", "main"), entry["file"]
    else:
        raise ModelError("Specify url or provide repo, file and optionally revision.")
    if not (isinstance(repo, str) and repo.count("/") == 1
            and all(_component(part) for part in repo.split("/"))
            and _component(revision) and isinstance(file, str) and len(file) <= 1024
            and file.endswith(".safetensors") and all(_component(part) for part in file.split("/"))):
        raise ModelError("Invalid repository, revision or .safetensors path.")
    result = {"type": _folder(entry["type"]), "repo": repo, "revision": revision, "file": file}
    if "size" in entry:
        if type(entry["size"]) is not int or not 0 < entry["size"] <= _MAX_SIZE:
            raise ModelError(f"Size must be a whole number of bytes between 1 and {_MAX_SIZE}.")
        result["size"] = entry["size"]
    if "sha256" in entry:
        if not isinstance(entry["sha256"], str) or not _SHA256.fullmatch(entry["sha256"]):
            raise ModelError("Invalid SHA-256 hash.")
        result["sha256"] = entry["sha256"].lower()
    return result


def _target(entry):
    return entry["type"], Path(entry["file"]).name.casefold()


def validate_models(entries):
    """Normalize a manifest and check that all destinations are unique."""
    if not isinstance(entries, list):
        raise ModelError("Expected a list of models.")
    validated = [_normalize(entry) for entry in entries]
    if len({_target(entry) for entry in validated}) != len(validated):
        raise ModelError("Multiple models share the same destination.")
    return validated


def _catalog_bytes(url):
    connection = http.client.HTTPSConnection("raw.githubusercontent.com", timeout=30)
    connection.debuglevel = 0
    try:
        connection.request("GET", url.removeprefix("https://raw.githubusercontent.com"))
        with connection.getresponse() as response:
            if response.status == 200:
                return response.read(1024 * 1024)
    except (OSError, http.client.HTTPException):
        pass
    finally:
        connection.close()
    raise ModelError("Public catalog unavailable.")


def list_catalog():
    """Fetch public ComfyUI-Manager metadata on demand."""
    contents = _catalog_bytes(_CATALOG_URL)
    if hashlib.sha256(contents).hexdigest() != _CATALOG_SHA256:
        raise ModelError("Catalog SHA-256 hash mismatch.")
    candidates = {}
    for row in json.loads(contents)["models"]:
        if not isinstance(row, dict):
            continue
        try:
            spec = _normalize({"type": row.get("type"), "url": row.get("url")})
        except ModelError:
            continue
        # Only the type determines the local folder. Ignore the catalog path.
        folder = row.get("save_path")
        if not isinstance(folder, str):
            continue
        if folder != "default":
            root, *parts = folder.split("/")
            if _folder(root) != spec["type"] or any(
                not _component(p) or p.lower() == "custom_nodes" for p in parts
            ):
                continue
        if row.get("filename") != Path(spec["file"]).name:
            continue
        # Exclude ambiguous destinations regardless of catalog order.
        key = _target(spec)
        if candidates.setdefault(key, spec) != spec:
            candidates[key] = None
    return [spec for spec in candidates.values() if spec is not None]


def colab_token():
    """Read the optional HF_TOKEN secret."""
    try:
        from google.colab import userdata
        return (userdata.get("HF_TOKEN") or "").strip() or None
    except Exception:  # noqa: BLE001 - keep Colab secret errors private
        return None


_HUB_HOST = "huggingface.co"
_DOWNLOAD_HOSTS = {
    _HUB_HOST, "cdn-lfs.huggingface.co", "cdn-lfs.hf.co", "cdn-lfs-us-1.hf.co",
    "cdn-lfs-eu-1.hf.co", "cas-bridge.xethub.hf.co",
    "eu.aws.cdn.hf.co",
    # Static snapshot of cdnDomains from huggingface.co/.well-known/meta.json.
    "aws.cdn.hf.co", "us.aws.cdn.hf.co", "us-east-1.aws.cdn.hf.co", "us-west-2.aws.cdn.hf.co",
    "eu-west-3.aws.cdn.hf.co", "ap-southeast-1.aws.cdn.hf.co",
    "us.gcp.cdn.hf.co", "us-east1.us.gcp.cdn.hf.co", "us-central1.us.gcp.cdn.hf.co",
    "us-west4.us.gcp.cdn.hf.co", "europe-west4.us.gcp.cdn.hf.co", "asia-southeast1.us.gcp.cdn.hf.co",
}
_COMMIT = re.compile(r"[0-9a-f]{40}")


class _Unavailable(ModelError):
    """Temporary failure allowing fallback to a verified cache."""


class _Restricted(ModelError):
    """The Hub requires explicit authorization."""


def _redirect(url, location):
    if (not location or not re.fullmatch(r"[!-~]+", location)
            or location.startswith("//") or "\\" in location or "#" in location):
        raise ModelError("Invalid redirect.")
    try:
        target = urljoin(url, location)
        parts = urlsplit(target)
        if parts.scheme == "https" and parts.netloc in _DOWNLOAD_HOSTS:
            return target
    except ValueError:
        pass
    raise ModelError("Redirect not allowed.")


def _network_error(error):
    if isinstance(error, TimeoutError):
        return _Unavailable(Issue.TIMEOUT)
    if isinstance(error, socket.gaierror):
        return _Unavailable(Issue.DNS)
    if isinstance(error, ssl.SSLError):
        return _Unavailable(Issue.TLS)
    return _Unavailable("Connection to Hugging Face interrupted.")


def _http_error(status, cdn):
    if status in (401, 403):
        if cdn:
            return ModelError(Issue.CDN_ACCESS, status=status)
        return _Restricted(Issue.ACCESS, status=status)
    if status == 404:
        return ModelError(Issue.MISSING)
    if status == 416:
        return ModelError(Issue.NO_RANGE)
    if status == 429:
        return _Unavailable(Issue.LIMIT)
    if status == 408 or 500 <= status < 600:
        return _Unavailable(Issue.SERVICE, status=status)
    return ModelError(Issue.REJECTED, status=status)


@contextmanager
def _request(method, url, token, byte_range=None):
    """Follow only approved hops. Retry once from the original URL before passing out a body."""
    target, auth = url, token
    retried = False
    for hop in range(6):
        can_retry = not retried and hop < 5
        parts = urlsplit(target)
        if parts.scheme != "https" or parts.netloc not in _DOWNLOAD_HOSTS:
            raise ModelError("Download host not allowed.")
        headers = {"Accept-Encoding": "identity"}
        if byte_range:
            headers["Range"] = byte_range
        cdn = parts.netloc != _HUB_HOST
        if cdn:
            auth = None
        if auth:
            headers["Authorization"] = "Bearer " + auth
        with ExitStack() as stack:
            try:
                connection = http.client.HTTPSConnection(parts.netloc, timeout=30)
                stack.callback(connection.close)
                # An earlier cell may have enabled global HTTP debugging.
                connection.debuglevel = 0
                path = parts.path + ("?" + parts.query if parts.query else "")
                connection.request(method, path, headers=headers)
                response = stack.enter_context(connection.getresponse())
            except (OSError, http.client.HTTPException) as error:
                if not can_retry or not isinstance(error, (TimeoutError, ConnectionError)):
                    raise _network_error(error) from None
            else:
                status = response.status
                if status in (301, 302, 303, 307, 308):
                    target = _redirect(target, response.getheader("Location"))
                    # The Hub's redirect describes the large file via X-Linked-*.
                    # Content-Length here describes only the redirect itself.
                    if method != "HEAD" or urlsplit(target).netloc == _HUB_HOST:
                        continue
                elif status not in (200, 206):
                    transient = status in (408, 500, 502, 503, 504) or (cdn and status in (401, 403))
                    if not can_retry or not transient or response.getheader("Retry-After") is not None:
                        raise _http_error(status, cdn)
                    response = None
                if response is not None:
                    # Local file writes and progress callbacks are outside the network exception handler.
                    yield response
                    return
        # Never replay a signed CDN link. Keep the same commit, range and six-hop budget.
        target, auth, retried = url, token, True
        time.sleep(1)
    raise ModelError("Too many redirects.")


def _url(spec, revision):
    return f"{_HUB}{spec['repo']}/resolve/{revision}/{spec['file']}"


def _metadata(spec, token):
    with _request("HEAD", _url(spec, spec["revision"]), token) as response:
        commit = response.getheader("X-Repo-Commit") or ""
        length = response.getheader("X-Linked-Size")
        linked = response.getheader("X-Linked-Etag")
        if response.status == 200 and length is None:
            length = response.getheader("Content-Length")
        tag = (linked or response.getheader("ETag") or "").removeprefix("W/").strip('"')
    if not _COMMIT.fullmatch(commit) or (
        _COMMIT.fullmatch(spec["revision"]) and spec["revision"] != commit
    ):
        raise ModelError("Missing or incorrect immutable revision.")
    if not re.fullmatch(r"[1-9][0-9]{0,15}", length or "") or int(length) > _MAX_SIZE:
        raise ModelError("Size unavailable for this file.")
    size = int(length)
    if size != spec.get("size", size):
        raise ModelError("Size mismatch between the remote file and the expected value.")
    digest = tag.lower() if _SHA256.fullmatch(tag) else None
    if linked is not None and not digest:
        raise ModelError("Invalid LFS hash.")
    if digest and digest != spec.get("sha256", digest):
        raise ModelError("SHA-256 hash differs from the expected value.")
    return commit, size, digest or spec.get("sha256")


_BLOCK = 1024 * 1024
_CACHE_RESERVE = 4 * _BLOCK  # Receipts, aria2 control data and block allocation.
_INSTALL_LOCK = threading.Lock()


class _Corrupt(ModelError):
    """The entire file was read and does not match the expected content."""


def _verify(path, size, expected):
    if path.stat().st_size != size:
        raise ModelError("Size mismatch. A partial file may be resumable.")
    digest = hashlib.sha256()
    with path.open("rb") as reader:
        # Check the container without deserializing weights or loading a pickle.
        prefix = reader.read(9)
        length = int.from_bytes(prefix[:8], "little")
        digest.update(prefix)
        for chunk in iter(lambda: reader.read(_BLOCK), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if expected and actual != expected:
        raise _Corrupt("SHA-256 hash mismatch. Check the source before retrying.")
    if not (2 <= length <= 100_000_000 and 8 + length < size and prefix[8:] == b"{"):
        raise _Corrupt("Invalid safetensors header.")
    return actual


class _AmbiguousCache(ModelError):
    """A crash and an unrelated file can leave identical traces."""


def _regular(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        raise ModelError("Links and special files are not allowed in the cache.")
    if info.st_nlink != 1:
        raise _AmbiguousCache("Ambiguous cache (multiple links). Keep the files together "
                              "and try again in a new session.")
    return info


def _identity(info):
    if info is not None:
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _publish_new(source, destination):
    """Install without replacing an existing file, even on a Drive mount."""
    # Exclusive rename is not portable. If interrupted between operations,
    # reject a double link or an empty reservation on the next access.
    try:
        os.link(source, destination)
    except OSError as error:
        if error.errno not in (errno.EPERM, errno.ENOSYS, errno.EOPNOTSUPP):
            raise
        with destination.open("xb") as reservation:
            owned = os.fstat(reservation.fileno())
        try:
            if owned.st_size or _identity(_regular(destination)) != _identity(owned):
                raise ModelError("Cache reservation changed.")
            os.replace(source, destination)
        except (OSError, ModelError, KeyboardInterrupt):
            current = destination.lstat()
            if current.st_size == 0 and _identity(current) == _identity(owned):
                destination.unlink()
            raise
    else:
        try:
            source.unlink()
        except OSError:
            if os.path.samestat(source.lstat(), destination.lstat()):
                destination.unlink()
            raise


def _directory(folder, create):
    if ".." in folder.parts or any(ord(char) < 32 for char in str(folder)):
        raise ModelError("Invalid cache path.")
    for path in (*reversed(folder.parents), folder):
        if path.is_symlink() or (path.exists() and not path.is_dir()):
            raise ModelError("Invalid cache directory or symbolic link.")
        if create and not path.exists():
            path.mkdir(exist_ok=True)


class _Cache:
    """A file, its resume data and proof of origin without URLs or tokens."""

    def __init__(self, base, spec, create):
        folder = Path(base).absolute() / spec["type"]
        _directory(folder, create)
        name = Path(spec["file"]).name
        self.path = folder / name
        self.part = folder / (name + ".part")
        self.control = folder / (name + ".part.aria2")
        self.receipt = folder / (name + ".source.json")
        self.source = hashlib.sha256(_url(spec, spec["revision"]).encode()).hexdigest()
        self.record = {}
        self.writable = create
        self.resume = self._partial_state()
        receipt = _regular(self.receipt)
        self.receipt_id = _identity(receipt)
        installed = _regular(self.path)
        if (receipt and not receipt.st_size) or (installed and not installed.st_size):
            raise _AmbiguousCache("Ambiguous cache (empty destination or receipt). Keep the files "
                                  "together and try again in a new session.")
        if _regular(folder / (name + ".aria2")):
            raise ModelError("Found aria2 control data at the destination.")
        if folder.exists() and any(
            p.name.casefold() == name.casefold() and p.name != name for p in folder.iterdir()
        ):
            raise ModelError("Name collision in the cache.")
        if receipt:
            if receipt.st_size > 1024:
                raise ModelError("Cannot read the cache origin.")
            try:
                self.record = json.loads(self.receipt.read_bytes())
            except (ValueError, RecursionError):
                raise ModelError("Cannot read the cache receipt.") from None
            if not isinstance(self.record, dict) or self.record.get("source") != self.source:
                raise ModelError("Cache reserved for a different source.")
            commit, size, digest, mode = (self.record.get(k) for k in ("commit", "size", "sha256", "mode"))
            if not (set(self.record) == {"source", "commit", "size", "sha256", "mode"}
                    and isinstance(commit, str) and _COMMIT.fullmatch(commit)
                    and (not _COMMIT.fullmatch(spec["revision"]) or spec["revision"] == commit)
                    and type(size) is int and 0 < size <= _MAX_SIZE
                    and mode in ("stream", "aria2", "verified", "complete")
                    and ((digest is None and mode in ("stream", "aria2"))
                         or (isinstance(digest, str) and _SHA256.fullmatch(digest)))):
                raise ModelError("Invalid cache receipt.")

    def _partial_state(self):
        return _identity(_regular(self.part)), _identity(_regular(self.control))

    def _check_receipt(self):
        # Remote lookups and callbacks can give another writer time
        # to change a directory or file in the cache.
        _directory(self.path.parent, False)
        if _identity(_regular(self.receipt)) != self.receipt_id:
            raise ModelError("Cache receipt changed during transfer.")

    def check_resume(self):
        self._check_receipt()
        if _regular(self.path) or self._partial_state() != self.resume:
            raise ModelError("Destination or resume data changed during transfer.")

    def offline(self, spec):
        if not _regular(self.path):
            return None
        if self.record.get("mode") in ("verified", "complete"):
            commit, size, digest = (self.record.get(k) for k in ("commit", "size", "sha256"))
            if size == spec.get("size", size) and digest == spec.get("sha256", digest):
                return commit, size, digest
        if "size" in spec and "sha256" in spec and _COMMIT.fullmatch(spec["revision"]):
            return spec["revision"], spec["size"], spec["sha256"]
        return None

    def check(self, commit, size, digest):
        self._check_receipt()
        installed = _regular(self.path)
        if not installed and self.record.get("commit") != commit:
            return False
        if self.record and (self.record.get("commit") != commit or self.record.get("size") != size
                            or (digest and self.record.get("sha256") not in (None, digest))):
            raise ModelError("Cache belongs to a different revision or hash.")
        if not installed:
            return False
        if _regular(self.control) or _regular(self.part):
            raise ModelError("Ambiguous cache with an unfinished transfer.")
        if not digest and self.record.get("mode") in ("verified", "complete"):
            digest = self.record.get("sha256")
        if not digest:
            raise ModelError("Cache has no verifiable proof of origin.")
        _verify(self.path, size, digest)
        if self.writable and self.record.get("mode") == "verified":
            self.record_state(commit, size, digest, "complete")
        return True

    def record_state(self, commit, size, digest, mode):
        data = {"source": self.source, "commit": commit, "size": size, "sha256": digest, "mode": mode}
        self._check_receipt()
        if self.record == data:
            return
        payload = json.dumps(data).encode()
        stage = None
        try:
            with tempfile.NamedTemporaryFile(dir=self.path.parent, suffix=".tmp", delete=False) as output:
                owned = os.fstat(output.fileno())
                stage = Path(output.name)
                output.write(payload)
                output.flush()
                os.fsync(output.fileno())
                owned = os.fstat(output.fileno())
            self._check_receipt()
            if not os.path.samestat(stage.lstat(), owned) or stage.read_bytes() != payload:
                raise ModelError("Could not verify the receipt write.")
            if self.record:
                os.replace(stage, self.receipt)
            else:
                self.check_resume()
                _publish_new(stage, self.receipt)
            info = _regular(self.receipt)
            if not info or not os.path.samestat(info, owned) or self.receipt.read_bytes() != payload:
                raise ModelError("Could not verify receipt publication.")
        except (OSError, ModelError, KeyboardInterrupt):
            if stage and not self.record:
                _directory(self.path.parent, False)
                current = _regular(self.receipt)
                if (current and os.path.samestat(current, owned) and current.st_size == len(payload)
                        and current.st_mtime_ns == owned.st_mtime_ns):
                    self.receipt.unlink()
            raise
        finally:
            if stage and stage.exists() and os.path.samestat(stage.lstat(), owned):
                stage.unlink()
        self.receipt_id = _identity(info)
        self.record = data

    def prepare(self, commit, size):
        self.check_resume()
        info = _regular(self.part)
        if (info or _regular(self.control)) and not self.record:
            raise ModelError("Partial transfer without proof of origin.")
        if not info and _regular(self.control):
            raise ModelError("Found aria2 control data without a partial file.")
        if info and (self.record["mode"] == "complete" or info.st_size > self.record["size"]
                     or (self.record["mode"] == "verified" and info.st_size != self.record["size"])):
            raise ModelError("Partial file does not match the receipt.")
        if info and self.record["commit"] != commit:
            self.archive(size)
            return 0
        allocated = 0
        if info:
            # A segmented file can be sparse despite its apparent size.
            allocated = min(info.st_size, getattr(info, "st_blocks", 0) * 512)
        if shutil.disk_usage(self.path.parent).free < size - allocated + _CACHE_RESERVE:
            raise ModelError("Insufficient disk space. A full local copy is required.")
        return allocated

    def archive(self, size):
        """Keep incompatible files together without assuming how much space they occupy."""
        self.check_resume()
        if _regular(self.control) and self.record["mode"] != "aria2":
            raise ModelError("aria2 control data does not match the receipt.")
        if shutil.disk_usage(self.path.parent).free < size + _CACHE_RESERVE:
            raise ModelError("Insufficient disk space to restart the transfer.")
        folder = Path(tempfile.mkdtemp(dir=self.path.parent, prefix=".resume-"))
        moved = []
        try:
            for path in (self.part, self.control, self.receipt):
                if _regular(path):
                    _publish_new(path, folder / path.name)
                    moved.append(path)
        except (OSError, ModelError, KeyboardInterrupt):
            for path in reversed(moved):
                _publish_new(folder / path.name, path)
            if not any(folder.iterdir()):
                folder.rmdir()
            raise
        self.record = {}
        self.receipt_id = None
        self.resume = (None, None)

    def finish(self, commit, size, digest):
        self._check_receipt()
        info = _regular(self.part)
        if _regular(self.control) or not info:
            raise ModelError("Incomplete aria2 transfer. Resume required.")
        actual = _verify(self.part, size, digest)
        if _regular(self.path) or _regular(self.path.with_name(self.path.name + ".aria2")):
            raise ModelError("Destination already exists.")
        # If publication stops mid-rename, the verified receipt identifies the file
        # under either name, even without a remote hash.
        self.record_state(commit, size, actual, "verified")
        if _regular(self.control) or _identity(_regular(self.part)) != _identity(info):
            raise ModelError("Partial file changed during verification.")
        _publish_new(self.part, self.path)
        self.record_state(commit, size, actual, "complete")
        return actual


class _Meter:
    def __init__(self, callback, size, offset):
        self.callback, self.size, self.offset = callback, size, offset
        self.reported = offset
        self.start = self.last = time.monotonic()
        if callback:
            callback(offset, size, 0)

    def update(self, done, speed=None):
        now = time.monotonic()
        # Report the first real block even if the transfer takes less than 300 ms.
        advanced = done > self.reported and (self.reported == self.offset or now - self.last >= 0.3)
        if self.callback and (done == self.size or advanced):
            self.reported = done
            self.last = now
            if speed is None:
                speed = max(0, done - self.offset) / max(now - self.start, 1e-6)
            self.callback(done, self.size, speed)


@contextmanager
def _data(url, token, size, byte_range):
    start, end = 0, size - 1
    if byte_range:
        match = re.fullmatch(r"bytes=([0-9]+)-([0-9]*)", byte_range)
        if not match:
            raise ModelError("Invalid byte range.")
        start, end = int(match[1]), int(match[2] or end)
        if not 0 <= start <= end < size:
            raise ModelError("Byte range out of bounds.")
    with _request("GET", url, token, byte_range) as response:
        expected = f"bytes {start}-{end}/{size}" if byte_range else None
        if (response.status != (206 if byte_range else 200)
                or response.getheader("Content-Range") != expected):
            raise ModelError(Issue.RANGE)
        if response.getheader("Content-Encoding", "identity").lower() != "identity":
            raise ModelError(Issue.ENCODING)
        if response.getheader("Content-Length", str(end-start+1)) != str(end-start+1):
            raise ModelError(Issue.LENGTH)
        yield response, end - start + 1, expected


def _stream(cache, source, url, token, size, meter):
    flags = os.O_WRONLY | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
    if cache.resume[0] is None:
        flags |= os.O_CREAT | os.O_EXCL
    with os.fdopen(os.open(cache.part, flags, 0o600), "ab") as output:
        info = os.fstat(output.fileno())
        if cache.resume[0] is not None and _identity(info) != cache.resume[0]:
            raise ModelError("Resume data changed before opening the file.")
        offset = info.st_size
        byte_range = f"bytes={offset}-" if offset else None
        if source:
            with source.open("rb") as reader:
                reader.seek(offset)
                _copy(reader, output, size - offset, meter, remote=False)
        else:
            with _data(url, token, size, byte_range) as (reader, length, _):
                _copy(reader, output, length, meter)
        current = _regular(cache.part)
        if not current or not os.path.samestat(current, info):
            raise ModelError("Partial file replaced during transfer.")


def _copy(reader, output, length, meter=None, *, remote=True):
    def read(count):
        try:
            return reader.read(count)
        except (OSError, http.client.HTTPException) as error:
            if not remote:
                raise
            raise _network_error(error) from None

    remaining = length
    while remaining:
        chunk = read(min(_BLOCK, remaining))
        if not chunk:
            raise ModelError("Transfer interrupted. Resume available.")
        remaining -= len(chunk)
        if not remaining and read(1):
            raise ModelError("Size of transferred data exceeds the expected value.")
        output.write(chunk)
        if meter and remaining:
            meter.update(meter.size - remaining)


@contextmanager
def _relay(url, token, size):
    """Temporary relay for one file. Python checks each HTTPS hop.

    aria2 receives neither the remote link nor the authorization header.
    """
    route = "/" + secrets.token_hex(24)

    class Handler(BaseHTTPRequestHandler):
        timeout = 30

        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path != route:
                self.send_error(404)
                return
            if self.server.failure and self.server.failure.issue == Issue.LIMIT:
                self.send_error(429)
                return
            sent = False
            try:
                with _data(url, token, size, self.headers.get("Range")) as (reader, length, span):
                    self.send_response(206 if span else 200)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Length", str(length))
                    if span:
                        self.send_header("Content-Range", span)
                    self.end_headers()
                    sent = True
                    _copy(reader, self.wfile, length)
            except ConnectionError:
                # aria2 can close a segment early. Upstream reads already raise ModelError.
                return
            except ModelError as error:
                self.server.record_failure(error)
                if not sent:
                    self.send_error(502)

    class Server(ThreadingHTTPServer):
        daemon_threads = False
        failure = None
        failure_lock = threading.Lock()

        def record_failure(self, error):
            # Keep the latest cause without its traceback. A 429 stops further upstream requests
            # even if another segment that was already in flight fails afterwards.
            with self.failure_lock:
                if self.failure is None or (self.failure.issue != Issue.LIMIT and error.issue != Issue.RELAY):
                    self.failure = ModelError(error.issue or str(error), status=error.status)

        def handle_error(self, request, client_address):
            # Never send network traces to a cell.
            self.record_failure(ModelError(Issue.RELAY))

    with Server(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.1,))
        thread.start()
        try:
            yield server, f"http://127.0.0.1:{server.server_port}{route}"
        finally:
            server.shutdown()
            thread.join()


class _ParallelUnavailable(ModelError):
    """The local relay or binary could not start. No process has been given a destination."""


def _parallel(cache, binary, url, token, size, meter):
    # aria2 may buffer stdout until completion when using a pipe.
    # Read measurements from stderr without exposing program output.
    args = [binary, "--no-conf", "--no-netrc", "--follow-torrent=false",
            "--follow-metalink=false", "--auto-file-renaming=false", "--allow-overwrite=false",
            "--file-allocation=none", "--continue=true", "--auto-save-interval=1",
            "-x8", "-s8", "-k1M", "--max-tries=2", "--retry-wait=1", "--timeout=45",
            "--human-readable=false", "--truncate-console-readout=false",
            "--stderr=true", "--summary-interval=0", "--download-result=hide", "--input-file=-"]
    with ExitStack() as stack:
        try:
            server, address = stack.enter_context(_relay(url, token, size))
            process = stack.enter_context(subprocess.Popen(
                args, cwd=cache.path.parent, env={}, stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"))
        except (OSError, subprocess.SubprocessError):
            raise _ParallelUnavailable(Issue.PARALLEL) from None
        try:
            with process.stdin:
                process.stdin.write(f"{address}\n  out={cache.part.name}\n")
            for line in process.stdout:
                match = re.search(r" (\d+)B/\d+B.*?DL:(\d+)B", line)
                if match and int(match[1]) < size:
                    meter.update(int(match[1]), int(match[2]))
            status = process.wait()
            # aria2 reports local failures by exit code. Its output can contain private paths.
            if status == 9:
                raise ModelError(Issue.SPACE)
            if status == 10:
                raise ModelError(Issue.RESUME)
            if status in (11, 13):
                raise ModelError(Issue.CONFLICT)
            if 14 <= status <= 18:
                raise ModelError(Issue.STORAGE)
            if status:
                raise server.failure or ModelError("aria2c failed. Resume available.")
        except BrokenPipeError:
            raise ModelError(Issue.RELAY) from None
        finally:
            if process.poll() is None:
                process.kill()


def _install(cache, metadata, source, url, token, progress):
    commit, size, digest = metadata
    allocated = cache.prepare(commit, size)
    binary = shutil.which("aria2c") if not source else None
    info = _regular(cache.part)
    mode = cache.record.get("mode") if info else None
    if info:
        digest = digest or cache.record["sha256"]
        # Without a reference hash, neither a saved prefix nor individual
        # segments can be verified after resuming.
        if digest and _regular(cache.control):
            if mode != "aria2" or not binary:
                raise ModelError("Resume with aria2c and the original partial file.")
        elif not digest or info.st_size == size or mode == "aria2":
            # Size alone proves neither integrity nor completion.
            if info.st_size == size and digest:
                try:
                    actual = cache.finish(commit, size, digest)
                except _Corrupt:
                    pass
                else:
                    if progress:
                        progress(size, size, 0)
                    return actual
            cache.archive(size)
            mode, allocated = None, 0
    meter = _Meter(progress, size, allocated)
    cache.check_resume()
    parallel = binary and mode in (None, "aria2")
    cache.record_state(commit, size, digest, "aria2" if parallel else "stream")
    try:
        cache.check_resume()
        if parallel:
            try:
                _parallel(cache, binary, url, token, size, meter)
            except _ParallelUnavailable:
                # Never append a sequential stream to a sparse or competing transfer.
                if cache.resume != (None, None):
                    raise
                cache.check_resume()
                cache.record_state(commit, size, digest, "stream")
                cache.check_resume()
                parallel = False
        if not parallel:
            _stream(cache, source, url, token, size, meter)
    finally:
        if not any(_regular(path) for path in (cache.part, cache.control, cache.path)):
            cache._check_receipt()
            cache.receipt.unlink()
    actual = cache.finish(commit, size, digest)
    meter.update(size)
    return actual


def _get_token(provider):
    try:
        value = provider() if provider is not None else None
        if value is None or (isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9_-]+", value)):
            return value
    except Exception:  # noqa: BLE001, S110 - keep provider exceptions private
        pass
    raise ModelError("Could not read a valid HF_TOKEN.")


def _resolve(spec, provider):
    try:
        return _metadata(spec, None), None
    except _Restricted:
        token = _get_token(provider)
        if not token:
            raise
    return _metadata(spec, token), token


def inspect_model(entry, *, token_provider=None):
    """Read the exact size in bytes without downloading the file or changing the cache."""
    metadata, _ = _resolve(_normalize(entry), token_provider)
    return metadata[1]


def _download(spec, models_dir, drive_dir, save_to_drive, token_provider, progress):
    if type(save_to_drive) is not bool or (save_to_drive and drive_dir is None):
        raise ModelError("Specify a Drive folder to enable backups.")
    try:
        local = _Cache(models_dir, spec, True)
    except ModelError:
        raise
    except (ValueError, TypeError, OverflowError):
        raise ModelError(Issue.FOLDER) from None
    drive = None
    if drive_dir is not None:
        if Path(drive_dir).absolute() == local.path.parent.parent:
            raise ModelError("Use separate local and Drive caches.")
        try:
            drive = _Cache(drive_dir, spec, save_to_drive)
        except _AmbiguousCache:
            warnings.warn("Ambiguous Drive cache. Keep the files together. "
                          "Using local storage only.", RuntimeWarning)
        except (OSError, ValueError):
            warnings.warn("Drive cache inaccessible or incompatible. Using local storage only.",
                          RuntimeWarning)
    try:
        metadata, token = _resolve(spec, token_provider)
    except _Unavailable:
        token = None
        metadata = local.offline(spec)
        if not metadata and drive:
            try:
                metadata = drive.offline(spec)
            except (OSError, ModelError):
                warnings.warn("Cannot access the offline Drive cache.", RuntimeWarning)
        if not metadata:
            raise
    commit, size, digest = metadata
    ready = local.check(*metadata)
    saved = False
    if drive and (not ready or save_to_drive):
        try:
            saved = drive.check(*metadata)
        except (OSError, ValueError):
            warnings.warn("Drive cache could not be verified. No Drive files were replaced.", RuntimeWarning)
            drive = None
    if not ready:
        source = drive.path if saved else None
        if source and not digest:
            digest = drive.record["sha256"]
        digest = _install(local, (commit, size, digest), source, _url(spec, commit), token, progress)
    elif progress:
        progress(size, size, 0)
    if drive and save_to_drive and not saved:
        digest = digest or local.record["sha256"]
        try:
            _install(drive, (commit, size, digest), local.path, None, None, progress)
        except (OSError, ValueError):
            warnings.warn("Drive backup failed. The verified local file is still available.",
                          RuntimeWarning)
    return local.path


def storage_issue(error):
    if error.errno == errno.ENOSPC:
        return Issue.SPACE
    if error.errno == errno.EDQUOT:
        return Issue.QUOTA
    if error.errno == errno.EFBIG:
        return Issue.SIZE_LIMIT
    if error.errno == errno.EROFS:
        return Issue.READ_ONLY
    if isinstance(error, PermissionError):
        return Issue.PERMISSION
    if isinstance(error, FileExistsError):
        return Issue.CONFLICT
    return Issue.STORAGE


def download_model(entry, models_dir, *, drive_dir=None, save_to_drive=False,
                   token_provider=None, progress=None):
    """Install one entry and return a Path under models_dir/type.

    drive_dir must already be accessible (for example, AtelierImages/models).
    The cache is read-only unless save_to_drive=True. Nothing is mounted
    automatically. Allow space for a full local copy. A failed backup
    emits a RuntimeWarning and leaves the local file usable.
    token_provider() is called after a 401 or 403. progress receives
    the bytes transferred, total size and speed in bytes per second.
    """
    spec = _normalize(entry)
    try:
        with _INSTALL_LOCK:
            return _download(spec, models_dir, drive_dir, save_to_drive, token_provider, progress)
    except ModelError:
        raise
    except OSError as error:
        raise ModelError(storage_issue(error)) from None
    except Exception:  # noqa: BLE001, S110 - suppress raw client and callback errors
        pass
    raise ModelError(Issue.TRANSFER)
