"""Model sidebar routes hosted by the local ComfyUI server."""

import asyncio
import json
import os
import re
import shutil
import stat
import threading
import warnings
from collections import deque
from contextlib import ExitStack
from pathlib import Path

from aiohttp import web

WEB_DIRECTORY = None
NODE_CLASS_MAPPINGS = {}
_LIMIT = 1024 * 1024
_PREFIX = "/atelier/models/"
_ready = False
_owner = object()
# Public generation identifier. Job numbers start over on each server launch.
_session_id = os.urandom(16).hex()
_lock = threading.Lock()
_operation = None
_job = 0
_request_id = None
_state = {"status": "idle", "current": 0, "total": 0, "speed": 0, "message": "Ready."}
_events = deque(maxlen=32)


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError
    return result


def _configuration():
    descriptor = int(os.environ.pop("ATELIER_CONFIG_FD"))
    if descriptor < 3:
        raise ValueError
    with os.fdopen(descriptor, "rb") as stream:
        raw = stream.read(_LIMIT + 1)
    if len(raw) > _LIMIT:
        raise ValueError
    value = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    if not isinstance(value, dict) or set(value) != {
        "selection", "drive_dir", "save_to_drive", "token", "origin"
    }:
        raise ValueError
    drive, save = value["drive_dir"], value["save_to_drive"]
    if type(save) is not bool or (save and drive is None):
        raise ValueError
    if drive is not None and (not isinstance(drive, str) or not Path(drive).is_absolute()
                              or ".." in Path(drive).parts or not drive.isprintable()):
        raise ValueError
    token = value["token"]
    if token is not None and (not isinstance(token, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", token)):
        raise ValueError
    origin = value["origin"]
    if origin is not None:
        match = re.fullmatch(r"https://([a-z0-9.-]+)(?::([1-9][0-9]{0,4}))?", origin)
        if (not match or any(not part or part.startswith("-") or part.endswith("-")
                             for part in match[1].split("."))
                or match[2] and (int(match[2]) > 65535 or match[2] == "443")):
            raise ValueError
    return value


def _same_origin(request):
    headers = request.headers
    if any(len(headers.getall(name, ())) > 1 for name in ("Origin", "Referer", "Sec-Fetch-Site", "Host")):
        return False
    expected = _config["origin"]
    if expected is None:
        # Only a CPU launch without a proxy uses the actual loopback port.
        address, port = request.transport.get_extra_info("sockname")[:2]
        if (address != "127.0.0.1" or request.remote != address or request.host != f"{address}:{port}"
                or any(name.lower().startswith(("forwarded", "x-forwarded-")) for name in headers)):
            return False
        expected = "http://" + request.host
    site = headers.get("Sec-Fetch-Site")
    if site is not None and site != "same-origin":
        return False
    if "Referer" in headers and not headers["Referer"].startswith(expected + "/"):
        return False
    if "Origin" in headers:
        return headers["Origin"] == expected
    # A same-origin GET may omit Origin. Every POST requires it.
    if request.method != "GET":
        return False
    if "Referer" in headers:
        return True  # The exact origin was checked above.
    if site == "same-origin":
        return request.host == expected.split("://", 1)[1]
    return (_config["origin"] is None and request.path == _PREFIX + "state"
            and "Referer" not in headers and "Sec-Fetch-Mode" not in headers)


def _json(data, status=200):
    return web.json_response(data, status=status, headers={"Cache-Control": "no-store"})


def _error(message, status):
    return _json({"error": message}, status)


def _diagnostic(error):
    # Never echo arbitrary text in a response or in the history.
    if isinstance(error, models.ModelError):
        if error.issue:
            return error.diagnostic()
        detail = str(error).casefold()
        # Match only known engine prefixes. Untrusted details can contain incidental status codes.
        for prefix, message in (
            ("access denied (401)", "Access denied (401). Check Hugging Face access and HF_TOKEN in Colab."),
            ("access denied (403)", "Access denied (403). Check Hugging Face access and HF_TOKEN in Colab."),
            ("could not read a valid hf_token", "Check HF_TOKEN in Colab Secrets and restart ComfyUI."),
            (("redirect not allowed", "download host not allowed"),
             "Blocked a redirect to an unapproved download address. Check the file on Hugging Face "
             "and use the latest notebook."),
            ("invalid redirect", "Blocked an invalid redirect. Retry the original file on Hugging Face."),
            ("too many redirects", "Too many redirects. Check the file on Hugging Face and retry later."),
            ("insufficient disk", "Insufficient disk space. Free up space in this session."),
            ("cache belongs to a different revision",
             "Cache belongs to a different revision or hash. Check the file version before retrying."),
            ("invalid lfs hash", "Hugging Face returned an invalid file hash. Check the source and retry later."),
            ("sha-256", "SHA-256 mismatch. Check the source and version."),
            ("size unavailable", "Could not confirm the file size. Check the file on Hugging Face."),
            ("size mismatch between", "Size mismatch. Check the expected size and revision on Hugging Face."),
            (("size mismatch", "size of transferred"), "Incorrect file size. Keep the files together and retry."),
            (("aria2", "resume with aria2", "found aria2", "incomplete aria2", "download relay"),
             "Incomplete aria2 transfer. Keep the resume files together and retry in the same session."),
            ("invalid safetensors", "Invalid format. Choose a safetensors file."),
            ("ambiguous cache", "Ambiguous cache. Keep the files together and retry in a new local session."),
            ("use separate local and drive caches",
             "Drive and local storage use the same folder. Select This session only and restart ComfyUI."),
            ("specify a drive folder",
             "Drive backup needs a folder. Reconnect Drive or select This session only and restart ComfyUI."),
            (("invalid cache directory", "links and special files", "invalid cache path"),
             "Unsafe model folder or file link. Use a fresh session with local storage."),
            (("cache reserved", "name collision", "destination already exists"),
             "A file with this name may come from a different source. Check installed files."),
            (("partial transfer without proof", "cache has no verifiable"),
             "File origin unknown. Keep the files together and retry in a fresh session."),
            (("could not verify", "cannot read the cache", "invalid cache receipt", "partial file does"),
             "Cannot verify the file receipt. Keep the files together and retry in a fresh session."),
            (("partial file", "cache receipt changed", "cache reservation", "destination or resume", "resume data"),
             "Files changed during transfer. Stop other downloads and check the folder before retrying."),
            ("missing or incorrect immutable", "Could not verify the revision. Check the file version."),
            (("invalid byte range", "byte range out"), "Invalid byte range. Retry in a fresh session."),
            ("connection to hugging face interrupted",
             "Connection to Hugging Face interrupted. Check your network and try again."),
            ("transfer interrupted", "Transfer interrupted. Retry the same file to resume."),
        ):
            if detail.startswith(prefix):
                return message
    return "Unexpected workshop error. Restart ComfyUI and retry the same file."


def _update(**changes):
    _state.update(changes)
    _events.append(_state.copy())


def _install(entry):
    saving = False

    def progress(current, total, speed):
        nonlocal saving
        with _lock:
            if (_config["save_to_drive"] and _state["total"] == _state["current"] > 0
                    and current < total):
                saving = True
            message = "Saving to Drive…" if saving else "Downloading…"
            _update(current=current, total=total, speed=speed, message=message)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        models.download_model(entry, _models_dir, drive_dir=_config["drive_dir"],
                              save_to_drive=_config["save_to_drive"],
                              token_provider=_token_provider, progress=progress)
    for warning in caught:
        if issubclass(warning.category, RuntimeWarning) and "Drive" in str(warning.message):
            if "Ambiguous Drive cache" in str(warning.message):
                return ("Local file verified. Ambiguous Drive cache. Keep the files together "
                        "and use the copy from this session.")
            if "could not be verified" in str(warning.message):
                return "Local file verified. Drive cache could not be verified. No Drive files were replaced."
            if _config["save_to_drive"]:
                return "The local file is verified. Drive backup failed. Check permissions and free space."
            return "Local file verified. Drive cache unavailable. Check your access."
    if _config["save_to_drive"]:
        return "Model installed and Drive copy verified."
    return "Model verified and installed."


def _inspect(entry):
    size = models.inspect_model(entry, token_provider=_token_provider)
    try:
        free = shutil.disk_usage(_models_dir).free
    except OSError as error:
        raise models.ModelError(models.storage_issue(error)) from None
    return {"size": size, "free": free}


async def _run(action, entry):
    try:
        if action == "catalog":
            return _json({"models": await asyncio.to_thread(models.list_catalog)})
        if action == "inspect":
            return _json(await asyncio.to_thread(_inspect, entry))
        message = await asyncio.to_thread(_install, entry)
    except Exception as error:  # noqa: BLE001 - keep raw errors out of responses and logs
        if action == "catalog":
            return _error("Catalog unavailable. You can use a direct Hugging Face link.", 502)
        message = _diagnostic(error)
        if action == "inspect":
            return _error(message, 502)
        with _lock:
            _update(status="error", speed=0, message=message)
    else:
        with _lock:
            _update(status="done", current=_state["total"], speed=0, message=message)


async def _post(request, action):
    if (len(request.headers.getall("Content-Type", ())) != 1
            or request.content_type != "application/json" or "Content-Encoding" in request.headers):
        return _error("Send one JSON entry.", 415)
    if request.content_length is None or request.content_length > 16384:
        return _error("Missing or excessive request size.", 413)
    try:
        raw = await asyncio.wait_for(request.read(), timeout=10)
        body = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
        fields = {"entry", "request_id"} if action == "download" else {"entry"}
        if not isinstance(body, dict) or set(body) != fields:
            raise ValueError
        request_id = body.get("request_id")
        if action == "download" and not (
            isinstance(request_id, str) and re.fullmatch(r"[0-9a-f]{32}", request_id)
        ):
            raise ValueError
        entry, = models.validate_models([body["entry"]])
    except (ValueError, RecursionError, OSError):
        return _error("Check the file type and Hugging Face link for the .safetensors file.", 400)
    return await _start(action, entry, request_id)


async def _start(action, entry=None, request_id=None):
    global _operation, _job, _request_id
    # Reserve the operation without yielding ComfyUI's event loop.
    # Closing the sidebar must neither interrupt the task nor release its slot.
    if _server._atelier_owner is not _owner:
        return _error("Extension unavailable. Restart ComfyUI.", 503)
    if _operation is not None and not _operation.done():
        return _error("An operation is already in progress. Wait for it to finish.", 409)
    if action == "download":
        with _lock:
            _job += 1
            _request_id = request_id
            _events.clear()
            _update(status="running", current=0, total=entry.get("size", 0), speed=0, message="Starting…")
    _operation = asyncio.create_task(_run(action, entry))
    if action != "download":
        return await asyncio.shield(_operation)
    return _json({"status": "running", "job": _job, "request_id": request_id}, 202)


async def _route(request):
    if not _ready or _server._atelier_owner is not _owner:
        return _error("Extension unavailable. Restart ComfyUI.", 503)
    if not _same_origin(request):
        return _error("Origin rejected.", 403)
    # ComfyUI exposes each route with and without the /api prefix.
    action = request.path.rsplit("/", 1)[-1]
    if request.method == "POST":
        return await _post(request, action)
    if request.method != "GET":
        return _error("Method not allowed.", 405)
    if action == "catalog":
        return await _start(action)
    try:
        free = (await asyncio.to_thread(shutil.disk_usage, _models_dir)).free
    except OSError:
        return _error("Cannot read disk space. Check session storage.", 503)
    if _server._atelier_owner is not _owner:
        return _error("Extension unavailable. Restart ComfyUI.", 503)
    with _lock:
        snapshot = dict(_state, events=list(_events), job=_job, request_id=_request_id,
                        session_id=_session_id)
    return _json(dict(snapshot, selection=_config["selection"], types=models.MODEL_TYPES, free=free))


def _read_workflow(path):
    # Pin every directory and read the checked descriptor. FileResponse would
    # reopen the path and could also substitute a .gz or .br sibling.
    # Traversal needs search permission, not a directory listing, on Linux.
    directory = getattr(os, "O_PATH", os.O_RDONLY) | os.O_DIRECTORY | os.O_NOFOLLOW
    with ExitStack() as stack:
        parent = None
        for part in path.parent.parts:
            parent = os.open(part, directory, dir_fd=parent)
            stack.callback(os.close, parent)
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        stack.callback(os.close, fd)
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > _LIMIT:
            return None
        data = bytearray()
        while len(data) <= info.st_size:
            block = os.read(fd, info.st_size + 1 - len(data))
            if not block:
                break
            data.extend(block)
        return bytes(data) if len(data) == info.st_size else None


async def _workflow(request):
    # Only the extra segment produced by decoding workflows%2F<name>.
    # Match the two workshop files and copy_workflows' conflict names.
    if not _ready or _server._atelier_owner is not _owner:
        return web.Response(status=503)
    # ComfyUI 0.49.3 cannot copy allow_head=False to the /api alias.
    if request.method != "GET":
        return web.Response(status=405, headers={"Allow": "GET"})
    if not _same_origin(request) or len(request.headers.getall("Comfy-User", ())) > 1:
        return web.Response(status=403)
    name = request.match_info["name"]
    if not re.fullmatch(r"(?:text|image)-to-image(?:\.new(?:\.(?:[2-9]|[1-9][0-9]+))?)?\.json", name):
        return web.Response(status=404)
    resolve = _server.user_manager.get_request_user_filepath
    try:
        user = resolve(request, None, create_dir=False)
        path = resolve(request, "workflows/" + name, create_dir=False)
    except (KeyError, ValueError):
        return web.Response(status=403)
    if not user or not path:
        return web.Response(status=403)
    user, path = Path(user), Path(path)
    if (not user.is_absolute() or ".." in user.parts
            or user.parent != Path(folder_paths.get_user_directory())
            or path != user / "workflows" / name
            or request.headers.get("Comfy-User") not in (None, "", user.name)):
        return web.Response(status=403)
    try:
        data = await asyncio.to_thread(_read_workflow, path)
    except OSError:
        return web.Response(status=404)
    if _server._atelier_owner is not _owner:
        return web.Response(status=503)
    if data is None:
        return web.Response(status=404)
    return web.Response(body=data, content_type="application/json", headers={
        "X-Content-Type-Options": "nosniff", "Content-Disposition": "attachment",
        "Cache-Control": "no-store",
    })


try:
    _config = _configuration()
except (KeyError, ValueError, TypeError, OSError, RecursionError, OverflowError):
    _config = None

try:
    import folder_paths
    from server import PromptServer

    _server = PromptServer.instance
    if hasattr(_server, "_atelier_owner"):
        # Previously installed routes must stop serving their selection.
        _server._atelier_owner = None
        raise ValueError
    if _config is None:
        raise ValueError
    from . import models

    _config["selection"] = models.validate_models(_config["selection"])
    _models_dir = folder_paths.models_dir
    _token_provider = (lambda: _config["token"]) if _config["token"] else None
    _server._atelier_owner = _owner
    _server.routes.get(_PREFIX + "state")(_route)
    _server.routes.get(_PREFIX + "catalog")(_route)
    _server.routes.post(_PREFIX + "inspect")(_route)
    _server.routes.post(_PREFIX + "download")(_route)
    _server.routes.get("/userdata/workflows/{name}")(_workflow)
    WEB_DIRECTORY = "web"
    _ready = True
except Exception:  # noqa: BLE001 - disable partially registered routes too
    _config = None
