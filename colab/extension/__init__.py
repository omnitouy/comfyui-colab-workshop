"""Model sidebar routes hosted by the local ComfyUI server."""

import asyncio
import json
import os
import re
import shutil
import threading
import warnings
from collections import deque
from pathlib import Path

from aiohttp import web

WEB_DIRECTORY = None
NODE_CLASS_MAPPINGS = {}
_LIMIT = 1024 * 1024
_PREFIX = "/atelier/models/"
_ready = False
_owner = object()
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
        detail = str(error).casefold()
        for code in ("401", "403"):
            if code in detail:
                return (f"Access denied ({code}). Check your Hugging Face permissions and "
                        "access to HF_TOKEN in Colab.")
        for keyword, message in (
            ("404", "File not found. Check the link and revision on Hugging Face."),
            ("disk", "Insufficient disk space. Free up space in this session."),
            ("cache belongs to a different revision",
             "Cache belongs to a different revision or hash. Check the file version before retrying."),
            ("hash", "SHA-256 mismatch. Check the source and version."),
            ("size", "Size unconfirmed. Check the file and its size on Hugging Face."),
            ("aria2", "Incomplete aria2 transfer. Keep the resume files and retry."),
            ("safetensors", "Invalid format. Choose a safetensors file."),
            ("ambiguous cache", "Ambiguous cache. Keep the files together and retry in a new local session."),
            ("cache", "Incompatible cache. Check the source and destination folder."),
            ("destination", "Destination in use. Check the files already installed."),
            ("revision", "Revision unconfirmed. Check the file version."),
            ("connection to hugging face interrupted",
             "Connection to Hugging Face interrupted. Check your network and try again."),
            ("interrupted", "Transfer interrupted. Retry the same file to resume."),
        ):
            if keyword in detail:
                return message
    return "Operation failed. Check the link, permissions and connection, then retry."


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
    return {"size": size, "free": shutil.disk_usage(_models_dir).free}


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
        snapshot = dict(_state, events=list(_events), job=_job, request_id=_request_id)
    return _json(dict(snapshot, selection=_config["selection"], types=models.MODEL_TYPES, free=free))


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
    WEB_DIRECTORY = "web"
    _ready = True
except Exception:  # noqa: BLE001 - disable partially registered routes too
    _config = None
