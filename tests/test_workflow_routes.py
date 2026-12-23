"""Decoded workflow GETs through the installed extension and ComfyUI's route aliases."""

import os
from types import SimpleNamespace

import pytest

from test_extension import HEADERS, ORIGIN, ROOT, exercise, package


BASE = "/userdata/workflows/"
NAME = "text-to-image.json"


@pytest.fixture
def users(tmp_path):
    root = tmp_path / "user"
    for user in ("default", "other"):
        folder = root / user / "workflows"
        folder.mkdir(parents=True)
        (folder / NAME).write_bytes(user.encode())

    def resolve(request, file, *, create_dir):
        assert create_dir is False
        user = request.headers.get("Comfy-User", "default")
        if user == "blocked":
            return None
        if user not in ("default", "other", "new"):
            raise KeyError(user)
        return str(root / user / (file or ""))

    def install(module):
        module.folder_paths.get_user_directory = lambda: str(root)
        module._server.user_manager = SimpleNamespace(get_request_user_filepath=resolve)
        return root

    return install


async def rejected(client, url, status, headers=HEADERS):
    async with client.get(url, headers=headers) as response:
        assert response.status == status
        assert "Content-Disposition" not in response.headers
        assert not await response.read()


def test_workflow_uses_current_user_and_current_file(exercise, users):
    async def scenario(client, module):
        root = users(module)
        url = "/api" + BASE + NAME
        for user in ("default", "other"):
            async with client.get(url, headers={**HEADERS, "Comfy-User": user}) as response:
                assert response.status == 200 and await response.read() == user.encode()
                assert response.headers["Cache-Control"] == "no-store"
        for user in ("unknown", "__system", "blocked"):
            await rejected(client, url, 403, {**HEADERS, "Comfy-User": user})
        await rejected(client, url, 404, {**HEADERS, "Comfy-User": "new"})
        assert not (root / "new").exists()
        edited = root / "default/workflows" / NAME
        edited.write_bytes(b'{"edited":true}')
        async with client.get(url, headers=HEADERS) as response:
            assert await response.json() == {"edited": True}
        edited.unlink()
        await rejected(client, url, 404)

    exercise(scenario)


def test_workflow_names_match_copy_workflows(exercise, users):
    async def scenario(client, module):
        folder = users(module) / "default/workflows"
        for stem in ("image-to-image", "text-to-image"):
            graph = (ROOT / "workflows" / (stem + ".json")).read_bytes()
            for suffix in ("", ".new", ".new.2", ".new.10"):
                name = stem + suffix + ".json"
                (folder / name).write_bytes(graph)
                async with client.get(BASE + name, headers=HEADERS) as response:
                    assert response.status == 200 and await response.read() == graph
            for suffix in (".new.0", ".new.1", ".new.02", ".new.-2", ".new.٢", ".new.new", ".old"):
                name = stem + suffix + ".json"
                (folder / name).write_bytes(graph)
                await rejected(client, BASE + name, 404)
        for name in ("other.json", NAME + ".part", NAME.upper(), "user.css"):
            (folder / name).write_bytes(b"private")
            await rejected(client, BASE + name, 404)
        for path in ("..%2F" + NAME, "sub%252F" + NAME, NAME + "%00", NAME + "%5Cother"):
            await rejected(client, BASE + path, 404)

    exercise(scenario)


def test_workflow_session_and_get_only(exercise, users, package):
    async def scenario(client, module):
        users(module)
        url = BASE + NAME
        for headers in ({}, {"Origin": "https://elsewhere.invalid"},
                        {**HEADERS, "Sec-Fetch-Site": "cross-site"},
                        [("Origin", ORIGIN), ("Comfy-User", "default"), ("Comfy-User", "other")]):
            await rejected(client, url, 403, headers)
        for method in ("HEAD", "POST", "PUT", "DELETE"):
            async with client.request(method, url, headers=HEADERS) as response:
                assert response.status == 405
        assert not package[0](no_config=True)._ready
        await rejected(client, url, 503)

    exercise(scenario)


@pytest.mark.parametrize("part", ["user", "user/default", "user/default/workflows",
                                  "user/default/workflows/" + NAME])
def test_workflow_rejects_symlink_at_any_level(exercise, users, part):
    async def scenario(client, module):
        path = users(module).parent / part
        original = path.rename(path.with_suffix(".original"))
        path.symlink_to(original)
        await rejected(client, BASE + NAME, 404)

    exercise(scenario)


def test_workflow_rejects_linked_and_special_files(exercise, users):
    async def scenario(client, module):
        root = users(module)
        path = root / "default/workflows" / NAME
        path.write_bytes(b"x" * (module._LIMIT + 1))
        await rejected(client, BASE + NAME, 404)
        path.write_bytes(b"private")
        os.link(path, root / "linked")
        await rejected(client, BASE + NAME, 404)
        path.unlink()
        os.mkfifo(path)
        await rejected(client, BASE + NAME, 404)

    exercise(scenario)


@pytest.mark.parametrize("traverse_only", [True, False])
def test_workflow_traversal_and_bounded_short_reads(exercise, users, monkeypatch, tmp_path,
                                                    traverse_only):
    async def scenario(client, module):
        path = users(module) / "default/workflows" / NAME
        original_open, original_read = os.open, os.read
        directories, reads = [], []
        search = getattr(os, "O_PATH", os.O_RDONLY)
        parents = len(tmp_path.parent.parts)

        def guarded_open(part, flags, *, dir_fd=None):
            assert flags & os.O_NOFOLLOW
            if flags & os.O_DIRECTORY:
                directories.append(part)
                if traverse_only and search and not flags & search:
                    raise PermissionError("Traversal only")
                expected = search if traverse_only else os.O_RDONLY
                assert flags == expected | os.O_DIRECTORY | os.O_NOFOLLOW
                # A sandbox may refuse to list the parents of the test folder, such as "/".
                # Open only those for search, after checking the route's own arguments.
                if len(directories) <= parents:
                    flags |= search
            else:
                assert part == NAME and not flags & search
            return original_open(part, flags, dir_fd=dir_fd)

        def short_read(fd, limit):
            reads.append(limit)
            return original_read(fd, min(limit, 2))

        with monkeypatch.context() as patch:
            if not traverse_only:
                patch.delattr(os, "O_PATH", raising=False)
            patch.setattr(os, "open", guarded_open)
            patch.setattr(os, "read", short_read)
            async with client.get(BASE + NAME, headers=HEADERS) as response:
                assert response.status == 200 and await response.read() == b"default"
        assert directories == list(path.parent.parts)
        assert reads == [8, 6, 4, 2, 1]

    exercise(scenario)


@pytest.mark.parametrize("change", ["shrink", "grow"])
def test_workflow_rejects_size_change(exercise, users, monkeypatch, change):
    async def scenario(client, module):
        path = users(module) / "default/workflows" / NAME
        original = os.read

        def altered(fd, limit):
            path.write_bytes(b"x" * (6 if change == "shrink" else 8))
            return original(fd, min(limit, 2))

        with monkeypatch.context() as patch:
            patch.setattr(os, "read", altered)
            await rejected(client, BASE + NAME, 404)

    exercise(scenario)


def test_workflow_directory_cannot_leak_descriptors(exercise, users, monkeypatch):
    async def scenario(client, module):
        path = users(module) / "default/workflows" / NAME
        path.unlink()
        path.mkdir()
        opened = []
        original = os.open

        def track(*args, **kwargs):
            fd = original(*args, **kwargs)
            opened.append(fd)
            return fd

        with monkeypatch.context() as patch:
            patch.setattr(os, "open", track)
            await rejected(client, BASE + NAME, 404)
        for fd in opened:
            with pytest.raises(OSError):
                os.fstat(fd)

    exercise(scenario)


def test_workflow_does_not_follow_replaced_parent(exercise, users, monkeypatch):
    async def scenario(client, module):
        root = users(module)
        folder = root / "default/workflows"
        original = os.open

        def swap(path, *args, **kwargs):
            if path == NAME:
                folder.rename(root / "saved")
                folder.symlink_to(root / "other/workflows")
            return original(path, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(os, "open", swap)
            async with client.get(BASE + NAME, headers=HEADERS) as response:
                assert response.status == 200 and await response.read() == b"default"
        await rejected(client, BASE + NAME, 404)

    exercise(scenario)
