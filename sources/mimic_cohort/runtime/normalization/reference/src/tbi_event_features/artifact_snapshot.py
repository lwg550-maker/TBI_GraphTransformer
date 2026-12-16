"""Private immutable snapshots for fail-closed artifact verification."""

from __future__ import annotations

import hashlib
import os
import stat
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, cast


FileIdentity = tuple[int, int, int, int]
DirectoryIdentity = tuple[int, int]
FileIdentities = dict[str, FileIdentity]
FileDigests = dict[str, str]
DirectoryIdentities = dict[str, DirectoryIdentity]


@dataclass(frozen=True)
class ArtifactSnapshot:
    root: Path
    sha256: dict[str, str]
    sizes: dict[str, int]
    directories: frozenset[str]
    root_identity: DirectoryIdentity
    file_identities: FileIdentities
    directory_identities: DirectoryIdentities


def _identity(stat: os.stat_result) -> FileIdentity:
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)


def _directory_identity(value: os.stat_result) -> DirectoryIdentity:
    return (value.st_dev, value.st_ino)


def _is_reparse_stat(value: os.stat_result) -> bool:
    return bool(
        getattr(value, "st_file_attributes", 0)
        & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    )


def _lstat(path: Path) -> os.stat_result:
    return path.stat(follow_symlinks=False)


def _assert_plain_path(path: Path, *, label: str) -> os.stat_result:
    try:
        observed = _lstat(path)
    except FileNotFoundError as exc:
        raise ValueError(f"{label} is missing") from exc
    if path.is_symlink() or _is_reparse_stat(observed):
        raise ValueError(f"{label} is a symlink, junction, or reparse point")
    return observed


def _assert_canonical_root(source_root: Path) -> os.stat_result:
    observed = _assert_plain_path(source_root, label="artifact root")
    if source_root.resolve(strict=True) != source_root:
        raise ValueError("artifact root is a path alias, junction, or symlink")
    return observed


def _assert_path_identity(
    path: Path,
    expected: FileIdentity,
    *,
    label: str,
) -> os.stat_result:
    try:
        observed = _assert_plain_path(path, label=label)
    except (OSError, ValueError) as exc:
        raise ValueError(f"{label} was replaced or identity changed") from exc
    if _identity(observed) != expected:
        raise ValueError(f"{label} was replaced or identity changed")
    return observed


def _assert_directory_path_identity(
    path: Path,
    expected: DirectoryIdentity,
    *,
    label: str,
) -> os.stat_result:
    try:
        observed = _assert_plain_path(path, label=label)
    except (OSError, ValueError) as exc:
        raise ValueError(f"{label} was replaced or identity changed") from exc
    if _directory_identity(observed) != expected:
        raise ValueError(f"{label} was replaced or identity changed")
    return observed


def _directory_chain(relative_directory: str) -> list[str]:
    chain = [""]
    if not relative_directory:
        return chain
    current = Path()
    for part in Path(relative_directory).parts:
        current /= part
        chain.append(current.as_posix())
    return chain


def _parent_directory(relative: str) -> str:
    parent = Path(relative).parent
    return "" if parent == Path(".") else parent.as_posix()


def _assert_directory_chain(
    root: Path,
    expected: DirectoryIdentities,
    *,
    relative_directory: str,
) -> None:
    for key in _directory_chain(relative_directory):
        if key not in expected:
            raise ValueError(f"artifact ancestor was not captured: {key or '.'}")
        directory = root if not key else root / Path(key)
        observed = _assert_directory_path_identity(
            directory,
            expected[key],
            label=f"artifact directory {key or '.'}",
        )
        if not stat.S_ISDIR(observed.st_mode):
            raise ValueError(f"artifact ancestor is not a directory: {key or '.'}")


def _assert_all_directory_identities(
    root: Path,
    expected: DirectoryIdentities,
) -> None:
    for relative in sorted(expected, key=lambda value: (len(Path(value).parts), value)):
        _assert_directory_chain(
            root,
            expected,
            relative_directory=relative,
        )


def _assert_all_file_identities(
    root: Path,
    expected_files: FileIdentities,
    expected_directories: DirectoryIdentities,
) -> None:
    for relative, expected_identity in sorted(expected_files.items()):
        parent_relative = _parent_directory(relative)
        _assert_directory_chain(
            root,
            expected_directories,
            relative_directory=parent_relative,
        )
        path = root / Path(relative)
        observed = _assert_path_identity(
            path,
            expected_identity,
            label=f"artifact file {relative}",
        )
        if not stat.S_ISREG(observed.st_mode):
            raise ValueError(f"artifact is not a regular file: {relative}")
        _assert_directory_chain(
            root,
            expected_directories,
            relative_directory=parent_relative,
        )


def _read_expected_file_sha256(
    root: Path,
    relative: str,
    *,
    expected_file_identity: FileIdentity,
    expected_directory_identities: DirectoryIdentities,
) -> str:
    parent_relative = _parent_directory(relative)
    _assert_directory_chain(
        root,
        expected_directory_identities,
        relative_directory=parent_relative,
    )
    path = root / Path(relative)
    before_path = _assert_path_identity(
        path,
        expected_file_identity,
        label=f"artifact file {relative}",
    )
    if not stat.S_ISREG(before_path.st_mode):
        raise ValueError(f"artifact is not a regular file: {relative}")
    _assert_directory_chain(
        root,
        expected_directory_identities,
        relative_directory=parent_relative,
    )
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        opened = os.fstat(handle.fileno())
        _assert_directory_chain(
            root,
            expected_directory_identities,
            relative_directory=parent_relative,
        )
        if _identity(opened) != expected_file_identity:
            raise ValueError(f"artifact changed before read: {relative}")
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
        after_handle = os.fstat(handle.fileno())
    _assert_directory_chain(
        root,
        expected_directory_identities,
        relative_directory=parent_relative,
    )
    after_path = _assert_path_identity(
        path,
        expected_file_identity,
        label=f"artifact file {relative}",
    )
    if (
        _identity(after_handle) != expected_file_identity
        or _identity(after_path) != expected_file_identity
    ):
        raise ValueError(f"artifact path was replaced during read: {relative}")
    _assert_directory_chain(
        root,
        expected_directory_identities,
        relative_directory=parent_relative,
    )
    return digest.hexdigest()


def _assert_all_file_digests(
    root: Path,
    expected_files: FileIdentities,
    expected_sha256: FileDigests,
    expected_directories: DirectoryIdentities,
) -> None:
    if set(expected_files) != set(expected_sha256):
        raise ValueError("artifact file identity and digest sets differ")
    for relative, expected_digest in sorted(expected_sha256.items()):
        observed_digest = _read_expected_file_sha256(
            root,
            relative,
            expected_file_identity=expected_files[relative],
            expected_directory_identities=expected_directories,
        )
        if observed_digest != expected_digest:
            raise ValueError(f"artifact file content digest changed: {relative}")


def _capture_directory_chain(
    root: Path,
    relative_directory: str,
    identities: DirectoryIdentities,
) -> None:
    for key in _directory_chain(relative_directory):
        directory = root if not key else root / Path(key)
        observed = _assert_plain_path(
            directory,
            label=f"artifact directory {key or '.'}",
        )
        if not stat.S_ISDIR(observed.st_mode):
            raise ValueError(f"artifact ancestor is not a directory: {key or '.'}")
        observed_identity = _directory_identity(observed)
        if key in identities and identities[key] != observed_identity:
            raise ValueError(
                f"artifact directory {key or '.'} was replaced or identity changed"
            )
        identities[key] = observed_identity
    _assert_directory_chain(
        root,
        identities,
        relative_directory=relative_directory,
    )


def _scan_tree(
    root: Path,
    *,
    expected_root_identity: DirectoryIdentity | None = None,
    expected_file_identities: FileIdentities | None = None,
    expected_file_sha256: FileDigests | None = None,
    expected_directory_identities: DirectoryIdentities | None = None,
    anchor_root: Path | None = None,
    expected_anchor_directory_identities: DirectoryIdentities | None = None,
    anchor_relative_directory: str = "",
) -> tuple[
    list[str],
    list[str],
    FileIdentities,
    FileDigests,
    DirectoryIdentities,
]:
    """Enumerate a plain tree without ever following a reparse directory."""
    root_stat = _assert_plain_path(root, label="artifact tree root")
    if not stat.S_ISDIR(root_stat.st_mode):
        raise ValueError("artifact tree root is not a directory")
    root_identity = expected_root_identity or _directory_identity(root_stat)
    if _directory_identity(root_stat) != root_identity:
        raise ValueError("artifact tree root identity changed")
    if (
        expected_directory_identities is not None
        and expected_directory_identities.get("") != root_identity
    ):
        raise ValueError("artifact tree root identity changed")
    directory_identities: DirectoryIdentities = {"": root_identity}

    def assert_anchor() -> None:
        if anchor_root is not None and expected_anchor_directory_identities is not None:
            _assert_directory_chain(
                anchor_root,
                expected_anchor_directory_identities,
                relative_directory=anchor_relative_directory,
            )

    assert_anchor()
    files: list[str] = []
    file_identities: FileIdentities = {}
    directories: list[str] = []
    pending = [(root, "")]
    while pending:
        assert_anchor()
        directory, directory_relative = pending.pop()
        _assert_directory_chain(
            root,
            directory_identities,
            relative_directory=directory_relative,
        )
        before = _assert_plain_path(
            directory,
            label=f"artifact directory {directory_relative or '.'}",
        )
        if not stat.S_ISDIR(before.st_mode):
            raise ValueError("artifact tree entry changed from a directory")
        with os.scandir(directory) as entries:
            children = sorted(entries, key=lambda item: item.name)
        after = _assert_plain_path(
            directory,
            label=f"artifact directory {directory_relative or '.'}",
        )
        if _directory_identity(before) != _directory_identity(after):
            raise ValueError("artifact directory changed during enumeration")
        assert_anchor()
        _assert_directory_chain(
            root,
            directory_identities,
            relative_directory=directory_relative,
        )
        for entry in children:
            path = Path(entry.path)
            observed = entry.stat(follow_symlinks=False)
            relative = path.relative_to(root).as_posix()
            if entry.is_symlink() or _is_reparse_stat(observed):
                raise ValueError(
                    f"artifact tree contains a symlink, junction, or reparse point: {relative}"
                )
            if stat.S_ISDIR(observed.st_mode):
                current = _assert_plain_path(
                    path,
                    label=f"artifact directory {relative}",
                )
                if not stat.S_ISDIR(current.st_mode):
                    raise ValueError(
                        f"artifact tree entry changed from a directory: {relative}"
                    )
                observed_identity = _directory_identity(current)
                if expected_directory_identities is not None:
                    if expected_directory_identities.get(relative) != observed_identity:
                        raise ValueError(
                            f"artifact directory {relative} was replaced or identity changed"
                        )
                directory_identities[relative] = observed_identity
                directories.append(relative)
                pending.append((path, relative))
            elif stat.S_ISREG(observed.st_mode):
                _assert_directory_chain(
                    root,
                    directory_identities,
                    relative_directory=directory_relative,
                )
                current = _assert_plain_path(
                    path,
                    label=f"artifact file {relative}",
                )
                if not stat.S_ISREG(current.st_mode):
                    raise ValueError(
                        f"artifact tree entry changed from a regular file: {relative}"
                    )
                observed_identity = _identity(current)
                if expected_file_identities is not None:
                    if expected_file_identities.get(relative) != observed_identity:
                        raise ValueError(
                            f"artifact file {relative} was replaced or identity changed"
                        )
                file_identities[relative] = observed_identity
                files.append(relative)
            else:
                raise ValueError(f"artifact tree entry is not a regular file: {relative}")
    assert_anchor()
    _assert_all_directory_identities(root, directory_identities)
    _assert_all_file_identities(root, file_identities, directory_identities)
    if expected_file_identities is not None and file_identities != expected_file_identities:
        raise ValueError("artifact file set or identity changed")
    if (
        expected_directory_identities is not None
        and directory_identities != expected_directory_identities
    ):
        raise ValueError("artifact directory set or identity changed")
    file_sha256: FileDigests = {}
    for relative, expected_identity in sorted(file_identities.items()):
        observed_sha256 = _read_expected_file_sha256(
            root,
            relative,
            expected_file_identity=expected_identity,
            expected_directory_identities=directory_identities,
        )
        if (
            expected_file_sha256 is not None
            and expected_file_sha256.get(relative) != observed_sha256
        ):
            raise ValueError(f"artifact file content changed: {relative}")
        file_sha256[relative] = observed_sha256
    if expected_file_sha256 is not None and file_sha256 != expected_file_sha256:
        raise ValueError("artifact file content set or digest changed")
    return (
        sorted(files),
        sorted(directories),
        file_identities,
        file_sha256,
        directory_identities,
    )


def _copy_opened_file(
    source_root: Path,
    relative: str,
    destination_root: Path,
    *,
    reject_hardlinks: bool,
    expected_source_file_identity: FileIdentity,
    expected_source_sha256: str,
    expected_source_directory_identities: DirectoryIdentities,
) -> tuple[str, int]:
    parent_relative = _parent_directory(relative)
    _assert_directory_chain(
        source_root,
        expected_source_directory_identities,
        relative_directory=parent_relative,
    )
    source = source_root / Path(relative)
    source_stat = _assert_plain_path(source, label=f"artifact {relative}")
    if _identity(source_stat) != expected_source_file_identity:
        raise ValueError(f"artifact file {relative} was replaced or identity changed")
    _assert_directory_chain(
        source_root,
        expected_source_directory_identities,
        relative_directory=parent_relative,
    )
    if not stat.S_ISREG(source_stat.st_mode):
        raise ValueError(f"artifact is missing or is a symlink: {relative}")
    if source.resolve(strict=True) != source.absolute():
        raise ValueError(f"artifact resolves through a path alias: {relative}")
    before_path = source_stat
    if reject_hardlinks and before_path.st_nlink != 1:
        raise ValueError(f"artifact is hard-linked: {relative}")
    destination = destination_root / Path(relative)
    destination.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with source.open("rb") as source_handle:
        opened = os.fstat(source_handle.fileno())
        _assert_directory_chain(
            source_root,
            expected_source_directory_identities,
            relative_directory=parent_relative,
        )
        if _identity(opened) != expected_source_file_identity:
            raise ValueError(f"artifact changed before snapshot: {relative}")
        with destination.open("xb") as destination_handle:
            while True:
                block = source_handle.read(1024 * 1024)
                if not block:
                    break
                digest.update(block)
                destination_handle.write(block)
        after_handle = os.fstat(source_handle.fileno())
    _assert_directory_chain(
        source_root,
        expected_source_directory_identities,
        relative_directory=parent_relative,
    )
    try:
        after_path = _lstat(source)
    except FileNotFoundError as exc:
        raise ValueError(f"artifact path was replaced during snapshot: {relative}") from exc
    if (
        _identity(after_handle) != expected_source_file_identity
        or _identity(after_path) != expected_source_file_identity
    ):
        raise ValueError(f"artifact path was replaced during snapshot: {relative}")
    _assert_directory_chain(
        source_root,
        expected_source_directory_identities,
        relative_directory=parent_relative,
    )
    observed_sha256 = digest.hexdigest()
    if observed_sha256 != expected_source_sha256:
        raise ValueError(f"artifact file content digest changed: {relative}")
    return observed_sha256, opened.st_size


def read_stable_bytes(
    path: Path | str,
    *,
    root: Path | str,
    reject_hardlinks: bool = True,
) -> tuple[bytes, str]:
    """Read one committed file once, then prove its path still names that object."""
    root = Path(root).absolute()
    path = Path(path).absolute()
    root_identity = _directory_identity(_assert_canonical_root(root))
    try:
        relative = path.relative_to(root).as_posix()
    except ValueError as exc:
        raise ValueError("artifact path escapes its trust root") from exc
    parent_relative = _parent_directory(relative)
    directory_identities: DirectoryIdentities = {"": root_identity}
    _capture_directory_chain(
        root,
        parent_relative,
        directory_identities,
    )
    _assert_directory_chain(
        root,
        directory_identities,
        relative_directory=parent_relative,
    )
    path_stat = _assert_plain_path(path, label=f"artifact {relative}")
    _assert_directory_chain(
        root,
        directory_identities,
        relative_directory=parent_relative,
    )
    if not stat.S_ISREG(path_stat.st_mode):
        raise ValueError(f"artifact is missing or is a symlink: {relative}")
    if path.resolve(strict=True) != path:
        raise ValueError(f"artifact resolves through a path alias: {relative}")
    before_path = path_stat
    if reject_hardlinks and before_path.st_nlink != 1:
        raise ValueError(f"artifact is hard-linked: {relative}")
    with path.open("rb") as handle:
        opened = os.fstat(handle.fileno())
        _assert_directory_chain(
            root,
            directory_identities,
            relative_directory=parent_relative,
        )
        if _identity(opened) != _identity(before_path):
            raise ValueError(f"artifact changed before read: {relative}")
        data = handle.read()
        after_handle = os.fstat(handle.fileno())
    _assert_directory_chain(
        root,
        directory_identities,
        relative_directory=parent_relative,
    )
    try:
        after_path = _lstat(path)
    except FileNotFoundError as exc:
        raise ValueError(f"artifact path was replaced during read: {relative}") from exc
    if _identity(opened) != _identity(after_handle) or _identity(opened) != _identity(after_path):
        raise ValueError(f"artifact path was replaced during read: {relative}")
    _assert_directory_chain(
        root,
        directory_identities,
        relative_directory=parent_relative,
    )
    return data, hashlib.sha256(data).hexdigest()


@contextmanager
def snapshot_tree(
    source_root: Path | str,
    *,
    reject_hardlinks: bool = True,
) -> Iterator[ArtifactSnapshot]:
    """Copy a tree through one opened handle per file and detect path swaps.

    Consumers only receive the private temporary copy. A source path is never
    reopened for content after its handle has been hashed and copied.
    """
    source_root = Path(source_root).absolute()
    source_root_identity = _directory_identity(_assert_canonical_root(source_root))
    (
        initial,
        initial_directories,
        source_file_identities,
        source_file_sha256,
        source_directory_identities,
    ) = _scan_tree(
        source_root,
        expected_root_identity=source_root_identity,
    )
    with tempfile.TemporaryDirectory(prefix="tbi-artifact-snapshot-") as temporary:
        destination_root = Path(temporary) / "snapshot"
        destination_root.mkdir()
        for relative in initial_directories:
            (destination_root / Path(relative)).mkdir(parents=True, exist_ok=True)
        digests: dict[str, str] = {}
        sizes: dict[str, int] = {}
        for relative in initial:
            digests[relative], sizes[relative] = _copy_opened_file(
                source_root,
                relative,
                destination_root,
                reject_hardlinks=reject_hardlinks,
                expected_source_file_identity=source_file_identities[relative],
                expected_source_sha256=source_file_sha256[relative],
                expected_source_directory_identities=source_directory_identities,
            )
        (
            final,
            final_directories,
            final_file_identities,
            final_file_sha256,
            final_directory_identities,
        ) = _scan_tree(
            source_root,
            expected_root_identity=source_root_identity,
            expected_file_identities=source_file_identities,
            expected_file_sha256=source_file_sha256,
            expected_directory_identities=source_directory_identities,
        )
        if (
            final != initial
            or final_directories != initial_directories
            or final_file_identities != source_file_identities
            or final_file_sha256 != source_file_sha256
            or final_directory_identities != source_directory_identities
        ):
            raise ValueError("artifact tree changed during snapshot")
        private_identity = _directory_identity(_assert_canonical_root(destination_root))
        (
            private_files,
            private_directories,
            private_file_identities,
            private_file_sha256,
            private_directory_identities,
        ) = _scan_tree(
            destination_root,
            expected_root_identity=private_identity,
        )
        if (
            private_files != initial
            or private_directories != initial_directories
            or private_file_sha256 != source_file_sha256
        ):
            raise ValueError("private snapshot tree differs from source namespace")
        snapshot = ArtifactSnapshot(
            destination_root,
            digests,
            sizes,
            frozenset(initial_directories),
            private_identity,
            private_file_identities,
            private_directory_identities,
        )
        _assert_all_directory_identities(
            source_root,
            source_directory_identities,
        )
        _assert_all_file_identities(
            source_root,
            source_file_identities,
            source_directory_identities,
        )
        _assert_all_file_digests(
            source_root,
            source_file_identities,
            source_file_sha256,
            source_directory_identities,
        )
        try:
            yield snapshot
        finally:
            (
                post_files,
                post_directories,
                post_file_identities,
                post_file_sha256,
                post_directory_identities,
            ) = _scan_tree(
                source_root,
                expected_root_identity=source_root_identity,
                expected_file_identities=source_file_identities,
                expected_file_sha256=source_file_sha256,
                expected_directory_identities=source_directory_identities,
            )
            if (
                post_files != initial
                or post_directories != initial_directories
                or post_file_identities != source_file_identities
                or post_file_sha256 != source_file_sha256
                or post_directory_identities != source_directory_identities
            ):
                raise ValueError("artifact tree changed while snapshot was in use")


@contextmanager
def snapshot_paths(
    source_root: Path | str,
    relative_paths: Iterable[str],
    *,
    reject_hardlinks: bool = True,
) -> Iterator[ArtifactSnapshot]:
    """Snapshot only explicitly selected files/trees into one private root."""
    source_root = Path(source_root).absolute()
    source_root_identity = _directory_identity(_assert_canonical_root(source_root))
    source_file_identities: FileIdentities = {}
    source_file_sha256: FileDigests = {}
    source_directory_identities: DirectoryIdentities = {"": source_root_identity}
    selections: list[
        tuple[str, bool, FileIdentity | DirectoryIdentity]
    ] = []
    for raw in sorted(set(relative_paths)):
        relative = Path(raw)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"selected artifact path escapes project root: {raw!r}")
        if not raw or relative.as_posix() != raw:
            raise ValueError(f"invalid selected artifact path: {raw!r}")
        parent_relative = _parent_directory(raw)
        _capture_directory_chain(
            source_root,
            parent_relative,
            source_directory_identities,
        )
        candidate = source_root / relative
        candidate_stat = _assert_plain_path(candidate, label=f"selected artifact {raw}")
        _assert_directory_chain(
            source_root,
            source_directory_identities,
            relative_directory=parent_relative,
        )
        if candidate.resolve(strict=True) != candidate.absolute():
            raise ValueError(f"selected artifact resolves through a path alias: {raw}")
        is_directory = stat.S_ISDIR(candidate_stat.st_mode)
        if is_directory:
            _capture_directory_chain(
                source_root,
                raw,
                source_directory_identities,
            )
        candidate_identity: FileIdentity | DirectoryIdentity = (
            _directory_identity(candidate_stat)
            if is_directory
            else _identity(candidate_stat)
        )
        selections.append((raw, is_directory, candidate_identity))
        if not is_directory:
            source_file_identities[raw] = cast(FileIdentity, candidate_identity)

    def selected_files(*, capture_subtrees: bool) -> tuple[list[str], list[str]]:
        files: set[str] = set()
        directories: set[str] = set()
        _assert_all_directory_identities(source_root, source_directory_identities)
        for raw, is_directory, expected_identity in selections:
            candidate = source_root / Path(raw)
            parent_relative = raw if is_directory else _parent_directory(raw)
            directories.update(
                key for key in _directory_chain(parent_relative) if key
            )
            _assert_directory_chain(
                source_root,
                source_directory_identities,
                relative_directory=parent_relative,
            )
            if is_directory:
                candidate_stat = _assert_directory_path_identity(
                    candidate,
                    cast(DirectoryIdentity, expected_identity),
                    label=f"selected artifact {raw}",
                )
            else:
                candidate_stat = _assert_path_identity(
                    candidate,
                    cast(FileIdentity, expected_identity),
                    label=f"selected artifact {raw}",
                )
            _assert_directory_chain(
                source_root,
                source_directory_identities,
                relative_directory=parent_relative,
            )
            if stat.S_ISDIR(candidate_stat.st_mode) != is_directory:
                raise ValueError(f"selected artifact type changed: {raw}")
            if is_directory:
                directories.add(raw)
                expected_subtree_files: FileIdentities | None = None
                expected_subtree_sha256: FileDigests | None = None
                expected_subtree_directories: DirectoryIdentities | None = None
                if not capture_subtrees:
                    prefix = f"{raw}/"
                    expected_subtree_files = {
                        key[len(prefix) :]: identity
                        for key, identity in source_file_identities.items()
                        if key.startswith(prefix)
                    }
                    expected_subtree_sha256 = {
                        key[len(prefix) :]: digest
                        for key, digest in source_file_sha256.items()
                        if key.startswith(prefix)
                    }
                    expected_subtree_directories = {
                        ("" if key == raw else key[len(prefix) :]): identity
                        for key, identity in source_directory_identities.items()
                        if key == raw or key.startswith(prefix)
                    }
                (
                    child_files,
                    child_directories,
                    child_file_identities,
                    child_file_sha256,
                    child_directory_identities,
                ) = _scan_tree(
                    candidate,
                    expected_root_identity=cast(
                        DirectoryIdentity,
                        expected_identity,
                    ),
                    expected_file_identities=expected_subtree_files,
                    expected_file_sha256=expected_subtree_sha256,
                    expected_directory_identities=expected_subtree_directories,
                    anchor_root=source_root,
                    expected_anchor_directory_identities=source_directory_identities,
                    anchor_relative_directory=raw,
                )
                if capture_subtrees:
                    for child, identity in child_file_identities.items():
                        key = (Path(raw) / child).as_posix()
                        existing = source_file_identities.get(key)
                        if existing is not None and existing != identity:
                            raise ValueError(
                                f"artifact file {key} was replaced or identity changed"
                            )
                        source_file_identities[key] = identity
                    for child, digest in child_file_sha256.items():
                        key = (Path(raw) / child).as_posix()
                        existing = source_file_sha256.get(key)
                        if existing is not None and existing != digest:
                            raise ValueError(
                                f"artifact file {key} content digest changed"
                            )
                        source_file_sha256[key] = digest
                    for child, identity in child_directory_identities.items():
                        key = raw if not child else (Path(raw) / child).as_posix()
                        existing = source_directory_identities.get(key)
                        if existing is not None and existing != identity:
                            raise ValueError(
                                f"artifact directory {key} was replaced or identity changed"
                            )
                        source_directory_identities[key] = identity
                files.update(
                    (Path(raw) / child).as_posix() for child in child_files
                )
                directories.update(
                    (Path(raw) / child).as_posix()
                    for child in child_directories
                )
            elif stat.S_ISREG(candidate_stat.st_mode):
                files.add(raw)
                observed_sha256 = _read_expected_file_sha256(
                    source_root,
                    raw,
                    expected_file_identity=cast(FileIdentity, expected_identity),
                    expected_directory_identities=source_directory_identities,
                )
                existing_sha256 = source_file_sha256.get(raw)
                if existing_sha256 is not None and existing_sha256 != observed_sha256:
                    raise ValueError(f"artifact file {raw} content digest changed")
                source_file_sha256[raw] = observed_sha256
            else:
                raise ValueError(f"selected artifact is not a regular file: {raw}")
        _assert_all_directory_identities(source_root, source_directory_identities)
        _assert_all_file_identities(
            source_root,
            source_file_identities,
            source_directory_identities,
        )
        if set(source_file_sha256) != files:
            raise ValueError("selected artifact file digest set changed")
        return sorted(files), sorted(directories)

    initial_files, initial_directories = selected_files(capture_subtrees=True)
    with tempfile.TemporaryDirectory(prefix="tbi-artifact-snapshot-") as temporary:
        destination_root = Path(temporary) / "snapshot"
        destination_root.mkdir()
        for relative in initial_directories:
            (destination_root / Path(relative)).mkdir(parents=True, exist_ok=True)
        digests: dict[str, str] = {}
        sizes: dict[str, int] = {}
        for relative in initial_files:
            digests[relative], sizes[relative] = _copy_opened_file(
                source_root,
                relative,
                destination_root,
                reject_hardlinks=reject_hardlinks,
                expected_source_file_identity=source_file_identities[relative],
                expected_source_sha256=source_file_sha256[relative],
                expected_source_directory_identities=source_directory_identities,
            )
        final_files, final_directories = selected_files(capture_subtrees=False)
        if final_files != initial_files or final_directories != initial_directories:
            raise ValueError("selected artifact set changed during snapshot")
        private_identity = _directory_identity(_assert_canonical_root(destination_root))
        (
            private_files,
            private_directories,
            private_file_identities,
            private_file_sha256,
            private_directory_identities,
        ) = _scan_tree(
            destination_root,
            expected_root_identity=private_identity,
        )
        if (
            private_files != initial_files
            or private_directories != initial_directories
            or private_file_sha256 != source_file_sha256
        ):
            raise ValueError("private snapshot tree differs from selected namespace")
        snapshot = ArtifactSnapshot(
            destination_root,
            digests,
            sizes,
            frozenset(initial_directories),
            private_identity,
            private_file_identities,
            private_directory_identities,
        )
        _assert_all_directory_identities(source_root, source_directory_identities)
        _assert_all_file_identities(
            source_root,
            source_file_identities,
            source_directory_identities,
        )
        _assert_all_file_digests(
            source_root,
            source_file_identities,
            source_file_sha256,
            source_directory_identities,
        )
        try:
            yield snapshot
        finally:
            post_files, post_directories = selected_files(capture_subtrees=False)
            if post_files != initial_files or post_directories != initial_directories:
                raise ValueError("selected artifact set changed while snapshot was in use")
            _assert_all_directory_identities(
                source_root,
                source_directory_identities,
            )
            _assert_all_file_identities(
                source_root,
                source_file_identities,
                source_directory_identities,
            )
            _assert_all_file_digests(
                source_root,
                source_file_identities,
                source_file_sha256,
                source_directory_identities,
            )


def stable_tree_sha256(path: Path | str) -> str:
    """Hash a tree with one handle per file and reject concurrent path swaps."""
    path = Path(path).absolute()
    root_identity = _directory_identity(_assert_canonical_root(path))
    (
        initial,
        initial_directories,
        file_identities,
        file_sha256,
        directory_identities,
    ) = _scan_tree(
        path,
        expected_root_identity=root_identity,
    )
    digest = hashlib.sha256()
    for relative in initial:
        parent_relative = _parent_directory(relative)
        _assert_directory_chain(
            path,
            directory_identities,
            relative_directory=parent_relative,
        )
        source = path / Path(relative)
        before_path = _assert_plain_path(source, label=f"artifact {relative}")
        expected_file_identity = file_identities[relative]
        if _identity(before_path) != expected_file_identity:
            raise ValueError(
                f"artifact file {relative} was replaced or identity changed"
            )
        _assert_directory_chain(
            path,
            directory_identities,
            relative_directory=parent_relative,
        )
        if not stat.S_ISREG(before_path.st_mode):
            raise ValueError(f"artifact is missing or is a symlink: {relative}")
        if before_path.st_nlink != 1:
            raise ValueError(f"artifact is hard-linked: {relative}")
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        content_digest = hashlib.sha256()
        with source.open("rb") as handle:
            opened = os.fstat(handle.fileno())
            _assert_directory_chain(
                path,
                directory_identities,
                relative_directory=parent_relative,
            )
            if _identity(opened) != expected_file_identity:
                raise ValueError(f"artifact changed before hashing: {relative}")
            while True:
                block = handle.read(1024 * 1024)
                if not block:
                    break
                digest.update(block)
                content_digest.update(block)
            after_handle = os.fstat(handle.fileno())
        _assert_directory_chain(
            path,
            directory_identities,
            relative_directory=parent_relative,
        )
        try:
            after_path = _lstat(source)
        except FileNotFoundError as exc:
            raise ValueError(f"artifact path was replaced during hashing: {relative}") from exc
        if (
            _identity(after_handle) != expected_file_identity
            or _identity(after_path) != expected_file_identity
        ):
            raise ValueError(f"artifact path was replaced during hashing: {relative}")
        _assert_directory_chain(
            path,
            directory_identities,
            relative_directory=parent_relative,
        )
        if content_digest.hexdigest() != file_sha256[relative]:
            raise ValueError(f"artifact file content digest changed: {relative}")
        digest.update(b"\0")
    (
        final,
        final_directories,
        final_file_identities,
        final_file_sha256,
        final_directory_identities,
    ) = _scan_tree(
        path,
        expected_root_identity=root_identity,
        expected_file_identities=file_identities,
        expected_file_sha256=file_sha256,
        expected_directory_identities=directory_identities,
    )
    if (
        final != initial
        or final_directories != initial_directories
        or final_file_identities != file_identities
        or final_file_sha256 != file_sha256
        or final_directory_identities != directory_identities
    ):
        raise ValueError("artifact tree changed during hashing")
    _assert_all_directory_identities(path, directory_identities)
    _assert_all_file_identities(path, file_identities, directory_identities)
    _assert_all_file_digests(
        path,
        file_identities,
        file_sha256,
        directory_identities,
    )
    return digest.hexdigest()


def copy_snapshot_tree(snapshot: ArtifactSnapshot, destination: Path | str) -> None:
    """Copy a verified private snapshot to a caller-owned empty destination."""
    (
        initial_files,
        initial_directories,
        initial_file_identities,
        initial_file_sha256,
        initial_directory_identities,
    ) = _scan_tree(
        snapshot.root,
        expected_root_identity=snapshot.root_identity,
        expected_file_identities=snapshot.file_identities,
        expected_file_sha256=snapshot.sha256,
        expected_directory_identities=snapshot.directory_identities,
    )
    if (
        set(initial_files) != set(snapshot.sha256)
        or frozenset(initial_directories) != snapshot.directories
        or initial_file_identities != snapshot.file_identities
        or initial_file_sha256 != snapshot.sha256
        or initial_directory_identities != snapshot.directory_identities
    ):
        raise ValueError("private snapshot tree is not closed-world")
    destination = Path(destination)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"output directory is not empty: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    for relative in sorted(snapshot.directories):
        (destination / relative).mkdir(parents=True, exist_ok=True)
    for relative in initial_files:
        digest, size = _copy_opened_file(
            snapshot.root,
            relative,
            destination,
            reject_hardlinks=True,
            expected_source_file_identity=snapshot.file_identities[relative],
            expected_source_sha256=snapshot.sha256[relative],
            expected_source_directory_identities=snapshot.directory_identities,
        )
        if digest != snapshot.sha256[relative] or size != snapshot.sizes[relative]:
            raise ValueError(f"private snapshot content changed: {relative}")
    (
        final_files,
        final_directories,
        final_file_identities,
        final_file_sha256,
        final_directory_identities,
    ) = _scan_tree(
        snapshot.root,
        expected_root_identity=snapshot.root_identity,
        expected_file_identities=snapshot.file_identities,
        expected_file_sha256=snapshot.sha256,
        expected_directory_identities=snapshot.directory_identities,
    )
    if (
        final_files != initial_files
        or final_directories != initial_directories
        or final_file_identities != snapshot.file_identities
        or final_file_sha256 != snapshot.sha256
        or final_directory_identities != snapshot.directory_identities
    ):
        raise ValueError("private snapshot tree changed during copy")
    _assert_all_directory_identities(
        snapshot.root,
        snapshot.directory_identities,
    )
    _assert_all_file_identities(
        snapshot.root,
        snapshot.file_identities,
        snapshot.directory_identities,
    )
    _assert_all_file_digests(
        snapshot.root,
        snapshot.file_identities,
        snapshot.sha256,
        snapshot.directory_identities,
    )
