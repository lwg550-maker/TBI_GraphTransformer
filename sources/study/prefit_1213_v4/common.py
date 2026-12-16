"""Workspace-safe I/O shared by pre-fit preparation and acceptance."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import stat
import tempfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).absolute().parent.parent
OUT = ROOT / "prefit_1213_v4"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def no_links(path):
    """Refuse Windows reparse points before reading or writing."""
    for part in (*reversed(path.parents), path):
        try:
            info = part.lstat()
        except FileNotFoundError:
            continue
        require(not stat.S_ISLNK(info.st_mode) and
                not (getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT),
                f"Filesystem link rejected: {part}")
    return path


def setup():
    require(Path.cwd() == ROOT and Path(__file__).absolute().parent == OUT,
            "Run from sources/study with Python -I -B")
    no_links(OUT)
    for key in ("TEMP", "TMP", "TMPDIR", "JOBLIB_TEMP_FOLDER", "XDG_CACHE_HOME",
                "TORCH_HOME", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR",
                "MPLCONFIGDIR", "NUMBA_CACHE_DIR"):
        os.environ[key] = str(OUT)
    tempfile.tempdir = str(OUT)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"


def local(name, exists=True):
    require(isinstance(name, str) and ":" not in name and "\\" not in name, "Invalid local path")
    relative = PurePosixPath(name)
    require(not relative.is_absolute() and relative.parts and ".." not in relative.parts,
            f"Path must stay within sources/study: {name}")
    path = no_links(ROOT.joinpath(*relative.parts))
    if exists:
        require(path.is_file(), f"Missing file: {name}")
    return path


def output(name):
    path = local("prefit_1213_v4/" + name, exists=False)
    require(path.is_relative_to(OUT), "Output path escaped the pre-fit directory")
    path.parent.mkdir(parents=True, exist_ok=True)
    no_links(path)
    if path.exists():
        require(path.is_file() and path.stat().st_nlink == 1, "Refuse shared output")
    return path


def digest(path):
    with no_links(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def json_bytes(obj):
    return (json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def read_json(path):
    def unique(pairs):
        out = {}
        for k, v in pairs:
            require(k not in out, "Duplicate JSON key")
            out[k] = v
        return out

    return json.loads(no_links(path).read_bytes(), object_pairs_hook=unique)


def publish_bytes(path, payload):
    """Do not overwrite a published version. A byte-identical replay is accepted."""
    no_links(path)
    if path.is_file():
        require(path.read_bytes() == payload, f"Published file differs: {path.name}")
        return
    # Staging within the authorized directory prevents partial published payloads.
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as handle:
        temp_path = Path(handle.name)
        handle.write(payload)
    try:
        temp_path.rename(path)  # Windows rename fails if another run published the destination.
    except FileExistsError:
        require(path.read_bytes() == payload, f"Concurrent output differs: {path.name}")
    finally:
        if temp_path.is_file():
            temp_path.unlink()


def table(path):
    with no_links(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        require(fields and len(fields) == len(set(fields)) and fields[0] == "window_id",
                f"Invalid CSV header: {path.name}")
        rows = {}
        for row in reader:
            window = row["window_id"]
            require(window and window not in rows and None not in row and None not in row.values(),
                    f"Invalid, duplicate or incomplete CSV row: {path.name}")
            rows[window] = row
    return fields, rows


def json_lines(path):
    with no_links(path).open(encoding="utf-8-sig") as stream:
        yield from map(json.loads, stream)


def keys_digest(keys):
    joined = "".join(f"{k}\n" for k in sorted(keys))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()
