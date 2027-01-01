"""Small deterministic I/O primitives for the independent V4 workflow."""

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results/v4"
CITIES = json.loads((ROOT / "configs/cities_v4.json").read_text())
SPEC = json.loads((ROOT / "configs/study_v4.json").read_text())
MAP = SPEC["map"]
EV = SPEC["evaluation"]


def canonical(obj):
    return json.dumps(
        obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode()


def digest(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def atomic(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.part")
    tmp.write_bytes(content)
    os.replace(tmp, path)


def put(path, obj):
    atomic(path, canonical(obj) + b"\n")


def read(path):
    return json.loads(Path(path).read_bytes())
