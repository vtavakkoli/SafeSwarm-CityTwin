"""Small synthetic integrity checks for distributed V4 output."""

import gzip
import json

import pytest

pytest.importorskip("scipy")
from scripts import v4_actions as batch


def test_shape():
    assert len(batch.GROUPS) == 120
    assert len({x[0] for x in batch.GROUPS.values()}) == 20
    assert batch.WIDTH * len(batch.GROUPS) == batch.TOTAL == 106800
    assert len({j.key() for j in batch.trials("munich-p0-NE")}) == batch.WIDTH


def test_verified_roundtrip(tmp_path):
    name = "munich-p0-NE"
    jobs = list(batch.trials(name))
    batch.write_part(tmp_path, name, ((j, {"ticks": 160}) for j in jobs))
    assert len(list(batch.read_part(tmp_path, name))) == batch.WIDTH
    path = tmp_path / (name + ".jsonl.gz")
    with gzip.open(path) as handle:
        lines = handle.readlines()
    altered = json.loads(lines[0])
    altered[1]["metrics"]["ticks"] = 20
    for invalid in [lines[:-1], lines + lines[:1], [batch.canonical(altered) + b"\n", *lines[1:]]]:
        with gzip.open(path, "wb") as handle:
            handle.writelines(invalid)
        with pytest.raises(ValueError):
            list(batch.read_part(tmp_path, name))


def test_incomplete_worker_and_merge(tmp_path):
    name = "munich-p0-NE"
    jobs = list(batch.trials(name))
    for rows in [[], [(jobs[0], {})], [(jobs[0], {})] * 2]:
        with pytest.raises(ValueError):
            batch.write_part(tmp_path, name, rows)
    assert not list(tmp_path.glob("*.jsonl.gz"))
    with pytest.raises(ValueError, match="shard"):
        batch.merge(tmp_path, tmp_path)
