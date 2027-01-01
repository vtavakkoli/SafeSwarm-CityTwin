"""Distributed execution of the immutable v4.0.0 matrix on independent Linux runners."""

import argparse
import gzip
import json
import os
from dataclasses import asdict
from itertools import product
from pathlib import Path
from zipfile import ZipFile

from scripts.v4_parallel import provision, worker_count
from src.v4.common import CITIES, EV, MAP, ROOT, canonical, digest, put, sha
from src.v4.study import evaluate, snapshot
from src.v4.trials import block, matrix

PIN = "6334c05bbc5ccea9d88475d9940c636eaf4d87273b0034f24a4698cf3c3b76bc"
TOTAL = 106800
WIDTH = 890
GROUPS = {
    f"{city}-p{patch}-{zone}": (city, patch, zone)
    for city, patch, zone in product(
        (c["id"] for c in CITIES if c["split"] == "test"), range(MAP["patches"]), EV["starts"]
    )
}


def trials(name):
    for seed in EV["seeds"]:
        yield from block(*GROUPS[name], seed)


def preflight(root):
    root.mkdir(exist_ok=True, parents=True)
    inputs = ROOT / "reproduction"
    provision(root, inputs)
    with ZipFile(inputs / "SafeSwarm-V4-Models-and-Validation.zip") as archive:
        frozen = json.loads(archive.read("results/v4/verification/test-plan-reference.json"))
    current = snapshot(root, False)
    if frozen != {"plan": current, "sha256": PIN} or digest(current) != PIN:
        raise ValueError("This runner differs from the v4.0.0 reference plan")
    put(root / "plan.json", frozen)
    print("Validated v4.0.0 plan", PIN, flush=True)


def validate_partition():
    expected = {job.key() for job in matrix()}
    if len(expected) != TOTAL or len(GROUPS) != 120:
        raise ValueError("Unexpected study size")
    for name in GROUPS:
        keys = {j.key() for j in trials(name)}
        if len(keys) != WIDTH or not keys <= expected:
            raise ValueError(f"Duplicate or unexpected trials in {name}")
        expected -= keys
    if expected:
        raise ValueError("Incomplete partition")


def write_part(folder, name, results):
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / (name + ".jsonl.gz")
    temp = path.with_suffix(".tmp")
    pending = {j.key() for j in trials(name)}
    with gzip.open(temp, "wb", compresslevel=4) as handle:
        for index, (job, metrics) in enumerate(results, 1):
            key = job.key()
            if key not in pending:
                raise ValueError("Duplicate or unexpected trial")
            pending.remove(key)
            row = {"job": asdict(job), "metrics": metrics}
            handle.write(canonical([key, row, digest([PIN, key, row])]) + b"\n")
            if index % 100 == 0:
                print(name, index, "episodes complete", flush=True)
    if pending or index != WIDTH:
        raise ValueError("Incomplete shard")
    temp.replace(path)
    print(name, WIDTH, sha(path), flush=True)


def read_part(folder, name):
    pending = {j.key() for j in trials(name)}
    with gzip.open(folder / (name + ".jsonl.gz"), "rb") as handle:
        for line in handle:
            key, row, checksum = json.loads(line)
            if (
                key not in pending
                or digest(row["job"]) != key
                or digest([PIN, key, row]) != checksum
                or canonical([key, row, checksum]) + b"\n" != line
                or row["job"].keys() & row["metrics"].keys()
            ):
                raise ValueError(f"Corrupt or unexpected episode in {name}")
            pending.remove(key)
            yield row["job"] | row["metrics"]
    if pending:
        raise ValueError(f"Missing episodes in {name}")


def merge(root, folder):
    from src.v4.report import export

    expected = {name + ".jsonl.gz" for name in GROUPS}
    if {p.name for p in folder.iterdir()} != expected:
        raise ValueError("Missing or unexpected shard files")
    validate_partition()
    rows = [r for name in GROUPS for r in read_part(folder, name)]
    if len(rows) != TOTAL:
        raise ValueError("Wrong number of episodes")
    completion = export(root, rows, False, PIN)
    report = root / "report"
    put(
        report / "sources.json",
        dict(
            commit=os.getenv("GITHUB_SHA"),
            run=os.getenv("GITHUB_RUN_ID"),
            plan=PIN,
            parts={f: sha(folder / f) for f in sorted(expected)},
        ),
    )
    if completion["episodes"] != TOTAL or completion["cities"] != 20:
        raise ValueError("Unexpected report dimensions")
    for name, fingerprint in completion["hashes"].items():
        if sha(report / name) != fingerprint:
            raise ValueError("Output checksum mismatch")
    lines = [
        "## V4 evaluation",
        "",
        "106,800 verified episodes across 20 cities. Independent sampling units are cities.",
        "Private city exposure remains unverified. Timing metrics span multiple hosts.",
        "",
        "| Contrast | Mean | Lower 95% | Upper 95% | Adjusted p |",
        "|---|---:|---:|---:|---:|",
    ]
    import csv

    with (report / "prespecified_tests.csv").open() as fh:
        for row in csv.DictReader(fh):
            lines.append(
                "| "
                + " | ".join(
                    [row["test"]] + [f"{float(row[v]):.8g}" for v in ("mean", "low", "high", "p_adjusted")]
                )
                + " |"
            )
    text = "\n".join(lines) + "\n"
    print(text)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        Path(os.environ["GITHUB_STEP_SUMMARY"]).write_text(text)
    for name in ("summary", "prespecified_tests", "counts", "training_variation", "city_differences"):
        print(f"BEGIN {name}")
        print((report / (name + ".csv")).read_text())
        print(f"END {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "worker", "merge"))
    parser.add_argument("--name", choices=GROUPS)
    parser.add_argument("--root", type=Path, default=ROOT / "results/v4-actions")
    args = parser.parse_args()
    root = args.root.resolve()
    folder = root / "parts"
    preflight(root)
    if args.stage == "plan":
        validate_partition()
        output = "groups=" + json.dumps(list(GROUPS), separators=(",", ":"))
        print(output)
        if os.getenv("GITHUB_OUTPUT"):
            with Path(os.environ["GITHUB_OUTPUT"]).open("a") as out:
                print(output, file=out)
    elif args.stage == "worker":
        if not args.name:
            parser.error("--name is required for a worker")
        workers = worker_count(os.getenv("WORKERS", "auto"))
        print("Workers", workers, flush=True)
        write_part(folder, args.name, evaluate(root, trials(args.name), False, workers))
        list(read_part(folder, args.name))
    else:
        merge(root, folder)


if __name__ == "__main__":
    main()
