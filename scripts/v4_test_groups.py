"""Assign every pytest module to one independent job and verify JUnit receipts."""

import argparse
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

GROUPS = ("v4", "controllers", "training", "publication", "cities", "runtime")


def group(path):
    name = path.name.removeprefix("test_")
    if name.startswith("v4_"):
        return "v4"
    if name.startswith(("ears_", "bio_", "prism_", "benchmark_")):
        return "controllers"
    if name.startswith(("train", "marl")):
        return "training"
    if name.startswith(("publication_v9", "publication_v7")):
        return "publication"
    if "city" in name:
        return "cities"
    return "runtime"


def run(label):
    files = sorted(
        p
        for p in Path("tests").rglob("*.py")
        if (p.name.startswith("test_") or p.name.endswith("_test.py")) and group(p) == label
    )
    if not files:
        raise ValueError(f"No test modules for {label}")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "--durations=5",
            f"--junitxml=receipts/{label}.xml",
            *map(str, files),
        ],
        check=True,
    )


def summarize():
    rows = []
    seen = set()
    for label in GROUPS:
        root = ET.parse(Path("receipts") / (label + ".xml")).getroot()
        cases = root.findall(".//testcase")
        if not cases or any(
            c.find("skipped") is not None or c.find("failure") is not None or c.find("error") is not None
            for c in cases
        ):
            raise ValueError(f"Missing, skipped or failed tests in {label}")
        for case in cases:
            key = case.get("classname"), case.get("name")
            if key in seen:
                raise ValueError(f"Repeated test {key}")
            seen.add(key)
        rows.append({"suite": label, "passed": len(cases)})
    result = {"total": len(seen), "groups": rows}
    print(json.dumps(result, indent=2))
    Path("receipts/totals.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=(*GROUPS, "summary"))
    args = parser.parse_args()
    if args.suite == "summary":
        summarize()
    else:
        run(args.suite)
