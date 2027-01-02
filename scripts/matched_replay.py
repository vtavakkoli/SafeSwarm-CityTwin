"""Local cross-check: one case per city, with every method, checkpoint and return rule."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts.matched import CITIES, OUT, SEEDS, jobs, prepare, run
from scripts.v4_parallel import worker_count


def replay(root, workers):
    prepare(root)
    tasks = [(root, j) for c in CITIES for j in jobs((c, 0, "NE", SEEDS[0]))]
    with ProcessPoolExecutor(worker_count(workers)) as pool, gzip.open(root / "replay.gz", "wt") as f:
        for i, row in enumerate(pool.map(run, tasks, chunksize=2), 1):
            f.write(json.dumps(row, allow_nan=False) + "\n")
            if i % 82 == 0:
                print(i, "of", len(tasks), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", default="auto")
    opt = parser.parse_args()
    replay(opt.out, opt.workers)
