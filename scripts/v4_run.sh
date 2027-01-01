#!/usr/bin/env bash
# Run from the repository root. One node owns the writer. Use local storage for SQLite.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
root="${ROOT_V4:-results/v4}"
workers="${WORKERS:-${SLURM_CPUS_PER_TASK:-4}}"
case "${1:-help}" in
  maps) python -m src.v4.qualify --root "$root" --fetch ;;
  verify) python -m src.v4.qualify --root "$root" --verify --expect docs/v4/map-index.json ;;
  pilot)
    python -m src.v4.learn --root "$root" --quick
    if [[ ! -f "$root/pilot/plan.json" ]]; then
      python -m src.v4.study freeze --pilot --root "$root"
    fi
    python -m src.v4.study run --pilot --root "$root" --workers "$workers"
    python -m src.v4.study report --pilot --root "$root"
    ;;
  train)
    # Whole-seed parallelism. Select one thread per process.
    for seed in 7103 8171 9209 10501 11903; do
      for method in ippo mappo qmix; do
        printf '%s %s\n' "$method" "$seed"
      done
    done | xargs -P "$workers" -n 2 bash -c 'python -m src.v4.learn --root "$0" --method "$1" --seed "$2"' "$root"
    ;;
  validate) python -m scripts.v4_validate --root "$root" --workers "$workers" ;;
  freeze) shift; python -m src.v4.study freeze --root "$root" "$@" ;;
  run) shift; python -m src.v4.study run --root "$root" --workers "$workers" "$@" ;;
  report) python -m src.v4.study report --root "$root" ;;
  diagnostics)
    shift
    for mode in scale sensitivity; do
      python -m src.v4.diagnostics "$mode" --root "$root" "$@"
    done
    ;;
  *) echo "Use maps | verify | pilot | train | validate | diagnostics [--quick] | freeze [--prior FILE] | run [--limit N] | report" ;;
esac
