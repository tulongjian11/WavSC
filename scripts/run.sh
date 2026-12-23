#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODE="${1:-single}"
DATASET="${2:-yeast}"
THREADS="${3:-16}"
OUTDIR="${4:-$ROOT/results/${DATASET}_${MODE}}"
shift $(( $# < 4 ? $# : 4 ))

cd "$ROOT"

case "$MODE" in
  single)
    make single
    "$ROOT/bin/wav_reproduce_single" \
      --dataset "$DATASET" --threads 1 --out "$OUTDIR" "$@"
    ;;
  openmp)
    make openmp
    "$ROOT/bin/wav_reproduce_openmp" \
      --dataset "$DATASET" --threads "$THREADS" --out "$OUTDIR" "$@"
    ;;
  *)
    echo "Usage: $0 {single|openmp} [dataset] [threads] [output-directory] [runner options]" >&2
    exit 2
    ;;
esac
