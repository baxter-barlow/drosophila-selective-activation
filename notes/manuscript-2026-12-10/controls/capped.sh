#!/bin/bash
# Runs one control script under a single memory limit for all its processes, at low priority.
# usage: capped.sh <script.py> [arguments]      (output goes to the terminal; redirect it to logs/)
export TMPDIR="${TMPDIR:-/tmp}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MALLOC_MMAP_THRESHOLD_=33554432 MALLOC_TRIM_THRESHOLD_=1073741824 MALLOC_TOP_PAD_=134217728
cd "$(dirname "$0")"
exec systemd-run --user --scope --quiet -p MemoryMax=${CAP:-14G} -p MemorySwapMax=0 nice -n 5 "${PYTHON:-python3}" -u -I "$@"
