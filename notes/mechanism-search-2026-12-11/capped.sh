#!/bin/bash
# Run one job with ONE memory limit for all its processes together. If it asks for more, the kernel ends this job and nothing else
# (on 2026-12-11 at 02:53 two jobs of this search side by side took the desktop down). usage: bash capped.sh 14G command args...
lim=$1; shift
exec systemd-run --user --scope --quiet -p MemoryMax="$lim" -p MemorySwapMax=0 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 5 "$@"
