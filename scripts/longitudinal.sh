#!/usr/bin/env bash
# Keep the raw data external. Resume after an interruption with the same command.
set -euo pipefail
umask 077
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
mkdir -p "$project/results"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
command=(uv run --project "$project" --locked python -u -m mi_alignment.paper.longitudinal "$@" --results "$project/results")
inhibit=(systemd-inhibit --what=sleep --mode=block --why="Longitudinal EEG analysis")
if command -v systemd-inhibit >/dev/null && "${inhibit[@]}" true 2>/dev/null; then
    command=("${inhibit[@]}" "${command[@]}")
else
    echo "Keep the computer awake during analysis."
fi
"${command[@]}" 2>&1 | tee -a "$project/results/longitudinal.log"
