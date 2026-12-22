#!/usr/bin/env bash
# Resolve user paths before changing directories. Only --download permits network I/O by the study.
set -euo pipefail
umask 077
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
mkdir -p "$project/results/replication"
command=(uv run --project "$project" --locked python -u -m mi_alignment.replication)
# The default report paths refer to the project even if called from another directory.
if [[ "$PWD" != "$project" ]]; then
    command+=(--reports "$project/results/stieger" --output "$project/results/replication")
fi
command+=("$@")
inhibit=(systemd-inhibit --what=sleep --mode=block --why="EEG replication")
if command -v systemd-inhibit >/dev/null && "${inhibit[@]}" true 2>/dev/null; then
    command=("${inhibit[@]}" "${command[@]}")
else
    echo "Mantenha o computador acordado durante a análise."
fi
"${command[@]}" 2>&1 | tee -a "$project/results/replication/run.log"
