#!/usr/bin/env bash
# Run in the foreground. Inhibit sleep only for the lifetime of the command.
set -euo pipefail

if [[ ${1:-} == --profiles || ${1:-} == --templates ]]; then
    module=matching
    log=profiles-overnight
    if [[ $1 == --templates ]]; then
        module=templates
        log=templates
    fi
    shift
    cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
    umask 077
    mkdir -p results
    command=(uv run --locked python -u -m "mi_alignment.paper.$module" "$@")
    inhibit=(systemd-inhibit --what=sleep --mode=block --why="EEG template analysis")
    if command -v systemd-inhibit >/dev/null && "${inhibit[@]}" true 2>/dev/null; then
        command=("${inhibit[@]}" "${command[@]}")
    fi
    "${command[@]}" 2>&1 | tee -a "results/$log.log"
    exit 0
fi

mode=overnight
if [[ ${1:-} == --s3-s5 || ${1:-} == --mechanisms || ${1:-} == --transfer ]]; then
    mode=${1#--}
    shift
fi
if [[ $# != 1 || ! -d "$1" ]]; then
    echo 'Usage: bash scripts/overnight.sh [--s3-s5|--mechanisms|--transfer] "/path/to/dados_stieger"' >&2
    echo '   or: bash scripts/overnight.sh --profiles [--report FILE] [--output FILE]' >&2
    echo '   or: bash scripts/overnight.sh --templates [--help]' >&2
    exit 2
fi
root=$(cd -- "$1" && pwd -P)
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
umask 077
mkdir -p results/stieger
log="results/stieger/$mode.log"

run_stieger_overnight() {
    date -Is
    local -a command=(uv run --locked python -u -m mi_alignment --simulate "--$mode" --stieger "$root")
    local -a inhibit=(systemd-inhibit --what=sleep --mode=block --why="Stieger longitudinal EEG analysis")
    if command -v systemd-inhibit >/dev/null && "${inhibit[@]}" true 2>/dev/null; then
        echo 'Requesting a temporary sleep inhibitor while the study runs.'
        "${inhibit[@]}" "${command[@]}" || return $?
    else
        echo 'Aviso: mantenha o computador acordado. A suspensão automática continua disponível.' >&2
        "${command[@]}" || return $?
    fi
    echo "Completed. See results/stieger/$mode.zip and $mode-simulation.zip."
}
run_stieger_overnight 2>&1 | tee -a "$log"
