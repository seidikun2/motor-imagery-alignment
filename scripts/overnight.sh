#!/usr/bin/env bash
# Run in the foreground. Inhibit sleep only for the lifetime of the command.
set -euo pipefail

if [[ ${1:-} == --study || ${1:-} == --learning ]]; then
    mode=${1#--}
    shift
    cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
    umask 077
    mkdir -p results
    python3 scripts/study.py "--$mode" "$@" 2>&1 | tee -a "results/$mode.log"
    exit 0
fi

module=
case ${1:-} in
    --profiles)  module=paper.matching; log=profiles-overnight ;;
    --templates) module=paper.templates; log=templates ;;
    --extensive) module=extensive; log=extensive ;;
    --quality)   module=extensive.quality; log=quality ;;
    --mi12)      module=mi12; log=mi12 ;;
    --mi12-within) module=mi12.within; log=mi12-within ;;
esac

if [[ -n ${module:-} ]]; then
    shift
    cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
    umask 077
    mkdir -p results
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    inhibit=()
    if command -v systemd-inhibit >/dev/null && systemd-inhibit --what=sleep true 2>/dev/null; then
        inhibit=(systemd-inhibit --what=sleep --mode=block --why="Longitudinal motor imagery analysis")
    else
        echo "Sleep inhibition unavailable. Keep the computer awake."
    fi
    run_study() {
        date -Is
        local -a runtime=(uv run --locked)
        if [[ $module == extensive* ]]; then runtime+=(--python 3.12); fi
        "${inhibit[@]}" "${runtime[@]}" python -u -m "mi_alignment.$module" "$@" || return $?
        if [[ $module != extensive ]]; then return 0; fi
        for option in "$@"; do
            case "$option" in --classical-only|-h|--help) return 0 ;; esac
        done
        "${inhibit[@]}" bash scripts/encoder.sh --resume-encoder "$@"
    }
    run_study "$@" 2>&1 | tee -a "results/$log.log"
    exit 0
fi

mode=overnight
if [[ ${1:-} == --s3-s5 || ${1:-} == --mechanisms || ${1:-} == --transfer ]]; then
    mode=${1#--}
    shift
fi
if [[ $# != 1 || ! -d "$1" ]]; then
    echo 'Usage: bash scripts/overnight.sh [--s3-s5|--mechanisms|--transfer] "/path/to/dados_stieger"' >&2
    echo '   or: bash scripts/overnight.sh --learning [--help]' >&2
    echo '   or: bash scripts/overnight.sh --extensive /path/to/dados_stieger [--help]' >&2
    echo '   or: bash scripts/overnight.sh --mi12 [--help]' >&2
    echo '   or: bash scripts/overnight.sh --mi12-within [--help]' >&2
    echo '   or: bash scripts/overnight.sh --quality [--help]' >&2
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
