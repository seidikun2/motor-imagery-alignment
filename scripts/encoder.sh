#!/usr/bin/env bash
# Keep the optional model stack separate from the locked analysis environment.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${MI_ENCODER_DEVICE:-cpu}" in
    cpu|cuda) ;;
    *) echo "Set MI_ENCODER_DEVICE to cpu or cuda" >&2; exit 2 ;;
esac
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
deps=(--with universal-brain==0.1.1 --with safetensors==0.8.0 --with huggingface-hub==2.8.0)
if [[ ${MI_ENCODER_DEVICE:-cpu} == cpu && $(uname -sm) == 'Linux x86_64' ]]; then
    base=https://download.pytorch.org/whl/cpu
    for pair in torch-2.10.0 torchaudio-2.10.0 torchvision-0.25.0; do
        deps+=(--with "${pair%-*}@$base/$pair%2Bcpu-cp312-cp312-manylinux_2_28_x86_64.whl")
    done
else
    deps+=(--with torch==2.10.0 --with torchaudio==2.10.0 --with torchvision==0.25.0)
fi
module=mi_alignment.extensive
if [[ ${1:-} == --test-encoder ]]; then
    module=unittest
    set -- discover -s tests -p test_extensive_encoder.py -v
fi
exec uv run --locked --isolated --python 3.12 "${deps[@]}" python -u -m "$module" "$@"
