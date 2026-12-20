#!/usr/bin/env bash
set -euo pipefail

if (( $# == 0 || $# > 2 )) || { (( $# == 2 )) && [[ "$2" != --apex-derived ]]; }; then
    echo "Usage: $0 OUTPUT_DIRECTORY [--apex-derived]" >&2
    exit 2
fi

root="$(cd "$(dirname "$0")/.." && pwd)"
out="$1"
shift
python="${PYTHON:-python}"
verifier="${DQI_VERIFIER:-$root/data/verifiers/dqi/verify_submission_dqi.py}"

"$python" "$root/vqcc/dqi/build.py" "$out/dqi.kmb" "$@"
"$python" "$verifier" "$out/dqi.kmb" --num-shots 102400 | tee "$out/default.json"
"$python" "$verifier" "$out/dqi.kmb" --num-shots 102400 --salt private_audit_1 | tee "$out/private_audit_1.json"
