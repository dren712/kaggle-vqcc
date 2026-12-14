#!/usr/bin/env bash
# Download public baseline notebook outputs (Apache-2.0) into public/.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p public
for k in ozertuu/google-quantum-ai-vqcc-33-63565-sota-apex; do
  d=public/$(basename "$k")
  mkdir -p "$d"
  kaggle kernels output "$k" -p "$d"
  mkdir -p "public/x/$(basename "$k")"
  unzip -q -o "$d/submission.zip" -d "public/x/$(basename "$k")"
done
