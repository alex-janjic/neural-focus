#!/usr/bin/env bash
# Fetches pinned reference tools/models used only by the evaluation: DeepFilterNet 0.5.6 CLI,
# DPDFNet-8 candidate model and the DNSMOS P.835 models.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/lib/common.sh"
mkdir -p "$ROOT/third_party/reference" "$ROOT/benchmarks/cache/models" "$ROOT/benchmarks/cache/dnsmos"
f="$ROOT/third_party/reference/deep-filter"
[[ -x "$f" ]] || { fetch_verified "https://github.com/Rikorose/DeepFilterNet/releases/download/v0.5.6/deep-filter-0.5.6-aarch64-apple-darwin" "$f" 4601e7f4e4c03e59a4c5b5000216ef3add3e808799cfccd95e14e83ea4611081; chmod +x "$f"; }
"$ROOT/scripts/fetch_model.sh"
cp -f "$ROOT/models/cache/dpdfnet2_48khz_hr.onnx" "$ROOT/benchmarks/cache/models/"
m="$ROOT/benchmarks/cache/models/dpdfnet8_48khz_hr.onnx"
[[ -f "$m" ]] || fetch_verified "https://huggingface.co/Ceva-IP/DPDFNet/resolve/dd6818d00f50c836fed43a6243ebe49116de5964/onnx/dpdfnet8_48khz_hr.onnx" "$m" 7b3afbb260a08fe9af3d16e3bda992971be1e7e951d1dee7c2d235f5c43f5631
d="$ROOT/benchmarks/cache/dnsmos/sig_bak_ovr.onnx"
[[ -f "$d" ]] || fetch_verified "https://github.com/microsoft/DNS-Challenge/raw/master/DNSMOS/DNSMOS/sig_bak_ovr.onnx" "$d" "$(cat "$ROOT/benchmarks/datasets/dnsmos.sha256")"
