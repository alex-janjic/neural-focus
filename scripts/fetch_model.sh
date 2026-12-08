#!/usr/bin/env bash
# Downloads the pinned production model, verifies its checksum, converts it to the native
# .nfm format and verifies the converted checksum. Idempotent.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/lib/common.sh"

MANIFEST="$ROOT/models/manifest.json"
read_manifest() { /usr/bin/plutil -extract "production_model.$1" raw -o - "$MANIFEST"; }
URL="$(read_manifest url)"
ONNX_SHA="$(read_manifest onnx_sha256)"
NFM_SHA="$(read_manifest converted_sha256)"
NFM_NAME="$(read_manifest converted_file)"
CACHE="$ROOT/models/cache"
ONNX="$CACHE/$(basename "$URL")"
NFM="$ROOT/models/$NFM_NAME"
mkdir -p "$CACHE"

sha() { shasum -a 256 "$1" | awk '{print $1}'; }

if [[ -f "$NFM" && "$(sha "$NFM")" == "$NFM_SHA" ]]; then
  ok "model $NFM_NAME present and verified"
  exit 0
fi

if [[ -f "$ONNX" && "$(sha "$ONNX")" == "$ONNX_SHA" ]]; then
  ok "cached $(basename "$ONNX") verified"
else
  fetch_verified "$URL" "$ONNX" "$ONNX_SHA"
fi

# Python is used only for this offline conversion step.
VENV="$ROOT/.venv"
if [[ ! -x "$VENV/bin/python" ]]; then
  if command -v uv >/dev/null 2>&1; then
    uv venv -q --python 3.12 "$VENV"
  else
    need python3 "Install Python 3.10-3.13 or uv (brew install uv)"
    python3 -m venv "$VENV"
  fi
fi
if ! "$VENV/bin/python" -c "import onnx, numpy" >/dev/null 2>&1; then
  if command -v uv >/dev/null 2>&1; then
    uv pip install -q --python "$VENV/bin/python" -r "$ROOT/tools/requirements.txt"
  else
    "$VENV/bin/python" -m pip install -q -r "$ROOT/tools/requirements.txt"
  fi
fi
"$VENV/bin/python" "$ROOT/tools/convert_model.py" "$ONNX" "$NFM.part"
got="$(sha "$NFM.part")"
if [[ "$got" != "$NFM_SHA" ]]; then
  rm -f "$NFM.part"
  die "converted model checksum mismatch (expected $NFM_SHA, got $got). Check tools/requirements.txt pins."
fi
mv "$NFM.part" "$NFM"
ok "converted and verified $NFM_NAME ($NFM_SHA)"
