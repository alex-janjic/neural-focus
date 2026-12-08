#!/usr/bin/env bash
# Neural Focus bootstrap: checks prerequisites, fetches pinned dependencies and
# the pinned, checksum-verified production model. Safe to run repeatedly.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/lib/common.sh"

TP="$ROOT/third_party"
mkdir -p "$TP"

step "Checking platform"
[[ "$(uname -s)" == "Darwin" ]] || die "Neural Focus builds on macOS only (found $(uname -s))."
[[ "$(uname -m)" == "arm64" ]] || die "Neural Focus targets Apple Silicon (arm64); found $(uname -m)."
ok "macOS $(sw_vers -productVersion) on $(uname -m)"

step "Checking developer tools"
xcode-select -p >/dev/null 2>&1 || die "Xcode Command Line Tools missing. Run: xcode-select --install"
need clang++ "Install Xcode Command Line Tools: xcode-select --install"
need git "Install Xcode Command Line Tools: xcode-select --install"
need cmake "Install CMake >= 3.22: brew install cmake"
need ninja "Install Ninja: brew install ninja"
need curl "curl is required"
need shasum "shasum is required"
ok "clang $(clang++ --version | head -1 | sed 's/.*version //;s/ .*//'), cmake $(cmake --version | head -1 | awk '{print $3}'), ninja $(ninja --version)"

# ---------------------------------------------------------------- JUCE
JUCE_TAG="9.0.7"
JUCE_SHA="ae9ad0d7bc5f7a96d11c69b23c1560132aadb99a"
step "JUCE $JUCE_TAG"
if [[ -d "$TP/JUCE/.git" ]] && [[ "$(git -C "$TP/JUCE" rev-parse HEAD)" == "$JUCE_SHA" ]]; then
  ok "already at $JUCE_SHA"
else
  rm -rf "$TP/JUCE"
  git -c advice.detachedHead=false clone --quiet --depth 1 --branch "$JUCE_TAG" https://github.com/juce-framework/JUCE.git "$TP/JUCE"
  got="$(git -C "$TP/JUCE" rev-parse HEAD)"
  [[ "$got" == "$JUCE_SHA" ]] || die "JUCE tag $JUCE_TAG resolved to $got, expected $JUCE_SHA"
  ok "cloned $JUCE_SHA"
fi

# ---------------------------------------------------------------- ONNX Runtime
ORT_VER="1.32.0"
ORT_SHA256="8ddca23f532b9d4fbb279ba9b08dab6c0ac94fdc9aec2eb44a1db7049216c043"
ORT_DIR="$TP/onnxruntime-osx-arm64-$ORT_VER"
step "ONNX Runtime $ORT_VER"
if [[ -f "$ORT_DIR/lib/libonnxruntime.$ORT_VER.dylib" ]]; then
  ok "already present"
else
  tgz="$TP/onnxruntime-osx-arm64-$ORT_VER.tgz"
  fetch_verified "https://github.com/microsoft/onnxruntime/releases/download/v$ORT_VER/onnxruntime-osx-arm64-$ORT_VER.tgz" "$tgz" "$ORT_SHA256"
  tar -xzf "$tgz" -C "$TP"
  rm -f "$tgz"
  ok "extracted to $ORT_DIR"
fi
ln -sfn "onnxruntime-osx-arm64-$ORT_VER" "$TP/onnxruntime"

# ---------------------------------------------------------------- GoogleTest
GTEST_TAG="v1.18.0"
GTEST_SHA="063de7e9578f82b369302001269680b4b1553359"
step "GoogleTest $GTEST_TAG"
if [[ -d "$TP/googletest/.git" ]] && [[ "$(git -C "$TP/googletest" rev-parse HEAD)" == "$GTEST_SHA" ]]; then
  ok "already at $GTEST_SHA"
else
  rm -rf "$TP/googletest"
  git -c advice.detachedHead=false clone --quiet --depth 1 --branch "$GTEST_TAG" https://github.com/google/googletest.git "$TP/googletest"
  got="$(git -C "$TP/googletest" rev-parse HEAD)"
  [[ "$got" == "$GTEST_SHA" ]] || die "googletest $GTEST_TAG resolved to $got, expected $GTEST_SHA"
  ok "cloned $GTEST_SHA"
fi

# ---------------------------------------------------------------- Model
step "Production model"
"$ROOT/scripts/fetch_model.sh"

step "Bootstrap complete"
ok "Next: ./scripts/build.sh"
