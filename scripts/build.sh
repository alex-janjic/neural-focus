#!/usr/bin/env bash
# Builds Neural Focus. usage: ./scripts/build.sh [release|debug] (default release)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/lib/common.sh"
CONFIG="${1:-release}"
case "$CONFIG" in
  release) BT=Release ;;
  debug)   BT=Debug ;;
  *) die "unknown configuration '$CONFIG' (release|debug)" ;;
esac
[[ -d "$ROOT/third_party/JUCE" && -f "$ROOT/models/dpdfnet2_48khz_hr.nfm" ]] || die "dependencies missing; run ./scripts/bootstrap.sh"
BUILD="$ROOT/build/$CONFIG"
step "Configuring ($BT)"
cmake -S "$ROOT" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE="$BT" >/dev/null
step "Building"
cmake --build "$BUILD"
AU="$BUILD/NeuralFocus_artefacts/$BT/AU/$PLUGIN_NAME.component"
[[ -d "$AU" ]] || die "build did not produce $AU"
ok "built $AU"
