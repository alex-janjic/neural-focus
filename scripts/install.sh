#!/usr/bin/env bash
# Installs Neural Focus.component into ~/Library/Audio/Plug-Ins/Components (no admin rights).
# usage: ./scripts/install.sh [--build]   --build: bootstrap, build, test, install and validate
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/lib/common.sh"
if [[ "${1:-}" == "--build" ]]; then
  "$ROOT/scripts/bootstrap.sh"
  "$ROOT/scripts/build.sh" release
  "$ROOT/scripts/test.sh" --quick
fi
SRC="$ROOT/build/release/NeuralFocus_artefacts/Release/AU/$PLUGIN_NAME.component"
[[ -d "$SRC" ]] || die "no build found at $SRC; run ./scripts/build.sh (or ./scripts/install.sh --build)"
mkdir -p "$AU_INSTALL_DIR"
DEST="$AU_INSTALL_DIR/$PLUGIN_NAME.component"
step "Installing to $DEST"
# Copy to a temporary name then swap: a host that still has the old version loaded keeps its
# mapped (now unlinked) file instead of seeing it change underneath it.
TMP="$AU_INSTALL_DIR/.$PLUGIN_NAME.component.installing"
rm -rf "$TMP"
ditto "$SRC" "$TMP"
rm -rf "$DEST"
mv "$TMP" "$DEST"
codesign --verify --deep --strict "$DEST" || die "installed bundle failed signature verification"
ok "installed"
# Ask macOS to rescan Audio Units (the registrar restarts on demand; harmless if absent).
killall -9 AudioComponentRegistrar >/dev/null 2>&1 || true
auval -a 2>/dev/null | grep -q "$AU_TYPE $AU_SUBTYPE $AU_MANUFACTURER" && ok "registered: $AU_TYPE $AU_SUBTYPE $AU_MANUFACTURER" || warn "not yet listed by auval -a; it will appear after the next AU rescan"
if [[ "${1:-}" == "--build" ]]; then "$ROOT/scripts/validate.sh"; fi
if pgrep -fq "Elgato Wave Link" ; then
  warn "Elgato Wave Link is running: quit it completely and reopen it to load this version."
fi
ok "Next: open Wave Link → microphone channel → Effects → Add effect → Neural Focus → Neural Focus"
