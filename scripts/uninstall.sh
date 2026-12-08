#!/usr/bin/env bash
# Removes only files that belong to Neural Focus.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/lib/common.sh"
removed=0
for p in "$AU_INSTALL_DIR/$PLUGIN_NAME.component" "$AU_INSTALL_DIR/.$PLUGIN_NAME.component.installing" \
         "/Library/Audio/Plug-Ins/Components/$PLUGIN_NAME.component"; do
  if [[ -e "$p" ]]; then
    if [[ "$p" == /Library/* && ! -w "$(dirname "$p")" ]]; then
      warn "$p was installed system-wide by the .pkg; remove it with: sudo rm -rf \"$p\""
      continue
    fi
    rm -rf "$p"; ok "removed $p"; removed=1
  fi
done
pkgutil --pkgs 2>/dev/null | grep -q '^com.neuralfocus.audio.pkg$' && warn "installer receipt present; forget it with: sudo pkgutil --forget com.neuralfocus.audio.pkg"
killall -9 AudioComponentRegistrar >/dev/null 2>&1 || true
[[ $removed == 1 ]] && ok "Neural Focus uninstalled. Restart Wave Link / your host." || ok "Neural Focus was not installed for this user."
