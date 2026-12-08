#!/usr/bin/env bash
# Produces dist/Neural-Focus-1.0.0-macOS-arm64.zip (the .component at the zip root, as Elgato's
# packaging guide requires) and dist/Neural-Focus-1.0.0-macOS-arm64.pkg.
#
# Signing: ad-hoc by default (local use). For public distribution set
#   NF_DEVELOPER_ID_APP="Developer ID Application: Name (TEAMID)"
#   NF_DEVELOPER_ID_INSTALLER="Developer ID Installer: Name (TEAMID)"
#   NF_NOTARY_PROFILE=<xcrun notarytool keychain profile>
# and the script signs with the hardened runtime + secure timestamp, notarizes and staples.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/lib/common.sh"
SRC="$ROOT/build/release/NeuralFocus_artefacts/Release/AU/$PLUGIN_NAME.component"
[[ -d "$SRC" ]] || "$ROOT/scripts/build.sh" release
DIST="$ROOT/dist"; STAGE="$DIST/stage"
NAME="Neural-Focus-$PLUGIN_VERSION-macOS-arm64"
rm -rf "$STAGE"; mkdir -p "$STAGE/root"
ditto --norsrc --noextattr --noacl "$SRC" "$STAGE/root/$PLUGIN_NAME.component"
xattr -cr "$STAGE/root"
export COPYFILE_DISABLE=1
COMP="$STAGE/root/$PLUGIN_NAME.component"

step "Signing"
if [[ -n "${NF_DEVELOPER_ID_APP:-}" ]]; then
  codesign --force --sign "$NF_DEVELOPER_ID_APP" --options runtime --timestamp "$COMP"
  ok "signed with $NF_DEVELOPER_ID_APP"
else
  codesign --force --sign - --options runtime --timestamp=none "$COMP"
  warn "ad-hoc signed (no Developer ID configured): fine for this Mac, not for public distribution"
fi
codesign --verify --deep --strict "$COMP"

step "Zip"
rm -f "$DIST/$NAME.zip"
(cd "$STAGE/root" && ditto -c -k --norsrc --noextattr --noacl --keepParent "$PLUGIN_NAME.component" "$DIST/$NAME.zip")
ok "$DIST/$NAME.zip ($(du -h "$DIST/$NAME.zip" | cut -f1))"

step "Installer package"
pkgbuild --root "$STAGE/root" --install-location "/Library/Audio/Plug-Ins/Components" \
  --identifier com.neuralfocus.audio.pkg --version "$PLUGIN_VERSION" "$STAGE/component.pkg" >/dev/null
cat > "$STAGE/distribution.xml" <<XML
<?xml version="1.0" encoding="utf-8"?>
<installer-gui-script minSpecVersion="2">
  <title>Neural Focus $PLUGIN_VERSION</title>
  <options customize="never" require-scripts="false" hostArchitectures="arm64"/>
  <volume-check><allowed-os-versions><os-version min="13.0"/></allowed-os-versions></volume-check>
  <license file="LICENSE.txt"/>
  <choices-outline><line choice="default"><line choice="com.neuralfocus.audio.pkg"/></line></choices-outline>
  <choice id="default"/>
  <choice id="com.neuralfocus.audio.pkg" visible="false"><pkg-ref id="com.neuralfocus.audio.pkg"/></choice>
  <pkg-ref id="com.neuralfocus.audio.pkg" version="$PLUGIN_VERSION" onConclusion="none">component.pkg</pkg-ref>
</installer-gui-script>
XML
mkdir -p "$STAGE/res"; cp "$ROOT/LICENSE" "$STAGE/res/LICENSE.txt"
PKGARGS=(--distribution "$STAGE/distribution.xml" --package-path "$STAGE" --resources "$STAGE/res")
[[ -n "${NF_DEVELOPER_ID_INSTALLER:-}" ]] && PKGARGS+=(--sign "$NF_DEVELOPER_ID_INSTALLER")
productbuild "${PKGARGS[@]}" "$DIST/$NAME.pkg" >/dev/null
ok "$DIST/$NAME.pkg ($(du -h "$DIST/$NAME.pkg" | cut -f1)) — installs to /Library/Audio/Plug-Ins/Components (admin)"

if [[ -n "${NF_NOTARY_PROFILE:-}" && -n "${NF_DEVELOPER_ID_INSTALLER:-}" ]]; then
  step "Notarization"
  xcrun notarytool submit "$DIST/$NAME.pkg" --keychain-profile "$NF_NOTARY_PROFILE" --wait
  xcrun stapler staple "$DIST/$NAME.pkg"
  ok "notarized and stapled"
else
  warn "not notarized (NF_NOTARY_PROFILE / Developer ID not configured)"
fi
(cd "$DIST" && shasum -a 256 "$NAME.zip" "$NAME.pkg" > "$NAME.sha256")
rm -rf "$STAGE"
ok "checksums: $DIST/$NAME.sha256"
