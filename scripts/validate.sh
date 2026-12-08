#!/usr/bin/env bash
# Validates the INSTALLED Audio Unit: discovery, auval, bundle contents, linkage, signing,
# and the native AudioToolbox host harness (processing, latency, state, instances, UI).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/lib/common.sh"
COMP="$AU_INSTALL_DIR/$PLUGIN_NAME.component"
RES="$ROOT/benchmarks/results"; mkdir -p "$RES"
[[ -d "$COMP" ]] || die "$COMP not installed; run ./scripts/install.sh"

step "Bundle contents"
BIN="$COMP/Contents/MacOS/$PLUGIN_NAME"
[[ -f "$BIN" ]] || die "missing binary"
[[ -f "$COMP/Contents/Resources/dpdfnet2_48khz_hr.nfm" ]] || die "model missing from bundle"
want="$(/usr/bin/plutil -extract production_model.converted_sha256 raw -o - "$ROOT/models/manifest.json")"
got="$(shasum -a 256 "$COMP/Contents/Resources/dpdfnet2_48khz_hr.nfm" | awk '{print $1}')"
[[ "$want" == "$got" ]] || die "bundled model checksum mismatch"
ok "model present and verified"
[[ "$(lipo -archs "$BIN")" == *arm64* ]] || die "binary is not arm64"
ok "architecture: $(lipo -archs "$BIN")"
if otool -L "$BIN" | tail -n +2 | awk '{print $1}' | grep -vE '^(/System/Library/|/usr/lib/)' ; then
  die "binary links non-system libraries (listed above)"
fi
ok "links only system frameworks/libraries"
codesign --verify --deep --strict "$COMP" && ok "code signature valid ($(codesign -dv "$COMP" 2>&1 | grep -E '^Signature|^Authority' | head -1 || echo ad-hoc))"
plid="$(/usr/bin/plutil -extract CFBundleIdentifier raw -o - "$COMP/Contents/Info.plist")"
[[ "$plid" == "com.neuralfocus.audio" ]] || die "unexpected bundle id $plid"
ok "bundle id $plid, version $(/usr/bin/plutil -extract CFBundleShortVersionString raw -o - "$COMP/Contents/Info.plist")"

step "Discovery (auval -a)"
auval -a 2>/dev/null | grep -q "$AU_TYPE $AU_SUBTYPE $AU_MANUFACTURER" || die "component not discovered by macOS"
ok "$(auval -a 2>/dev/null | grep "$AU_TYPE $AU_SUBTYPE $AU_MANUFACTURER")"

step "Apple validation (auval -strict -v $AU_TYPE $AU_SUBTYPE $AU_MANUFACTURER)"
auval -strict -v "$AU_TYPE" "$AU_SUBTYPE" "$AU_MANUFACTURER" > "$RES/auval.log" 2>&1 || { tail -40 "$RES/auval.log"; die "auval failed (log: $RES/auval.log)"; }
grep -q "AU VALIDATION SUCCEEDED" "$RES/auval.log" || die "auval did not succeed"
ok "AU VALIDATION SUCCEEDED (log: benchmarks/results/auval.log)"

step "Native host harness (nf_auhost)"
[[ -x "$ROOT/build/release/nf_auhost" ]] || "$ROOT/scripts/build.sh" release
"$ROOT/build/release/nf_auhost" --speech "$ROOT/tests/audio/ref_noisy_48k.wav" \
  --snapshot "$RES/ui_snapshot.png" --json "$RES/au_host_results.json" | tee "$RES/au_host.log" | grep -E "FAIL|PASSED|FAILED" || true
grep -q "ALL PASSED" "$RES/au_host.log" || die "host harness reported failures (log: $RES/au_host.log)"
ok "all host checks passed"
