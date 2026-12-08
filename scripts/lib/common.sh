# Shared helpers for Neural Focus scripts. Source, don't execute.
if [[ -t 1 ]]; then
  _B=$'\033[1m'; _G=$'\033[32m'; _R=$'\033[31m'; _Y=$'\033[33m'; _N=$'\033[0m'
else
  _B=""; _G=""; _R=""; _Y=""; _N=""
fi
step() { printf '%s==> %s%s\n' "$_B" "$*" "$_N"; }
ok()   { printf '  %s✓%s %s\n' "$_G" "$_N" "$*"; }
warn() { printf '  %s!%s %s\n' "$_Y" "$_N" "$*" >&2; }
die()  { printf '%serror:%s %s\n' "$_R" "$_N" "$*" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || die "'$1' not found. $2"; }

# fetch_verified URL DEST SHA256 — downloads to DEST and fails loudly on checksum mismatch.
fetch_verified() {
  local url="$1" dest="$2" want="$3" tmp
  tmp="$dest.part"
  curl -fL --retry 3 --silent --show-error -o "$tmp" "$url" || { rm -f "$tmp"; die "download failed: $url"; }
  local got
  got="$(shasum -a 256 "$tmp" | awk '{print $1}')"
  if [[ "$got" != "$want" ]]; then
    rm -f "$tmp"
    die "checksum mismatch for $url
    expected $want
    got      $got"
  fi
  mv "$tmp" "$dest"
  ok "verified $(basename "$dest") ($want)"
}

PLUGIN_NAME="Neural Focus"
PLUGIN_VERSION="1.0.0"
AU_TYPE="aufx"; AU_SUBTYPE="Nfoc"; AU_MANUFACTURER="Nfcs"
AU_INSTALL_DIR="$HOME/Library/Audio/Plug-Ins/Components"
