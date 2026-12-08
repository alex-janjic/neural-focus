#!/usr/bin/env bash
# Downloads the public evaluation datasets (pinned by SHA-256 in benchmarks/datasets/raw_checksums.sha256).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/lib/common.sh"
RAW="$ROOT/benchmarks/datasets/raw"; mkdir -p "$RAW"
url_for() {
  case "$1" in
    clean_testset_wav.zip) echo "https://datashare.ed.ac.uk/bitstream/handle/10283/2791/clean_testset_wav.zip" ;;
    esc50.zip) echo "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip" ;;
    *_48k.zip) echo "https://zenodo.org/records/1227121/files/$1?download=1" ;;
    *) die "no URL for $1" ;;
  esac
}
while read -r sum path; do
  f="$(basename "$path")"
  if [[ -f "$RAW/$f" && "$(shasum -a 256 "$RAW/$f" | awk '{print $1}')" == "$sum" ]]; then ok "$f"; continue; fi
  fetch_verified "$(url_for "$f")" "$RAW/$f" "$sum"
done < "$ROOT/benchmarks/datasets/raw_checksums.sha256"
