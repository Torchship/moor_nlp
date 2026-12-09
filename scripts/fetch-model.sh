#!/usr/bin/env bash
# Download the semantic-rescue embedding model at a pinned Hugging Face revision
# and verify every file against the sha256 in models/<name>/manifest.json.
#   usage: scripts/fetch-model.sh [model-dir]       (default: models/e5-small-v2)
#   env:   HF_ENDPOINT (default https://huggingface.co), HF_TOKEN (optional)
#          WITH_INT8=1 also fetch the optional int8 file listed under "optional_files"
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DIR="${1:-$ROOT/models/e5-small-v2}"
MAN="$DIR/manifest.json"
[ -f "$MAN" ] || { echo "no manifest at $MAN" >&2; exit 1; }
command -v python3 >/dev/null || { echo "python3 is needed to read the manifest" >&2; exit 1; }
EP="${HF_ENDPOINT:-https://huggingface.co}"
AUTH=(); [ -n "${HF_TOKEN:-}" ] && AUTH=(-H "Authorization: Bearer $HF_TOKEN")
# lines: <dest path> <remote path> <sha256>
LIST=$(python3 - "$MAN" "${WITH_INT8:-0}" <<'P'
import json, sys
m = json.load(open(sys.argv[1]))
fs = list(m["files"].items())
if sys.argv[2] == "1":
    fs += list(m.get("optional_files", {}).items())
print(m["hf_repo"], m["revision"])
for dest, f in fs:
    print(dest, f.get("remote", dest), f["sha256"])
P
)
read -r REPO REV <<<"$(head -1 <<<"$LIST")"
fail=0
while read -r dest remote sha; do
  out="$DIR/$dest"; mkdir -p "$(dirname "$out")"
  if [ -f "$out" ] && echo "$sha  $out" | sha256sum -c --status; then
    echo "ok (cached)  $dest"; continue
  fi
  url="$EP/$REPO/resolve/$REV/$remote"
  echo "fetch        $url"
  curl -fL --retry 3 -sS "${AUTH[@]}" -o "$out.part" "$url"
  if echo "$sha  $out.part" | sha256sum -c --status; then
    mv "$out.part" "$out"; echo "ok           $dest"
  else
    echo "SHA256 MISMATCH $dest (expected $sha, got $(sha256sum "$out.part" | cut -d' ' -f1))" >&2
    rm -f "$out.part"; fail=1
  fi
done < <(tail -n +2 <<<"$LIST")
exit $fail
