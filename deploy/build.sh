#!/usr/bin/env bash
# Build the daemon image with moor_nlp, tagged with the commit it is built from.
#   usage: deploy/build.sh [base image]      (default moor:latest)
# Tags moor-nlp:<commit> and moor-nlp:latest, then checks that every library resolves inside the image.
set -euo pipefail
cd "$(dirname "$0")/.."
BASE="${1:-moor:latest}"
COMMIT=$(git describe --always --dirty --abbrev=12 --exclude '*')
DATE=$(git log -1 --format=%cI)
case "$COMMIT" in *-dirty) echo "warning: uncommitted changes; the image is stamped $COMMIT" >&2;; esac
docker build -f deploy/Dockerfile --build-arg MOOR_IMAGE="$BASE" --build-arg MOOR_NLP_COMMIT="$COMMIT" --build-arg MOOR_NLP_COMMIT_DATE="$DATE" \
  -t "moor-nlp:$COMMIT" -t moor-nlp:latest .
docker run --rm --entrypoint /bin/sh "moor-nlp:$COMMIT" -c '
  missing=$(for f in /opt/moor-nlp/lib/libmoor_nlp.so /opt/moor-nlp/lib/libonnxruntime_providers_cuda.so; do ldd "$f" | grep "not found"; done)
  [ -z "$missing" ] || { echo "$missing"; exit 1; }
  test -x ./moor-daemon && ./moor-daemon --help | grep -q -- --native-library
  echo "libraries resolve; moor-daemon takes --native-library"'
echo "built moor-nlp:$COMMIT"
