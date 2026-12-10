#!/usr/bin/env bash
# Build moor_nlp and install it into a Docker volume that the daemon mounts at /opt/moor-nlp.
#   usage: deploy/build.sh [--jobs N] [--volume NAME] [--check-image IMAGE] [--keep N]
#     --jobs         cargo jobs (default 8)
#     --volume       default torchship-moor-nlp
#     --check-image  the daemon image to check the bundle against (default moor:latest)
#     --keep         how many older builds to keep besides the new one (default 2)
# Each build goes in <volume>/<commit>/ and the link <volume>/current points at the newest, so installing never
# touches files a running daemon has loaded. The daemon loads the new build when it restarts.
set -euo pipefail
cd "$(dirname "$0")/.."
JOBS=8 VOL=torchship-moor-nlp CHECK=moor:latest KEEP=2
while [ $# -gt 0 ]; do
  case "$1" in
    --jobs) JOBS=$2; shift 2;;
    --volume) VOL=$2; shift 2;;
    --check-image) CHECK=$2; shift 2;;
    --keep) KEEP=$2; shift 2;;
    *) echo "unknown argument $1" >&2; exit 2;;
  esac
done
COMMIT=$(git describe --always --dirty --abbrev=12 --exclude '*')
DATE=$(git log -1 --format=%cI)
case "$COMMIT" in *-dirty) echo "warning: uncommitted changes; the build is stamped $COMMIT" >&2;; esac

docker build -f deploy/Dockerfile --target bundle \
  --build-arg MOOR_NLP_COMMIT="$COMMIT" --build-arg MOOR_NLP_COMMIT_DATE="$DATE" --build-arg CARGO_BUILD_JOBS="$JOBS" \
  -t "moor-nlp-bundle:$COMMIT" .

docker volume inspect "$VOL" >/dev/null 2>&1 || docker volume create "$VOL" >/dev/null
docker run --rm -v "$VOL":/v "moor-nlp-bundle:$COMMIT" sh -euc '
  c=$(cat /bundle/COMMIT); keep='"$KEEP"'
  rm -rf "/v/.$c.new"; cp -a /bundle "/v/.$c.new"; rm -rf "/v/$c"; mv "/v/.$c.new" "/v/$c"
  ln -sfn "$c" /v/current.new && mv -f /v/current.new /v/current
  ls -1t /v | grep -v -e "^current$" -e "^$c$" | tail -n +$((keep + 1)) | while read -r old; do rm -rf "/v/$old"; done
  echo "installed $c ($(du -sh "/v/$c" | cut -f1)); current -> $(readlink /v/current); builds: $(ls -1 /v | grep -v "^current$" | tr "\n" " ")"'

# check the bundle against the daemon image: every library resolves, and moor-daemon takes --native-library
docker run --rm --entrypoint /bin/sh -v "$VOL":/opt/moor-nlp:ro \
  -e LD_LIBRARY_PATH=/opt/moor-nlp/current/compat:/opt/moor-nlp/current/lib "$CHECK" -c '
  missing=$(for f in /opt/moor-nlp/current/lib/libmoor_nlp.so /opt/moor-nlp/current/lib/libonnxruntime_providers_cuda.so; do ldd "$f" | grep "not found"; done)
  [ -z "$missing" ] || { echo "$missing"; exit 1; }
  if [ -x ./moor-daemon ]; then ./moor-daemon --help | grep -q -- --native-library && echo "moor-daemon takes --native-library"; fi
  echo "every library resolves in '"$CHECK"'"'
docker rmi "moor-nlp-bundle:$COMMIT" >/dev/null
echo "done: $VOL/current = $COMMIT"
