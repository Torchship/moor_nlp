# Deploying moor_nlp on Torchship

The library runs inside the daemon, so the daemon container changes: it gets a new image, the nvidia runtime and one
more flag. The other moor containers stay as they are.

## 1. Build the image on the game host

```sh
git clone https://github.com/Torchship/moor_nlp.git && cd moor_nlp   # or git pull
deploy/build.sh                    # FROM moor:latest; tags moor-nlp:<commit> and moor-nlp:latest
```

`build.sh` stamps the library with `git describe` of the checkout (`-dirty` if it has uncommitted changes). It also
checks that every shared library resolves inside the image and that `moor-daemon` takes `--native-library`. The image
holds:

| path | what |
|---|---|
| `/opt/moor-nlp/lib/libmoor_nlp.so` | the library, GPU build (falls back to CPU) |
| `/opt/moor-nlp/lib/` | the ONNX Runtime CUDA provider, CUDA 12.4 runtime, cuBLAS, cuFFT and cuDNN 9.1 |
| `/opt/moor-nlp/compat/` | NVIDIA `cuda-compat-12-8`: the host driver (535) is CUDA 12.2, the provider needs 12.4+ |
| `/opt/moor-nlp/model/` | e5-small-v2 at its pinned revision, sha256-checked against `models/e5-small-v2/manifest.json` |

`LD_LIBRARY_PATH`, `MOOR_NLP_MODEL`, `MOOR_NLP_DEVICE=auto` and `NVIDIA_DRIVER_CAPABILITIES` are set in the image.

## 2. The stack (Portainer stack 13), `daemon` service only

```diff
   daemon:
-    image: moor:latest
+    image: moor-nlp:<commit>            # the tag build.sh printed; a commit tag says which build runs
+    pull_policy: never                  # built on the host, not in a registry
+    runtime: nvidia
     container_name: "torchship-daemon"
     environment:
       - RUST_BACKTRACE=1
       - HOME=/db
+      - NVIDIA_VISIBLE_DEVICES=all
     ...
     command: >
        ./moor-daemon /db/development.db
         ...
         --lexical-scopes false
+        --native-library /opt/moor-nlp/lib/libmoor_nlp.so
```

Use `runtime: nvidia` without `deploy.resources...devices` or `--gpus`. On this host `--gpus all` fails with
"AMD CDI spec not found"; Frigate runs the same way.

Recreate only the daemon, then restart the hosts so they drop their old RPC link:

```sh
docker run --rm -v /var/run/docker.sock:/var/run/docker.sock \
  -v /srv/portainer/data/compose/13:/data/compose/13:ro -w /data/compose/13 \
  docker:cli docker compose -p torchship -f /data/compose/13/docker-compose.yml \
  --env-file /data/compose/13/stack.env up -d --no-deps daemon
docker restart torchship-telnet-host torchship-web-host
```

`moor:latest` is mooR eb5b9f3, 10 commits past the 28e34c5 the daemon runs now. Those commits are compiler fixes and
"keep RPC threads alive after a panic", with no change to the native ABI. The library is pinned to 28e34c5's
`moor-native-verb`. The other containers keep their image until they are recreated.

If the library fails to load (missing file, ABI or glibc mismatch), the daemon refuses to start. A model or GPU
problem does not stop it: the model loads on a background thread after startup, and if it fails, the matcher stays
lexical.

## 3. In the game, once (as a wizard)

Bind the verbs, then make `:match` call the library with the MOO matcher as its fallback. The top-level README,
"Install in the game", has the code. After that:

```moo
;$intent_matcher:native_status()
```

| key | expect |
|---|---|
| `commit` | the tag in `image:` (the build you meant to load) |
| `gpu_build` | 1 |
| `matcher_rev` | `$intent_matcher.rev` (it read the live tables) |
| `semantic` | `state "ready"`, `provider "cuda"`, `model "e5-small-v2"`; `"loading"` for the first seconds |

`;$intent_matcher:run_probe()` should give the same score as before the switch.

## Rollback

Put `image: moor:latest` back, remove `runtime`, `NVIDIA_VISIBLE_DEVICES` and `--native-library`, and recreate the
daemon the same way. The MOO wrapper falls back to `:match_moo` when the native verb raises, so nothing in the
database needs undoing.
