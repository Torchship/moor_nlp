# Deploying moor_nlp on Torchship

The mooR image stays as you build it (`docker build . -t moor:latest ...` in the moor checkout). moor_nlp is
built separately into a Docker volume. The daemon mounts that volume and loads the library from it with
`--native-library`.

## 1. Build into the volume (on the game host)

```sh
git clone https://github.com/Torchship/moor_nlp.git && cd moor_nlp     # later: git pull
deploy/build.sh --jobs 32
```

This builds the library with mooR's toolchain (`rust:1.98.1-bookworm`) and installs it into the volume
`torchship-moor-nlp`:

```
<volume>/current -> 0c0f95af7b71              the build the daemon loads at its next start
<volume>/0c0f95af7b71/COMMIT
                     lib/libmoor_nlp.so        the library (GPU build, falls back to CPU)
                     lib/...                   ONNX Runtime CUDA provider, CUDA 12.4, cuBLAS, cuFFT, cuDNN 9.1
                     compat/                   NVIDIA cuda-compat-12-8: the 535 driver is CUDA 12.2, the provider needs 12.4+
                     model/                    e5-small-v2 at its pinned revision, sha256-checked
```

Each build gets its own directory, and `current` switches over only once the copy is complete. A rebuild never
changes files the running daemon has open; the daemon loads the new build at its next start. The two builds before
the new one are kept for rollback (`--keep N`). The script then checks that every library resolves inside
`moor:latest` and that `moor-daemon` takes `--native-library`. It needs about 570 MB per build.

## 2. Compose (Portainer stack 13): the `daemon` service and the volume list

```diff
   daemon:
     image: moor:latest
+    runtime: nvidia
     container_name: "torchship-daemon"
     environment:
       - RUST_BACKTRACE=1
       - HOME=/db
+      - NVIDIA_VISIBLE_DEVICES=all
+      - NVIDIA_DRIVER_CAPABILITIES=compute,utility
+      - LD_LIBRARY_PATH=/opt/moor-nlp/current/compat:/opt/moor-nlp/current/lib
+      - MOOR_NLP_MODEL=/opt/moor-nlp/current/model
     ...
     volumes:
       - torchship-db:/db
       - torchship-ipc:/var/run/moor
       - torchship-config:/root/.config/moor
+      - torchship-moor-nlp:/opt/moor-nlp:ro
     command: >
        ./moor-daemon /db/development.db
         ...
         --lexical-scopes false
+        --native-library /opt/moor-nlp/current/lib/libmoor_nlp.so
 ...
 volumes:
   ...
+  torchship-moor-nlp:
+    external: true
```

`external: true` keeps the name `torchship-moor-nlp` as is; without it Compose would look for
`torchship_torchship-moor-nlp`. Use `runtime: nvidia` and no `--gpus`: on this host `--gpus all` fails with "AMD
CDI spec not found". Frigate runs the same way.

Recreate only the daemon (not Portainer's "Update the stack"), then restart the hosts so they drop the old RPC link:

```sh
docker run --rm -v /var/run/docker.sock:/var/run/docker.sock \
  -v /srv/portainer/data/compose/13:/data/compose/13:ro -w /data/compose/13 \
  docker:cli docker compose -p torchship -f /data/compose/13/docker-compose.yml \
  --env-file /data/compose/13/stack.env up -d --no-deps daemon
docker restart torchship-telnet-host torchship-web-host
```

If the library fails to load (missing file, ABI or glibc mismatch), the daemon refuses to start. A model or GPU
problem does not stop it: the model loads on a background thread after startup, and if it fails, the matcher stays
lexical.

## 3. In the game, once (as a wizard)

Bind `:match`, `:tokens` and `native_status` to the library. The code is in the top-level README, under
"Install in the game". Torchship has had this done since 2026-12-10, with the MOO pipeline verbs deleted. After that:

```moo
;$intent_matcher:native_status()
```

| key | expect |
|---|---|
| `commit` | what `build.sh` printed (`done: torchship-moor-nlp/current = …`) |
| `gpu_build` | 1 |
| `matcher_rev` | `$intent_matcher.rev` (it read the live tables) |
| `semantic` | `state "ready"`, `provider "cuda"`, `model "e5-small-v2"`; `"loading"` for the first seconds |

`;$intent_matcher:run_probe()` should give the same score as before the switch.

## Updating

`git pull && deploy/build.sh --jobs 32`, then `docker restart torchship-daemon torchship-telnet-host
torchship-web-host`. The compose file does not change again.

## Rollback

- **To an older build:** point the link back, then restart the daemon:
  `docker run --rm -v torchship-moor-nlp:/v alpine ln -sfn <commit> /v/current`
- **Off entirely:** first put the MOO matcher back from `ref/verbs.moo`: program the deleted verbs, and program
  `:match` and `:tokens`, which makes them MOO verbs again. Then remove the `--native-library` line and recreate
  the daemon. Without the library and without those verbs, NPCs understand no speech.
