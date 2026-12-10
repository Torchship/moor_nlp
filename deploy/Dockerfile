# The moor_nlp bundle: the GPU library, the CUDA runtime it needs, NVIDIA's compat driver libraries and the model.
# Nothing here goes into the mooR image. deploy/build.sh builds this and copies /bundle into a Docker volume that
# the daemon mounts at /opt/moor-nlp (deploy/README.md).

# 1. The library, built on the same toolchain and Debian release as mooR's own image (rust:1.98.1-bookworm),
#    so it needs no newer glibc than the daemon has.
FROM rust:1.98.1-bookworm AS lib
ARG MOOR_NLP_COMMIT
ARG MOOR_NLP_COMMIT_DATE=""
RUN test -n "$MOOR_NLP_COMMIT" || { echo "pass --build-arg MOOR_NLP_COMMIT=<commit> (deploy/build.sh does)"; exit 1; }
RUN apt-get update && apt-get install -y --no-install-recommends python3 && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
COPY models ./models
COPY scripts ./scripts
ARG CARGO_BUILD_JOBS=8
RUN MOOR_NLP_COMMIT="$MOOR_NLP_COMMIT" MOOR_NLP_COMMIT_DATE="$MOOR_NLP_COMMIT_DATE" \
    cargo build --release --locked -j "$CARGO_BUILD_JOBS" -p moor-nlp --no-default-features --features gpu \
 && mkdir -p /out/lib \
 && cp -L target/release/libmoor_nlp.so target/release/libonnxruntime_providers_cuda.so \
          target/release/libonnxruntime_providers_shared.so /out/lib/
# the model at its pinned revision, every file checked against models/e5-small-v2/manifest.json
RUN scripts/fetch-model.sh models/e5-small-v2 \
 && mkdir -p /out/model \
 && cp models/e5-small-v2/model.onnx models/e5-small-v2/tokenizer.json models/e5-small-v2/config.json \
       models/e5-small-v2/manifest.json models/e5-small-v2/none_exemplars.txt /out/model/

# 2. The CUDA 12 runtime and cuDNN 9 the CUDA provider links against (the versions tested on the A2), and NVIDIA's
#    forward-compatibility driver libraries: the host driver (535) is CUDA 12.2, the provider wants 12.4+.
FROM python:3.11-slim-bookworm AS cuda
RUN pip install --no-cache-dir --no-deps --target /w \
      nvidia-cuda-runtime-cu12==12.4.127 nvidia-cublas-cu12==12.4.5.8 \
      nvidia-cufft-cu12==11.2.1.3 nvidia-cudnn-cu12==9.1.0.70 \
 && mkdir -p /out/lib && cp -L /w/nvidia/*/lib/*.so* /out/lib/
ADD https://developer.download.nvidia.com/compute/cuda/repos/debian12/x86_64/cuda-compat-12-8_570.86.15-1_amd64.deb /tmp/compat.deb
RUN dpkg-deb -x /tmp/compat.deb /tmp/c && mkdir -p /out/compat && cp -a /tmp/c/usr/local/cuda-12.8/compat/. /out/compat/

# 3. The bundle, laid out as it sits in the volume under /opt/moor-nlp/<commit>/.
FROM alpine:3 AS bundle
ARG MOOR_NLP_COMMIT
COPY --from=cuda /out/lib/ /bundle/lib/
COPY --from=cuda /out/compat/ /bundle/compat/
COPY --from=lib /out/lib/ /bundle/lib/
COPY --from=lib /out/model/ /bundle/model/
RUN echo "$MOOR_NLP_COMMIT" > /bundle/COMMIT
LABEL org.opencontainers.image.source="https://github.com/Torchship/moor_nlp" \
      org.opencontainers.image.revision="${MOOR_NLP_COMMIT}"
