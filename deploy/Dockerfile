# The Torchship daemon image with moor_nlp: the mooR image plus the GPU library, the CUDA runtime it needs and the model.
# Build from the repo root with deploy/build.sh (it passes the commit stamp), or:
#   docker build -f deploy/Dockerfile --build-arg MOOR_NLP_COMMIT=$(git describe --always --dirty --abbrev=12 --exclude '*') \
#     --build-arg MOOR_NLP_COMMIT_DATE=$(git log -1 --format=%cI) -t moor-nlp:<commit> .
# The daemon then runs with `--native-library /opt/moor-nlp/lib/libmoor_nlp.so` and the nvidia runtime (deploy/README.md).
ARG MOOR_IMAGE=moor:latest

# 1. The library, built on bookworm so it needs no newer glibc than the mooR image (Debian 12, glibc 2.36).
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
RUN MOOR_NLP_COMMIT="$MOOR_NLP_COMMIT" MOOR_NLP_COMMIT_DATE="$MOOR_NLP_COMMIT_DATE" cargo build --release --locked -p moor-nlp --no-default-features --features gpu \
 && mkdir -p /out/lib \
 && cp -L target/release/libmoor_nlp.so target/release/libonnxruntime_providers_cuda.so \
          target/release/libonnxruntime_providers_shared.so /out/lib/
# the model at its pinned revision, every file checked against models/e5-small-v2/manifest.json
RUN scripts/fetch-model.sh models/e5-small-v2 \
 && mkdir -p /out/model \
 && cp models/e5-small-v2/model.onnx models/e5-small-v2/tokenizer.json models/e5-small-v2/config.json \
       models/e5-small-v2/manifest.json models/e5-small-v2/none_exemplars.txt /out/model/

# 2. The CUDA 12 runtime and cuDNN 9 the CUDA provider links against (the versions it was tested with on the A2),
#    and NVIDIA's forward-compatibility driver libraries: the host driver (535) is CUDA 12.2, the provider wants 12.4+.
FROM python:3.11-slim-bookworm AS cuda
RUN pip install --no-cache-dir --no-deps --target /w \
      nvidia-cuda-runtime-cu12==12.4.127 nvidia-cublas-cu12==12.4.5.8 \
      nvidia-cufft-cu12==11.2.1.3 nvidia-cudnn-cu12==9.1.0.70 \
 && mkdir -p /out/lib && cp -L /w/nvidia/*/lib/*.so* /out/lib/
ADD https://developer.download.nvidia.com/compute/cuda/repos/debian12/x86_64/cuda-compat-12-8_570.86.15-1_amd64.deb /tmp/compat.deb
RUN dpkg-deb -x /tmp/compat.deb /tmp/c && mkdir -p /out/compat && cp -a /tmp/c/usr/local/cuda-12.8/compat/. /out/compat/

# 3. The daemon image.
FROM ${MOOR_IMAGE}
ARG MOOR_NLP_COMMIT
COPY --from=cuda /out/lib/ /opt/moor-nlp/lib/
COPY --from=cuda /out/compat/ /opt/moor-nlp/compat/
COPY --from=lib /out/lib/ /opt/moor-nlp/lib/
COPY --from=lib /out/model/ /opt/moor-nlp/model/
ENV LD_LIBRARY_PATH=/opt/moor-nlp/compat:/opt/moor-nlp/lib \
    MOOR_NLP_MODEL=/opt/moor-nlp/model \
    MOOR_NLP_DEVICE=auto \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
LABEL org.opencontainers.image.source="https://github.com/Torchship/moor_nlp" \
      org.opencontainers.image.revision="${MOOR_NLP_COMMIT}"
