# syntax=docker/dockerfile:1.7
#
# Build from the NIXL repository root:
#   docker buildx build \
#     -f benchmark/storage_compression/Dockerfile \
#     -t nixl-storage-compression:dev .

# Keep the vLLM image pinned to the scheduler contract used by the LMCache branch.
ARG BASE_IMAGE=vllm/vllm-openai:v0.25.1

FROM ${BASE_IMAGE}

ARG DEBIAN_FRONTEND=noninteractive
ARG NVCOMP_VERSION=6.1.0.15
ARG NVCOMP_SHA256_CUDA12=bef703f5754162eee72e69ca88eecd75b5484688b75f9dc4f1120d8f785778ce
ARG NVCOMP_SHA256_CUDA13=6ae05e27ccab303fdb29009605a6ddf5abfc64be7fd95ae43c5e615bf69d3376
ARG NVCOMP_PREFIX=/opt/nvcomp
ARG RUST_VERSION=1.88.0
ARG NIXL_PREFIX=/opt/nixl
ARG KVTC_PREFIX=/opt/kvtc
ARG KVTC_REPO=ssh://git@gitlab-master.nvidia.com:12051/dl/llm-research/kvtc_v2.git
ARG KVTC_REF=kstaniszewsk/main_pre_release_26_12_14
ARG LMCACHE_REPO=ssh://git@gitlab-master.nvidia.com:12051/nbu-sw-a-team/ai-inference/lmcachenixlservice.git
ARG LMCACHE_REF=nixl-op-ga
ARG NIXL_CUDA_ARCH_LIST=80,90
ARG NPROC

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

RUN set -eux; \
    cuda_major="${CUDA_VERSION%%.*}"; \
    cuda_major_minor="$(cut -d. -f1,2 <<< "${CUDA_VERSION}" | tr . -)"; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        clang \
        cmake \
        curl \
        git \
        libaio-dev \
        libibverbs-dev \
        "libcufile-dev-${cuda_major_minor}" \
        "gds-tools-${cuda_major_minor}" \
        "libcudss1-dev-cuda-${cuda_major}" \
        "libcusolver-dev-${cuda_major_minor}" \
        "libcusparse-dev-${cuda_major_minor}" \
        libnuma-dev \
        libopenblas-dev \
        librdmacm-dev \
        liburing-dev \
        libzstd-dev \
        lsb-release \
        ninja-build \
        openssh-client \
        pkg-config \
        rapidjson-dev \
        rdma-core \
        wget \
        xz-utils \
        zlib1g-dev; \
    rm -rf /var/lib/apt/lists/*

# nvCOMP supplies the GPU lossless-compression backend used by NIXL operations.
RUN set -eux; \
    cuda_major="${CUDA_VERSION%%.*}"; \
    test "$(dpkg --print-architecture)" = amd64; \
    case "${cuda_major}" in \
      12) sha256="${NVCOMP_SHA256_CUDA12}" ;; \
      13) sha256="${NVCOMP_SHA256_CUDA13}" ;; \
      *) echo "Unsupported CUDA major for nvCOMP: ${cuda_major}" >&2; exit 1 ;; \
    esac; \
    archive="nvcomp-linux-x86_64-${NVCOMP_VERSION}_cuda${cuda_major}-archive"; \
    wget --tries=3 --waitretry=5 --no-verbose \
      "https://developer.download.nvidia.com/compute/nvcomp/redist/nvcomp/linux-x86_64/${archive}.tar.xz" \
      -O /tmp/nvcomp.tar.xz; \
    echo "${sha256}  /tmp/nvcomp.tar.xz" | sha256sum -c -; \
    install -d "${NVCOMP_PREFIX}"; \
    tar -xJf /tmp/nvcomp.tar.xz --strip-components=1 -C "${NVCOMP_PREFIX}"; \
    rm -f /tmp/nvcomp.tar.xz

# Use current Python packaging tools without replacing the PyTorch/CUDA stack
# already selected by the vLLM image.
COPY --from=ghcr.io/astral-sh/uv:0.9.17 /uv /usr/local/bin/uv
RUN uv pip install --system \
        matplotlib \
        meson \
        meson-python \
        patchelf \
        pybind11 \
        pyyaml \
        setuptools \
        wheel

# Clone the private integration sources using the SSH agent forwarded by
# BuildKit. Accept GitLab's host key before cloning.
WORKDIR /opt/src
RUN mkdir -p -m 0700 /root/.ssh \
    && ssh-keyscan -p 12051 gitlab-master.nvidia.com >> /root/.ssh/known_hosts
RUN --mount=type=ssh \
    git clone --depth 1 --branch "${LMCACHE_REF}" --single-branch \
      "${LMCACHE_REPO}" lmcachenixlservice \
    && git clone --depth 1 --branch "${KVTC_REF}" --single-branch \
      "${KVTC_REPO}" kvtc_v2

# Install KVTC GPU and CPU ABIs under one prefix understood by
# -Dkvtc_opt_path.
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --profile minimal --default-toolchain "${RUST_VERSION}"
ENV PATH=/root/.cargo/bin:${PATH}

WORKDIR /opt/src/kvtc_v2/kvtc_opt

RUN set -eux; \
    test -x "$(command -v nvcc)"; \
    cargo build --release -p kvtc_opt; \
    kernel_lib="$(find target/release/build -path '*/out/libkvtc_gpu_kernels.so' -print -quit)"; \
    gpu_libdir="${KVTC_PREFIX}/lib/x86_64-linux-gnu"; \
    test -n "${kernel_lib}"; \
    install -d "${KVTC_PREFIX}/include" "${gpu_libdir}"; \
    install -m 0644 include/kvtc_opt.h "${KVTC_PREFIX}/include/"; \
    install -m 0755 target/release/libkvtc_gpu.so "${gpu_libdir}/"; \
    install -m 0755 "${kernel_lib}" "${gpu_libdir}/"; \
    meson setup cpu/build-container cpu \
      --prefix="${KVTC_PREFIX}" \
      --libdir=lib \
      -Dtests=disabled; \
    meson compile -C cpu/build-container -j "${NPROC:-$(nproc)}"; \
    meson install -C cpu/build-container; \
    ldconfig

WORKDIR /workspace/nixl
COPY . /workspace/nixl

# Build the operations runtime and the storage/codec plugins used by both
# the LMCache benchmark and the standalone storage-overhead benchmark.
RUN meson setup build-storage-compression \
      --prefix="${NIXL_PREFIX}" \
      --buildtype=release \
      -Dbuild_nixl_operations=true \
      -Dbuild_tests=false \
      -Dbuild_examples=false \
      -Denable_plugins=POSIX,GDS,GDS_MT,NVCOMP,KVTC,FAKE \
      -Dnvcomp_path="${NVCOMP_PREFIX}" \
      -Dnixl_cuda_arch_list="${NIXL_CUDA_ARCH_LIST}" \
      -Dkvtc_opt_path="${KVTC_PREFIX}" \
    && meson compile -C build-storage-compression -j "${NPROC:-$(nproc)}" \
    && meson install -C build-storage-compression

ENV NIXL_PREFIX=${NIXL_PREFIX} \
    NIXL_PLUGIN_DIR=${NIXL_PREFIX}/lib/x86_64-linux-gnu/plugins \
    LD_LIBRARY_PATH=${NIXL_PREFIX}/lib/x86_64-linux-gnu:${NIXL_PREFIX}/lib/x86_64-linux-gnu/plugins:${NVCOMP_PREFIX}/lib:${KVTC_PREFIX}/lib/x86_64-linux-gnu:${KVTC_PREFIX}/lib \
    PYTHONPATH=${NIXL_PREFIX}/lib/python3/dist-packages \
    USER=nixlbench \
    LOGNAME=nixlbench

# The vLLM image carries released NIXL CUDA wheels. Their bundled shared
# libraries have the same SONAMEs as this source build and can be loaded first,
# producing undefined-symbol failures when the newer bindings are imported.
RUN uv pip uninstall --system nixl nixl-cu12 nixl-cu13 \
    && uv pip install --system --no-deps \
      build-storage-compression/src/bindings/python/nixl-meta/nixl-*.whl \
    && uv pip install --system --no-build-isolation /opt/src/lmcachenixlservice \
    && uv pip install --system --no-deps -e /workspace/nixl/benchmark/kvbench

# requests and transformers are supplied by the vLLM base image. Verify them
# rather than reinstalling and changing vLLM's resolved dependency set.
# Run the standalone benchmark at container runtime with a mounted filesystem.
RUN set -eux; \
    python3 -c "import vllm, lmcache, matplotlib, nixl, nixl._operations_api, requests, torch, transformers; print('CUDA:', torch.version.cuda, 'vLLM:', vllm.__version__)"; \
    python3 -m compileall -q /workspace/nixl/benchmark/storage_compression; \
    install -m 0755 benchmark/storage_compression/bench_raw_storage.py /usr/local/bin/bench-raw-storage; \
    bench-raw-storage --help >/dev/null; \
    test -f "${NIXL_PLUGIN_DIR}/libplugin_FAKE.so"; \
    nvcomp_plugin="$(find "${NIXL_PREFIX}" -name libplugin_NVCOMP.so -print -quit)"; \
    kvtc_plugin="$(find "${NIXL_PREFIX}" -name libplugin_KVTC.so -print -quit)"; \
    test -n "${nvcomp_plugin}"; \
    test -n "${kvtc_plugin}"

WORKDIR /workspace/nixl/benchmark/storage_compression
ENTRYPOINT []
CMD ["/bin/bash"]
