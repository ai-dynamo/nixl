# Storage compression benchmark

This benchmark compares five in-process LMCache/NIXL storage paths:

- `vanilla`: direct CUDA-buffer-to-storage transfers
- `nvcomp`: nvCOMP lossless marshaling
- `kvtc`: GPU KVTC lossy marshaling
- `vanilla-posix`: direct pinned-DRAM-to-POSIX transfers
- `kvtc-posix`: CPU KVTC compression, POSIX storage, and GPU decompression
  into pinned DRAM

Every arm uses `LMCacheConnectorV1`. The first three use a CUDA NIXL buffer
and `GDS_MT`; the POSIX arms use LMCache's pinned CPU pool and `POSIX`. Their
configuration restricts stores and retrievals to `NixlStorageBackend`, so the
shared CPU pool cannot bypass POSIX as an L1 cache.

The workload is a deterministic random-ticket schedule of stateful
conversations. A client never has two turns in flight and its turns always run
in order. Each cell emits the ticket manifest, request-level streamed
TTFT/latency/ITL records, and `profile_export_aiperf.json`. After each context
length finishes, the runner also writes a Pareto summary and plot comparing all
selected modes:

- X: tokens/sec/client, defined as ``1000 / p90 corrected TPOT`` by default.
- Y: tokens/sec/GPU, defined as aggregate requested output-token throughput
  divided by the GPU count.

Both axes are maximized. Corrected TPOT excludes TTFT and uses the requested
output length from the deterministic workload manifest.

## Build

Use the NIXL repository root as the main build context. LMCache and the KVTC v2
repository are cloned from GitLab using the SSH agent forwarded to BuildKit.
The native source is built from the `kvtc_opt` directory in the KVTC repository:

```bash
cd /path/to/nixl

docker buildx build \
  --ssh default \
  --build-arg BASE_IMAGE=vllm/vllm-openai:v0.25.1 \
  --build-arg NIXL_CUDA_ARCH_LIST=90 \
  -f benchmark/storage_compression/Dockerfile \
  -t nixl-storage-compression:dev \
  --load .
```

LMCache is cloned from
`ssh://git@gitlab-master.nvidia.com:12051/nbu-sw-a-team/ai-inference/lmcachenixlservice.git`
at branch `nixl-op-ga`.

Load an SSH key authorized for both repositories into your agent before
building. BuildKit forwards the agent socket without copying the private key
into the image:

```bash
ssh-add ~/.ssh/gitlab

docker buildx build \
  --ssh default \
  -f benchmark/storage_compression/Dockerfile \
  -t nixl-storage-compression:dev \
  --load .
```

The LMCache repository URL and branch can be overridden with `LMCACHE_REPO`
and `LMCACHE_REF`. KVTC defaults to
`dl/llm-research/kvtc_v2.git` at
`kstaniszewsk/main_pre_release_26_12_14`; override it with `KVTC_REPO` and
`KVTC_REF`. The default LMCache `nixl-op-ga` branch contains the
operations-agent KVTC integration required by the `kvtc` arms.
`NIXL_CUDA_ARCH_LIST` defaults to `80,90`; restrict it to the target GPU
architecture to reduce build time.

## Run

Mount the target GDS filesystem, results directory, and KVTC calibration:

```bash
docker run --rm -it \
  --gpus '"device=0"' \
  --ipc=host \
  --cap-add SYS_ADMIN \
  --device /dev/nvidia-fs \
  -v /run/udev:/run/udev:ro \
  -v /mnt/gds/lmcache:/opt/lmcache_storage \
  -v "$PWD/results":/opt/results \
  -v /path/to/calibration:/opt/kvtc_calibration_data:ro \
  nixl-storage-compression:dev \
  ./run_benchmark.sh all
```

The default KVTC file is
`/opt/kvtc_calibration_data/kvtc_config.kvtc_opt.json`. It is checked only for
the KVTC arms.

Run one arm or inspect generated commands without starting vLLM:

```bash
./run_benchmark.sh vanilla
./run_benchmark.sh nvcomp
./run_benchmark.sh kvtc
./run_benchmark.sh vanilla-posix
./run_benchmark.sh kvtc-posix
./run_benchmark.sh gds
./run_benchmark.sh posix
./run_benchmark.sh all
./run_benchmark.sh all --dry-run
```

`gds` runs `vanilla`, `nvcomp`, and `kvtc`. `posix` runs `vanilla-posix` and
`kvtc-posix`, without nvCOMP. `all` runs all five arms.

Each context/concurrency cell starts a fresh vLLM process and clears the
storage directory, preventing deterministic requests from reusing artifacts
from a previous cell. Results are written under:

```text
/opt/results/<mode>/context_<tokens>/concurrency_<value>/
/opt/results/pareto/context_<tokens>/pareto.json
/opt/results/pareto/context_<tokens>/pareto.png
```

### Standalone storage overhead

Use the same image and GDS mount with `bench-raw-storage` in place of
`./run_benchmark.sh all`. No vLLM server, model, or KVTC calibration is needed:

```bash
docker run --rm \
  --gpus '"device=0"' \
  --ipc=host \
  --cap-add SYS_ADMIN \
  --device /dev/nvidia-fs \
  -v /run/udev:/run/udev:ro \
  -v /mnt/gds/lmcache:/opt/lmcache_storage \
  nixl-storage-compression:dev \
  bench-raw-storage --directory /opt/lmcache_storage \
    --backend GDS_MT POSIX --with-fake --iterations 10
```

This compares core NIXL, Operations `opXfer`, and FAKE noop on 40 × 30 MiB,
submitted as one 40-descriptor request or 40 separate requests posted
back-to-back. FAKE noop exercises the Operations storage path without running
codec copies or reconstructing data, so that arm is timing-only.

## Runtime overrides

Important environment variables and defaults:

- `MODEL=Qwen/Qwen3-8B`
- `STORAGE_PATH=/opt/lmcache_storage`
- `RESULTS_PATH=/opt/results`
- `NIXL_POOL_SIZE=0` (dynamic file storage)
- `NIXL_BUFFER_SIZE=8589934592` (bytes, GDS arms)
- `CPU_BUFFER_SIZE_GB=8` (pinned LMCache pool, POSIX arms)
- `CHUNK_SIZE=192`
- `KVTC_CONFIG_PATH=/opt/kvtc_calibration_data/kvtc_config.kvtc_opt.json`
- `KVTC_RANK_ID` (unset uses LMCache's worker-derived rank)
- `KVTC_BLOCK_SIZE` (unset uses `CHUNK_SIZE`)
- `KVTC_LAYOUT=layer_major` (`layer_major` or `token_major`)
- `CONTEXT_LENGTHS=8192` (comma-separated)
- `CONVERSATION_CLIENTS=12`, `CONVERSATION_TURNS=8`
- `INPUT_TOKENS_MIN=128`, `INPUT_TOKENS_MAX=512`
- `OUTPUT_TOKENS_MIN=128`, `OUTPUT_TOKENS_MAX=512`
- `CONCURRENCY=1,2,4,8` (comma-separated)
- `WARN_GDS_COMPAT=1` (print a warning if GDS_MT reports compatibility fallback)
- `GPU_MEMORY_UTILIZATION=0.8`
- `TENSOR_PARALLEL_SIZE=1`
- `GPU_COUNT=TENSOR_PARALLEL_SIZE`
- `TPOT_STAT=p90` (`avg`, `p50`, `p90`, `p95`, or `p99`)
- `MAX_MODEL_LEN` (unset is calculated from the largest possible conversation)

For example:

```bash
CONTEXT_LENGTHS=8192,16384 \
CONCURRENCY=1,8,16 \
CONVERSATION_CLIENTS=64 \
NIXL_BUFFER_SIZE=$((16 * 1024 * 1024 * 1024)) \
KVTC_RANK_ID=pp000_tp000 \
KVTC_BLOCK_SIZE=256 \
./run_benchmark.sh all
```

Additional vLLM arguments can be supplied with `VLLM_EXTRA_ARGS`. Set
`PORT`, `HEALTH_TIMEOUT`, `REQUEST_TIMEOUT`, or `RANDOM_SEED` as needed.

## GDS requirements

`GDS_MT` requires a working GPUDirect Storage installation and a compatible
filesystem/device. The container may need host-specific device nodes,
filesystem mounts, NVIDIA Container Toolkit settings, and a compatible
`/etc/cufile.json`. The benchmark prints a prominent warning when GDS_MT reports
a compatibility-mode fallback, but continues so integration tests can still
run on non-GDS storage.

On the development host used for this benchmark, GPU 1 cannot register NIXL's
256 MiB operations payload pool: it has only 256 MiB BAR1 and NVIDIA-FS
permits about 131 MiB pinned. GPU 0 has 128 GiB BAR1 and should therefore be
used to validate native GDS.

The host must expose the NVIDIA-FS character device to the container. If the
module is loaded but `/dev/nvidia-fs` is absent, repair the host's NVIDIA GDS
installation or create the device using the dynamically assigned major number:

```bash
major="$(awk '$2 == "nvidia-fs" { print $1 }' /proc/devices)"
sudo mknod -m 666 /dev/nvidia-fs c "${major}" 0
```

`/tmp/gds` on this development host is ext4 over LVM/device-mapper and fails a
strict cuFile file registration with `CU_FILE_IO_NOT_SUPPORTED`; it is not a
native-GDS target. Use a direct GDS-supported NVMe filesystem or a supported
network filesystem/RDMA mount at `/mnt/gds/lmcache`. Confirm the run by checking
that `vllm.log` contains no compatibility fallback and that NVIDIA-FS native
read/write counters increase.

The POSIX arms do not require GDS, `/dev/nvidia-fs`, or a GDS-supported
filesystem. They still require a CUDA GPU because KVTC CPU mode decompresses
on the GPU before copying the decoded page into LMCache's pinned DRAM pool.

## Lightweight checks

These checks do not need a GPU or model download:

```bash
python3 -m unittest discover -s tests -v
python3 -m compileall -q .
bash -n run_benchmark.sh
```

## GDS counters

`./run_benchmark.sh gds --counters` records cuFile user-space counters for every GDS cell
(`vanilla`, `nvcomp`, `kvtc`; POSIX cells are skipped). It sets `CUFILE_STATS_LEVEL=3` and a
copy of `cufile.json` with `profile.cufile_stats=3` for vLLM, then samples `gds_stats -p <pid>`
every `COUNTERS_INTERVAL` seconds (default 5) for each vLLM process that has `libcufile` mapped,
plus once more right before the server stops. Per cell it writes:

- `gds_stats_pid<pid>.txt`: the last complete `gds_stats` output of that process;
- `gds_counters.txt`: one line per GPU with `Read.posix`, `Read.unalign`, `Write.posix`,
  `Write.unalign` and the related `nvfs`, `p2pdma`, `dr`, `err`, `MiB`, `n` counters.

`Read.posix`/`Write.posix` count `cuFileRead`/`cuFileWrite` calls served through POSIX (compat
mode); a native-GDS run should show zero. `Read.unalign`/`Write.unalign` count calls with at least
one parameter that is not 4 KiB aligned.

Requirements: `gds_stats` from the `gds-tools-<cuda>` package matching the image's `libcufile`
(the Dockerfile installs it; override the path with `GDS_STATS_BIN`), and the benchmark must run
as the same user as vLLM so `gds_stats` can open the process's stats. The flag is a no-op with a
warning when the tool is missing.

