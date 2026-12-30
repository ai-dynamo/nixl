# NIXL Infinia Plugin

This backend provides high-performance object storage using DDN's Infinia storage system with C++20 coroutine-based async API.

## Dependencies

This backend requires the Infinia Async SDK libraries. The Infinia installation should include:

- **libred_async.so** - C++20 coroutine-based async API
- **Headers**: `<red_version.h>`, `<red/red_async.hpp>`, `<red/red_client_types.h>`, `<red/red_status.h>`

A C++20 compiler (GCC 10+ or Clang 14+) is required for coroutine support.

The plugin supports Infinia SDK 2.5 and later. SDK 2.6 and newer adds the
batch-execution-mode API (`rae_batch_execution_mode_t` and the mode-parameterized
`red_async::BatchTask::start`); the build probes `red_version.h` and defines
`HAVE_RED_ASYNC_2_6` to compile that code in only when the installed SDK provides
it. With SDK 2.5 the plugin builds on the 2.5 code path: batch requests always
run in `per_operation` mode and the `batch_execution_mode` option is ignored.

**libred_sdk.so** is the run-time library that `libred_async.so` depends on
(its `DT_NEEDED`). A shared plugin links only against `libred_async.so` and
defers `libred_sdk.so` resolution to run time, where it is loaded alongside it
from the SDK's `lib/` directory via the rpath or `LD_LIBRARY_PATH`; so a shared
build does not need `libred_sdk.so`. A **static** plugin, in contrast, must
resolve every `libred_async` relocation at link time, so it links `libred_sdk`
explicitly and the configure step fails with a clear error if it cannot be
found. The unit tests are the same story: they link `libred_async` directly and
are skipped when `libred_sdk.so` is absent (the batch-execution-mode tests
additionally require SDK 2.6 and are compiled out on 2.5).

### Build Configuration

```bash
# Configure with Infinia support
meson setup build -Dinfinia_path=/path/to/infinia/installation

# Build
cd build
ninja
```

The `infinia_path` should point to the Infinia installation directory containing `lib/` and `include/` subdirectories.

## Configuration

The Infinia backend supports configuration through:

- Backend parameter maps (`nixl_b_params_t`) a key–value map of strings, i.e., `params["cluster"] = "mycluster";`
- NIXL's common TOML configuration (via `NIXL_CONFIG_FILE` and `nixl::config`)
- Environment variables (`RED_*`)

### Backend Parameters

Backend parameters are passed as a key-value map (`nixl_b_params_t`) when creating the backend instance:

| Parameter | Description | Default | Required |
|-----------|-------------|---------|----------|
| `cluster` | Infinia cluster name | `cluster1` | No |
| `tenant` | Tenant name | `red` | No |
| `subtenant` | Subtenant name | `red` | No |
| `dataset` | Dataset/bucket name | `nixl` | No |
| `sthreads` | Number of service threads | `8` | No |
| `num_buffers` | Number of buffers for operations | `512` | No |
| `num_ring_entries` | Number of ring buffer entries | `512` | No |
| `coremasks` | CPU core affinity mask (hexadecimal) | `0x2` | No |
| `use_dmabuf` | Use DMA-BUF RDMA data transfer | `true` | No |
| `key_metadata` | OBJ keys (`metaInfo`) contain metadata information, handled by the Infinia client library. Needs Infinia SDK 2.6 or above | `false` | No |
| `key_format` | Where the model and the cache salt are in a key, for example `<model>/<cache_salt>/<*>`. Only with `tenants`; empty leaves the choice to the Infinia client library | (empty) | No |
| `tenants` | Tenants and subtenants to serve in multi-tenant mode, see [Multi-Tenant Mode](#multi-tenant-mode). Needs Infinia SDK 2.6 or above | (empty: single tenant) | No |
| `max_retries` | Maximum retries for failed operations | (library default) | No |
| `batch_size` | Async operations per batch | (library default) | No |
| `batch_execution_mode` | RED BatchTask execution mode: `per_operation` or `cache_batch` | `per_operation` | No |

### Environment Variables

The following environment variables are supported:

| Variable | Description | Example |
|----------|-------------|---------|
| `RED_CLUSTER` | Infinia cluster name | `mycluster` |
| `RED_TENANT` | Tenant name (can include subtenant as `tenant/subtenant`) | `mytenant/mysubtenant` |
| `RED_DATASET` | Dataset name | `mydataset` |

### Configuration Priority

Configuration precedence is slightly different for connection settings vs. tuning knobs.

**Cluster / tenant / dataset (`cluster`, `tenant`, `subtenant`, `dataset`)**

1. **Environment / NIXL TOML**: `RED_CLUSTER`, `RED_TENANT`, `RED_DATASET`
   - If the environment variable is set, it wins.
   - Otherwise, NIXL looks for the same key in the active TOML config
     (e.g., `RED_CLUSTER` in `infinia_example.conf`).
2. **Backend Parameters**: Values passed directly in the backend parameter map.
3. **Built-in Defaults**: `cluster1` / `red` / `red` / `red`.

**Tuning knobs (`sthreads`, `num_buffers`, `num_ring_entries`, `coremasks`, `use_dmabuf`, `key_metadata`)**

1. **Backend Parameters**: Highest priority for these knobs. An explicit backend
   parameter wins even when its value equals the compiled default
   (e.g. `params["sthreads"] = "8"` is not overwritten by TOML).
2. **NIXL TOML**: Applied only if that knob was **not** set via backend parameters.
   - Start with a compiled default (e.g. `sthreads = 8`).
   - If you set a backend parameter, TOML is skipped for that knob.
   - Otherwise, if TOML has `infinia.sthreads = 16`, then `sthreads = 16`.
3. **Built-in Defaults**: As listed in the table above.

**Retry/batching (`max_retries`, `batch_size`)**

1. **Backend Parameters**: Highest priority (e.g. `params["max_retries"] = "5"`).
   An explicit backend parameter wins even when its value equals the library default.
2. **NIXL TOML**: Applied only if that knob was **not** set via backend parameters:
   - `infinia.max_retries` overrides `red_async::RED_ASYNC_DEFAULT_MAX_RETRIES`.
   - `infinia.batch_size` overrides `red_async::RED_ASYNC_DEFAULT_BATCH_SIZE`.
3. **Library Defaults**: `red_async::RED_ASYNC_DEFAULT_MAX_RETRIES` and
   `red_async::RED_ASYNC_DEFAULT_BATCH_SIZE`.

### Batch Execution Mode

`batch_execution_mode` selects how RED cache operations are submitted:
`per_operation` preserves one request per operation, while `cache_batch` submits
supported operations through the native cache-batch API. The default is
`per_operation`.

This option requires Infinia SDK 2.6+ (`HAVE_RED_ASYNC_2_6`). On a 2.5 SDK the
option is ignored and all batch requests run in `per_operation` mode.

The precedence is:

1. Per-request override: set `nixl_opt_args_t::customParam` to `per_operation`
   or `cache_batch` when creating a transfer request. This does not affect
   `queryMem()`.
2. Backend parameter: set `params["batch_execution_mode"]` when creating the
   INFINIA backend.
3. Environment variable `infinia.batch_execution_mode`, if supplied (for example,
   via `env 'infinia.batch_execution_mode=cache_batch' your-command`).
4. NIXL TOML: set `infinia.batch_execution_mode` in the active config file.
5. Built-in default: `per_operation`.

Mode names are case-insensitive and accept hyphens in place of underscores.
Only the effective value is validated; overridden lower-priority values are not
read. Invalid effective backend/environment/TOML values fail backend
initialization; an invalid per-request value returns `NIXL_ERR_INVALID_PARAM`.
The selected mode is retained when a prepared transfer request is posted again.

`cache_batch` supports the RED cache operations `PUT`, `GET`, `ERASE`, and `HEAD`;
the plugin uses `PUT`/`GET` for transfers and `HEAD` for `queryMem()`. There is no
automatic fallback from `cache_batch` to `per_operation`. Unsupported operations
are rejected by `BatchTask`; a failed HEAD batch is handled as cache misses.

Infinia reserves the entire `customParam` string for the per-request mode; it
cannot be combined with another backend-specific option in the same string.
`infinia_example.conf` is a NIXL TOML configuration example and includes the
native-batch settings.

### Multi-Tenant Mode

`tenants` lets one plugin instance serve several tenants and subtenants. It is a
list of `tenant/subtenant` entries separated by `;`. An entry may be followed by
`:` and its datasets separated by `,`:

```cpp
nixl_b_params_t params = {{"cluster", "mycluster"},
                          {"tenants", "tenant1/sub1:ds1;tenant2/sub2:ds2,ds3"}};
agent.createBackend("INFINIA", params);
```

A non-empty `tenants` turns multi-tenant mode on. Without it the plugin runs in
single-tenant mode exactly as before.

- `tenants` cannot be combined with `tenant`, `subtenant` or `dataset`. Giving
  both fails start-up with an invalid-config error. The plugin does not check the
  value itself: the Infinia client library does, and a malformed list fails
  start-up. A tenant, subtenant or dataset from `RED_TENANT`, `RED_DATASET` or the
  TOML file is ignored with a warning when `tenants` is set.
- `key_format` is passed to the Infinia client library as given, which checks it.
  Giving it without `tenants` fails start-up.
- Each subtenant is listed once. A subtenant without a dataset list uses the
  dataset from its own client configuration.
- The plugin passes the keys of every request on unchanged and the Infinia client
  library picks the tenant, subtenant and dataset of each key. A key that belongs
  to none of the listed subtenants fails; it never falls back to another one.
- Each listed subtenant needs its own client configuration, which the Infinia client
  library looks up itself. Existing single-tenant setups are not found
  automatically. Run `redcli client setup --copy-to-multitenant` once per
  tenant/subtenant to add one; the existing certificate is reused in place.
- `sthreads`, `coremasks`, `num_buffers` and `num_ring_entries` size one pool that
  all listed tenants share.
- Multi-tenant mode needs Infinia SDK 2.6 or above. With an older SDK a `tenants`
  setting fails start-up.

### Failure Behavior

Storage-operation failures are handled to keep inference available during an
Infinia node or network failure. Failed cache queries are reported as misses;
failed reads return `NIXL_ERR_NOT_FOUND` so callers can recompute missing data;
failed cache writes return `NIXL_SUCCESS` because cache population is optional.
These fallbacks apply to failed transfer submission and completion as well as
individual query operations. Backend initialization and invalid-parameter errors
remain errors.

### Configuration Examples

#### Minimal Configuration

```cpp
nixl_b_params_t params = {{"cluster", "mycluster"}, {"dataset", "mydataset"}};
agent.createBackend("INFINIA", params);
```

#### Environment Variable Configuration

```bash
export RED_CLUSTER=mycluster
export RED_TENANT=mytenant/mysubtenant
export RED_DATASET=mydataset
```

```cpp
agent.createBackend("INFINIA", {});
```

#### NIXL TOML configuration (common config)

NIXL also provides a common TOML-based configuration system. The INFINIA
backend uses this to read `RED_*` connection settings and the `[infinia]`
tuning table.

To use it, point `NIXL_CONFIG_FILE` at the example (or a copy of it):

```bash
export NIXL_CONFIG_FILE=/path/to/src/plugins/infinia/infinia_example.conf
```

The plugin does not accept a configuration file path as a backend parameter.
Tools such as `nixlbench` pick up the file through `NIXL_CONFIG_FILE`; nixlbench
also accepts `--infinia_config_file /path/to/config.toml`.
`infinia_nixl_test` also accepts the path directly:

- `infinia_nixl_test -F /path/to/src/plugins/infinia/infinia_example.conf [...options...]`

The example `infinia_example.conf` shows how to set:

- `RED_CLUSTER`, `RED_TENANT`, `RED_DATASET` (fixed after shared configuration resolution)
- `[infinia].sthreads`, `num_buffers`, `num_ring_entries`, `coremasks`, `use_dmabuf`, `key_metadata`, `max_retries`, `batch_size`, `batch_execution_mode` (tuning and execution settings)

Backend parameters may override the `[infinia]` tuning settings (`sthreads`, `num_buffers`,
`num_ring_entries`, `coremasks`, `use_dmabuf`, `key_metadata`, `max_retries`, `batch_size`), while
`RED_CLUSTER`, `RED_TENANT`, and `RED_DATASET` remain fixed after shared configuration
resolution and cannot be overridden by backend parameters.

When debug logging is enabled, the INFINIA backend emits a single line during
initialization starting with `INFINIA effective config:`. This log line
prints the final resolved values for cluster, tenant, dataset, tuning knobs,
and batching after applying environment variables, NIXL TOML config, and
backend parameters. It is the easiest way to verify that your configuration is
being interpreted as expected.

## Transfer Operations

The Infinia backend supports read and write operations between local memory and Infinia storage. Key aspects:

### Supported Memory Types

- **DRAM_SEG**: Host memory (CPU RAM) - pre-registered for zero-copy transfers
- **VRAM_SEG**: Device memory (GPU VRAM) - requires CUDA or ROCm/HIP (via `-Drocm_path=<prefix>`), pre-registered for zero-copy transfers
- **OBJ_SEG**: Object storage (no physical memory backing)

### Device ID to Object Key Mapping

- Each object in Infinia storage is identified by a unique key
- The backend maintains a mapping between device IDs (`devId`) and object keys
- When registering OBJ_SEG memory:
  - If `metaInfo` is provided in the blob descriptor, it is used as the object key
  - Otherwise, the device ID is converted to a string and used as the object key
  - The plugin always passes `metaInfo` unchanged as the key. The `key_metadata` setting says
    whether the key contains metadata information that the Infinia client library handles:
    - With `key_metadata` false (the default), the key is used as given as the object name
    - With `key_metadata` true, the key may contain metadata information. The Infinia client
      library consumes it, and it is not part of the object name. The rest of the key is the
      object name, which should be text
    - Invalid metadata information fails that operation in `PER_OPERATION` mode, or the whole
      batch in `CACHE_BATCH` mode
    - Needs Infinia SDK 2.6 or above
  - With `key_metadata` true, pass the key byte for byte, because the metadata information is
    binary and can contain any byte value, including NUL:
    - Python: pass `metaInfo` as `bytes`, not `str`, because a `str` is re-encoded as UTF-8.
      `metaInfo` comes back from NIXL as `bytes`, so compare keys as `bytes`
    - C++: build the key with `std::string(ptr, len)`, never from a C string
  - Logs show keys with non-printable bytes escaped, followed by the key length
- This mapping is used during transfer operations to locate the correct Infinia storage object

### Memory Registration

- **VRAM_SEG**: GPU memory is pre-registered via DMA-BUF (`red_config_t::register_user_dmabuf()`) when `use_dmabuf` is enabled and the buffer is page-aligned; otherwise it falls back to `red_config_t::register_user_memory()`
- **DRAM_SEG**: Memory is registered with Infinia using `red_config_t::register_user_memory()` to obtain a handle for zero-copy transfers
- **OBJ_SEG**: No physical memory registration; only creates devId-to-key mapping
- Transfer buffers must be fully contained within registered memory regions

### Asynchronous Operations

- All transfer operations are asynchronous using C++20 coroutines
- The backend uses `red_async::BatchTask` for parallel batch execution
- Operations are executed in the background with automatic polling
- Transfer handles can be prepared once and posted multiple times for efficient repeated operations
- The `checkXfer` function polls for operation completion (non-blocking)
- Request handles must be released using `releaseReqH` after operations complete
