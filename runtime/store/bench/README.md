# NIXL Store benchmark

Measures the latency of single operations and the bandwidth of runs of them, through
`NSConnector`. It needs two nodes:

- the **target** runs the Manager and an NSClient that stores the data;
- the **initiator** runs an NSClient without storage and the benchmark, so all
  data goes over the network to the target.

## What it measures

Every iteration of a test stores the keys, runs the tested operation on every
key, and clears the keys. Only the tested operation is timed.

| Test | Untimed before | Timed | Untimed after |
| --- | --- | --- | --- |
| `put` | - | put | clear |
| `upsert` | put | upsert | clear |
| `get` | put | get | clear |
| `clear` | put | clear | - |
| `size-query` | put | size query | clear |

The first `--warmup` iterations of each test are not counted. With `--threads N`,
N threads share one connector and run the operations of an iteration at the
same time. Each operation is a blocking call that returns when the operation is
complete.

Each test prints one line:

```
test=Put threads=1 keys=64 value_size=4096 iterations=1000 latency_us_mean=... latency_us_p50=... latency_us_p99=... latency_us_max=... ops_per_s=... bandwidth_mib_per_s=...
```

- Latency is the time of one call, over every operation of the measured
  iterations.
- `ops_per_s` and bandwidth use the time of whole iterations, so they include the
  start and end of each one. Use many more keys than `--threads`.
- Bandwidth is shown for put, upsert and get only, and counts the value bytes.

## Running

Build the release binaries once, on a file system both nodes see:

```
cargo build --release --locked
```

Start the target, and wait for `target ready`:

```
bench/target.sh --value-size 65536 --keys 256
```

Run the initiator with the same options:

```
bench/initiator.sh --target <target-ip> --value-size 65536 --keys 256 --threads 8 --test put
```

Options (both scripts accept all of them and ignore those that do not apply):

| Option | Default | Meaning |
| --- | --- | --- |
| `--target IP` | - | Address of the target; required for the initiator. An IP, not a host name. |
| `--port N` | 50051 | Manager port. |
| `--value-size N` | 4096 | Bytes of every value. |
| `--keys N` | 64 | Keys, and so operations, in one iteration. |
| `--threads N` | 1 | Concurrent operations, at most 64: the connector's active-call limit. |
| `--warmup N` | 100 | Iterations that are not counted. |
| `--iterations N` | 1000 | Measured iterations. |
| `--test NAME` | all | `put`, `upsert`, `get`, `clear` or `size-query`. |

`--value-size` and `--keys` must be the same on both sides: the target
sizes its storage from them. `BIN_DIR` names the binaries (default
`target/release`) and `LOG_DIR` the directory for logs and the generated
NSClient config files (default: a new temporary directory). `WAIT_SECONDS` is how
long the scripts wait for a process to become ready (default 120).

## Notes

- A run starts by clearing its keys, in case an earlier run stopped before it
  could.
- Slots hold a power of two of at least 64 bytes, so a value size that is not a
  power of two uses more memory than its size. Bandwidth counts the real size.
- The target's storage holds four times the keys. An upsert needs the old and
  the new value of a key for a moment, and cleared slots are freed shortly after
  the clear completes.
- The scripts do not set UCX devices or CPU pinning. Set them in the environment
  of both scripts if you need them.

## RPC benchmark

`rpc_bench` runs the Manager and NSClient RPC endpoints over loopback TCP on one
Linux host. The Manager worker returns a fixed answer to each `SizeQuery`.
The benchmark reuses a bounded window of RPC credits per client and checks
each reply. This isolates the transport and its queue handoffs from the store's
business logic, IPC, and NIXL data transfers.

```sh
cargo build --release --locked -p nixl-store-nsclient \
    --example rpc_bench --features nixl-sys/stub-api
target/release/examples/rpc_bench --clients 1 --depth 64
target/release/examples/rpc_bench --clients 4 --depth 32
```

`--requests` and `--warmup` set the measured and warm-up counts per client.
All clients finish warm-up before one shared gate starts the timed run.
The output reports aggregate completed RPCs per second and p50 and p99 latency
from submission to dequeue from the NSClient response queue. Sweep `--depth`
and `--clients` to compare one busy socket with several busy sockets.
`--request-queues` controls the number of Manager business workers. Each
connection maps to one queue by client ID, so the distribution can vary across
runs. `registrations_per_queue` reports the counts in queue index order as a
comma-separated list. `--send-batch-frames` and `--receive-batch-frames` set
the respective caps on both endpoints.
`--timeout-secs` (default 120) bounds the whole run, from setup to shutdown.
If it expires, the benchmark exits with status 1.
