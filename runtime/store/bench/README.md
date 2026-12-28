# NIXL Store benchmark

Measures call latency, item throughput, and bandwidth through the scalar and
batch `NSConnector` APIs. It needs two nodes:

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
up to N threads share one connector, with one active call per worker. By
default each call handles one key. With `--batch-size N`, workers share batches
of up to N keys. Only the last batch can be shorter. The flag selects the
`*_many` API even with `--batch-size 1` and applies to the selected test and its
warmup. Untimed setup and cleanup always use the scalar API. The connector
accepts up to 4,096 items in one call with its default options.

Each test prints one line:

```
test=Put threads=1 keys=64 value_size=4096 iterations=1000 batch_size=scalar calls=64000 latency_us_mean=... latency_us_p50=... latency_us_p99=... latency_us_max=... calls_per_s=... ops_per_s=... bandwidth_mib_per_s=...
```

- Each latency sample covers one public call, including the completion of every
  item in a batch. Percentiles use the nearest-rank method.
- `calls_per_s`, `ops_per_s` (completed items per second), and bandwidth use the
  wall time of the tested phase across all workers. Use more calls than workers
  for sustained throughput measurements.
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

To measure one 1,024-item `get_many` call per iteration:

```sh
bench/target.sh --keys 1024
bench/initiator.sh --target <target-ip> --keys 1024 --batch-size 1024 --test get
```

Options (both scripts accept all of them and ignore those that do not apply):

| Option | Default | Meaning |
| --- | --- | --- |
| `--target IP` | - | Address of the target; required for the initiator. An IP, not a host name. |
| `--port N` | 50051 | Manager port. |
| `--value-size N` | 4096 | Bytes of every value. |
| `--keys N` | 64 | Keys in one iteration. |
| `--threads N` | 1 | Concurrent calls, up to the connector's limit of 64. |
| `--batch-size N` | scalar | Maximum keys in each timed call. |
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
- Restart the target between initiator runs. The Manager currently stops
  when a registered NSClient disconnects at the end of a run.
- Slots hold a power of two of at least 64 bytes, so a value size that is not a
  power of two uses more memory than its size. Bandwidth counts the real size.
- The target's storage holds four times the keys. An upsert needs the old and
  the new value of a key for a moment, and cleared slots are freed shortly after
  the clear completes.
- In batch mode the initiator sizes staging for up to 64 live connector records,
  bounded by the key count, with at least one slot per worker for scalar setup.
  When running the binary directly, configure the local NSClient's staging
  for the expected number of live items.
- The scripts do not set UCX devices or CPU pinning. Set them in the environment
  of both scripts if you need them.

## RPC benchmark

`rpc_bench` runs the Manager and NSClient RPC endpoints over loopback TCP on one
Linux host. The stub handlers answer `SizeQuery` and `InstallReadFence`.
The benchmark reuses a bounded window of RPC credits per client and checks
each reply. This isolates the transport and its queue handoffs from the store's
business logic, IPC, and NIXL data transfers.

```sh
cargo build --release --locked -p nixl-store-bench \
    --example rpc_bench --features nixl-sys/stub-api
target/release/examples/rpc_bench --clients 1 --depth 64
target/release/examples/rpc_bench --clients 4 --depth 32
target/release/examples/rpc_bench --clients 4 --depth 32 --rate 50000 --duration-secs 5
target/release/examples/rpc_bench --mode bidirectional --clients 4 --depth 32 --duration-secs 5
target/release/examples/rpc_bench --mode bidirectional --clients 4 --depth 32 --duration-secs 5 --manager-in-flight 8
target/release/examples/rpc_bench --mode reply-bypass --clients 4 --depth 32 --blocked-requests 32
target/release/examples/rpc_bench --mode nsclient-reply-bypass --clients 4 --depth 32 --blocked-requests 32
```

`--warmup` sets the warm-up count per client in each active direction. A shared
gate starts the timed run when all request drivers are ready. Sweep `--depth`
and `--clients` to compare one busy socket with several busy sockets. The
benchmark reports p50, p99, p99.9 (`p999_us`), and maximum (`max_us`) latency
from request submission to reply dequeue by default.

- `unidirectional` is the default. Each NSClient sends `--requests` size
  queries during the run. With `--rate`, the benchmark schedules that many size
  queries per second **across all clients** for `--duration-secs`, assigning
  arrivals round-robin independently of replies. Each client may hold up to
  `--depth` arrivals waiting for credit in addition to its outstanding RPCs.
  Arrivals that overflow this backlog or are still unsubmitted at the deadline
  count as missed. Submitted requests are drained. The result adds
  `offered_rpc_per_s`, `offered`, `missed`, and `missed_fraction` (missed
  divided by offered). The total offered equals `completed + drained + missed`,
  and `rpc_per_s` counts only replies the pacing thread dequeues within the
  window. Latency runs from scheduled arrival to that dequeue, when the credit
  becomes reusable. It includes pacing wake-up delays, credit waits, and the
  per-client reply handoff. `latency_scope=replies` means the percentiles and
  maximum cover completed and drained replies. Missed arrivals are accounted
  for in the miss fraction. When every arrival misses, latency fields read
  `NaN`. Rate mode attempts to reserve sample space for each client's share of
  arrivals before timing. The reply handoff can affect saturation, so compare
  both latency and misses at the same offered rate.
- `bidirectional` also runs a Manager request pipeline on each connection.
  `--manager-in-flight` defaults to `--depth`. A lower limit leaves Manager
  requests queued when the wire window is full while preserving the credit
  depth and NSClient request queue capacity.
  Both directions submit for `--duration-secs` and then drain their outstanding
  requests. Each direction reports one line of results. Throughput counts replies
  dequeued during the common window, and the percentiles include the drained
  replies. If either direction has no samples, the benchmark reports an error
  and exits with status 1. The benchmark stores one latency sample per reply,
  so longer runs use more memory.
- `reply-bypass` sends `--requests` size queries per client while one Manager
  request occupies its only in-flight slot on each connection. The benchmark
  prequeues `--blocked-requests` more Manager requests per connection. It
  verifies that size-query replies arrive before the held requests complete
  and drains and validates the Manager backlog after timing. The backlog stays
  fixed during timing, so this mode exercises scanning past blocked requests.
  Use `--blocked-requests 0` as a control with the same in-flight limit.
- `nsclient-reply-bypass` sends `--requests` Manager read fences per client
  at pipeline depth `--depth`. One size query holds NSClient's sole in-flight
  slot on each connection, with `--blocked-requests` more size queries already
  queued. The benchmark checks that the Manager receives all fence replies
  before releasing and draining the held size queries. It reports one
  Manager-to-NSClient result line and the fixed `nsclient_in_flight=1`.
  Use `--blocked-requests 0` for the control.

`--request-queues` controls the number of Manager business workers. Each
connection maps to one queue by client ID, so the distribution can vary across
runs. `registrations_per_queue` reports the counts in queue index order as a
comma-separated list. `--send-batch-frames` and `--receive-batch-frames` set
the respective caps on both endpoints.
`--timeout-secs` (default 120) bounds the whole run, from setup to shutdown.
If it expires, the benchmark exits with status 1.

For a diagnostic run, build the example with
`--features nixl-sys/stub-api,send-queue-diagnostics`. It reports Manager
replies selected past blocked requests, removals with entries on both sides,
and the subset of those removals with Manager requests behind the reply.
It also counts blocked requests inspected, split by whether the search found
a reply. Counts exclude warmup and reply-bypass cleanup. Bidirectional counts
include its final drain. Use a build without the diagnostics feature for timings.
