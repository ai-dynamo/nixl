# Key changes

A store that makes a key readable on one of this Agent's disks is reported to every
*key-change observer* (`KeyChangeObserver`, one call per store batch, on the Agent
executor):

- the ETCD client (`key_lookup_method` etcd; not with etcd
  discovery alone, see [discovery_key_lookup.md](discovery_key_lookup.md)) publishes the key to
  `keyloc/<namespace>/<key>`; this is a *publisher* and also handles repeated stores;
- alternatively, the [TCPStore client](tcpstore.md) publishes the key's disk UUIDs through the
  same observer interface;
- the client key-change notifier (`key_change_callback`) queues a `STORED` event for the
  application.

Observers report the keys the Agent stored on *its* disks. A remote store (a location hint
naming another Agent) is reported by the owner, which announces the key and calls its own
callback; the requester reports only its local stores.

The callback and either provider can be configured together: `KeyChangeFanout` hands
each batch to the publisher first, then the callback, even if the publisher threw. A failed publication
still makes the store `ERROR` ; a Python callback can never fail a store.

## Callback delivery

`ClientKeyChangeNotifier` (`events/notifier.rs`) owns one worker thread. Events get consecutive sequence numbers
(from 1) when they are queued, which is the transition order. The worker delivers
nonempty batches of at most 256 events outside the queue lock and starts only after the
Agent constructor completed (`open()`). A callback exception is logged, counted
(`stats()["key_change_callback_errors"]`) and not retried. `close()` delivers what is
queued. Repeated stores (the value was readable already) produce no event. `STORED` is
produced by stores; `REMOVED` by [eviction](store.md#eviction) when it removes a key from a disk and by
[`batch_delete`](delete.md) on every owner that deleted the key. The reports of one key keep the order of the
changes on the disk ([key locks](delete.md#ordering)).

The Python binding calls the callable on that thread with the GIL taken once per batch,
and defers the first call until `Agent(...)` has returned.

## Startup replay

`replay_existing_keys=True` needs a `key_change_callback` or a built-in provider that announces keys (an etcd/TCPStore `key_lookup_method`; `ValueError`
otherwise). After construction a worker lists the recovered readable keys
(`LocalG3::list_keys()`), queues them as `STORED` events and, with ETCD, re-announces them
(idempotent). The ETCD replay stops at its first failure (logged); stores announce their
keys again anyway. `batch_store`, `batch_load` and `batch_exists` raise `RuntimeError` and
the Agent serves peers only after the callback processed every replayed batch
(also when it raised): until then it answers no HELLO, so their requests wait or time out. The ETCD client still registers and goes online during
replay (it needs that to announce), so peers can see the Agent but not use it yet.

The TCPStore client behaves the same: it registers its disks and goes online during replay,
and the replay stops at its first failure (logged). Without the flag the keys published
before the restart stay valid, because both providers identify a disk by its persistent UUID.

Tests: the unit tests of `events/notifier.rs` and `events/fanout.rs` (ordering, batching, failures,
close, fan-out), `crates/ssd_pooling/tests/etcd.rs` and `tests/tcpstore.rs` (provider and callback
together, replay to the provider; one run for each of etcd and TCPStore) and
`tests/test_key_change.py` (Python, one process per test because several disk Agents in
one process crash NIXL's POSIX backend).
