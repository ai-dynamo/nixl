# events

Key-change reporting. When the keys readable on a local disk change (an object is stored or
removed, or the set is replayed at startup), the agent builds a batch of `KeyChange` values
and hands it to a `KeyChangeObserver`. Observers publish the change (etcd, tcpstore) or
forward it to the application callback.

The public surface is the observer trait and the batch types; the fanout and the client notifier
are crate-internal building blocks.

## Reporting changes

```rust
use ssd_pooling::events::{KeyChange, KeyChangeObserver, KeyChanges};
use ssd_pooling::types::KeyChangeKind;

let changes = KeyChanges::from(vec![KeyChange {
    kind: KeyChangeKind::Stored,
    identity: ("ns".into(), b"key".to_vec()), // (namespace, key)
    device_id: 0,
    repeated: false,
}]);
observer.on_key_changes(changes).await?;
```

`KeyChanges` is an `Arc<[KeyChange]>`, so a batch is cloned cheaply for several observers.

Rules for observers:

- `on_key_changes` returns a `LocalBoxFuture` (not `Send`); drive it on the thread that owns
  the observer.
- An error means the change is not confirmed. The caller may repeat the call; an etcd key may
  have been published nevertheless, so repeating is idempotent.
- Every change must name a registered device whose disk is still in use.
- `repeated: true` marks a key that was already readable on the device (repeated store or
  startup replay). Publishers repeat their idempotent publication; observers of changes
  (the client callback) ignore it.
- `on_key_changes_traced(changes, &parent)` is the same call below a telemetry span.
  The default implementation ignores the span and calls `on_key_changes`.

## Implementing an observer

```rust
struct Log;

impl KeyChangeObserver for Log {
    fn on_key_changes(&self, changes: KeyChanges) -> LocalBoxFuture<'_, Result<()>> {
        Box::pin(async move {
            for c in changes.iter() {
                println!("{:?} {:?}", c.kind, c.identity);
            }
            Ok(())
        })
    }
}
```

## Crate-internal parts

- `KeyChangeFanout` calls a list of observers in order. Every observer sees every change even
  if an earlier one failed; the first error is returned after all have run. Each observer is
  traced in its own `announce.*` span and timed in the key-announce metric.
- `ClientKeyChangeNotifier` delivers non-repeated changes to the application callback on a
  dedicated worker thread (`ssd_pooling-keychange`), in order, in batches of at most 256 events,
  with increasing sequence numbers starting at 1.
  - It is thread-safe. The queue is unbounded and `enqueue` never fails.
  - Nothing is delivered until `open()`. `close()` delivers the queue if open, then stops and
    joins the worker; it is idempotent, also runs on drop, and called from the callback it
    only starts closing. Events queued while never opened are discarded.
  - A panic in the callback is caught and counted (`callback_errors()`); the batch is
    dropped and delivery continues.
  - `when_delivered(f)` runs `f` on the worker after everything queued before it was
    delivered.
