# Catalog Verification

Catalog unit tests are in `crates/manager/src/catalog/registration_tests.rs`
and `crates/manager/src/catalog/placement_tests.rs`. They are private child
modules of `catalog`, so they can verify normalized internal state, membership
transitions, admission fencing, and callbacks without expanding the production
API.

The tests currently cover:

- normalization of registration metadata and NSClient-owned capacity;
- enforcement of initial pool epochs for new registrations;
- rejection of duplicate segments, duplicate size classes, empty classes,
  zero dimensions, inconsistent free bytes/extents, arithmetic overflow, and
  capacity reports larger than their segment, by size class or by total free
  bytes;
- acceptance of size classes whose totals sum to more than the segment;
- rejection of malformed allocation constraints and maximum-size round-up
  overflow;
- use of reported slot sizes as shared capacity-class identities;
- stale-report rejection, stable class layouts, epoch-fenced reports, and
  free-ratio policy inputs that do not gate a reported-full segment;
- separation of Manager-owned capacity from catalog capacity accounting;
- segment and peer activation plus registration abort transitions;
- unique, nonzero peer IDs under concurrent registration;
- non-reuse and typed exhaustion of peer IDs;
- independent segment draining and ordered peer-wide deregistration;
- peer draining taking over a segment drain already in progress;
- stale Global-candidate rejection without invoking admission callbacks;
- unchanged callback-error propagation and catalog reuse after failure;
- deterministic proof that guarded callbacks hold the peer lifecycle lock.

Same-epoch cross-segment `SlotRef` rejection remains deferred until
registration represents authoritative slot-index ranges.

Run the catalog tests with:

```sh
cargo test -p nixl-store-manager catalog
```

Run the complete Manager test suite with:

```sh
cargo test -p nixl-store-manager
```

Check formatting and compile all Manager targets with strict linting:

```sh
cargo fmt --check
cargo clippy -p nixl-store-manager --all-targets -- -D warnings
```

The remaining catalog methods still containing `unimplemented!()` are outside
the registration and deregistration scope and are not covered by these tests.
