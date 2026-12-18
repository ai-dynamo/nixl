# Review instructions

## Code style

* Cargo workspace in `runtime/ssd_pooling` (own `Cargo.lock`, excluded from the NIXL root workspace): the library crate `ssd_pooling` (`crates/ssd_pooling`) and the
  PyO3 extension crate `ssd_pooling_py` (`crates/ssd_pooling_py`). `cargo fmt --check` and
  `cargo clippy --workspace --all-targets -- -D warnings` must pass (toolchain pinned in
  `rust-toolchain.toml`).
* Module layout: one directory module per area under `crates/ssd_pooling/src/`, with a `mod.rs`, a `README.md` that states what the module is for and how a
  caller uses it, and files named after the type or concern they hold (`snake_case`). Keep the
  public surface narrow: items used only inside the crate are `pub(crate)` or `pub(super)`;
  items that exist only for integration tests, examples or tools are `pub` with
  `#[doc(hidden)] // test support`.
* Configuration types are named `*Config` (`AgentConfig`, `LocalG3Config`, `EtcdConfig`,
  `ControlConfig`, ...) with a `Default` that documents the defaults.
* State of an Agent lives on its single agent thread (`Rc`, `RefCell`, `Cell`; `!Send`); do
  not add locks to it. Only the facade `SsdPoolingAgent` and the types in `crate::types` are
  `Send + Sync`.
* Do not define types inside functions; declare supporting types at module scope. Prefer
  named helper functions over inline closures longer than 10 lines.
* No `unsafe` without a `// SAFETY:` comment that states the invariant. Memory that NIXL may
  still access is kept alive by a transfer keepalive until NIXL reports completion.
* Naming: `{Local,Remote}{Storer,Loader}` are long-lived per-Agent components behind a
  `{Local,Remote}{Store,Load}` trait where substitution is needed, created by the task
  factory; their inputs are `{Local,Remote}{Store,Load}Item`. `Request`/`Reply` are reserved
  for peer RPC messages (for example `RemoteStoreRequest`). `*Task` types are one-shot.
* Errors: `crate::error::Error` with an `ErrorKind`; leaf module `error` depends on nothing.
* Every module and public item has a doc comment; code comments explain why, not what.

## Python / Rust API consistency
The Python API (`python/ssd_pooling`, `_native.pyi`) must match the Rust facade `SsdPoolingAgent`
(`crates/ssd_pooling/src/agent`): they expose the same methods, with the same behavior and the same
method documentation (Rust doc comments and Python docstrings). Check defaults, inputs,
results, errors, state transitions, ownership and lifetime guarantees across both APIs.

Well-reasoned exceptions are permitted, but each must be documented in code comments next to
the affected API or binding, including the reason for the difference (the header comment of
`crates/ssd_pooling_py/src/lib.rs` lists them). Flag undocumented or unjustified differences in
reviews. Keep the PyO3 binding as conversion/forwarding code; shared behavior belongs in
`SsdPoolingAgent`. Review the Rust facade, the binding, the Python API and the native stubs
together, even when a change touches only one of them.

## Documentation
Documentation (docs, READMEs, doc comments, code comments) describes the code as it is now:
no history, no references to merge requests, issues or bug numbers.

## Environment
Before touching code that starts a NIXL/UCX Agent in a test or the build scripts, read
`docs/environment.md` (GPU/`UCX_TLS`, loopback "no route", ...).
Add new gotchas there.

## Tests
Rust tests are `cargo test`; the test layout is in
`docs/testing.md`. Tests that take over ~3 s or start many Agents are named `slow_*`: the fast phase
is `cargo test --workspace -- --test-threads=1 --skip slow_`, the slow phase
`cargo test --workspace --tests -- --test-threads=1 slow_`; run both before merging. Never put the text
`slow_` in the name of a fast test. Put new unit tests next to the code, multi-Agent scenarios in
`crates/ssd_pooling/tests/`; keep tests with Agents with disks serialised (`--test-threads=1`).
