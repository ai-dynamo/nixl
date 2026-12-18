# `nixl_rt`: awaitable NIXL transfers on tokio

NIXL has no completion callback or file descriptor: a transfer is posted and then
polled with `get_xfer_status` until it finishes (the poll also drives the backend).
`nixl_rt` hides that polling behind `async`: tasks `.await` a transfer, and a
per-thread reactor does the polling and wakes them.

## The pieces

```
 any thread                       agent thread (tokio current_thread + LocalSet)
 ──────────                       ─────────────────────────────────────────────
 AgentThread ── submit ─────────▶ AgentRuntime          (handle, on this thread only)
             ── run_on_agent_thread   │ spawn_tracked(task)
             ── shutdown              │ add_nixl_agent(nixl agent) ─▶ NixlAsyncAgent
                                      │                                 │ transfer(op, lists, peer, Keepalive).await
                                  NixlReactor  ◀── polls every ─────────┘ notifications ─▶ Notif
                                  (root loop: poll, wake tasks, spin or park)
```

| Struct | Role |
|---|---|
| `AgentThread` | Owns one OS thread with its runtime. `Send + Sync`, cheap to clone; the way other threads (e.g. Python) reach the agent. |
| `AgentThreadConfig` | Spin tail, idle notification poll period, thread name. |
| `AgentRuntime` | Handle *on* the agent thread (`!Send`): spawn tasks, register NIXL agents. |
| `NixlReactor` | One per thread. Polls every registered NIXL agent, completes and wakes finished transfers, decides spin vs park. You rarely call it directly. |
| `NixlAsyncAgent` | One `nixl_sys::Agent` registered with the reactor. Provides the awaitable `transfer` and notifications. |
| `NixlAsyncAgentConfig` | Per-agent tuning (status poll interval, metric labels). |
| `Keepalive` | Everything a transfer touches (buffers, registrations, leases); dropped only once NIXL is done. |
| `Notif` | An incoming NIXL notification (`sender`, `payload`). |
| `BusyCounter` | Shared count of outstanding work (`AgentRuntime::busy`, `AgentThread::busy`); non-zero keeps the reactor spinning. Cheap to clone; clones share the count. |
| `BusyGuard` | One unit of outstanding work, released on drop. Prefer `AgentRuntime::busy_guard()`, which also wakes a parked reactor; `BusyCounter::guard()` does not. Never `mem::forget` a guard. |

## Lifecycle

### 1. Start the agent thread (from any thread)

```rust
let thread = AgentThread::start(AgentThreadConfig::default())?;
```

This spawns the OS thread and runs the reactor loop as the root future of its
runtime. Everything that touches NIXL then runs on that thread.

### 2. Get onto the agent thread

```rust
// Fire and forget.
thread.submit(|rt: &AgentRuntime| { /* runs on the agent thread */ })?;

// Blocking round trip with a result; runs inline if already on the agent thread.
let n = thread.run_on_agent_thread(|rt| rt.tracked_len())?;
```

Closures must be `Send`. What they create on the agent thread (`Rc`, `RefCell`,
`NixlAsyncAgent`, ...) does not need to be, and stays there.

### 3. Register NIXL agents and spawn tasks (on the agent thread)

```rust
thread.submit(|rt| {
    let agent: nixl_sys::Agent = make_ucx_agent();          // plain nixl-sys setup
    let ep = rt.add_nixl_agent(agent, NixlAsyncAgentConfig::default());

    rt.spawn_tracked(async move {
        // ... use `ep`, see below
    });
})?;
```

`add_nixl_agent` hands the agent to the thread's `NixlReactor` and returns the
`NixlAsyncAgent` used to transfer. A thread can drive several (e.g. one UCX agent
plus a POSIX agent per disk). `spawn_tracked` spawns a `!Send` task that `close`
waits for.

### 4. Await a transfer

```rust
ep.transfer(XferOp::Write, &local, &remote, "peer", Keepalive::new(buf.clone())).await?;
```

`transfer` creates the NIXL request from the descriptor lists, posts it and checks
it once. If it is still in flight, the request and its `Keepalive` move into the
reactor, which polls it each turn and wakes the task when it finishes. A failing
request creation returns `Error::CreateXfer` (nothing was posted).

`transfer_observed` is the same call, also counted in the metrics and traced.

**Dropping the future does not cancel the transfer.** The reactor keeps the
request and the `Keepalive` until NIXL reports a final status, so buffers are never
freed under in-flight I/O, even if the future is dropped by a timeout, `select!` or
shutdown. Put everything the transfer touches into the `Keepalive`:

```rust
let keep = Keepalive::new(slot.pin())
    .with(registration)
    .guard(peer_use_count);
```

A success or error from `get_xfer_status` ends polling. The runtime releases
the native request before reporting the result. POSIX transfers release the
keepalive immediately. UCX peer transfers hold their keepalive for 30 seconds
after an error, while the bookkeeping guards are released immediately. The
reactor wakes at expiry even when idle.

### 5. Notifications

```rust
ep.set_notification_handler(|n: Notif| handle(n.sender, n.payload));
ep.send_notif("peer", b"hello")?;
```

There is one handler per `NixlAsyncAgent` (setting another replaces it); route
inside it if several components listen. It is a plain callback run by the reactor
on the agent thread, so it must not block: spawn a task (or forward into a channel)
for async work. Setting a handler makes the reactor poll this agent's
notifications, also while idle (every `AgentThreadConfig::idle_poll`, via a
`TimerFd`).

### 6. Shut down

```rust
thread.shutdown();   // or drop the last AgentThread clone
```

In-flight transfers get a bounded time to finish. What is left fails with
`Error::Closed`, and queued `run_on_agent_thread` calls return an error instead of
hanging.

## How the loop behaves

- **Busy** (transfers in flight, or a `BusyGuard` held): the loop spins, polling
  NIXL and yielding to tasks without parking the thread. This is where the latency
  comes from.
- **Recently busy** (within `spin_tail`, default 300 µs): keeps spinning.
- **Idle**: parks until a command, a new transfer (`transfer` / `busy_guard()` wake
  the reactor) or the idle notification tick.
