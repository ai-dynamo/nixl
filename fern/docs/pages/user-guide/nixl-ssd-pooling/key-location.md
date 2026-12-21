---
title: Key Location
description: How loads find a key, what an Agent announces, and how to follow key changes.
---

An Agent finds a key on its own disks, on peers named by `location_hints`, or through a
[metadata provider](/nixl/user-guide/nixl-ssd-pooling/metadata-providers). Which provider
combinations are valid is described in
[discovery and key lookup](/nixl/user-guide/nixl-ssd-pooling/discovery-key-lookup).

## How a key is found

`batch_exists` predicts quickly whether `batch_load` of the same keys will succeed. It is
optimistic: a hit can become stale at once, and `batch_load` must still succeed at the owner.

- With no hint, or when the hints include this Agent, the local disks are checked first.
- Remote Agents are considered when there is no hint or a hint names another Agent.
- Hinting only this Agent's name is a fast local-only check or load, for example
  `batch_exists([{"key": b"keyA", "location_hints": ["myClientName"]}])`.
- Values missing locally are loaded from their owners (see
  [stores and loads](/nixl/user-guide/nixl-ssd-pooling/store)).

| Hints | Provider | `batch_exists` | `batch_load` |
|---|---|---|---|
| none | none | local only | local only |
| none | yes | local, then the provider's owners decide | local, then the owners the provider lists, one after another |
| only this Agent | either | local only | local only |
| other Agents | none | local if hinted, then all other hinted Agents are asked at once | local if hinted, then the other hinted Agents in hint order |
| other Agents | yes | local if hinted, then the provider decides; no peer is asked | as without provider; the provider is not consulted |

Because of the last rows, `batch_exists` and `batch_load` can disagree when a provider is
configured. With hints, `batch_exists` trusts the provider and `batch_load` trusts the
hints. The provider can miss a value the hinted peer holds, or list one it no longer holds.

If the provider cannot be reached, `batch_exists` returns `ERROR` for every key it checks
remotely, hinted keys included. `batch_load` returns `ERROR` only for unhinted keys and
still asks the hinted Agents. A key with no live owner is `NOT_FOUND`: never announced,
or its owners are offline, expired or gone. Batch status precedence is ERROR, NOT_FOUND,
SUCCESS.

## What an Agent announces

With a built-in provider (`key_lookup_method` etcd or tcpstore), an Agent announces every
key it stores on its own disks before the object turns `SUCCESS`. If the announcement
fails, the object is `ERROR`. Storing again repeats the announcement. It also announces
removals when [eviction or a delete](/nixl/user-guide/nixl-ssd-pooling/delete) removes a
key from a disk. A remote store is announced by the owner, not by the requester.

## key_change_callback

Set `key_change_callback` to follow the keys of this Agent's disks in your application.

- It receives lists of events with kind `STORED` or `REMOVED`.
- `STORED` comes from stores. A repeated store of a readable value produces no event.
- `REMOVED` comes from eviction and from `batch_delete` on every owner that deleted the key.
- Events arrive in the order the changes happened, in batches of at most 256.
- It runs on an NSP thread, never before `Agent(...)` has returned. Return quickly. Never
  block, never call `close()`, never call back into the Agent.
- An exception is logged and counted in `stats()["key_change_callback_errors"]`. The batch
  is not retried and the store is not failed.
- A built-in provider and the callback can be configured together.

## replay_existing_keys

After a restart on existing disks, keys published before stay valid and loadable. With
`replay_existing_keys=True`, the Agent also reports every recovered key once as `STORED` and
announces it to the provider again. This is harmless to repeat.

It needs a `key_change_callback` or an etcd or tcpstore `key_lookup_method`. Otherwise the
constructor raises `ValueError`. With `clean_start=True` nothing is recovered, so there is
nothing to replay.

Until the callback has processed all replayed batches (also if it raised):

- `batch_store`, `batch_load` and `batch_exists` raise `RuntimeError`.
- The Agent does not answer peers, so their requests wait or time out.
- The Agent is already visible to peers through the provider, but they cannot use it yet.

If announcing to the provider fails during replay, the replay to the provider stops and the
failure is logged. Later stores announce their keys anyway.
