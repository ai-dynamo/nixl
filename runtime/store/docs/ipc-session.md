# Session messages

The key words "MUST", "MUST NOT", "SHOULD", "SHOULD NOT" and "MAY" in this
document are to be interpreted as described in BCP 14 (RFC 2119, RFC 8174)
when, and only when, they appear in all capitals.

After the [attachment handshake](ipc-attach-handshake.md), the connected
socket carries session messages. The `nixl-store-ipc` crate implements them
in the `session` module. In this version only the connector sends session
messages. Results travel in the
[shared completion records](ipc-shared-completion.md), not on the socket.

## Frames

Session messages use the frames of the
[attachment handshake](ipc-attach-handshake.md#frames). The largest session
payload is 64 KiB.

A session payload is one message, encoded with `postcard`. A session payload
has no protocol version prefix. Session frames carry no descriptors in this
version.

NSClient MAY read bytes of several session frames in one `recvmsg`. This
exception covers only frames from the connector after Attached.

Rationale:

- The handshake fixes the protocol version for the whole session.
- No session frame from the connector carries descriptors. A read past a
  frame boundary therefore takes no descriptor into the wrong frame.
- One `recvmsg` can then return many Requests frames. Exact reads take two
  `recvmsg` calls per frame: one for the length, one for the payload.
- NSClient frames will carry memfds with region refresh. The connector
  therefore keeps exact reads.

## Messages

The connector sends one enum to NSClient:

| Index | Message | Fields |
| --- | --- | --- |
| 0 | Requests | `items`: sequence of request items |
| 1 | Detach | None |

A request item has these fields:

| Field | Type | Meaning |
| --- | --- | --- |
| `operation` | `u64` | `IpcOperationId` of the item, also the tag of its record |
| `record` | `u32` | Index of the completion record of the item |
| `key` | bytes | Key of the object |
| `request` | enum | The operation and its arguments |

The `request` enum has these variants:

| Index | Variant | Fields |
| --- | --- | --- |
| 0 | Put | copy arguments |
| 1 | Upsert | copy arguments |
| 2 | Get | copy arguments |
| 3 | SizeQuery | None |
| 4 | Clear | None |

Copy arguments have these fields:

| Field | Type | Meaning |
| --- | --- | --- |
| `length` | `u64` | Put and Upsert: length of the value to store, in bytes. Get: length of the destination buffer of the connector, in bytes |
| `copy` | enum: Auto (index 0), Callback (index 1) | Copy mode of the connector |
| `device` | enum: CpuDram (index 0), Vram (index 1) | Memory type of the connector buffer |

The connector MUST publish Assigned in the record of an item before it sends
the item. The connector MUST send items in increasing `operation` order,
within one Requests message and across the Requests messages of the session. NSClient MUST build the object identity of an item from the
namespace of the attachment and `key`.

NSClient sends no session messages in this version. The connector MUST treat
any frame from NSClient as a protocol fault.

Rationale:

- The connected socket identifies the session. The namespace is fixed in
  Hello. A request therefore cannot name another session or namespace.
- The connector owns the completion records and their free list. The
  connector therefore cuts batches into Requests messages. NSClient handles
  every item independently.
- The connector mints operation IDs in increasing order and dispatches in
  queue order. With items sent in ID order, NSClient detects a reused ID with
  one number per session, whether the earlier operation is live or finished.

## Faults and refusals

NSClient MUST treat each of these as a protocol fault:

- A frame with a payload length of zero or above 64 KiB.
- Descriptors, or truncated ancillary data, in a `recvmsg` after Attached.
- A payload that does not decode as one message, such as an unknown variant
  index.
- A payload with bytes after the message.
- A Requests message with no items.
- Two items of one Requests message with the same `record`.
- Two items of one Requests message with the same `operation`.
- An item whose `operation` is not above the `operation` of every earlier
  item of the session.
- An item whose record is not Assigned with the tag `operation`.
- Detach while the session has a live operation.
- A frame after Detach.

A protocol fault closes the session, as
[Session failure and teardown](nsconnector-lifecycle.md#session-failure-and-teardown)
describes.

NSClient MAY refuse an item that is not a protocol fault. A refused item
ends with Completed in its record, with the reason in the terminal result.
Reasons include a key above the key limit of NSClient and a zero
`length`. Other reasons are a `copy` or `device`
that NSClient does not support, and full admission.

NSClient does not check for one key in several items. The connector rejects
every repeated key of a logical batch before dispatch, as
[Admission, validation and dispatch](nsconnector-operations.md#admission-validation-and-dispatch)
describes.

## Detach

The connector MUST NOT send Detach before it has retired every record of the
session. The connector MUST NOT send a frame after Detach. The connector MUST
close the socket after it sends Detach.

A live operation is an accepted item without a Completed record. NSClient
MUST NOT reply to Detach.

Rationale:

- The connector retires a record only after it observes Completed. NSClient
  publishes Completed for a granted buffer only after CopyDone or NotStarted.
  At Detach, NSClient therefore has ended-access evidence for every buffer.
  A reply would carry nothing for the connector.

## End of file

End of file after Detach is the normal end of a session. NSClient MUST treat
end of file before Detach as connector failure. The connector MUST treat end
of file as NSClient failure, because NSClient sends no final message in this
version.
[Session failure and teardown](nsconnector-lifecycle.md#session-failure-and-teardown)
describes how each side handles the failure of the other.

## Open questions

- Hello carries no key, item or frame limits. The connector cannot yet learn
  the key limit of NSClient before it sends a request.
- NSClient messages, such as region drain, update and resume, arrive with
  region refresh.
