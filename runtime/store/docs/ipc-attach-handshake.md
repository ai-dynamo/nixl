# Attachment handshake

The key words "MUST", "MUST NOT", "SHOULD", "SHOULD NOT" and "MAY" in this
document are to be interpreted as described in BCP 14 (RFC 2119, RFC 8174)
when, and only when, they appear in all capitals.

The `nixl-store-ipc` crate implements the attachment setup of
[NSConnector lifecycle](nsconnector-lifecycle.md#attachment-setup-and-memory)
in the `attach` and `liveness` modules. The handshake has three messages:
Hello, Offer and Attached. NSClient MAY answer Hello with Rejected instead of
Offer. Hello also carries the liveness memfd of the connector.

## Frames

Every message travels in one frame on the connected Unix stream socket. A
frame is a 4-byte little-endian payload length, followed by the payload.

| Rule | Value |
| --- | --- |
| Payload length | At least 1 byte |
| Largest handshake payload | 64 KiB |
| Most descriptors in one frame | 253 (`SCM_MAX_FD`) |

The sender MUST attach the file descriptors of a frame in `SCM_RIGHTS` to the
first byte of the frame. The receiver MUST check the payload length before it
reserves a buffer for the payload. The receiver MUST reject a frame whose
length is zero or above its maximum.

The receiver MUST read exactly the bytes of one frame. The receiver MUST NOT
read bytes of the next frame. [Session messages](ipc-session.md#frames) allow
NSClient one exception, for session frames. The receiver MUST pass `MSG_CMSG_CLOEXEC` to
`recvmsg`. The receiver MUST reject a frame with descriptors in a later
`recvmsg` than the one that returns the frame's first byte. The receiver MUST
reject truncated ancillary data.

A frame MAY take several `sendmsg` or `recvmsg` calls. The sender MUST keep
the descriptors on every attempt until the first byte is sent.

Rationale:

- The next frame can carry descriptors, such as the memfd of a region
  replacement. A read past the frame boundary would take those descriptors
  into the wrong frame.
- The kernel does not report which byte carried descriptors. One `recvmsg`
  can return bytes of earlier sends together with the descriptors of a later
  send.

## Payload encoding

A payload is the protocol version, then one message, both encoded with
`postcard`. The protocol version is a `u16` and is 1. The receiver MUST decode
the protocol version before the message. The receiver MUST reject a payload
with another protocol version. The receiver MUST reject a payload with bytes
after the message.

The field order in the tables below is the encoding order. An enum encodes as
the `postcard` variant index, then the fields of the variant.

## Messages

Hello goes from the connector to NSClient:

| Field | Type | Meaning |
| --- | --- | --- |
| `namespace` | bytes | Namespace of the attachment |
| `capacity` | `u32` | Record capacity that the connector requests |

The reply goes from NSClient to the connector. The reply is an enum with two
variants: Offer (index 0) and Rejected (index 1). Offer has these fields:

| Field | Type | Meaning |
| --- | --- | --- |
| `session` | `u64` | `IpcSessionId` of the attachment |
| `capacity` | `u32` | Record capacity of the completion memfd |
| `regions` | sequence of region entries | Region table |

A region entry carries the [region descriptor](ipc-shared-memory.md#region-descriptor):

| Field | Type |
| --- | --- |
| `region_id` | `u64` |
| `kind` | enum: Staging (index 0), Local (index 1) |
| `length` | `u64` |
| `pool_epoch` | `u64` |

Rejected has one field, the reason, an enum:

| Index | Reason | Meaning |
| --- | --- | --- |
| 0 | `PeerNotAdmitted` | The connector does not run as the effective uid of NSClient |
| 1 | `ProtocolVersion` | Hello carries another protocol version |
| 2 | `Malformed` | Hello is not a valid frame or message, or Hello does not carry exactly one descriptor |
| 3 | `Namespace` | The namespace exceeds the namespace limit of NSClient |
| 4 | `Capacity` | The requested record capacity is zero |
| 5 | `Refused` | NSClient declines for a reason of its own |
| 6 | `Liveness` | The descriptor of Hello fails the checks of [Liveness locks](#liveness-locks) |

A connector of another protocol version cannot decode Rejected. That
connector detects the version mismatch from the version prefix instead.

Attached goes from the connector to NSClient. Attached has one field,
`session`, a `u64`.

## Descriptors

Hello carries one descriptor: the liveness memfd of the connector. Rejected
and Attached carry no descriptors. Offer carries one descriptor per region
entry, then three more:

| Position | Descriptor |
| --- | --- |
| 0 to R-1 | Memfd of region entry 0 to R-1 |
| R | Completion memfd |
| R+1 | Eventfd directed to the connector |
| R+2 | Eventfd directed to NSClient |

R is the number of region entries. R+3 MUST NOT exceed 253 (`SCM_MAX_FD`).
R therefore MUST NOT exceed 250. The region memfds and the completion memfd
MUST be distinct files.

Rationale:

- `SCM_MAX_FD` limits the descriptors of one `sendmsg`. One frame carries its
  descriptors in one `sendmsg`, so Offer carries at most 253 descriptors. The
  limit applies to the region table of one Offer.

## Liveness locks

The connector MUST create a liveness memfd for each attachment. NSClient
creates no liveness memfd. The connector MUST pass `MFD_CLOEXEC` to
`memfd_create`. A liveness memfd MUST have length 0. The connector MUST seal
the liveness memfd with `F_SEAL_SHRINK`, `F_SEAL_GROW`, `F_SEAL_WRITE` and
`F_SEAL_SEAL`.

The descriptor from `memfd_create` is the lock descriptor. The connector
MUST open a second open file description of the memfd through
`/proc/self/fd/<lock descriptor>`, with `O_RDONLY` and `O_CLOEXEC`. That
descriptor is the sent descriptor. The connector therefore needs `/proc`
mounted in its mount namespace. The connector MUST take an open file
description lock for writing on the whole memfd with `fcntl` `F_OFD_SETLK`
on the lock descriptor. The connector MUST take the lock before it sends the
sent descriptor. The connector MUST send only the sent descriptor, and only
to NSClient. The connector MUST NOT send the lock descriptor to any process.
The connector SHOULD make sure that a child created by `fork` holds no lock
descriptor.

The liveness lock reports the end of the process that holds the lock. The
connector MUST hold its liveness lock until its side of the attachment
reaches Closed
([lifecycle](nsconnector-lifecycle.md#shutdown-fork-and-recovery)). The
connector MUST NOT release its liveness lock earlier, including during
detach. The connector MAY close its lock descriptor after its side reaches
Closed.

NSClient MUST check that the liveness memfd has length 0 and these four
seals. NSClient MUST check with `fcntl` `F_OFD_GETLK` that a write lock on
another open file description holds the memfd. The lock that `F_OFD_GETLK`
reports MUST have `l_type` `F_WRLCK`, `l_pid` -1, `l_start` 0 and `l_len` 0.
After the handshake, NSClient MUST treat a lock that fails this check as a
failure of the connector, not as a free lock.

After the handshake, a free lock on the liveness memfd means that the
connector has ended access to the shared memory of the attachment. Before
the connector reaches Closed, a free lock means that the connector process
has exited or has executed another program.

Rationale:

- NSClient reuses shared memory only after the connector has ended access to
  the memory. The lock supplies that evidence when the connector exits.
- The connector frees no shared memory, so the connector needs no such
  evidence from NSClient. The connector learns that NSClient has ended from
  the socket.
- An open file description lock belongs to the open file description. The
  kernel releases the lock when the last descriptor of that description
  closes. The connector never sends the lock descriptor, so only the
  connector holds that description, apart from forked children (below).
- The lock descriptor closes when the connector exits. The lock descriptor
  also closes when the connector executes another program, because the
  descriptor is close-on-exec. Both events end access to the mappings.
- The sent descriptor is another open file description of the same memfd.
  NSClient sees the lock as a conflict. A close of any copy of the sent
  descriptor does not release the lock. NSClient can send the sent
  descriptor back, and the connector can close that copy safely.
- The kernel releases a POSIX record lock (`F_SETLK`) when the holder closes
  any descriptor of the file. NSClient could then release the lock by
  sending the memfd back. `flock` locks belong to the open file description
  that `SCM_RIGHTS` shares, so NSClient would own those locks too.
- `F_OFD_GETLK` also reports a conflicting POSIX record lock, with the pid of
  its holder in `l_pid`. `F_OFD_GETLK` reports -1 in `l_pid` only for an open
  file description lock. The check of `l_pid` therefore rejects a connector
  that takes a POSIX record lock by mistake.
- Linux has no close-on-fork flag. A child created by `fork` inherits the
  lock descriptor. A child that keeps the lock descriptor holds the lock
  until the child exits or executes another program. The lock then reports
  the end of the connector late, never early. `MADV_DONTFORK` keeps the
  shared mappings out of the child.
- The `liveness` module replaces each lock descriptor in the child with a
  copy of its sent descriptor. A `pthread_atfork` child handler calls
  `dup3`. The descriptor number stays open in the child, so a later close in
  the child closes no other file. `vfork`, raw `clone` and the glibc `_Fork`
  skip the handlers, so a child made by them keeps the lock descriptor.
- NSClient in the same process as the connector sees the lock of the
  connector, because the lock belongs to another open file description.
- `/proc/self` stays visible to the process itself with `hidepid`. The lock
  needs no pid, and works across pid namespaces. Open file description locks
  exist since Linux 3.15.
- The seals keep the liveness memfd empty, so the memfd carries no data. The
  length check also rejects a region memfd or the completion memfd sent as a
  liveness memfd.

## Sequence

1. The connector connects to the NSClient socket.
2. The connector creates its liveness memfd and lock, and sends Hello.
3. NSClient reads the peer credentials with `SO_PEERCRED`.
4. NSClient checks that the peer uid equals the effective uid of NSClient.
5. NSClient reads and checks Hello, including the liveness memfd.
6. NSClient creates the completion memfd for the session and the granted capacity.
7. NSClient sends Offer with its descriptors.
8. The connector checks Offer and its descriptors, then maps the memfds.
9. The connector sends Attached.
10. NSClient checks the session in Attached.

NSClient MUST send Rejected with the matching reason when step 4 or step 5
fails. In step 5, NSClient MAY skip Rejected when Hello does not arrive: on end
of file, at the deadline, or on a socket error. NSClient MUST NOT send Offer
to a connector that fails step 4. NSClient MAY send Rejected with `Refused`
instead of Offer.

The granted capacity MUST be at least 1 and at most the requested capacity.
Region IDs in one Offer MUST be distinct. The length of each region memfd MUST
equal `length` in its region entry.

In step 8 the connector MUST check these facts:

- The granted capacity is at least 1 and at most the requested capacity.
- Offer has at most 250 region entries with distinct region IDs.
- Offer carries exactly R+3 descriptors.
- No two of the region memfds and the completion memfd are the same file.
  The connector compares the device and inode numbers of the memfds.
- Each region memfd passes the checks of
  [Receiving a shared memfd](ipc-shared-memory.md#receiving-a-shared-memfd).
- The completion memfd and the eventfds pass the checks of
  [shared completion records](ipc-shared-completion.md).

The connector MUST complete every check before it sends Attached. A connector
that fails a check MUST NOT send Attached and MUST close the socket.

## Deadline and failure

Each side MUST give up the handshake at a deadline. NSClient MUST treat end of
file before Attached as a failed attachment. NSClient can end a handshake by
closing the socket instead of sending Rejected. The connector MUST treat end of
file during the handshake as a refused attachment. After a failed handshake,
each side MUST close the socket.

After Offer the connector holds the memfds, even when the handshake later
fails. NSClient has granted no buffer at that point.

NSClient MAY fail the handshake after the connector has sent Attached, for
example at its deadline. The connector then sees the failure on its next
exchange on the socket.

## After the handshake

After Attached the socket is at a frame boundary on both sides. The socket
then carries the [session messages](ipc-session.md).

Rationale:

- Hello comes first because NSClient needs the namespace and the requested
  capacity before it creates the completion memfd.
- Attached tells NSClient that the connector has mapped every memfd. NSClient
  completes the attachment only then.
- The protocol version leads every payload. A receiver detects another
  version before it decodes a message of an unknown shape.
- Credentials of a `socketpair` name the process that created the pair, not
  the process that holds the other end. A connector therefore connects to the
  NSClient listening socket.
- A second mapping of the completion memfd would be a second connector
  writer of the records. Two regions on one file would alias each other.

## Open questions

- Hello carries no frame, item or byte limits. The limits for requests are
  not yet negotiated.
- The connector does not check the credentials of NSClient.
