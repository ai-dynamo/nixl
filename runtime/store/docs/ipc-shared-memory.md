# Shared memory

The key words "MUST", "MUST NOT", "SHOULD", "SHOULD NOT" and "MAY" in this
document are to be interpreted as described in BCP 14 (RFC 2119, RFC 8174)
when, and only when, they appear in all capitals.

The `nixl-store-ipc` crate implements the shared memory of
[NSConnector lifecycle](nsconnector-lifecycle.md#attachment-setup-and-memory).
NSClient shares two kinds of memory with a connector: data regions and
[shared completion records](nsconnector-lifecycle.md#shared-completion-records).
The [NSClient core state design](nsclient-core-state-design.md#region-addressing)
gives each region its own backing.

## Terms

- A **shared region** is a region that connectors map: the staging region and
  every region of an NSClient-authority segment.
- A **Global region** is a region of a Manager-authority segment.
- The **completion memfd** holds the completion records of one attachment.
- A **shared memfd** is the memfd of a shared region or a completion memfd.

## Creating a shared memfd

NSClient creates each shared memfd in three steps:

1. NSClient calls `memfd_create` with `MFD_CLOEXEC | MFD_ALLOW_SEALING`.
2. NSClient sets the memfd size with `ftruncate`.
3. NSClient adds the seals `F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL`.

`SealedMemfd::create_with_page_size` performs these steps. NSClient MUST NOT
add `F_SEAL_WRITE`, because both NSClient and connectors write into shared
memfds. The memfd name only labels the memfd in `/proc/<pid>/fd`. A restarted
NSClient creates new memfds.

Rationale:

- The memory has no name. The kernel frees the memory when the last memfd and
  the last mapping close. A crashed NSClient leaves no shared-memory object.
- Only a process that holds the memfd can map the memory. A process holds the
  memfd after receiving it or inheriting it across `fork`. A process that may
  `ptrace` NSClient can also open the memfd through `/proc/<pid>/fd`.
- A memfd crosses container and mount namespaces as a file descriptor. A memfd
  needs no `/dev/shm` space, which Docker limits to 64 MB by default.

## Data regions

The backing of a shared region MUST be a shared memfd of the region length.
NSClient MUST keep the memfd of each shared region open while the region
exists. A connector that attaches later receives a copy of that memfd.
NSClient MUST NOT give a connector access to the backing of a Global region.

### Page size

The region configuration selects the page size: standard, 2 MiB or 1 GiB.
NSClient MUST reject a huge-page region whose length is not a multiple of the
page size.

For a huge-page shared region, NSClient MUST add `MFD_HUGETLB` and the
matching `MFD_HUGE_2MB` or `MFD_HUGE_1GB` in step 1 of
[Creating a shared memfd](#creating-a-shared-memfd). For a huge-page Global
region, NSClient MUST map anonymous memory with `MAP_HUGETLB` and the matching
`MAP_HUGE_2MB` or `MAP_HUGE_1GB`. For a standard-page Global region, NSClient
advises transparent huge pages with `MADV_HUGEPAGE`. For a standard-page shared
region, NSClient and the connector SHOULD advise transparent huge pages with
`MADV_HUGEPAGE` on each mapping. Each advice is best effort, and the region
works without it.

A shared region gets transparent huge pages only when the host setting
`/sys/kernel/mm/transparent_hugepage/shmem_enabled` is `advise`, `within_size`
or `always`. Many distributions set `shmem_enabled` to `never`. A huge-page
shared region does not depend on that setting.

Huge pages come from the hugetlb pool of the host. NSClient reserves the pages
when NSClient maps the region. Creating the region fails when the pool lacks
enough free pages.

The region descriptor does not carry the page size. A connector maps a
huge-page memfd like any other memfd.

Rationale:

- The process that first touches a page of a shared region decides its page
  size. The connector writes first for a PUT, so the connector advises too.

## Completion memfd

NSClient MUST create one completion memfd for each attachment, during attach.
The record capacity of the attachment sets the size of the completion memfd.
The completion records specification defines the layout and the header.

The completion memfd MUST use standard pages. NSClient MUST write the header
before NSClient sends the completion memfd. NSClient MUST NOT give the
completion memfd of one attachment to another connector. NSClient MUST close
the completion memfd when the attachment ends.

Rationale:

- The completion memfd holds a few kilobytes. A huge page would leave most of
  its memory unused.

## Receiving a shared memfd

The connector MUST pass `MSG_CMSG_CLOEXEC` to `recvmsg` when the connector
receives file descriptors. Before mapping a shared memfd, the connector MUST
check two facts in this order:

1. The memfd carries `F_SEAL_SHRINK`, `F_SEAL_GROW` and `F_SEAL_SEAL`.
2. The memfd size equals the expected length.

| Memfd | Expected length |
| --- | --- |
| Memfd of a shared region | `length` in the region descriptor |
| Completion memfd | Size that the record capacity of the attachment sets |

The connector MUST reject a memfd that fails either check.
`SealedMemfd::from_received` performs both checks on a memfd that the
connector has already received. `SealedMemfd::map` maps the memfd with
`MAP_SHARED`, read-write protection and `MADV_DONTFORK`, so every mapping of a
shared memfd carries it. This applies to mappings of both created and received
memfds. If `madvise` fails, the method unmaps the memory and returns the error.

Rationale:

- `MSG_CMSG_CLOEXEC` sets close-on-exec during the receive. Setting
  `FD_CLOEXEC` afterwards races with another thread that calls `exec`.
- Once the seals are in place, the size cannot change. The size check
  therefore stays valid for the life of the mapping.
- `MADV_DONTFORK` keeps a forked child of the application from inheriting the
  mapping.

## Region descriptor

`IpcRegionInfo` describes one shared region to a connector:

| Field | Meaning |
| --- | --- |
| `region_id` | `RegionId` of the region |
| `kind` | `Staging` or `Local` |
| `length` | Length of the region and of its memfd, in bytes |
| `pool_epoch` | Current `PoolEpoch` of the region |
