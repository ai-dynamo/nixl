# GPUNETIO device PUT details

BlueFlame (`doorbell_mode=sm_bf`) backend: thread (0, 0, 0) of each block also
prepares its PUT work request in a shared 64 B staging buffer, and the SDK copies
it to the channel's BlueFlame register. Other issuers use the regular doorbell on
the same queue. This keeps staging private even when a block uses multiple engines.
The SDK follows a BlueFlame write with a doorbell record update and a regular
doorbell, so the NIC can always fetch the request from the queue, and PUTs keep
the queue's full depth as in `sm_db` mode. Build the consumer with DOCA 3.6 or
newer and a TMA-capable GPU target. GET, readSession acquisition, `flags::defer`,
and PUTs larger than `DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE` return
`NIXL_ERR_NOT_SUPPORTED` on a BlueFlame QP before a WQE is reserved. Multi-chunk
PUTs, deferred batches, and any shape that would submit more than one 64 B WQEBB
need the default `sm_db` mode. Host transfers, notifications, and the host data
QPs are unchanged.

Device-view layouts: this native context uses device-view ABI 5, distinct from the
earlier ABI 4, 3 and 2 context layouts. ABI 4 adds the per-lane `blue_flame` flag;
DOCA 3.6 exports a BlueFlame QP with the generic GPU doorbell tag, so the device
cannot select the notification mechanism from `nic_handler` alone. ABI 5 copies
the context's channel array and count into each view, so standard operations reach
their lane without loading the context. Standard operations read only a view's
first 48 bytes, the size of an ABI 3 or 4 view, before checking its layout ID;
later layouts add fields after them.

PUT publishes source stores from every participating thread before the leader posts
the WRITE. It publishes them at GPU scope: the source, the send queue and its
doorbell record are all in the memory of the backend's GPU. Source data written by
other threads or CTAs must be visible at GPU scope to the calling thread before the
PUT. Keep source buffers unchanged and registered until their PUT status, or a
later request's status on the same channel, returns `NIXL_SUCCESS`. That completion
permits local source reuse. A remote GPU consumer requires its own visibility
protocol before reading the target; local PUT completion alone provides no
remote-kernel synchronization.
