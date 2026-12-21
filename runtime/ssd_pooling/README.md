# NIXL SSD Pooling

NIXL SSD Pooling is a distributed, persistent object cache built on NIXL.
Each Agent stores objects on its local SSDs and loads them back, from its own
disks or from other Agents' disks over UCX/RDMA.
