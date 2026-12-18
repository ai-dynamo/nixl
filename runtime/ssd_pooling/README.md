# NIXL SSD Pooling

NIXL SSD Pooling is a distributed, persistent object cache built on [NIXL](https://github.com/ai-dynamo/nixl) (NVIDIA Inference Xfer Library). Each Agent stores objects on its local SSDs and loads them back, from its own disks or from other Agents' disks over UCX/RDMA. It is written in Rust and has a Rust API and a Python API (`nixl.ssd_pooling`).

<img src="../../fern/docs/assets/figures/nixl-ssd-pooling/NIXL_SSD_Pooling_Architecture.png" alt="NIXL SSD Pooling components and ownership" width="600">

The user documentation lives in the NIXL Fern documentation: [NIXL SSD Pooling](../../fern/docs/pages/user-guide/nixl-ssd-pooling/index.md) (published as `/nixl/user-guide/nixl-ssd-pooling`). It describes the deployment scenarios and has the guides for stores and loads, deletion and eviction, discovery, key location, metadata providers, recipes, telemetry and benchmarking. The Rust and Python examples, logging, build, test and architecture notes for developers are in [DEVELOPING.md](DEVELOPING.md).

Source layout:

* `crates/ssd_pooling`: the library. Every module has a README.md with its API and the rules for callers.
* `crates/ssd_pooling_py`: the PyO3 extension module `nixl.ssd_pooling._native`.
* `python/ssd_pooling`: the Python package.
* `docs/`: design notes and internals (peer protocol, RPC, G3 disk format, build environment, chaos and test documentation).
* `benchmark/`: load and fan-in benchmarks.
