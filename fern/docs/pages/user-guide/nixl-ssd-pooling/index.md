---
title: NIXL SSD Pooling
description: NIXL SSD Pooling is a distributed, persistent object cache that stores objects on SSDs and loads them from local or remote disks over NIXL.
---

NIXL SSD Pooling (NSP) is a distributed, persistent object cache built on the [NVIDIA Inference Xfer Library (NIXL)](https://github.com/ai-dynamo/nixl). Each Agent stores objects on SSDs and loads them back, from its own disks or from the disks of other Agents over UCX/RDMA. NSP is written in Rust and has a Rust API and a Python API.

An application, called the framework here, embeds one Agent in each process that owns SSDs. The framework stores and loads objects by key, and the Agents move the data between disks and memory without a central server. Stored objects stay on disk across restarts, and the Agent recovers them when it starts again. When a disk fills up, NSP can evict old objects, or the framework can delete objects itself.

NSP can manage peer and key metadata itself, with etcd or a PyTorch TCPStore. A framework that already tracks keys and peers can instead manage the metadata and tell the Agents where keys live. This gives two typical deployments.

### Scenario 1: NSP-managed metadata

<div className="diagram-light">
<Frame caption="Scenario 1: NSP-managed metadata">
<img src="../../../assets/figures/nixl-ssd-pooling/scenario-etcd-light.svg" alt="NSP integrated into a framework, with metadata managed by NSP through etcd" />
</Frame>
</div>
<div className="diagram-dark">
<Frame caption="Scenario 1: NSP-managed metadata">
<img src="../../../assets/figures/nixl-ssd-pooling/scenario-etcd-dark.svg" alt="NSP integrated into a framework, with metadata managed by NSP through etcd" />
</Frame>
</div>

The framework runs one Agent per node and treats NSP as a blackbox. All Agents use the same etcd for peer discovery and for finding the owner of a key, so they find each other without help from the framework. The framework only asks to store and load objects by key and never says which Agent owns a key. A store lands on the disks of the calling Agent. A load asks etcd for the owner and reads the object from the owner's disks over UCX/RDMA. Eviction keeps the disks from filling up, and after a restart an Agent announces the keys on its disks again. The [blackbox recipe](/nixl/user-guide/nixl-ssd-pooling/recipes/blackbox) shows the complete setup.

### Scenario 2: framework-managed metadata

<div className="diagram-light">
<Frame caption="Scenario 2: framework-managed metadata">
<img src="../../../assets/figures/nixl-ssd-pooling/scenario-framework-light.svg" alt="NSP integrated into a framework, with metadata managed by the framework" />
</Frame>
</div>
<div className="diagram-dark">
<Frame caption="Scenario 2: framework-managed metadata">
<img src="../../../assets/figures/nixl-ssd-pooling/scenario-framework-dark.svg" alt="NSP integrated into a framework, with metadata managed by the framework" />
</Frame>
</div>

The framework keeps its own index of which Agent owns which key, and it connects the Agents itself. It hands the transfer information of each Agent to the other nodes over its own control channel. The Agents use no external database. The framework chooses the owner of every key and names it as a location hint with each store and load. An Agent reports the keys that became readable through a notification callback, so the framework can keep its index current. The framework also decides what to delete, so the Agents do not evict objects on their own. The [kvcr](/nixl/user-guide/nixl-ssd-pooling/recipes/kvcr) and [indexed](/nixl/user-guide/nixl-ssd-pooling/recipes/indexed) recipes show two variants of this scenario.

Peer discovery and key lookup are separate settings, so other combinations are possible, for example etcd for discovery only, or a callback that finds the owner of a key. See [Discovery and Key Lookup](/nixl/user-guide/nixl-ssd-pooling/discovery-key-lookup) for the valid combinations.

## Architecture

<img src="../../../assets/figures/nixl-ssd-pooling/NIXL_SSD_Pooling_Architecture.png" alt="NIXL SSD Pooling components and ownership" width="600" />

An NSP Agent is thread-safe. Any number of application threads can share one NSP Agent and call it at the same time. Callbacks that you register, such as the key-change callback and a lookup callback, run on NSP threads. They must return quickly and must not call back into the NSP Agent.

## Where to go next

[Agent Initialization](/nixl/user-guide/nixl-ssd-pooling/agent-initialization) shows how to create and start an Agent. [Stores and Loads](/nixl/user-guide/nixl-ssd-pooling/store) explains where objects are placed and how they are loaded, and [Delete and Eviction](/nixl/user-guide/nixl-ssd-pooling/delete) how objects are removed and how full disks make room. [Key Location](/nixl/user-guide/nixl-ssd-pooling/key-location) and [Metadata Providers](/nixl/user-guide/nixl-ssd-pooling/metadata-providers) describe how keys are found and reported. The [recipes](/nixl/user-guide/nixl-ssd-pooling/recipes) are complete, runnable setups. [Telemetry](/nixl/user-guide/nixl-ssd-pooling/telemetry) covers traces and metrics, and [Benchmarking](/nixl/user-guide/nixl-ssd-pooling/benchmarking) measures load bandwidth and latency. To build NSP with NIXL, see [Building NIXL from Source](/nixl/developer-guide/building-nixl-from-source).
