# NIXL Usage Examples

## Overview

The purpose of this document is to provide references to NIXL usage examples in different contexts.

## RL Post-Training

### Weight transfers

In reinforcement learning (RL) post-training, weight transfer refers to copying the trainer’s updated model parameters to the inference workers used in the rollout process.

Model weights are typically sharded across both training and inference workers. An efficient transfer design should:

- Parallelize transfers across all training workers to use as much of the available network bandwidth as possible.
- Transfer locally available shards without gathering the full model onto a training worker.
- Account for the shards each inference worker owns to avoid transferring unused model weights to these workers.

There are multiple designs to achieve these goals with different trade-offs:
1. `Pull Mode`: Training workers prepare the weights and announce readiness. Inference workers initiate pull transfers and install the weights.
    - The trainer does not need to know the inference setup, and multiple inference engines can operate independently.
    - In the `Async Pull Mode` variant, each inference worker pulls published weights from a staging buffer independently of the trainer and the other inference workers.
    - In the `Async Pull Mode with Storage` variant, training workers publish model weights to storage workers. Inference workers then pull the weights from those storage workers.
2. `Push Mode`: Training workers prepare the weights to match inference engine requirements and push them to inference workers.
    - **Simplicity:** Apart from pausing and resuming the inference engines, the update is one-sided.
    - **Reduced elasticity and fault tolerance:** Training workers must know the complete inference setup.
3. `Collective Mode`: Training workers prepare the weights, all workers participate in the transfer, and inference workers install the weights.
    - **Most opportunity for transfer optimization:** Because all workers participate, they can coordinate transfers across the full system topology to use as much of the available bandwidth as possible.
    - **Limited elasticity and fault tolerance:** Training and inference workers must maintain a shared collective group.

NIXL's unique combination of performance, flexibility, and easy-to-use APIs makes it a great backend for implementing any of these strategies, allowing the user to select a design based on their needs.

#### Framework-agnostic libraries

1. [ModelExpress RL](https://github.com/ai-dynamo/modelexpress/tree/main/docs/rl)
    - Implements an `Async Pull Mode` design.
    - [Prime-RL](https://github.com/PrimeIntellect-ai/prime-rl) provides an integration example.
2. [vLLM](https://github.com/vllm-project/vllm) Weight Transfer API [sharded_rdt](https://docs.vllm.ai/en/stable/training/weight_transfer/sharded_rdt/) backend
    - Implements a `Pull Mode` design.
    - [SkyRL](https://github.com/novasky-ai/skyrl) provides an integration example with a Megatron trainer.
    - Discussed in [Large-Scale Sharded Weight Transfer with Ray Direct Transport (RDT) in vLLM](https://vllm.ai/blog/2026-08-22-rdt-weight-transfer).
3. [TorchStore](https://github.com/meta-pytorch/torchstore)
    - TorchStore supports `Pull Mode` for direct transfers and `Async Pull Mode with Storage` when using storage workers.
    - [TitanRL](https://github.com/pytorch/torchtitan/blob/main/torchtitan/rl/README.md) provides an integration example.

#### RL frameworks

1. [Prime-RL](https://github.com/PrimeIntellect-ai/prime-rl)
    - The [MX backend](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/src/prime_rl/transports/weights/modelexpress.py) integrates ModelExpress RL.
    - The [NIXL backend](https://github.com/PrimeIntellect-ai/prime-rl/tree/main/src/prime_rl/transports/weights/nixl) implements a `Pull Mode` design with details discussed in [GLM-5.2 RL weight transfer in 4 seconds using NIXL and ModelExpress](https://www.primeintellect.ai/blog/nixl-modelexpress-weight-transfer).
2. [Miles](https://github.com/radixark/miles)
    - The [P2P protocol](https://github.com/radixark/miles/blob/main/docs/advanced/p2p-weight-transfer.md) implements a `Push Mode` design with NIXL as an optional backend.
3. [verl](https://github.com/verl-project/verl)
    - The [sharded_nixl backend](https://github.com/verl-project/verl/pull/8395) implements a `Collective Mode` design.
4. [SkyRL](https://github.com/novasky-ai/skyrl)
    - Integrates the vLLM `sharded_rdt` Weight Transfer backend.
5. [TitanRL](https://github.com/pytorch/torchtitan/blob/main/torchtitan/rl/README.md)
    - Integrates TorchStore.
