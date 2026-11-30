---
title: NVCOMP
description: Local lossless ANS compression and decompression for CUDA VRAM buffers.
---

Use NVCOMP when both buffers are on the same CUDA device. Set the local agent name as the
transfer target and explicitly select the `NVCOMP` backend. A WRITE encodes plaintext into a
frame, and a READ decodes that frame back into plaintext.

See the [NVCOMP plugin README](https://github.com/ai-dynamo/nixl/blob/main/src/plugins/nvcomp/README.md)
for build requirements, request options, and a C++ round-trip example.
