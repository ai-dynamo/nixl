---
title: NVCOMP
description: Local lossless ANS compression and decompression for CUDA VRAM buffers.
---

Use NVCOMP when both buffers are on the same CUDA device. Set the local agent name as the
transfer target and explicitly select the `NVCOMP` backend. A WRITE encodes plaintext into a
frame, and a READ decodes that frame back into plaintext.

The `nixl-cu13` wheel includes the NIXL NVCOMP plugin and loads the
[CUDA 13 nvCOMP runtime](https://developer.nvidia.com/nvcomp-downloads) from a separate
installation. Add the runtime library directory to `LD_LIBRARY_PATH` so the loader can
find `libnvcomp.so.6`. Compacted ANS frames require nvCOMP 6.1 or later on the decoder.
Check the installed runtime version, since `libnvcomp.so.6` identifies only the major
version. Other NIXL backends do not require nvCOMP.

See the [NVCOMP plugin README](https://github.com/ai-dynamo/nixl/blob/main/src/plugins/nvcomp/README.md)
for build requirements, request options, and a C++ round-trip example.
