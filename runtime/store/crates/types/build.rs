// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let protoc = protoc_bin_vendored::protoc_bin_path()?;
    // SAFETY: the build script is single-threaded; no other thread reads the
    // environment while PROTOC is set.
    unsafe {
        std::env::set_var("PROTOC", protoc);
    }

    prost_build::Config::new()
        // Boxed so that an optional proposal does not grow every `Message`.
        .boxed(".nixl.store.manager.v2.StartPutRequest.local_proposal")
        // A replacement can carry two references. Box one reference in the
        // uncommon Local fence so it does not inflate every decoded frame.
        .boxed(".nixl.store.manager.v2.ResolveReadFence.old_slot_ref")
        .compile_protos(&["proto/manager.proto"], &["proto"])?;

    println!("cargo:rerun-if-changed=proto/manager.proto");
    Ok(())
}
