// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Language adaptation over the public Rust Connector; no Store execution.
#![cfg(all(target_os = "linux", feature = "python"))]
mod batch;
mod buffer;
mod callback;
mod connector;
mod future;
mod process;
mod records;
mod results;
mod wait;

use pyo3::prelude::*;

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<connector::Connector>()?;
    module.add_class::<results::Status>()?;
    module.add_class::<results::PutResult>()?;
    module.add_class::<results::PlacementDescriptor>()?;
    module.add_class::<buffer::BufferRef>()?;
    module.add_class::<buffer::MemoryType>()?;
    module.add_class::<results::GetResult>()?;
    module.add_class::<results::DestinationState>()?;
    module.add_class::<future::Future>()?;
    module.add("StoreError", module.py().get_type::<results::StoreError>())?;
    module.add_class::<results::SizeResult>()?;
    module.add_class::<records::PutItem>()?;
    module.add_class::<records::GetItem>()?;
    Ok(())
}
