// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Memory registration: leaf registrations and the composite registration with rollback,
//! retirement of ranges and cleanup of orphans (see [`super::RemoteTransfer`]).

use nixl_sys::{MemType, MemoryRegion, NixlDescriptor};

use super::envelope;
use super::{Composite, RemoteTransfer, TransferError, UCX_BACKEND};
use crate::types::TransferMetadata;

/// A raw address range registered with NIXL.
#[derive(Debug)]
struct RawRegion {
    addr: usize,
    len: usize,
}

impl MemoryRegion for RawRegion {
    /// # Safety
    ///
    /// `addr`/`len` describe memory owned by the caller, who must keep it mapped until the
    /// transfer that references the region has completed (the transfer's keepalive holds it).
    unsafe fn as_ptr(&self) -> *const u8 {
        self.addr as *const u8
    }
    fn size(&self) -> usize {
        self.len
    }
}

impl NixlDescriptor for RawRegion {
    fn mem_type(&self) -> MemType {
        MemType::Dram
    }
    fn device_id(&self) -> u64 {
        0
    }
}

impl RemoteTransfer {
    /// Register `[address, address+length)` of DRAM. Exporting the metadata afterwards makes
    /// it reachable by peers. Registering the same start address twice is an error.
    ///
    /// # Safety contract
    /// The caller keeps the memory valid until [`Self::deregister_memory`] or drop.
    pub fn register_memory(&self, address: usize, length: usize) -> Result<(), TransferError> {
        if length == 0 {
            return Err(TransferError::Invalid("empty registration".into()));
        }
        if let Some(c) = &self.0.composite {
            return self.register_composite(c, address, length);
        }
        let mut regs = self.0.regs.borrow_mut();
        if regs.contains_key(&(address as u64)) {
            return Err(TransferError::Invalid("range already registered".into()));
        }
        let h = self.0.ep.agent().register_memory(
            &RawRegion {
                addr: address,
                len: length,
            },
            None,
        )?;
        regs.insert(address as u64, (length as u64, h));
        Ok(())
    }

    /// Deregister a range registered with the same address and length.
    #[doc(hidden)] // test support
    pub fn deregister_memory(&self, address: usize, length: usize) -> bool {
        if let Some(c) = &self.0.composite {
            return self.deregister_composite(c, address, length);
        }
        let mut regs = self.0.regs.borrow_mut();
        match regs.get(&(address as u64)) {
            Some((l, _)) if *l == length as u64 => {
                regs.remove(&(address as u64)); // dropping the handle deregisters
                true
            }
            _ => false,
        }
    }

    // ---- grouped contexts -------------------------------------------------------------------

    fn register_composite(
        &self,
        c: &Composite,
        address: usize,
        length: usize,
    ) -> Result<(), TransferError> {
        let (begin, len) = (address as u64, length as u64);
        if !Self::cleanup_orphans(c) || c.failed.get() || c.regs.borrow().contains_key(&begin) {
            return Err(TransferError::Invalid(
                "range already registered or transport inconsistent".into(),
            ));
        }
        for child in &c.children {
            if let Err(e) = child.register_memory(address, length) {
                if !Self::retire_range(c, begin, len) {
                    c.orphans.borrow_mut().insert(begin, len);
                    c.failed.set(true);
                }
                *c.metadata.borrow_mut() = None;
                return Err(e);
            }
        }
        c.regs.borrow_mut().insert(begin, len);
        *c.metadata.borrow_mut() = None;
        Ok(())
    }

    fn deregister_composite(&self, c: &Composite, address: usize, length: usize) -> bool {
        let (begin, len) = (address as u64, length as u64);
        if c.regs.borrow().get(&begin) != Some(&len) {
            return false;
        }
        *c.metadata.borrow_mut() = None;
        if !Self::retire_range(c, begin, len) {
            // Retain every remaining context registration and the facade record for retry.
            // Fail closed: no new local transfer or metadata export until consistency returns.
            c.failed.set(true);
            return false;
        }
        c.regs.borrow_mut().remove(&begin);
        c.failed.set(!Self::composite_consistent(c));
        true
    }

    pub(super) fn composite_metadata(
        &self,
        c: &Composite,
    ) -> Result<TransferMetadata, TransferError> {
        if c.failed.get() || !Self::composite_consistent(c) {
            return Err(TransferError::Invalid(
                "inconsistent composite UCX registrations".into(),
            ));
        }
        if let Some(m) = &*c.metadata.borrow() {
            return Ok(m.clone());
        }
        let mut parts = Vec::with_capacity(c.children.len());
        for (index, child) in c.children.iter().enumerate() {
            let md = child.local_metadata()?;
            parts.push((c.nodes[index], md.blob));
        }
        let refs: Vec<(i32, &[u8])> = parts.iter().map(|(n, b)| (*n, b.as_slice())).collect();
        let md = TransferMetadata {
            backend: UCX_BACKEND.into(),
            blob: envelope::encode_composite_metadata(&refs),
        };
        *c.metadata.borrow_mut() = Some(md.clone());
        Ok(md)
    }

    /// Every registration of the composite is registered, with its length, in every context,
    /// and no retirement is pending.
    pub(super) fn composite_consistent(c: &Composite) -> bool {
        if !c.orphans.borrow().is_empty() {
            return false;
        }
        c.regs.borrow().iter().all(|(addr, len)| {
            c.children
                .iter()
                .all(|ch| ch.0.regs.borrow().get(addr).is_some_and(|(l, _)| l == len))
        })
    }

    /// Deregister the range from every context that has it; true if all succeeded.
    pub(super) fn retire_range(c: &Composite, address: u64, length: u64) -> bool {
        let mut ok = true;
        for child in &c.children {
            let has = child.0.regs.borrow().contains_key(&address);
            if has {
                ok = child.deregister_memory(address as usize, length as usize) && ok;
            }
        }
        ok
    }

    pub(super) fn cleanup_orphans(c: &Composite) -> bool {
        let mut ok = true;
        let pending: Vec<(u64, u64)> = c.orphans.borrow().iter().map(|(a, l)| (*a, *l)).collect();
        for (address, length) in pending {
            if Self::retire_range(c, address, length) {
                c.orphans.borrow_mut().remove(&address);
            } else {
                ok = false;
            }
        }
        if ok && Self::composite_consistent(c) {
            c.failed.set(false);
        }
        ok
    }
}
