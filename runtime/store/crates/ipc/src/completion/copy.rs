// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use nixl_store_types::internal::{Assignment, CopyError, CopyOutcome};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

const IDLE: u64 = 0;
const STARTED: u64 = 1;
const EXCLUDED: u64 = 2;
/// Not stored: returned when the gate belongs to a later assignment.
const STALE: u64 = 3;

/// Private copy-start gates, one word per record index: `operation << 2 | decision`.
/// Preallocated per attachment; a copy needs no allocation. The operation tag
/// in every CAS keeps a stale handle from acting on a reused index.
pub(super) struct CopyGates(Box<[AtomicU64]>);
impl CopyGates {
    pub(super) fn new(capacity: usize) -> Arc<Self> {
        Arc::new(Self((0..capacity).map(|_| AtomicU64::new(0)).collect()))
    }
    fn gate(&self, a: Assignment) -> &AtomicU64 {
        &self.0[a.index.get() as usize]
    }
    fn decide(&self, a: Assignment, decision: u64) -> Result<(), u64> {
        let tag = a.operation.get() << 2;
        self.gate(a)
            .compare_exchange(
                tag | IDLE,
                tag | decision,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .map(|_| ())
            .map_err(|current| {
                if current >> 2 == a.operation.get() {
                    current & 3
                } else {
                    STALE
                }
            })
    }
}

/// Arms the gate of a new copy assignment. The connector is serialized and
/// the previous assignment of this index has retired. Stale handles of earlier
/// assignments may still exist; their CAS carries the old tag and fails.
pub(super) fn arm(gates: &Arc<CopyGates>, assignment: Assignment) -> CopyCancel {
    gates
        .gate(assignment)
        .store(assignment.operation.get() << 2 | IDLE, Ordering::Release);
    CopyCancel(Handle {
        gates: Arc::clone(gates),
        assignment,
    })
}

pub(super) fn work(gates: &Arc<CopyGates>, assignment: Assignment) -> CopyWork {
    CopyWork(Handle {
        gates: Arc::clone(gates),
        assignment,
    })
}

struct Handle {
    gates: Arc<CopyGates>,
    assignment: Assignment,
}
impl std::fmt::Debug for Handle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CopyGate")
            .field("assignment", &self.assignment)
            .finish_non_exhaustive()
    }
}

/// Local copy-start exclusion. It never writes a shared completion record.
#[derive(Debug)]
pub struct CopyCancel(Handle);

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum ExcludeError {
    #[error("copy already started; wait for its ended-access report")]
    Started,
    #[error("copy start was already excluded")]
    Excluded,
    #[error("the record index was reused by a later assignment")]
    Stale,
}
impl CopyCancel {
    /// Wins only before the worker starts. Keep the report until BufferReady,
    /// or discard it if NSClient completes without granting a buffer.
    pub fn exclude(&self) -> Result<CopyReport, ExcludeError> {
        let h = &self.0;
        h.gates
            .decide(h.assignment, EXCLUDED)
            .map(|()| CopyReport {
                gates: Arc::clone(&h.gates),
                assignment: h.assignment,
                outcome: CopyOutcome::NotStarted,
            })
            .map_err(|previous| match previous {
                STARTED => ExcludeError::Started,
                EXCLUDED => ExcludeError::Excluded,
                STALE => ExcludeError::Stale,
                _ => unreachable!("a failed gate CAS never observes Idle"),
            })
    }
}

/// One queued work item. Start it immediately before actual data access.
#[derive(Debug)]
#[must_use]
pub struct CopyWork(Handle);
impl CopyWork {
    /// Returns None when copying was excluded or the index was reused.
    /// No data access is then allowed.
    pub fn try_start(self) -> Option<StartedCopy> {
        let h = self.0;
        h.gates
            .decide(h.assignment, STARTED)
            .ok()
            .map(|()| StartedCopy(h))
    }
}

/// The worker's local copy permission. Dropping it does not report ended access.
#[derive(Debug)]
#[must_use]
pub struct StartedCopy(Handle);
impl StartedCopy {
    /// Reports the actual result to the coordinator, which alone writes CopyDone.
    ///
    /// # Safety
    /// All data access for this work item, including asynchronous access, has
    /// ended. No retained callback or worker can access the grant again. Keep
    /// actual data mappings and buffer holds alive until that condition holds.
    pub unsafe fn finish(self, result: Result<(), CopyError>) -> CopyReport {
        CopyReport {
            gates: self.0.gates,
            assignment: self.0.assignment,
            outcome: result.map_or_else(CopyOutcome::Failed, |()| CopyOutcome::Success),
        }
    }
}

/// Ended-access evidence for one assignment. Only the coordinator consumes it.
#[must_use]
pub struct CopyReport {
    gates: Arc<CopyGates>,
    assignment: Assignment,
    outcome: CopyOutcome,
}
impl std::fmt::Debug for CopyReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CopyReport")
            .field("assignment", &self.assignment)
            .field("outcome", &self.outcome)
            .finish_non_exhaustive()
    }
}
impl CopyReport {
    pub(super) fn outcome(&self) -> CopyOutcome {
        self.outcome
    }
    /// Only a gate decision for exactly this attachment and assignment creates a
    /// report, so gate identity plus assignment identifies the decided copy.
    pub(super) fn matches(&self, gates: &Arc<CopyGates>, assignment: Assignment) -> bool {
        Arc::ptr_eq(&self.gates, gates) && self.assignment == assignment
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nixl_store_types::internal::*;
    use std::sync::{Arc, Barrier};

    fn assignment() -> Assignment {
        Assignment {
            session: IpcSessionId::new(1),
            operation: IpcOperationId::new(1),
            index: RecordIndex::new(0),
        }
    }

    #[test]
    fn exclusion_prevents_every_start() {
        let gates = CopyGates::new(1);
        let cancel = arm(&gates, assignment());
        let first = work(&gates, assignment());
        let second = work(&gates, assignment());
        let report = cancel.exclude().unwrap();
        assert_eq!(report.outcome(), CopyOutcome::NotStarted);
        assert!(first.try_start().is_none());
        assert!(second.try_start().is_none());
        assert!(work(&gates, assignment()).try_start().is_none());
        assert!(matches!(cancel.exclude(), Err(ExcludeError::Excluded)));
        assert!(report.matches(&gates, assignment()));
    }

    #[test]
    fn started_work_requires_an_ended_report() {
        for result in [
            Ok(()),
            Err(CopyError::NoCopyFnRegistered),
            Err(CopyError::CallbackFailed),
            Err(CopyError::UnsupportedDevice),
            Err(CopyError::UnexpectedCopySpec),
        ] {
            let gates = CopyGates::new(1);
            let cancel = arm(&gates, assignment());
            let started = work(&gates, assignment()).try_start().unwrap();
            assert!(matches!(cancel.exclude(), Err(ExcludeError::Started)));
            assert!(work(&gates, assignment()).try_start().is_none());
            // SAFETY: this test performs no data access.
            let report = unsafe { started.finish(result) };
            assert_eq!(
                report.outcome(),
                result.map_or_else(CopyOutcome::Failed, |()| CopyOutcome::Success)
            );
            assert!(report.matches(&gates, assignment()));
            assert!(matches!(cancel.exclude(), Err(ExcludeError::Started)));
        }
    }

    #[test]
    fn start_and_exclusion_have_one_winner() {
        let gates = CopyGates::new(1);
        for n in 1..=1000 {
            let a = Assignment {
                operation: IpcOperationId::new(n),
                ..assignment()
            };
            let cancel = arm(&gates, a);
            let work = work(&gates, a);
            let barrier = Arc::new(Barrier::new(2));
            let worker_barrier = Arc::clone(&barrier);
            let worker = std::thread::spawn(move || {
                worker_barrier.wait();
                work.try_start()
            });
            let coordinator = std::thread::spawn(move || {
                barrier.wait();
                cancel.exclude()
            });
            match (worker.join().unwrap(), coordinator.join().unwrap()) {
                (Some(started), Err(ExcludeError::Started)) => {
                    // SAFETY: no data access was performed by the worker.
                    let report = unsafe { started.finish(Ok(())) };
                    assert_eq!(report.outcome(), CopyOutcome::Success);
                    assert!(report.matches(&gates, a));
                }
                (None, Ok(report)) => {
                    assert_eq!(report.outcome(), CopyOutcome::NotStarted);
                    assert!(report.matches(&gates, a));
                }
                _ => panic!("start and exclusion did not have exactly one winner"),
            }
        }
    }

    #[test]
    fn stale_handles_cannot_act_on_a_reused_index() {
        let gates = CopyGates::new(1);
        let old = assignment();
        let old_cancel = arm(&gates, old);
        let old_work = work(&gates, old);
        let new = Assignment {
            operation: IpcOperationId::new(2),
            ..old
        };
        let new_cancel = arm(&gates, new);
        assert!(old_work.try_start().is_none());
        assert!(matches!(old_cancel.exclude(), Err(ExcludeError::Stale)));
        let started = work(&gates, new).try_start().unwrap();
        assert!(matches!(new_cancel.exclude(), Err(ExcludeError::Started)));
        // SAFETY: this test performs no data access.
        let report = unsafe { started.finish(Ok(())) };
        assert!(report.matches(&gates, new));
        assert!(!report.matches(&gates, old));
    }

    #[test]
    fn reports_are_bound_to_the_attachment_and_assignment() {
        let gates = CopyGates::new(2);
        let report = arm(&gates, assignment()).exclude().unwrap();
        assert!(report.matches(&gates, assignment()));
        assert!(!report.matches(&CopyGates::new(2), assignment()));
        for wrong in [
            Assignment {
                operation: IpcOperationId::new(2),
                ..assignment()
            },
            Assignment {
                index: RecordIndex::new(1),
                ..assignment()
            },
        ] {
            assert!(!report.matches(&gates, wrong));
        }
    }
}
