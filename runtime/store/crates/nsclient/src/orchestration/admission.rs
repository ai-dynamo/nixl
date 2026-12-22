// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Admission of new operations.
//!
//! New work is bounded where it enters: an operation is admitted only when its
//! session, the whole process and, for a GET, the completion credit pool all
//! have room. Admitted work always makes progress, so these limits bound every
//! queue behind them.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use nixl_store_types::internal::IpcSessionId;
use thiserror::Error;

use super::{OrchestrationConfig, lock};

/// Why an operation was not admitted. None of them has any effect on a peer.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
pub enum AdmissionError {
    /// The session, the process or the credit pool is at its limit.
    #[error("the NSClient is at an admission limit")]
    Busy,
    /// The session is not open.
    #[error("the session is unknown")]
    UnknownSession,
    /// The session or the whole NSClient no longer admits work.
    #[error("admission is closed")]
    Closed,
    /// The session id is already open.
    #[error("the session is already open")]
    DuplicateSession,
    /// The maximum number of sessions is already open.
    #[error("too many sessions are open")]
    TooManySessions,
}

/// One live session's count.
#[derive(Debug)]
struct SessionCount {
    limit: usize,
    active: usize,
    open: bool,
}

/// The limits and the live counts, guarded by one short mutex.
#[derive(Debug)]
struct Counts {
    max_sessions: usize,
    process_limit: usize,
    session_limit: usize,
    active: usize,
    /// The size of the GET completion credit pool.
    credits: usize,
    free_credits: usize,
    closed: bool,
    sessions: HashMap<IpcSessionId, SessionCount>,
}

/// The slot an admitted operation holds until it retires.
///
/// Dropping the permit returns the operation's slot in the session and process
/// counts, so a retired operation can never leak one.
#[derive(Debug)]
pub struct OperationPermit {
    shared: Arc<Mutex<Counts>>,
    session: IpcSessionId,
}

impl Drop for OperationPermit {
    fn drop(&mut self) {
        let mut counts = lock(&self.shared);
        counts.active -= 1;
        if let Some(session) = counts.sessions.get_mut(&self.session) {
            session.active -= 1;
            if !session.open && session.active == 0 {
                counts.sessions.remove(&self.session);
            }
        }
    }
}

/// A GET's claim on the storage of one completion held by the Manager layer.
///
/// Dropping the credit returns it. The credit is dropped once the delivery of
/// the GET's completion is resolved.
#[derive(Debug)]
pub struct CompletionCredit {
    shared: Arc<Mutex<Counts>>,
}

impl Drop for CompletionCredit {
    fn drop(&mut self) {
        lock(&self.shared).free_credits += 1;
    }
}

/// Counts the live operations and decides which new ones are admitted.
#[derive(Clone, Debug)]
pub struct Admission {
    shared: Arc<Mutex<Counts>>,
}

impl Admission {
    /// Creates an admission controller with the limits of `config`.
    pub fn new(config: &OrchestrationConfig) -> Self {
        Self {
            shared: Arc::new(Mutex::new(Counts {
                max_sessions: config.max_sessions,
                process_limit: config.process_admission_limit,
                session_limit: config.session_admission_limit,
                active: 0,
                credits: config.get_completion_credits,
                free_credits: config.get_completion_credits,
                closed: false,
                sessions: HashMap::new(),
            })),
        }
    }

    /// Starts admitting operations for `session`, up to the configured
    /// session limit.
    ///
    /// The limit counts an operation until it retires, which can be after the
    /// connector got its result and reused its completion record. The record
    /// capacity therefore does not lower the limit: the records already bound
    /// the unfinished operations, and a lower limit would refuse a reused
    /// record while an earlier operation cleans up.
    ///
    /// Returns an error if admission is closed, the session is already open, or
    /// the maximum number of sessions is open.
    pub fn open_session(&self, session: IpcSessionId) -> Result<(), AdmissionError> {
        let mut counts = lock(&self.shared);
        if counts.closed {
            return Err(AdmissionError::Closed);
        }
        if counts.sessions.contains_key(&session) {
            return Err(AdmissionError::DuplicateSession);
        }
        // A closed session stays in the map until its operations retire, but
        // it no longer counts as an attachment.
        let open = counts.sessions.values().filter(|count| count.open).count();
        if open >= counts.max_sessions {
            return Err(AdmissionError::TooManySessions);
        }
        let limit = counts.session_limit;
        counts.sessions.insert(
            session,
            SessionCount {
                limit,
                active: 0,
                open: true,
            },
        );
        Ok(())
    }

    /// Stops admitting operations for `session`.
    ///
    /// Operations already admitted keep their slots until they retire. Does
    /// nothing for an unknown session.
    pub fn close_session(&self, session: IpcSessionId) {
        let mut counts = lock(&self.shared);
        if let Some(count) = counts.sessions.get_mut(&session) {
            count.open = false;
            if count.active == 0 {
                counts.sessions.remove(&session);
            }
        }
    }

    /// The most sessions open at once.
    pub fn max_sessions(&self) -> usize {
        lock(&self.shared).max_sessions
    }

    /// Stops admitting operations for every session, as the first step of shutdown.
    pub fn close(&self) {
        lock(&self.shared).closed = true;
    }

    /// Admits a PUT or upsert for `session`, or says why not.
    ///
    /// Returns [`AdmissionError::Busy`] when the session or process limit has
    /// no room. A refused operation leaves nothing behind.
    pub fn admit_put(&self, session: IpcSessionId) -> Result<OperationPermit, AdmissionError> {
        self.admit(session, false)
    }

    /// Admits a clear for `session`, or says why not.
    ///
    /// Returns [`AdmissionError::Busy`] when the session or process limit has
    /// no room. A refused operation leaves nothing behind.
    pub fn admit_clear(&self, session: IpcSessionId) -> Result<OperationPermit, AdmissionError> {
        self.admit(session, false)
    }

    /// Admits a size query for `session`, or says why not.
    ///
    /// Returns [`AdmissionError::Busy`] when the session or process limit has
    /// no room. A refused operation leaves nothing behind.
    pub fn admit_size_query(
        &self,
        session: IpcSessionId,
    ) -> Result<OperationPermit, AdmissionError> {
        self.admit(session, false)
    }

    /// Admits a GET for `session`, or says why not.
    ///
    /// Besides its permit the GET gets a completion credit, which is held until
    /// the delivery of its completion is resolved. Returns
    /// [`AdmissionError::Busy`] when the session limit, the process limit or the
    /// credit pool has no room. A refused operation leaves nothing behind.
    pub fn admit_get(
        &self,
        session: IpcSessionId,
    ) -> Result<(OperationPermit, CompletionCredit), AdmissionError> {
        let permit = self.admit(session, true)?;
        let credit = CompletionCredit {
            shared: Arc::clone(&self.shared),
        };
        Ok((permit, credit))
    }

    /// Returns the number of admitted operations that have not retired.
    pub fn active_operations(&self) -> usize {
        lock(&self.shared).active
    }

    /// Returns the number of GET completion credits not yet returned: those of
    /// live GETs and of completions the Manager layer has not accepted yet.
    pub fn completion_credits_in_use(&self) -> usize {
        let counts = lock(&self.shared);
        counts.credits - counts.free_credits
    }

    /// Returns the number of admitted, unretired operations of `session`, or
    /// `None` if the session is unknown or fully closed.
    pub fn session_operations(&self, session: IpcSessionId) -> Option<usize> {
        lock(&self.shared).sessions.get(&session).map(|s| s.active)
    }

    /// Counts one more operation for `session`, taking a credit when
    /// `takes_credit` is set. All counts change together.
    fn admit(
        &self,
        session: IpcSessionId,
        takes_credit: bool,
    ) -> Result<OperationPermit, AdmissionError> {
        let mut counts = lock(&self.shared);
        // Borrow the fields separately, so the session entry is looked up once.
        let counts = &mut *counts;
        if counts.closed {
            return Err(AdmissionError::Closed);
        }
        let entry = counts
            .sessions
            .get_mut(&session)
            .ok_or(AdmissionError::UnknownSession)?;
        if !entry.open {
            return Err(AdmissionError::Closed);
        }
        let busy = entry.active >= entry.limit
            || counts.active >= counts.process_limit
            || (takes_credit && counts.free_credits == 0);
        if busy {
            return Err(AdmissionError::Busy);
        }
        counts.active += 1;
        if takes_credit {
            counts.free_credits -= 1;
        }
        entry.active += 1;
        Ok(OperationPermit {
            shared: Arc::clone(&self.shared),
            session,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const S1: IpcSessionId = IpcSessionId::new(1);
    const S2: IpcSessionId = IpcSessionId::new(2);
    const BUSY: AdmissionError = AdmissionError::Busy;

    fn admission(session: usize, process: usize, credits: usize) -> Admission {
        let config = OrchestrationConfig {
            session_admission_limit: session,
            process_admission_limit: process,
            get_completion_credits: credits,
            ..OrchestrationConfig::default()
        };
        config.validate().unwrap();
        let admission = Admission::new(&config);
        admission.open_session(S1).unwrap();
        admission.open_session(S2).unwrap();
        admission
    }

    #[test]
    fn admission_enforces_limits_credits_closure_and_session_identity() {
        let session = admission(2, 10, 20);
        let first = session.admit_put(S1).unwrap();
        let _second = session.admit_put(S1).unwrap();
        assert_eq!(session.admit_put(S1).unwrap_err(), BUSY);
        session.admit_put(S2).unwrap();
        drop(first);
        session.admit_put(S1).unwrap();

        let process = admission(2, 2, 20);
        let _a = process.admit_put(S1).unwrap();
        let _b = process.admit_put(S2).unwrap();
        assert_eq!(process.admit_put(S1).unwrap_err(), BUSY);
        assert_eq!(process.active_operations(), 2);

        let credits = admission(1, 1, 2);
        let (permit, credit) = credits.admit_get(S1).unwrap();
        // The operation retires, but its completion is still queued.
        drop(permit);
        let (second, _credit) = credits.admit_get(S1).unwrap();
        drop(second);
        assert_eq!(credits.admit_get(S1).unwrap_err(), BUSY);
        // A retired GET's credit stays in use until its completion is accepted.
        assert_eq!(credits.active_operations(), 0);
        assert_eq!(credits.completion_credits_in_use(), 2);
        // A PUT needs no credit.
        credits.admit_put(S1).unwrap();
        drop(credit);
        assert_eq!(credits.completion_credits_in_use(), 1);
        credits.admit_get(S1).unwrap();

        let refused = admission(1, 10, 11);
        let _held = refused.admit_put(S1).unwrap();
        assert_eq!(refused.admit_get(S1).unwrap_err(), BUSY);
        assert_eq!(refused.active_operations(), 1);
        refused.admit_get(S2).unwrap();

        let session = admission(5, 10, 20);
        let held = session.admit_put(S1).unwrap();
        session.close_session(S1);
        assert_eq!(session.admit_put(S1).unwrap_err(), AdmissionError::Closed);
        assert_eq!(session.session_operations(S1), Some(1));
        drop(held);
        assert_eq!(session.session_operations(S1), None);
        assert_eq!(
            session.admit_put(S1).unwrap_err(),
            AdmissionError::UnknownSession
        );

        let closed = admission(5, 10, 20);
        let held = closed.admit_put(S1).unwrap();
        closed.close();
        assert_eq!(closed.admit_put(S2).unwrap_err(), AdmissionError::Closed);
        let third = IpcSessionId::new(3);
        assert_eq!(
            closed.open_session(third).unwrap_err(),
            AdmissionError::Closed
        );
        drop(held);
        assert_eq!(closed.active_operations(), 0);

        let duplicate = admission(5, 10, 20);
        let error = duplicate.open_session(S1).unwrap_err();
        assert_eq!(error, AdmissionError::DuplicateSession);

        let config = OrchestrationConfig {
            max_sessions: 2,
            ..OrchestrationConfig::default()
        };
        let full = Admission::new(&config);
        full.open_session(S1).unwrap();
        full.open_session(S2).unwrap();
        let third = IpcSessionId::new(3);
        assert_eq!(
            full.open_session(third).unwrap_err(),
            AdmissionError::TooManySessions
        );
        // A closed session that still has an operation frees its place.
        let _held = full.admit_put(S1).unwrap();
        full.close_session(S1);
        full.open_session(third).unwrap();
        assert_eq!(full.session_operations(S1), Some(1));
    }
}
