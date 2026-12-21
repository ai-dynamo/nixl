// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Location-hint rules shared by the client tasks.
//!
//! An empty hint list means "anywhere"; otherwise hints select this agent and/or remote owners.

/// Whether `owners` contains `owner`.
pub(crate) fn contains(owners: &[String], owner: &str) -> bool {
    owners.iter().any(|o| o == owner)
}

/// Whether the local disks are consulted: no hints, or this agent is hinted.
pub(crate) fn selects_local(hints: &[String], me: &str) -> bool {
    hints.is_empty() || contains(hints, me)
}

/// Whether another agent is hinted explicitly.
pub(crate) fn hints_remote(hints: &[String], me: &str) -> bool {
    hints.iter().any(|h| h != me)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(s: &[&str]) -> Vec<String> {
        s.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn rules() {
        assert!(selects_local(&[], "me"));
        assert!(selects_local(&v(&["a", "me"]), "me"));
        assert!(!selects_local(&v(&["a"]), "me"));
        assert!(!hints_remote(&[], "me"));
        assert!(!hints_remote(&v(&["me"]), "me"));
        assert!(hints_remote(&v(&["me", "b"]), "me"));
    }
}
