// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! The two responsibilities of a metadata service, configured independently.
//!
//! - [`PeerDiscoveryMethod`]: how this agent learns which peers exist and how to reach them
//!   (membership and transfer metadata). Without one, the application calls `add_peer`.
//! - [`KeyLookupMethod`]: how this agent learns which owners hold a key when the caller gave
//!   no location hint. Without one, objects without hints are served from the local disks only.

use std::fmt;

use crate::error::{Error, Result};
use crate::types::MetadataLookup;

/// How the agent discovers its peers (membership and transfer metadata).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PeerDiscoveryMethod {
    /// etcd hosts.
    Etcd {
        /// `host:port` list.
        hosts: Vec<String>,
    },
    /// Job-scoped TCPStore.
    TcpStore {
        /// Numeric IP.
        host: String,
        /// Nonzero port.
        port: u16,
        /// Unique run namespace.
        namespace: String,
    },
}

/// How the agent finds the owners of keys that carry no location hint.
///
/// Leaves room for further methods (for example a deterministic hash of the key onto the peer
/// set); a method only needs to answer `RemoteKeyLookup::find_remote`.
#[derive(Clone)]
pub enum KeyLookupMethod {
    /// etcd key catalog; keys are announced by their owners. Needs
    /// [`PeerDiscoveryMethod::Etcd`] on the same hosts.
    Etcd {
        /// `host:port` list.
        hosts: Vec<String>,
    },
    /// TCPStore key catalog. Needs [`PeerDiscoveryMethod::TcpStore`] on the same server and
    /// namespace.
    TcpStore {
        /// Numeric IP.
        host: String,
        /// Nonzero port.
        port: u16,
        /// Unique run namespace.
        namespace: String,
    },
    /// Caller supplied lookup; combines with any discovery method (or none).
    Callback(MetadataLookup),
}

impl fmt::Debug for KeyLookupMethod {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Etcd { hosts } => f.debug_struct("Etcd").field("hosts", hosts).finish(),
            Self::TcpStore {
                host,
                port,
                namespace,
            } => f
                .debug_struct("TcpStore")
                .field("host", host)
                .field("port", port)
                .field("namespace", namespace)
                .finish(),
            Self::Callback(_) => f.write_str("Callback(..)"),
        }
    }
}

impl KeyLookupMethod {
    /// Whether the agent announces the keys it stores to a catalog (etcd, TCPStore).
    pub(crate) fn announces_keys(&self) -> bool {
        !matches!(self, Self::Callback(_))
    }
}

/// What the configuration selects.
#[derive(Clone, Debug, Default)]
pub(crate) struct EffectiveMethods {
    pub(crate) discovery: Option<PeerDiscoveryMethod>,
    pub(crate) lookup: Option<KeyLookupMethod>,
}

impl EffectiveMethods {
    /// Reject combinations the first version cannot run.
    ///
    /// A catalog lookup resolves an owner through the member records of the same service, so it
    /// needs that service as discovery. TCPStore discovery keeps its disk catalog inside the
    /// member slot and cannot be split from the lookup yet.
    // Not collapsible: a guard (`if d != k`) would let equal hosts fall through to the arms below,
    // which reject them.
    #[allow(clippy::collapsible_match)]
    pub(crate) fn validate(&self) -> Result<()> {
        match (&self.discovery, &self.lookup) {
            (
                Some(PeerDiscoveryMethod::Etcd { hosts: d }),
                Some(KeyLookupMethod::Etcd { hosts: k }),
            ) => {
                if d != k {
                    return Err(Error::invalid(
                        "key_lookup_method etcd must use the same hosts as peer_discovery_method etcd",
                    ));
                }
            }
            (None, Some(KeyLookupMethod::Etcd { .. })) => {
                return Err(Error::invalid(
                    "key_lookup_method etcd needs peer_discovery_method etcd",
                ));
            }
            (_, Some(KeyLookupMethod::Etcd { .. })) => {
                return Err(Error::invalid(
                    "key_lookup_method etcd needs peer_discovery_method etcd, not tcpstore",
                ));
            }
            (
                Some(PeerDiscoveryMethod::TcpStore { .. }),
                Some(KeyLookupMethod::TcpStore { .. }),
            ) => {
                if self.discovery_tcpstore_endpoint() != self.lookup_tcpstore_endpoint() {
                    return Err(Error::invalid(
                        "key_lookup_method tcpstore must use the same server and namespace as peer_discovery_method tcpstore",
                    ));
                }
            }
            (_, Some(KeyLookupMethod::TcpStore { .. })) => {
                return Err(Error::invalid(
                    "key_lookup_method tcpstore needs peer_discovery_method tcpstore",
                ));
            }
            (Some(PeerDiscoveryMethod::TcpStore { .. }), _) => {
                return Err(Error::invalid(
                    "peer_discovery_method tcpstore needs key_lookup_method tcpstore (discovery without key lookup is supported for etcd only)",
                ));
            }
            _ => {}
        }
        Ok(())
    }

    fn discovery_tcpstore_endpoint(&self) -> Option<(&str, u16, &str)> {
        match &self.discovery {
            Some(PeerDiscoveryMethod::TcpStore {
                host,
                port,
                namespace,
            }) => Some((host, *port, namespace)),
            _ => None,
        }
    }

    fn lookup_tcpstore_endpoint(&self) -> Option<(&str, u16, &str)> {
        match &self.lookup {
            Some(KeyLookupMethod::TcpStore {
                host,
                port,
                namespace,
            }) => Some((host, *port, namespace)),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::types::AgentConfig;

    fn hosts(h: &str) -> Vec<String> {
        vec![h.to_owned()]
    }

    fn etcd_discovery(h: &str) -> Option<PeerDiscoveryMethod> {
        Some(PeerDiscoveryMethod::Etcd { hosts: hosts(h) })
    }

    fn etcd_lookup(h: &str) -> Option<KeyLookupMethod> {
        Some(KeyLookupMethod::Etcd { hosts: hosts(h) })
    }

    fn tcpstore_discovery(port: u16, ns: &str) -> Option<PeerDiscoveryMethod> {
        Some(PeerDiscoveryMethod::TcpStore {
            host: "10.0.0.1".into(),
            port,
            namespace: ns.into(),
        })
    }

    fn tcpstore_lookup(port: u16, ns: &str) -> Option<KeyLookupMethod> {
        Some(KeyLookupMethod::TcpStore {
            host: "10.0.0.1".into(),
            port,
            namespace: ns.into(),
        })
    }

    fn callback() -> KeyLookupMethod {
        KeyLookupMethod::Callback(Arc::new(|_| Ok(Default::default())))
    }

    fn config(
        discovery: Option<PeerDiscoveryMethod>,
        lookup: Option<KeyLookupMethod>,
    ) -> AgentConfig {
        AgentConfig {
            name: "a".into(),
            peer_discovery_method: discovery,
            key_lookup_method: lookup,
            ..Default::default()
        }
    }

    fn rejected(c: &AgentConfig) -> String {
        c.validate().unwrap_err().to_string()
    }

    #[test]
    fn default_selects_neither() {
        let c = config(None, None);
        c.validate().unwrap();
        let m = c.effective_methods();
        assert!(m.discovery.is_none() && m.lookup.is_none());
    }

    #[test]
    fn independent_configurations_are_accepted() {
        let h = "http://h:1";
        for (d, k) in [
            (etcd_discovery(h), etcd_lookup(h)),
            (etcd_discovery(h), None),
            (etcd_discovery(h), Some(callback())),
            (None, Some(callback())),
            (tcpstore_discovery(5, "n"), tcpstore_lookup(5, "n")),
        ] {
            config(d.clone(), k.clone())
                .validate()
                .unwrap_or_else(|e| panic!("{d:?} + {k:?}: {e}"));
        }
    }

    #[test]
    fn a_catalog_lookup_needs_its_own_service_as_discovery() {
        let h = "http://h:1";
        assert_eq!(
            rejected(&config(None, etcd_lookup(h))),
            "key_lookup_method etcd needs peer_discovery_method etcd"
        );
        assert!(
            rejected(&config(tcpstore_discovery(5, "n"), etcd_lookup(h))).contains("not tcpstore")
        );
        assert!(
            rejected(&config(etcd_discovery(h), etcd_lookup("http://other:1")))
                .contains("same hosts")
        );
        assert_eq!(
            rejected(&config(None, tcpstore_lookup(5, "n"))),
            "key_lookup_method tcpstore needs peer_discovery_method tcpstore"
        );
        assert!(
            rejected(&config(etcd_discovery(h), tcpstore_lookup(5, "n")))
                .contains("needs peer_discovery_method tcpstore")
        );
        assert!(
            rejected(&config(tcpstore_discovery(5, "n"), tcpstore_lookup(5, "m")))
                .contains("same server and namespace")
        );
        assert!(
            rejected(&config(tcpstore_discovery(5, "n"), tcpstore_lookup(6, "n")))
                .contains("same server and namespace")
        );
    }

    #[test]
    fn tcpstore_discovery_cannot_drop_its_lookup_yet() {
        for k in [None, Some(callback())] {
            assert!(rejected(&config(tcpstore_discovery(5, "n"), k))
                .contains("discovery without key lookup is supported for etcd only"));
        }
    }

    #[test]
    fn replay_needs_a_catalog_or_a_callback() {
        let h = "http://h:1";
        let mut c = config(etcd_discovery(h), None);
        c.replay_existing_keys = true;
        assert!(rejected(&c).contains("replay_existing_keys needs"));
        c.key_lookup_method = Some(callback());
        assert!(rejected(&c).contains("replay_existing_keys needs"));
        c.key_lookup_method = etcd_lookup(h);
        c.validate().unwrap();
        c.key_lookup_method = None;
        c.key_change_callback = Some(Arc::new(|_| Ok(())));
        c.validate().unwrap();
    }
}
