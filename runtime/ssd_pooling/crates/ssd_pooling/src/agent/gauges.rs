// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Observable gauges of an agent: staging occupancy and the agent statistics fields.
//!
//! The callbacks run on the metric reader thread and read atomics only.

use std::sync::atomic::Ordering::Relaxed;
use std::sync::Arc;

use super::admission::Admitter;
use crate::events::notifier::ClientKeyChangeNotifier;
use crate::staging::pool::StagingGauges;
use crate::telemetry::{attr, GaugeRegistration, AGENT_KEY};
use crate::types::AgentStats;

/// Everything a gauge callback reads.
#[derive(Clone)]
pub(super) struct GaugeSources {
    pub(super) name: String,
    pub(super) slots: u64,
    pub(super) staging: Arc<StagingGauges>,
    pub(super) admitter: Arc<Admitter>,
    pub(super) notifier: Option<Arc<ClientKeyChangeNotifier>>,
}

/// The statistics of an agent, from the sources that also feed its gauges.
pub(super) fn agent_stats(
    admitter: &Admitter,
    staging: &StagingGauges,
    notifier: Option<&ClientKeyChangeNotifier>,
) -> AgentStats {
    let mut s = admitter.stats();
    s.staging_free_slots = staging.free.load(Relaxed);
    s.staging_quarantined_slots = staging.quarantined.load(Relaxed);
    s.key_change_callback_errors = notifier.map_or(0, |n| n.callback_errors());
    s
}

impl GaugeSources {
    fn stats(&self) -> AgentStats {
        agent_stats(&self.admitter, &self.staging, self.notifier.as_deref())
    }
}

type Field = fn(&AgentStats) -> u64;

/// An `AgentStats` field exported as `nixl.ssd_pooling.agent.<name>`.
struct StatGauge {
    name: &'static str,
    unit: &'static str,
    description: &'static str,
    field: Field,
}

const STAT_GAUGES: [StatGauge; 8] = [
    StatGauge {
        name: "nixl.ssd_pooling.agent.retained_handles",
        unit: "{handle}",
        description: "Batch handles not yet released",
        field: |s| s.retained_handles,
    },
    StatGauge {
        name: "nixl.ssd_pooling.agent.in_progress_batches",
        unit: "{batch}",
        description: "Batches in progress",
        field: |s| s.in_progress_batches,
    },
    StatGauge {
        name: "nixl.ssd_pooling.agent.registered_regions",
        unit: "{region}",
        description: "Registered caller memory regions",
        field: |s| s.registered_regions,
    },
    StatGauge {
        name: "nixl.ssd_pooling.agent.staging_free_slots",
        unit: "{slot}",
        description: "Free staging slots",
        field: |s| s.staging_free_slots,
    },
    StatGauge {
        name: "nixl.ssd_pooling.agent.staging_quarantined_slots",
        unit: "{slot}",
        description: "Quarantined staging slots",
        field: |s| s.staging_quarantined_slots,
    },
    StatGauge {
        name: "nixl.ssd_pooling.agent.direct_quarantined_handles",
        unit: "{handle}",
        description: "Batches with quarantined caller buffers",
        field: |s| s.direct_quarantined_handles,
    },
    StatGauge {
        name: "nixl.ssd_pooling.agent.key_change_callback_errors",
        unit: "{batch}",
        description: "Key-change callback batches that threw",
        field: |s| s.key_change_callback_errors,
    },
    StatGauge {
        name: "nixl.ssd_pooling.agent.outstanding_work",
        unit: "{unit}",
        description: "Units of work keeping the event loop awake",
        field: |s| s.outstanding_work,
    },
];

/// Register the gauges; empty while telemetry is off. Drop the result before the Agent's
/// session.
pub(super) fn register(src: GaugeSources) -> Vec<GaugeRegistration> {
    let mut out = Vec::new();
    if !crate::telemetry::enabled() {
        return out;
    }
    let s = src.clone();
    out.extend(GaugeRegistration::create(
        "nixl.ssd_pooling.staging.slots",
        "{slot}",
        "Staging slots by state",
        move |o| {
            // Atomics only. The counters change one by one, so a sample can be off by a slot
            // in flight; serving is what remains of the pool.
            let free = s.staging.free.load(Relaxed);
            let quarantined = s.staging.quarantined.load(Relaxed);
            let receiving = s.staging.receiving.load(Relaxed);
            let leased = s.slots.min(free + quarantined + receiving);
            for (state, count) in [
                ("free", free),
                ("receive", receiving),
                ("serve", s.slots - leased),
                ("quarantined", quarantined),
            ] {
                o.observe(
                    count as f64,
                    &[attr(AGENT_KEY, s.name.as_str()), attr("state", state)],
                );
            }
        },
    ));
    let s = src.clone();
    out.extend(GaugeRegistration::create(
        "nixl.ssd_pooling.staging.waiters",
        "{waiter}",
        "Acquires waiting for a staging slot",
        move |o| {
            for (i, usage) in ["SERVE", "RECEIVE"].into_iter().enumerate() {
                o.observe(
                    s.staging.waiting[i].load(Relaxed) as f64,
                    &[attr(AGENT_KEY, s.name.as_str()), attr("use", usage)],
                );
            }
        },
    ));
    for gauge in STAT_GAUGES {
        let s = src.clone();
        let field = gauge.field;
        out.extend(GaugeRegistration::create(
            gauge.name,
            gauge.unit,
            gauge.description,
            move |o| {
                o.observe(
                    field(&s.stats()) as f64,
                    &[attr(AGENT_KEY, s.name.as_str())],
                );
            },
        ));
    }
    out
}
