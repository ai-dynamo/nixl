// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#![forbid(unsafe_code)]

use std::net::SocketAddr;
use std::num::NonZeroUsize;

use clap::Parser;
use nixl_store_logging::init_tracing;
use nixl_store_manager::business::{Manager, ManagerConfig};
use nixl_store_manager::rpc::tcp::RpcConfig;
use nixl_store_rpc::{
    DEFAULT_READ_AHEAD_BYTES, DEFAULT_RECEIVE_BATCH_FRAMES, DEFAULT_SEND_BATCH_BYTES,
    DEFAULT_SEND_BATCH_FRAMES,
};
use tracing::{error, info};

#[derive(Parser)]
#[command(version, about)]
struct Args {
    /// Address on which the Manager TCP server listens.
    #[arg(long, default_value = "127.0.0.1:50051")]
    listen: SocketAddr,

    /// Maximum accepted connections, including incomplete registrations.
    #[arg(long, default_value = "128")]
    max_connections: NonZeroUsize,

    /// Number of incoming request queues and business workers.
    #[arg(long, default_value = "1")]
    request_queues: NonZeroUsize,

    /// TCP read-ahead buffer capacity in bytes per registered connection.
    #[arg(long, default_value_t = DEFAULT_READ_AHEAD_BYTES)]
    read_ahead_bytes: usize,

    /// TCP send batch buffer capacity in bytes per registered connection.
    #[arg(long, default_value_t = DEFAULT_SEND_BATCH_BYTES)]
    send_batch_bytes: usize,

    /// Maximum number of TCP frames sent in one batch.
    #[arg(long, default_value_t = DEFAULT_SEND_BATCH_FRAMES)]
    send_batch_frames: usize,

    /// Maximum number of received TCP frames one connection handles before
    /// the RPC thread polls other work.
    #[arg(long, default_value_t = DEFAULT_RECEIVE_BATCH_FRAMES)]
    receive_batch_frames: usize,

    /// Maximum Global slot indices per peer. A buddy segment needs about
    /// `2 * length / smallest slot size` of them.
    #[arg(long, default_value_t = ManagerConfig::default().max_global_slots_per_peer)]
    max_global_slots_per_peer: u64,
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    init_tracing("manager");
    let args = Args::parse();
    // Install Unix handlers before exposing the listener, including during startup.
    #[cfg(unix)]
    let shutdown_signal = {
        use tokio::signal::unix::{SignalKind, signal};
        let mut interrupt = signal(SignalKind::interrupt()).inspect_err(|error| {
            error!(%error, "interrupt handler setup failed");
        })?;
        let mut terminate = signal(SignalKind::terminate()).inspect_err(|error| {
            error!(%error, "termination handler setup failed");
        })?;
        async move {
            let received = tokio::select! {
                received = interrupt.recv() => received,
                received = terminate.recv() => received,
            };
            received.ok_or_else(|| std::io::Error::other("Manager signal stream closed"))
        }
    };
    #[cfg(not(unix))]
    let shutdown_signal = tokio::signal::ctrl_c();
    let config = RpcConfig {
        max_connections: args.max_connections.get(),
        incoming_request_queue_count: args.request_queues.get(),
        read_ahead_bytes: args.read_ahead_bytes,
        send_batch_bytes: args.send_batch_bytes,
        send_batch_frames: args.send_batch_frames,
        receive_batch_frames: args.receive_batch_frames,
        ..RpcConfig::new(args.listen)
    };
    let business = ManagerConfig {
        max_global_slots_per_peer: args.max_global_slots_per_peer,
        ..ManagerConfig::default()
    };
    let mut manager = Manager::start(config, business)?;
    let mut failure = manager.failure();
    info!(
        service = "manager",
        version = env!("CARGO_PKG_VERSION"),
        listen_addr = %manager.local_addr(),
        max_connections = args.max_connections.get(),
        request_queues = args.request_queues.get(),
        max_global_slots_per_peer = args.max_global_slots_per_peer,
        "Manager started"
    );

    let outcome = tokio::select! {
        signal = shutdown_signal => signal,
        reason = failure.wait_for(|reason| reason.is_some()) => {
            let reason = reason.map(|value| value.clone().unwrap())
                .unwrap_or_else(|_| "Manager failure channel closed".to_owned());
            Err(std::io::Error::other(reason))
        }
    };
    if let Err(error) = &outcome {
        error!(%error, "Manager failed; stopping");
    } else {
        info!("Manager shutdown signal received");
    }
    let shutdown = manager.shutdown();
    outcome?;
    shutdown?;
    info!("Manager stopped");
    Ok(())
}
