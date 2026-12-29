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

use std::error::Error;
use std::io;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use clap::Parser;
use nixl_store_logging::{abort_on_panic, init_tracing};
use nixl_store_nsclient::frontend::{
    IpcListener, OfferedRegions, SessionReplies, StopOutcome, shut_down,
};
use nixl_store_nsclient::manager_connection::ManagerConnection;
use nixl_store_nsclient::orchestration::{
    AcquireSeqGenerator, NixlTransferBackend, Orchestrator, PeerMetadataCache, SharedServices,
    StagingPool,
};
use nixl_store_nsclient::rpc::RpcConfig;
use nixl_store_nsclient::settings::Settings;
use nixl_store_nsclient::{CoreError, NsClientConfig, NsClientRuntime, new_instance_id};
use nixl_store_rpc::{read_ahead_capacity, send_batch_capacity, validate_nonzero};
use nixl_store_types::api::IdentifierLimits;
use tokio::sync::watch;
use tracing::{error, info};

/// The identifier limits of the Manager protocol and of connector sessions.
const LIMITS: IdentifierLimits = IdentifierLimits::new(4096, 1024);

/// Command-line options override the corresponding config file settings.
#[derive(Parser)]
#[command(version, about)]
struct Args {
    /// TOML config file; `nsclient.example.toml` lists its keys.
    #[arg(long)]
    config: Option<PathBuf>,
    /// Manager control-plane address [default: 127.0.0.1:50051].
    #[arg(long)]
    manager: Option<SocketAddr>,
    /// TCP read-ahead buffer capacity in bytes [default: 32768].
    #[arg(long)]
    read_ahead_bytes: Option<usize>,
    /// TCP send batch buffer capacity in bytes [default: 32768].
    #[arg(long)]
    send_batch_bytes: Option<usize>,
    /// Maximum number of frames in one TCP send batch [default: 32].
    #[arg(long)]
    send_batch_frames: Option<usize>,
    /// Maximum number of received TCP frames handled before the RPC worker
    /// polls other work [default: 32].
    #[arg(long)]
    receive_batch_frames: Option<usize>,
    /// Socket path that connectors attach to; required here or in the file.
    #[arg(long)]
    socket: Option<PathBuf>,
    /// Seconds that stopping the IPC listener and the orchestrator may take
    /// [default: 10].
    #[arg(long)]
    shutdown_grace: Option<u64>,
}

/// Reads the config file that `--config` names, if any, applies the options
/// over it and builds the memory configuration.
fn load(args: &Args) -> Result<(Settings, NsClientConfig), Box<dyn Error>> {
    let settings = match &args.config {
        Some(path) => Settings::load(path)?,
        None => Settings::default(),
    };
    resolve(args, settings)
}

/// Applies each option given in `args` over `settings`, checks that a socket
/// path is set and builds the memory configuration.
fn resolve(
    args: &Args,
    mut settings: Settings,
) -> Result<(Settings, NsClientConfig), Box<dyn Error>> {
    if let Some(manager) = args.manager {
        settings.manager = manager;
    }
    if let Some(bytes) = args.read_ahead_bytes {
        read_ahead_capacity(bytes)?;
        settings.rpc_read_ahead_bytes = bytes;
    }
    if let Some(bytes) = args.send_batch_bytes {
        send_batch_capacity(bytes)?;
        settings.rpc_send_batch_bytes = bytes;
    }
    if let Some(frames) = args.send_batch_frames {
        validate_nonzero("send_batch_frames", frames)?;
        settings.rpc_send_batch_frames = frames;
    }
    if let Some(frames) = args.receive_batch_frames {
        validate_nonzero("receive_batch_frames", frames)?;
        settings.rpc_receive_batch_frames = frames;
    }
    if let Some(socket) = &args.socket {
        settings.socket = Some(socket.clone());
    }
    if let Some(seconds) = args.shutdown_grace {
        settings.shutdown_grace = Duration::from_secs(seconds);
    }
    settings.socket_path()?;
    let nsclient = settings.nsclient_config()?;
    Ok((settings, nsclient))
}

#[tokio::main]
async fn main() -> ExitCode {
    abort_on_panic("nsclient");
    init_tracing("nsclient");
    let args = Args::parse();
    info!(
        service = "nsclient",
        version = env!("CARGO_PKG_VERSION"),
        "NSClient starting"
    );
    let (settings, nsclient) = match load(&args) {
        Ok(loaded) => loaded,
        Err(error) => {
            error!(%error, "NSClient configuration is invalid");
            return ExitCode::FAILURE;
        }
    };
    match start(nsclient) {
        Ok(core) => {
            info!(
                allocated_bytes = core.config().total_memory_bytes(),
                registration_count = core.registration_count(),
                segment_count = core.global_segments().count(),
                "NSClient startup state initialized"
            );
            match serve(core, &settings).await {
                Ok(()) => {
                    info!("NSClient stopped");
                    ExitCode::SUCCESS
                }
                Err(error) => {
                    error!(%error, "NSClient stopped after a failure");
                    ExitCode::FAILURE
                }
            }
        }
        Err(error) => {
            error!(%error, "NSClient startup failed");
            ExitCode::FAILURE
        }
    }
}

async fn serve(core: NsClientRuntime, settings: &Settings) -> Result<(), Box<dyn Error>> {
    #[cfg(unix)]
    let shutdown_signal = {
        use tokio::signal::unix::{SignalKind, signal};
        let mut interrupt = signal(SignalKind::interrupt())?;
        let mut terminate = signal(SignalKind::terminate())?;
        async move {
            let received = tokio::select! {
                received = interrupt.recv() => received,
                received = terminate.recv() => received,
            };
            received.ok_or_else(|| io::Error::other("NSClient signal stream closed"))
        }
    };
    #[cfg(not(unix))]
    let shutdown_signal = tokio::signal::ctrl_c();

    let registration = core.manager_registration()?;
    let mut connection = ManagerConnection::start(
        RpcConfig {
            read_ahead_bytes: settings.rpc_read_ahead_bytes,
            send_batch_bytes: settings.rpc_send_batch_bytes,
            send_batch_frames: settings.rpc_send_batch_frames,
            receive_batch_frames: settings.rpc_receive_batch_frames,
            ..RpcConfig::new(settings.manager)
        },
        (&registration).into(),
        LIMITS,
    )?;
    let outcome = run(&core, &connection, settings, shutdown_signal).await;
    // RPC stops before its advertised regions are deregistered. No live region
    // is re-registered or returned to an allocator during session-loss recovery.
    let stopped = connection.shutdown();
    let deregistered = core.shutdown();
    stopped?;
    deregistered?;
    outcome?;
    Ok(())
}

/// Starts the orchestrator once the Manager has registered this client, then
/// the IPC listener, and serves until a shutdown signal, a Manager connection
/// failure or a listener failure. Returns after the listener and the
/// orchestrator have stopped; exits the process if they outlive the grace
/// period.
async fn run(
    core: &NsClientRuntime,
    connection: &ManagerConnection,
    settings: &Settings,
    shutdown_signal: impl Future<Output = io::Result<()>>,
) -> Result<(), Box<dyn Error>> {
    let shutdown_signal = async {
        let result = shutdown_signal.await;
        if result.is_ok() {
            info!("NSClient shutdown signal received");
        }
        result
    };
    tokio::pin!(shutdown_signal);
    let binding = tokio::select! {
        result = &mut shutdown_signal => return Ok(result?),
        binding = connection.registered() => binding?,
    };
    let replies = Arc::new(SessionReplies::default());
    let config = settings.orchestration;
    let orchestrator = Arc::new(Orchestrator::start(
        &config,
        SharedServices {
            staging: StagingPool::for_core(core),
            local_slots: Arc::clone(core.local_slots()),
            peers: PeerMetadataCache::new(config.peer_cache_capacity),
            acquire_seq: AcquireSeqGenerator::new(),
            peer_id: binding.peer_id,
        },
        Arc::<SessionReplies>::clone(&replies),
        connection.client(),
        binding.session_id,
        NixlTransferBackend::starter(core.nixl_agent(), core.local_regions()),
    )?);
    let listener = match listen(core, connection, settings, &orchestrator, replies) {
        Ok(listener) => listener,
        Err(error) => {
            // No session ever opened, so nothing can delay this.
            Arc::try_unwrap(orchestrator)
                .map_err(|_| ())
                .expect("no listener shares the orchestrator")
                .shutdown()
                .await;
            return Err(error);
        }
    };
    info!(socket_path = %settings.socket_path()?.display(), "NSClient started");
    let outcome = tokio::select! {
        result = shutdown_signal => result.map_err(Into::into),
        reason = failed(connection.failure()) => Err(io::Error::other(
            format!("the Manager connection failed: {reason}"),
        ).into()),
        reason = failed(listener.failure()) => Err(io::Error::other(
            format!("the IPC listener failed: {reason}"),
        ).into()),
    };
    match shut_down(listener, orchestrator, settings.shutdown_grace).await {
        StopOutcome::Clean => outcome,
        StopOutcome::SessionsRunning(sessions) => {
            error!(
                sessions = ?sessions.iter().map(|session| session.get()).collect::<Vec<_>>(),
                "connector sessions outlived the shutdown grace period; exiting"
            );
            std::process::exit(1);
        }
        StopOutcome::OperationsRunning => {
            error!("operations outlived the shutdown grace period; exiting");
            std::process::exit(1);
        }
    }
}

/// Attaches the orchestrator to the Manager connection and binds the socket
/// path, offering the staging region and the Local segments.
fn listen(
    core: &NsClientRuntime,
    connection: &ManagerConnection,
    settings: &Settings,
    orchestrator: &Arc<Orchestrator>,
    replies: Arc<SessionReplies>,
) -> Result<IpcListener, Box<dyn Error>> {
    connection.attach_router(
        orchestrator.router(),
        Arc::clone(orchestrator.local_slots()),
    )?;
    info!("orchestration started");
    let listener = IpcListener::bind(
        settings.socket_path()?,
        settings.listener,
        Arc::clone(orchestrator),
        replies,
        OfferedRegions::for_core(core)?,
        LIMITS,
    )?;
    Ok(listener)
}

/// Waits until `failure` reports a failure and returns its reason.
async fn failed(mut failure: watch::Receiver<Option<String>>) -> String {
    match failure.wait_for(Option::is_some).await {
        Ok(reason) => reason.as_deref().unwrap_or_default().to_owned(),
        Err(_) => "its failure observer closed".to_owned(),
    }
}

fn start(config: NsClientConfig) -> Result<NsClientRuntime, CoreError> {
    let agent_name = format!("nixl-store-nsclient,{}", new_instance_id(None));
    NsClientRuntime::start(config, &agent_name)
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use nixl_store_nsclient::orchestration::OrchestrationConfig;
    use nixl_store_rpc::{
        ConfigError, DEFAULT_READ_AHEAD_BYTES, DEFAULT_RECEIVE_BATCH_FRAMES,
        DEFAULT_SEND_BATCH_BYTES, DEFAULT_SEND_BATCH_FRAMES,
    };

    use super::*;

    fn args(options: &[&str]) -> Args {
        Args::try_parse_from(std::iter::once("nsclient").chain(options.iter().copied())).unwrap()
    }

    fn file(text: &str) -> Settings {
        Settings::from_toml(text).unwrap()
    }

    const FILE: &str = r#"
        manager = "10.0.0.5:1"
        rpc_read_ahead_bytes = "64KiB"
        rpc_send_batch_bytes = "96KiB"
        rpc_send_batch_frames = 16
        rpc_receive_batch_frames = 12
        socket = "/f.sock"
        shutdown_grace = "3s"
    "#;

    #[test]
    fn an_option_overrides_the_file() {
        let options = args(&[
            "--socket",
            "/a.sock",
            "--shutdown-grace",
            "7",
            "--manager",
            "127.0.0.1:2",
            "--read-ahead-bytes",
            "49152",
            "--send-batch-bytes",
            "8192",
            "--send-batch-frames",
            "8",
            "--receive-batch-frames",
            "6",
        ]);
        let (settings, _) = resolve(&options, file(FILE)).unwrap();
        assert_eq!(settings.manager, "127.0.0.1:2".parse().unwrap());
        assert_eq!(settings.rpc_read_ahead_bytes, 48 * 1024);
        assert_eq!(settings.rpc_send_batch_bytes, 8 * 1024);
        assert_eq!(settings.rpc_send_batch_frames, 8);
        assert_eq!(settings.rpc_receive_batch_frames, 6);
        assert_eq!(settings.socket_path().unwrap(), Path::new("/a.sock"));
        assert_eq!(settings.shutdown_grace, Duration::from_secs(7));
    }

    #[test]
    fn the_file_fills_missing_options() {
        let (settings, _) = resolve(&args(&[]), file(FILE)).unwrap();
        assert_eq!(settings.manager, "10.0.0.5:1".parse().unwrap());
        assert_eq!(settings.rpc_read_ahead_bytes, 64 * 1024);
        assert_eq!(settings.rpc_send_batch_bytes, 96 * 1024);
        assert_eq!(settings.rpc_send_batch_frames, 16);
        assert_eq!(settings.rpc_receive_batch_frames, 12);
        assert_eq!(settings.socket_path().unwrap(), Path::new("/f.sock"));
        assert_eq!(settings.shutdown_grace, Duration::from_secs(3));
    }

    #[test]
    fn built_in_values_fill_the_rest() {
        let (settings, nsclient) = resolve(&args(&["--socket", "/a.sock"]), file("")).unwrap();
        assert_eq!(settings.manager, "127.0.0.1:50051".parse().unwrap());
        assert_eq!(settings.rpc_read_ahead_bytes, DEFAULT_READ_AHEAD_BYTES);
        assert_eq!(settings.rpc_send_batch_bytes, DEFAULT_SEND_BATCH_BYTES);
        assert_eq!(settings.rpc_send_batch_frames, DEFAULT_SEND_BATCH_FRAMES);
        assert_eq!(
            settings.rpc_receive_batch_frames,
            DEFAULT_RECEIVE_BATCH_FRAMES
        );
        assert_eq!(settings.shutdown_grace, Duration::from_secs(10));
        assert_eq!(nsclient.total_memory_bytes(), 3 * 1024 * 1024);
        assert_eq!(settings.orchestration, OrchestrationConfig::default());
    }

    #[test]
    fn invalid_rpc_buffer_cli_values_are_rejected() {
        for (option, field, out_of_range) in [
            (
                "--read-ahead-bytes",
                "read_ahead_bytes",
                ConfigError::ReadAheadCapacityOutOfRange,
            ),
            (
                "--send-batch-bytes",
                "send_batch_bytes",
                ConfigError::SendBatchCapacityOutOfRange,
            ),
        ] {
            for (bytes, expected) in [
                (0, ConfigError::Zero { field }),
                (isize::MAX as usize + 1, out_of_range),
            ] {
                let options = args(&[option, &bytes.to_string()]);
                let error = resolve(&options, file(FILE)).expect_err("invalid RPC buffer capacity");
                assert_eq!(error.downcast_ref::<ConfigError>(), Some(&expected));
            }
        }
    }

    #[test]
    fn zero_batch_frames_cli_values_are_rejected() {
        for (option, field) in [
            ("--send-batch-frames", "send_batch_frames"),
            ("--receive-batch-frames", "receive_batch_frames"),
        ] {
            let options = args(&[option, "0"]);
            let error = resolve(&options, file(FILE)).expect_err("invalid batch frame limit");
            assert_eq!(
                error.downcast_ref::<ConfigError>(),
                Some(&ConfigError::Zero { field })
            );
        }
    }

    #[test]
    fn a_socket_path_is_required() {
        let error = resolve(&args(&[]), file("")).expect_err("no socket path");
        assert!(error.to_string().contains("socket"), "{error}");
    }

    #[test]
    fn relative_paths_are_kept() {
        let (settings, _) = resolve(&args(&[]), file(r#"socket = "run/ns.sock""#)).unwrap();
        assert_eq!(settings.socket_path().unwrap(), Path::new("run/ns.sock"));
    }

    #[test]
    fn the_config_option_names_a_file() {
        assert_eq!(
            args(&["--config", "/etc/ns.toml"]).config,
            Some(PathBuf::from("/etc/ns.toml"))
        );
    }
}
