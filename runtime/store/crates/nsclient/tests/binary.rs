// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Runs the `nixl-store-nsclient` binary from a config file against a
//! Manager, with a connector attached through the socket path that stores,
//! replaces, reads and clears values; this needs real NIXL. Also runs it with
//! a Local segment, which the connector maps and PUT leaves free, with and
//! without Local proposals, and checks that an invalid config file stops the
//! binary before startup. The binary and the Manager each log at debug level
//! to their own file.

#[path = "binary/batches.rs"]
mod batches;
#[path = "binary/callbacks.rs"]
mod callbacks;
mod common;

use std::fs::File;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use nixl_store_manager::business::{Manager, ManagerConfig};
use nixl_store_manager::rpc::tcp::RpcConfig;
use nixl_store_nsconnector::{
    CompletionMetadata, CompletionResult, CompletionStatus, Connector, GetDisposition,
    IdentifierLimits, LocalFailure, Namespace, Options, RefusalDetail,
};

/// How long the binary may take to start or to stop.
const PATIENCE: Duration = Duration::from_secs(30);
/// Names a directory that keeps the binary's log after the test; CI uploads
/// it. Without it, the log goes to the test's temporary directory.
const LOG_DIR: &str = "NIXL_STORE_TEST_LOGS";

/// The log level of the binary and of the Manager.
const LOG_LEVEL: &str = "debug";

/// The file for a log, in `LOG_DIR` if set, else in `scratch`.
fn log_file(scratch: &Path, name: &str) -> PathBuf {
    match std::env::var_os(LOG_DIR) {
        Some(dir) => {
            std::fs::create_dir_all(&dir).unwrap();
            PathBuf::from(dir).join(name)
        }
        None => scratch.join(name),
    }
}

/// The `nixl-store-nsclient` process, killed if the test ends while it runs.
struct NsClientProcess {
    child: Child,
    log: PathBuf,
}

impl NsClientProcess {
    /// Starts the binary with the config file `config`, the Manager address
    /// `manager` and the connector socket path `socket`.
    fn start(manager: SocketAddr, socket: &Path, config: &Path, log: PathBuf) -> Self {
        Self::start_with_filter(manager, socket, config, log, LOG_LEVEL)
    }

    /// Starts the binary as [`Self::start`] does, logging what the
    /// `RUST_LOG` filter `filter` selects.
    fn start_with_filter(
        manager: SocketAddr,
        socket: &Path,
        config: &Path,
        log: PathBuf,
        filter: &str,
    ) -> Self {
        let output = File::create(&log).unwrap();
        let child = Command::new(env!("CARGO_BIN_EXE_nixl-store-nsclient"))
            .arg("--config")
            .arg(config)
            .arg("--manager")
            .arg(manager.to_string())
            .arg("--socket")
            .arg(socket)
            .env("RUST_LOG", filter)
            .env("NO_COLOR", "1")
            .stdin(Stdio::null())
            .stdout(output.try_clone().unwrap())
            .stderr(output)
            .spawn()
            .unwrap();
        Self { child, log }
    }

    /// Waits until the socket file exists; panics if the process ends first.
    fn wait_for_socket(&mut self, socket: &Path) {
        let deadline = Instant::now() + PATIENCE;
        while !socket.exists() {
            if let Some(status) = self.child.try_wait().unwrap() {
                panic!(
                    "NSClient exited with {status} before binding:\n{}",
                    self.log()
                );
            }
            assert!(Instant::now() < deadline, "no socket file:\n{}", self.log());
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// Sends SIGTERM and waits for the exit status.
    fn terminate(&mut self) -> ExitStatus {
        let pid = libc::pid_t::try_from(self.child.id()).unwrap();
        // SAFETY: kill only sends a signal to the child, which is still ours.
        assert_eq!(unsafe { libc::kill(pid, libc::SIGTERM) }, 0);
        self.wait()
    }

    /// Waits for the exit status.
    fn wait(&mut self) -> ExitStatus {
        let deadline = Instant::now() + PATIENCE;
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                return status;
            }
            assert!(
                Instant::now() < deadline,
                "NSClient did not stop:\n{}",
                self.log()
            );
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    fn log(&self) -> String {
        std::fs::read_to_string(&self.log).unwrap_or_default()
    }
}

impl Drop for NsClientProcess {
    fn drop(&mut self) {
        if matches!(self.child.try_wait(), Ok(None)) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

/// Writes a config file into `dir` with `text` and returns its path.
fn write_config(dir: &Path, text: &str) -> PathBuf {
    let path = dir.join("nsclient.toml");
    std::fs::write(&path, text).unwrap();
    path
}

/// Sends the logs of this process, the Manager's, to `log`.
fn log_this_process(log: &Path) {
    let file = File::create(log).unwrap();
    tracing_subscriber::fmt()
        .with_env_filter(LOG_LEVEL)
        .with_ansi(false)
        .with_writer(std::sync::Mutex::new(file))
        .init();
}

/// The status of a finished operation; panics with NSClient's log on a local
/// failure.
fn status(
    result: Result<CompletionResult, LocalFailure>,
    nsclient: &NsClientProcess,
) -> CompletionStatus {
    match result {
        Ok(result) => result.status,
        Err(failure) => panic!("local failure {failure:?}:\n{}", nsclient.log()),
    }
}

/// A value of `length` bytes that differs from `seed`'s other values.
fn value(length: usize, seed: u8) -> Vec<u8> {
    (0..length)
        .map(|n| (n as u8).wrapping_mul(37).wrapping_add(seed))
        .collect()
}

/// Reads `key` into a buffer longer than `expected` and checks the copied
/// bytes and that the tail stays untouched.
fn assert_reads(connector: &Connector, key: &[u8], expected: &[u8], nsclient: &NsClientProcess) {
    let mut destination = vec![0xa5; expected.len() + 31];
    let result = connector.get(key, &mut destination);
    assert_eq!(
        status(result.outcome, nsclient),
        CompletionStatus::Success,
        "{}",
        nsclient.log()
    );
    assert_eq!(
        result.disposition,
        GetDisposition::Copied(expected.len() as u64)
    );
    assert!(
        destination[..expected.len()] == *expected,
        "the value read differs"
    );
    assert_eq!(&destination[expected.len()..], &[0xa5; 31]);
}

#[test]
fn a_connector_stores_and_reads_values_and_sigterm_stops_cleanly() {
    if !common::nixl_available() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    log_this_process(&log_file(dir.path(), "manager-binary-smoke.log"));
    let mut manager = Manager::start(
        RpcConfig::new("127.0.0.1:0".parse().unwrap()),
        ManagerConfig::default(),
    )
    .unwrap();
    let socket = dir.path().join("nsclient.sock");
    let config = write_config(dir.path(), r#"shutdown_grace = "5s""#);
    let log = log_file(dir.path(), "nsclient-binary-smoke.log");
    let mut nsclient = NsClientProcess::start(manager.local_addr(), &socket, &config, log);
    nsclient.wait_for_socket(&socket);

    let limits = IdentifierLimits::new(4096, 1024);
    let namespace = Namespace::try_new(b"smoke", limits).unwrap();
    let connector = Connector::connect(Options::new(&socket, namespace)).unwrap();
    let missing = CompletionStatus::ResolveRefusal(RefusalDetail::MissingKey);
    assert_eq!(status(connector.size_query(b"k"), &nsclient), missing);
    assert_eq!(
        status(
            connector.clear(b"k").wait().unwrap().into_result(),
            &nsclient
        ),
        missing
    );

    // PUT stores a value once; GET and the size query see it.
    let first = value(4097, 1);
    assert_eq!(
        status(connector.put(b"k", &first), &nsclient),
        CompletionStatus::Success,
        "{}",
        nsclient.log()
    );
    assert_eq!(
        status(connector.put(b"k", b"other"), &nsclient),
        CompletionStatus::ResolveRefusal(RefusalDetail::KeyAlreadyBound)
    );
    assert_eq!(
        connector.size_query(b"k").unwrap().metadata,
        CompletionMetadata::Length(4097)
    );
    assert_reads(&connector, b"k", &first, &nsclient);

    // UPSERT replaces a bound value and stores an unbound one.
    let second = value(60_000, 2);
    assert_eq!(
        status(connector.upsert(b"k", &second), &nsclient),
        CompletionStatus::Success,
        "{}",
        nsclient.log()
    );
    assert_reads(&connector, b"k", &second, &nsclient);
    assert_eq!(
        status(connector.upsert(b"new", b"\0\xffnew"), &nsclient),
        CompletionStatus::Success
    );
    assert_reads(&connector, b"new", b"\0\xffnew", &nsclient);

    // CLEAR unbinds the key.
    assert_eq!(
        status(
            connector.clear(b"k").wait().unwrap().into_result(),
            &nsclient
        ),
        CompletionStatus::Success
    );
    let mut destination = [0x77; 16];
    let result = connector.get(b"k", &mut destination);
    assert_eq!(status(result.outcome, &nsclient), missing);
    assert_eq!(result.disposition, GetDisposition::Unchanged);
    assert_eq!(destination, [0x77; 16]);

    callbacks::check(&socket, &nsclient);
    batches::check_metadata(&socket, &nsclient);
    batches::check_values(&socket, &nsclient);

    connector.shutdown().unwrap();
    drop(connector);

    let status = nsclient.terminate();
    assert!(
        status.success(),
        "NSClient exited with {status}:\n{}",
        nsclient.log()
    );
    assert!(!socket.exists(), "NSClient left its socket file");
    manager.shutdown().unwrap();
}

#[test]
fn a_local_segment_is_offered_and_left_free() {
    if !common::nixl_available() {
        return;
    }
    // A tracing subscriber is process-wide and set once: this test installs
    // none, so its Manager events go to the smoke test's log when both run in
    // one process, and are not logged when this test runs alone.
    let dir = tempfile::tempdir().unwrap();
    let mut manager = Manager::start(
        RpcConfig::new("127.0.0.1:0".parse().unwrap()),
        ManagerConfig::default(),
    )
    .unwrap();
    let socket = dir.path().join("nsclient.sock");
    let config = write_config(
        dir.path(),
        r#"
        shutdown_grace = "5s"

        [[local_segment]]
        length = "1MiB"
        max_object = "64KiB"
        "#,
    );
    let log = log_file(dir.path(), "nsclient-binary-local-segment.log");
    let mut nsclient = NsClientProcess::start(manager.local_addr(), &socket, &config, log);
    nsclient.wait_for_socket(&socket);

    // The connector maps every offered region, the Local one included, before
    // it can attach.
    let limits = IdentifierLimits::new(4096, 1024);
    let namespace = Namespace::try_new(b"local", limits).unwrap();
    let connector = Connector::connect(Options::new(&socket, namespace)).unwrap();
    let stored = value(4097, 3);
    assert_eq!(
        status(connector.put(b"k", &stored), &nsclient),
        CompletionStatus::Success,
        "{}",
        nsclient.log()
    );
    assert_reads(&connector, b"k", &stored, &nsclient);
    connector.shutdown().unwrap();
    drop(connector);

    let status = nsclient.terminate();
    assert!(
        status.success(),
        "NSClient exited with {status}:\n{}",
        nsclient.log()
    );
    // With Local proposals off, PUT uses staging only, so the Local segment
    // ends with nothing allocated.
    assert_local_segment_free(&nsclient.log());
    manager.shutdown().unwrap();
}

/// Checks that the Local segment's stop line in `log` shows no slot in use.
fn assert_local_segment_free(log: &str) {
    let stop = log
        .lines()
        .find(|line| line.contains("Local segment at stop"))
        .unwrap_or_else(|| panic!("no Local segment stop line:\n{log}"));
    for field in [
        "proposed=0",
        "bound=0",
        "orphaned=0",
        "quarantined=0",
        "allocated_bytes=0",
    ] {
        assert!(stop.contains(field), "{stop}");
    }
}

#[test]
fn local_proposals_round_trip_through_refusal() {
    if !common::nixl_available() {
        return;
    }
    // No tracing subscriber is installed here, for the reason given in
    // `a_local_segment_is_offered_and_left_free`.
    let dir = tempfile::tempdir().unwrap();
    let mut manager = Manager::start(
        RpcConfig::new("127.0.0.1:0".parse().unwrap()),
        ManagerConfig::default(),
    )
    .unwrap();
    let socket = dir.path().join("nsclient.sock");
    let config = write_config(
        dir.path(),
        r#"
        shutdown_grace = "5s"

        [[local_segment]]
        length = "1MiB"
        max_object = "64KiB"

        [orchestration]
        local_proposals = true
        "#,
    );
    let log = log_file(dir.path(), "nsclient-binary-local-proposals.log");
    // The PUT state transitions are logged at trace level only.
    let filter = format!("{LOG_LEVEL},nixl_store_nsclient::orchestration::put=trace");
    let mut nsclient =
        NsClientProcess::start_with_filter(manager.local_addr(), &socket, &config, log, &filter);
    nsclient.wait_for_socket(&socket);

    // Registration leaves Local segments out, so the Manager does not know the
    // proposed segment, refuses every Local proposal, and places every value in
    // a Global slot. Each PUT and upsert therefore takes the refusal path: the
    // connector copies into the proposed Local slot, and NSClient writes the
    // value from there to the Global slot. Every value fits both a Local slot
    // and staging, so each one is proposed.
    let limits = IdentifierLimits::new(4096, 1024);
    let namespace = Namespace::try_new(b"proposals", limits).unwrap();
    let connector = Connector::connect(Options::new(&socket, namespace)).unwrap();
    let first = value(4097, 4);
    assert_eq!(
        status(connector.put(b"k", &first), &nsclient),
        CompletionStatus::Success,
        "{}",
        nsclient.log()
    );
    assert_reads(&connector, b"k", &first, &nsclient);
    let second = value(60_000, 5);
    assert_eq!(
        status(connector.put(b"k", &second), &nsclient),
        CompletionStatus::ResolveRefusal(RefusalDetail::KeyAlreadyBound),
        "{}",
        nsclient.log()
    );
    assert_reads(&connector, b"k", &first, &nsclient);
    assert_eq!(
        status(connector.upsert(b"k", &second), &nsclient),
        CompletionStatus::Success,
        "{}",
        nsclient.log()
    );
    assert_reads(&connector, b"k", &second, &nsclient);
    assert_eq!(
        status(connector.upsert(b"new", b"\0\xffnew"), &nsclient),
        CompletionStatus::Success,
        "{}",
        nsclient.log()
    );
    assert_reads(&connector, b"new", b"\0\xffnew", &nsclient);
    connector.shutdown().unwrap();
    drop(connector);

    let status = nsclient.terminate();
    assert!(
        status.success(),
        "NSClient exited with {status}:\n{}",
        nsclient.log()
    );
    let log = nsclient.log();
    // Each PUT and upsert left `Proposed` once, for the write from the Local
    // slot (an accepted slot would go to `Committing` instead).
    let proposed = log
        .lines()
        .filter(|line| {
            line.contains("PUT state transition")
                && line.contains("from=\"Proposed\"")
                && ["Copying", "ResolvingPeer", "Writing"]
                    .iter()
                    .any(|to| line.contains(&format!("to=\"{to}\"")))
        })
        .count();
    assert_eq!(proposed, 3, "{log}");
    // The duplicate PUT was rejected by StartPut after its copy into the
    // proposed Local slot, retiring directly from `Proposed`.
    let rejected = log
        .lines()
        .filter(|line| {
            line.contains("PUT state transition")
                && line.contains("from=\"Proposed\"")
                && line.contains("to=\"Retired\"")
        })
        .count();
    assert_eq!(rejected, 1, "{log}");
    // Every Local slot was freed after its write or rejection.
    assert_local_segment_free(&log);
    manager.shutdown().unwrap();
}

#[test]
fn an_invalid_config_file_stops_nsclient_before_startup() {
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("nsclient.sock");
    let config = write_config(dir.path(), "bogus = 1");
    let log = log_file(dir.path(), "nsclient-invalid-config.log");
    // Nothing listens on port 1: NSClient must stop before it connects.
    let mut nsclient =
        NsClientProcess::start("127.0.0.1:1".parse().unwrap(), &socket, &config, log);
    let status = nsclient.wait();
    assert_eq!(status.code(), Some(1), "{}", nsclient.log());
    assert!(nsclient.log().contains("bogus"), "{}", nsclient.log());
    assert!(!socket.exists(), "NSClient bound its socket path");
}
