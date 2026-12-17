// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use nixl_store_nsconnector::{IdentifierLimits, Namespace, Options};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    path::PathBuf,
    process::{Child, ChildStdin, Command, Stdio},
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc::{self, Receiver},
    },
    time::Duration,
};
static NEXT: AtomicUsize = AtomicUsize::new(0);
#[allow(dead_code)]
pub struct Peer {
    child: Child,
    input: ChildStdin,
    events: Receiver<String>,
    pub directory: PathBuf,
}
#[allow(dead_code)]
impl Peer {
    pub fn start(scenario: &str, capacity: u32) -> Self {
        let binary = std::env::var_os("NSCONNECTOR_TEST_PEER").expect(
            "Build cargo build -p nixl-store-nsconnector-test-peer and set NSCONNECTOR_TEST_PEER to its absolute binary path");
        let directory = std::env::temp_dir().join(format!(
            "nsc-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&directory).unwrap();
        let stderr = fs::File::create(directory.join("peer.stderr")).unwrap();
        let mut child = Command::new(binary)
            .arg(directory.join("peer.sock"))
            .arg(scenario)
            .arg(capacity.to_string())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(stderr)
            .spawn()
            .unwrap();
        let input = child.stdin.take().unwrap();
        let output = child.stdout.take().unwrap();
        let (tx, events) = mpsc::channel();
        std::thread::spawn(move || {
            for line in BufReader::new(output).lines() {
                if tx.send(line.unwrap()).is_err() {
                    break;
                }
            }
        });
        let peer = Self {
            child,
            input,
            events,
            directory,
        };
        assert_eq!(peer.event(), "READY");
        peer
    }
    pub fn options(&self) -> Options {
        Options::new(
            self.directory.join("peer.sock"),
            Namespace::try_new(b"tenant", IdentifierLimits::new(65_000, 64)).unwrap(),
        )
    }
    pub fn event(&self) -> String {
        self.events
            .recv_timeout(Duration::from_secs(8))
            .unwrap_or_else(|error| {
                panic!(
                    "peer event {error}: {}",
                    fs::read_to_string(self.directory.join("peer.stderr")).unwrap()
                )
            })
    }
    pub fn command(&mut self, command: &str) {
        writeln!(self.input, "{command}").unwrap();
    }
    pub fn finish(&mut self) {
        self.finish_with_status(true);
    }
    pub fn finish_with_status(&mut self, success: bool) -> String {
        let until = std::time::Instant::now() + Duration::from_secs(8);
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                let stderr = fs::read_to_string(self.directory.join("peer.stderr")).unwrap();
                assert_eq!(status.success(), success, "peer {status}: {stderr}");
                return stderr;
            }
            assert!(std::time::Instant::now() < until, "peer failed to exit");
            std::thread::sleep(Duration::from_millis(5));
        }
    }
}
impl Drop for Peer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = fs::remove_dir_all(&self.directory);
    }
}
