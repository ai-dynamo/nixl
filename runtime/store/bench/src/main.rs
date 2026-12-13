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

//! Measures the latency of single NSConnector operations and the bandwidth of
//! runs of them. Every iteration of a test stores the keys, runs the tested
//! operation on every key, and clears the keys again; only the tested
//! operation is timed.

use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::Barrier;
use std::thread;
use std::time::{Duration, Instant};

use clap::{Parser, ValueEnum};
use nixl_store_nsconnector::{
    CompletionStatus, Connector, IdentifierLimits, ItemResult, Namespace, Options, RefusalDetail,
};

const MIB: f64 = (1 << 20) as f64;

#[derive(Parser)]
#[command(version, about)]
struct Args {
    /// Socket path of the local NSClient.
    #[arg(long)]
    socket: PathBuf,
    /// Iterations run before measuring starts.
    #[arg(long, default_value_t = 100)]
    warmup: usize,
    /// Measured iterations.
    #[arg(long, default_value = "1000")]
    iterations: NonZeroUsize,
    /// Keys, and so operations, in one iteration.
    #[arg(long, default_value = "64")]
    keys: NonZeroUsize,
    /// Bytes of every value.
    #[arg(long, default_value_t = 4096)]
    value_size: usize,
    /// Threads that run the operations of an iteration at the same time. At
    /// most 64, the connector's active-call limit: more calls would wait in its
    /// queue, and the wait would count as latency.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u8).range(1..=64))]
    threads: u8,
    /// Test to run; all of them if absent.
    #[arg(long)]
    test: Option<Test>,
}

/// A connector operation; as a test, the operation that is timed.
#[derive(Clone, Copy, Debug, PartialEq, ValueEnum)]
enum Test {
    Put,
    Upsert,
    Get,
    Clear,
    SizeQuery,
}

fn main() {
    let args = Args::parse();
    let limits = IdentifierLimits::new(4096, 1024);
    let namespace = Namespace::try_new(b"bench", limits).expect("valid namespace");
    let connector =
        Connector::connect(Options::new(&args.socket, namespace)).expect("connector attaches");
    let keys: Vec<Vec<u8>> = (0..args.keys.get())
        .map(|n| format!("key-{n}").into_bytes())
        .collect();
    // Remove keys that an earlier run may have left bound by stopping early.
    for key in &keys {
        let result = connector
            .clear(key)
            .wait()
            .and_then(ItemResult::into_result);
        match &result {
            Ok(done)
                if matches!(
                    done.status,
                    CompletionStatus::Success
                        | CompletionStatus::ResolveRefusal(RefusalDetail::MissingKey)
                ) => {}
            _ => panic!(
                "clearing {} before the run failed: {result:?}",
                String::from_utf8_lossy(key)
            ),
        }
    }
    let tests = match args.test {
        Some(test) => vec![test],
        None => vec![
            Test::Put,
            Test::Upsert,
            Test::Get,
            Test::Clear,
            Test::SizeQuery,
        ],
    };
    for test in tests {
        run_test(&connector, test, &keys, &args);
    }
    connector.shutdown().expect("connector shuts down");
}

/// Runs the warmup and measured iterations of `test` and prints one result line.
fn run_test(connector: &Connector, test: Test, keys: &[Vec<u8>], args: &Args) {
    let mut latencies = Vec::with_capacity(args.iterations.get() * keys.len());
    let mut wall = Duration::ZERO;
    for iteration in 0..args.warmup + args.iterations.get() {
        // Setup and cleanup are not timed.
        if test != Test::Put {
            run_iteration(connector, Test::Put, keys, args);
        }
        let (iteration_latencies, iteration_wall) = run_iteration(connector, test, keys, args);
        if iteration >= args.warmup {
            latencies.extend(iteration_latencies);
            wall += iteration_wall;
        }
        if test != Test::Clear {
            run_iteration(connector, Test::Clear, keys, args);
        }
    }
    latencies.sort_unstable();
    let micros = |latency: Duration| latency.as_secs_f64() * 1e6;
    let mean = latencies.iter().sum::<Duration>() / latencies.len() as u32;
    let percentile = |p: usize| latencies[(latencies.len() * p / 100).min(latencies.len() - 1)];
    let seconds = wall.as_secs_f64();
    let bandwidth = if matches!(test, Test::Put | Test::Upsert | Test::Get) {
        format!(
            "{:.1}",
            (latencies.len() * args.value_size) as f64 / seconds / MIB
        )
    } else {
        "n/a".to_owned()
    };
    println!(
        "test={test:?} threads={} keys={} value_size={} iterations={} \
         latency_us_mean={:.1} latency_us_p50={:.1} latency_us_p99={:.1} latency_us_max={:.1} \
         ops_per_s={:.0} bandwidth_mib_per_s={bandwidth}",
        args.threads,
        args.keys,
        args.value_size,
        args.iterations,
        micros(mean),
        micros(percentile(50)),
        micros(percentile(99)),
        micros(*latencies.last().expect("at least one iteration")),
        latencies.len() as f64 / seconds,
    );
}

/// Runs `op` once for every key, split over `args.threads` threads. Returns
/// the latency of each operation and the time the whole iteration took.
fn run_iteration(
    connector: &Connector,
    op: Test,
    keys: &[Vec<u8>],
    args: &Args,
) -> (Vec<Duration>, Duration) {
    let threads = usize::from(args.threads);
    // The threads start together, after their buffers are allocated.
    let start = Barrier::new(threads);
    thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|index| {
                let start = &start;
                scope.spawn(move || {
                    // Source of a put or upsert, destination of a get.
                    let mut buffer = vec![0xab; args.value_size];
                    start.wait();
                    let begin = Instant::now();
                    let latencies = keys
                        .iter()
                        .skip(index)
                        .step_by(threads)
                        .map(|key| {
                            let started = Instant::now();
                            execute(connector, op, key, &mut buffer);
                            started.elapsed()
                        })
                        .collect::<Vec<_>>();
                    (latencies, begin, Instant::now())
                })
            })
            .collect();
        let results: Vec<_> = workers
            .into_iter()
            .map(|worker| worker.join().expect("worker thread"))
            .collect();
        // The iteration lasts from the first worker's start to the last one's end.
        let first = results.iter().map(|(_, begin, _)| *begin).min();
        let last = results.iter().map(|(_, _, end)| *end).max();
        let latencies = results.into_iter().flat_map(|(latencies, ..)| latencies);
        (
            latencies.collect(),
            last.expect("a worker") - first.expect("a worker"),
        )
    })
}

/// Runs one operation to completion; panics unless it succeeds.
fn execute(connector: &Connector, op: Test, key: &[u8], buffer: &mut [u8]) {
    let result = match op {
        Test::Put => connector.put(key, buffer),
        Test::Upsert => connector.upsert(key, buffer),
        Test::Get => connector.get(key, buffer).outcome,
        Test::Clear => connector
            .clear(key)
            .wait()
            .and_then(ItemResult::into_result),
        Test::SizeQuery => connector.size_query(key),
    };
    let status = result.unwrap_or_else(|failure| panic!("{op:?} failed locally: {failure:?}"));
    assert_eq!(
        status.status,
        CompletionStatus::Success,
        "{op:?} was refused"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iterations_keys_and_threads_are_in_range() {
        for option in ["--iterations", "--keys", "--threads"] {
            let args = ["bench", "--socket", "s", option, "0"];
            assert!(Args::try_parse_from(args).is_err(), "{option} accepted 0");
        }
        assert!(Args::try_parse_from(["bench", "--socket", "s", "--threads", "65"]).is_err());
        assert!(Args::try_parse_from(["bench", "--socket", "s", "--threads", "64"]).is_ok());
        assert!(Args::try_parse_from(["bench", "--socket", "s", "--warmup", "0"]).is_ok());
    }
}
