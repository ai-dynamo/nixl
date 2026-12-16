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

//! Measures NSConnector call latency and item throughput for scalar and batch
//! operations. Each iteration prepares the keys, runs the tested operation on
//! them, and cleans up. Only the tested operation is timed.

use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::Barrier;
use std::thread;
use std::time::{Duration, Instant};

use clap::{Parser, ValueEnum};
use nixl_store_nsconnector::{
    CompletionResult, CompletionStatus, Connector, IdentifierLimits, ItemResult, LocalFailure,
    Namespace, Options, RefusalDetail,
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
    /// Keys in one iteration.
    #[arg(long, default_value = "64")]
    keys: NonZeroUsize,
    /// Bytes of every value.
    #[arg(long, default_value_t = 4096)]
    value_size: usize,
    /// Maximum concurrent calls. At most 64, the connector's active-call limit.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u8).range(1..=64))]
    threads: u8,
    /// Maximum keys per timed call. Uses the batch API when set, even for one key.
    #[arg(long)]
    batch_size: Option<NonZeroUsize>,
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
    let options = Options::new(&args.socket, namespace);
    if let Some(size) = args.batch_size {
        let largest_call = size.get().min(args.keys.get());
        assert!(
            largest_call <= options.maximum_batch_items,
            "a call would have {largest_call} keys, exceeding the connector limit of {}",
            options.maximum_batch_items
        );
    }
    let connector = Connector::connect(options).expect("connector attaches");
    let keys: Vec<Vec<u8>> = (0..args.keys.get())
        .map(|n| format!("key-{n}").into_bytes())
        .collect();
    let keys: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
    // Remove keys that an earlier run may have left bound by stopping early.
    for &key in &keys {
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
fn run_test(connector: &Connector, test: Test, keys: &[&[u8]], args: &Args) {
    let mut latencies = Vec::new();
    let mut wall = Duration::ZERO;
    for iteration in 0..args.warmup + args.iterations.get() {
        // Use the same scalar setup and cleanup for both benchmark modes.
        if test != Test::Put {
            run_iteration(connector, Test::Put, keys, args, None);
        }
        let (iteration_latencies, iteration_wall) =
            run_iteration(connector, test, keys, args, args.batch_size);
        if iteration >= args.warmup {
            latencies.extend(iteration_latencies);
            wall += iteration_wall;
        }
        if test != Test::Clear {
            run_iteration(connector, Test::Clear, keys, args, None);
        }
    }
    latencies.sort_unstable();
    let micros = |latency: Duration| latency.as_secs_f64() * 1e6;
    let mean_us = latencies.iter().copied().map(micros).sum::<f64>() / latencies.len() as f64;
    let seconds = wall.as_secs_f64();
    let items = keys.len() as f64 * args.iterations.get() as f64;
    let calls = latencies.len();
    let batch_size = args
        .batch_size
        .map_or("scalar".to_owned(), |size| size.to_string());
    let bandwidth = if matches!(test, Test::Put | Test::Upsert | Test::Get) {
        format!("{:.1}", items * args.value_size as f64 / seconds / MIB)
    } else {
        "n/a".to_owned()
    };
    println!(
        "test={test:?} threads={} keys={} value_size={} iterations={} batch_size={batch_size} calls={calls} \
         latency_us_mean={:.1} latency_us_p50={:.1} latency_us_p99={:.1} latency_us_max={:.1} \
         calls_per_s={:.0} ops_per_s={:.0} bandwidth_mib_per_s={bandwidth}",
        args.threads,
        args.keys,
        args.value_size,
        args.iterations,
        mean_us,
        micros(percentile(&latencies, 50)),
        micros(percentile(&latencies, 99)),
        micros(*latencies.last().expect("at least one iteration")),
        calls as f64 / seconds,
        items / seconds,
    );
}

/// Selects the nearest-rank percentile from sorted, nonempty samples.
fn percentile(sorted_samples: &[Duration], percent: u128) -> Duration {
    let rank = (sorted_samples.len() as u128 * percent).div_ceil(100) as usize;
    sorted_samples[rank - 1]
}

/// Groups keys into calls, then distributes calls across the workers.
fn run_iteration(
    connector: &Connector,
    op: Test,
    keys: &[&[u8]],
    args: &Args,
    batch_size: Option<NonZeroUsize>,
) -> (Vec<Duration>, Duration) {
    let items_per_call = batch_size.map_or(1, NonZeroUsize::get).min(keys.len());
    let calls = keys.chunks(items_per_call);
    let threads = usize::from(args.threads).min(calls.len());
    // Start the active workers together once their buffers are ready.
    let start = Barrier::new(threads);
    thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|index| {
                let start = &start;
                let calls = calls.clone().skip(index).step_by(threads);
                scope.spawn(move || {
                    let items_per_call = calls.clone().next().expect("worker has a call").len();
                    let source = if matches!(op, Test::Put | Test::Upsert) {
                        vec![0xab; args.value_size]
                    } else {
                        Vec::new()
                    };
                    let sources = if batch_size.is_some() && matches!(op, Test::Put | Test::Upsert)
                    {
                        vec![source.as_slice(); items_per_call]
                    } else {
                        Vec::new()
                    };
                    // Touch GET destination pages before starting the timer.
                    let (mut destination, mut get_buffers) = match (op, batch_size) {
                        (Test::Get, None) => (vec![0xab; args.value_size], Vec::new()),
                        (Test::Get, Some(_)) => (
                            Vec::new(),
                            vec![vec![0xab; args.value_size]; items_per_call],
                        ),
                        _ => (Vec::new(), Vec::new()),
                    };
                    let mut destinations: Vec<_> =
                        get_buffers.iter_mut().map(Vec::as_mut_slice).collect();
                    let mut latencies = Vec::with_capacity(calls.len());
                    start.wait();
                    let begin = Instant::now();
                    for keys in calls {
                        let latency = if batch_size.is_some() {
                            execute_many(connector, op, keys, &sources, &mut destinations)
                        } else {
                            execute(connector, op, keys[0], &source, &mut destination)
                        };
                        latencies.push(latency);
                    }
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
fn execute(
    connector: &Connector,
    op: Test,
    key: &[u8],
    source: &[u8],
    destination: &mut [u8],
) -> Duration {
    let started = Instant::now();
    let result = match op {
        Test::Put => connector.put(key, source),
        Test::Upsert => connector.upsert(key, source),
        Test::Get => connector.get(key, destination).outcome,
        Test::Clear => connector
            .clear(key)
            .wait()
            .and_then(ItemResult::into_result),
        Test::SizeQuery => connector.size_query(key),
    };
    let latency = started.elapsed();
    check_item(op, key, result);
    latency
}

fn execute_many(
    connector: &Connector,
    op: Test,
    keys: &[&[u8]],
    sources: &[&[u8]],
    destinations: &mut [&mut [u8]],
) -> Duration {
    let count = keys.len();
    let started = Instant::now();
    let result = match op {
        Test::Put => connector.put_many(keys, &sources[..count]),
        Test::Upsert => connector.upsert_many(keys, &sources[..count]),
        Test::Get => connector.get_many(keys, &mut destinations[..count]),
        Test::Clear => connector
            .clear_many(keys)
            .wait()
            .and_then(std::convert::identity),
        Test::SizeQuery => connector.size_query_many(keys),
    };
    let latency = started.elapsed();
    let items = result.unwrap_or_else(|failure| panic!("{op:?} batch failed locally: {failure:?}"));
    assert_eq!(items.len(), count, "{op:?} batch result count");
    for (&key, item) in keys.iter().zip(items) {
        check_item(op, key, item.into_result());
    }
    latency
}

fn check_item(op: Test, key: &[u8], result: Result<CompletionResult, LocalFailure>) {
    let status =
        result.unwrap_or_else(|failure| panic!("{op:?} {key:?} failed locally: {failure:?}"));
    assert_eq!(
        status.status,
        CompletionStatus::Success,
        "{op:?} {key:?} was refused"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_rank_with_exactly_one_hundred_samples() {
        let samples: Vec<_> = (1..=100).map(Duration::from_micros).collect();

        assert_eq!(percentile(&samples, 50), Duration::from_micros(50));
        assert_eq!(percentile(&samples, 99), Duration::from_micros(99));
    }

    #[test]
    fn iteration_and_call_options_are_in_range() {
        for option in ["--iterations", "--keys", "--threads", "--batch-size"] {
            let args = ["bench", "--socket", "s", option, "0"];
            assert!(Args::try_parse_from(args).is_err(), "{option} accepted 0");
        }
        assert!(Args::try_parse_from(["bench", "--socket", "s", "--threads", "65"]).is_err());
        assert!(Args::try_parse_from(["bench", "--socket", "s", "--threads", "64"]).is_ok());
        let scalar = Args::try_parse_from(["bench", "--socket", "s", "--warmup", "0"]).unwrap();
        assert_eq!(scalar.batch_size, None);
        let batch = Args::try_parse_from(["bench", "--socket", "s", "--batch-size", "1"]).unwrap();
        assert_eq!(batch.batch_size, NonZeroUsize::new(1));
    }
}
