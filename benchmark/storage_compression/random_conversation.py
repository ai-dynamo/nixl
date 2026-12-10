#!/usr/bin/env python3
"""Run bounded, randomly ordered, deterministic stateful conversations."""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from conversation_helpers import (
    Conversation,
    format_duration,
    metric,
    percentile,
    random_token_text,
    send_turn_sync,
)


@dataclass(frozen=True)
class Ticket:
    priority: int
    client_id: int
    turn: int
    input_tokens: int
    output_tokens: int


def make_tickets(args: argparse.Namespace) -> list[Ticket]:
    rng = random.Random(args.random_seed)
    client_ids = [
        client_id for client_id in range(args.clients) for _ in range(args.turns)
    ]
    rng.shuffle(client_ids)

    next_turn = [0] * args.clients
    tickets = []
    for priority, client_id in enumerate(client_ids):
        tickets.append(
            Ticket(
                priority=priority,
                client_id=client_id,
                turn=next_turn[client_id],
                input_tokens=rng.randint(
                    args.input_tokens_min, args.input_tokens_max
                ),
                output_tokens=rng.randint(
                    args.output_tokens_min, args.output_tokens_max
                ),
            )
        )
        next_turn[client_id] += 1
    return tickets


def write_manifest(args: argparse.Namespace, tickets: list[Ticket]) -> None:
    artifact_dir = Path(args.artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "version": 1,
        "random_seed": args.random_seed,
        "clients": args.clients,
        "turns_per_client": args.turns,
        "initial_tokens": args.initial_tokens,
        "input_tokens_range": [args.input_tokens_min, args.input_tokens_max],
        "output_tokens_range": [args.output_tokens_min, args.output_tokens_max],
        "tickets": [asdict(ticket) for ticket in tickets],
    }
    with (artifact_dir / "workload_manifest.json").open("w") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")


async def run(
    args: argparse.Namespace,
    tickets: list[Ticket],
) -> tuple[list[dict[str, Any]], float]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    conversations = {}
    for client_id in range(args.clients):
        rng = random.Random(args.random_seed + client_id + 1)
        conversations[client_id] = Conversation(
            client_id=client_id,
            initial_context=random_token_text(tokenizer, args.initial_tokens, rng),
            rng=rng,
        )

    pending = list(tickets)
    in_flight_clients: set[int] = set()
    active: set[asyncio.Task] = set()
    records: list[dict[str, Any]] = []
    started = time.perf_counter()

    async def execute(ticket: Ticket) -> tuple[Ticket, dict[str, Any]]:
        conversation = conversations[ticket.client_id]
        record = await asyncio.to_thread(
            send_turn_sync,
            args.url,
            tokenizer,
            args.model,
            conversation,
            ticket.input_tokens,
            ticket.output_tokens,
            args.timeout,
        )
        return ticket, record

    async def report_progress() -> None:
        total = len(tickets)
        while True:
            await asyncio.sleep(args.progress_interval)
            completed = len(records)
            elapsed = time.perf_counter() - started
            rate = completed / elapsed if elapsed else 0.0
            remaining = (total - completed) / rate if rate else 0.0
            failed = sum(record["error"] is not None for record in records)
            print(
                f"Progress: {completed}/{total} ({completed / total:.1%}), "
                f"elapsed={format_duration(elapsed)}, rate={rate:.2f} req/s, "
                f"ETA={format_duration(remaining)}, errors={failed}",
                flush=True,
            )

    progress_task = asyncio.create_task(report_progress())
    try:
        while pending or active:
            while pending and len(active) < args.concurrency:
                eligible_index = next(
                    (
                        index
                        for index, ticket in enumerate(pending)
                        if ticket.client_id not in in_flight_clients
                        and conversations[ticket.client_id].turn == ticket.turn
                    ),
                    None,
                )
                if eligible_index is None:
                    break
                ticket = pending.pop(eligible_index)
                in_flight_clients.add(ticket.client_id)
                active.add(asyncio.create_task(execute(ticket)))

            if not active:
                raise RuntimeError(
                    "No eligible ticket remains; workload dependencies are invalid"
                )

            completed_tasks, active = await asyncio.wait(
                active, return_when=asyncio.FIRST_COMPLETED
            )
            completed_results = [task.result() for task in completed_tasks]
            completed_results.sort(key=lambda item: item[1]["finished_at"])
            for ticket, record in completed_results:
                records.append(record)
                conversation = conversations[ticket.client_id]
                conversation.turn += 1
                in_flight_clients.remove(ticket.client_id)
    finally:
        progress_task.cancel()
        for task in active:
            task.cancel()
        await asyncio.gather(progress_task, *active, return_exceptions=True)

    return records, time.perf_counter() - started


def write_artifacts(
    args: argparse.Namespace,
    records: list[dict[str, Any]],
    elapsed: float,
) -> None:
    artifact_dir = Path(args.artifact_dir)
    with (artifact_dir / "profile_export.jsonl").open("w") as stream:
        for record in sorted(
            records, key=lambda item: (item["started_at"], item["client_id"])
        ):
            stream.write(json.dumps(record) + "\n")

    successful = [record for record in records if record["error"] is None]
    errors = [record for record in records if record["error"] is not None]
    total_output_tokens = sum(record["output_tokens"] for record in successful)
    total_prompt_tokens = sum(record["prompt_tokens"] for record in successful)
    requested_output = [ticket.output_tokens for ticket in make_tickets(args)]

    profile = {
        "parameters": {
            "isl": args.initial_tokens,
            "osl": f"{args.output_tokens_min}-{args.output_tokens_max}",
            "concurrency": args.concurrency,
            "clients": args.clients,
            "turns": args.turns,
            "scheduling": "random_tickets",
            "input_tokens_range": [
                args.input_tokens_min,
                args.input_tokens_max,
            ],
            "output_tokens_range": [
                args.output_tokens_min,
                args.output_tokens_max,
            ],
        },
        "request_count": len(successful),
        "error_count": len(errors),
        "duration_seconds": elapsed,
        "request_throughput": {
            "avg": len(successful) / elapsed if elapsed else 0.0,
            "unit": "requests/sec",
        },
        "output_token_throughput": {
            "avg": total_output_tokens / elapsed if elapsed else 0.0,
            "unit": "tokens/sec",
        },
        "prompt_token_throughput": {
            "avg": total_prompt_tokens / elapsed if elapsed else 0.0,
            "unit": "tokens/sec",
        },
        "time_to_first_token": metric(
            [record["ttft_ms"] for record in successful], "ms"
        ),
        "request_latency": metric(
            [record["latency_ms"] for record in successful], "ms"
        ),
        "inter_token_latency": metric(
            [record["itl_ms"] for record in successful], "ms"
        ),
        "input_sequence_length": metric(
            [float(record["prompt_tokens"]) for record in successful], "tokens"
        ),
        "output_sequence_length": metric(
            [float(record["output_tokens"]) for record in successful], "tokens"
        ),
        "requested_output_sequence_length": {
            **metric([float(value) for value in requested_output], "tokens"),
            "p99": percentile([float(value) for value in requested_output], 99),
        },
        "errors": errors,
    }
    with (artifact_dir / "profile_export_aiperf.json").open("w") as stream:
        json.dump(profile, stream, indent=2)
        stream.write("\n")

    print(
        f"Completed {len(successful)}/{len(records)} requests in {elapsed:.2f}s; "
        f"concurrency={args.concurrency}, "
        f"output={total_output_tokens / elapsed:.2f} tok/s"
    )
    if errors:
        raise RuntimeError(f"{len(errors)} requests failed; see profile export")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--artifact-dir", required=True)
    parser.add_argument("--clients", type=int, default=40)
    parser.add_argument("--turns", type=int, default=10)
    parser.add_argument("--initial-tokens", type=int, default=16384)
    parser.add_argument("--input-tokens-min", type=int, default=256)
    parser.add_argument("--input-tokens-max", type=int, default=1024)
    parser.add_argument("--output-tokens-min", type=int, default=256)
    parser.add_argument("--output-tokens-max", type=int, default=1024)
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--random-seed", type=int, default=12345)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--progress-interval", type=float, default=15)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.clients < 1 or args.turns < 1 or args.concurrency < 1:
        raise ValueError("clients, turns, and concurrency must be positive")
    if args.initial_tokens < 1:
        raise ValueError("initial-tokens must be positive")
    if not 0 < args.input_tokens_min <= args.input_tokens_max:
        raise ValueError("invalid input token range")
    if not 0 < args.output_tokens_min <= args.output_tokens_max:
        raise ValueError("invalid output token range")


def main() -> None:
    args = parse_args()
    validate_args(args)
    tickets = make_tickets(args)
    write_manifest(args, tickets)
    records, elapsed = asyncio.run(run(args, tickets))
    write_artifacts(args, records, elapsed)


if __name__ == "__main__":
    main()
