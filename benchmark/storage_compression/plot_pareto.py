#!/usr/bin/env python3
"""Create normalized throughput Pareto summaries and comparison plots."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterable


def percentile(values: list[float], pct: float) -> float:
    if not values:
        raise ValueError("cannot calculate a percentile of an empty sequence")
    ordered = sorted(values)
    position = (len(ordered) - 1) * pct / 100
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def statistic(values: list[float], name: str) -> float:
    if name == "avg":
        return sum(values) / len(values)
    if not name.startswith("p") or not name[1:].isdigit():
        raise ValueError(f"unsupported TPOT statistic: {name}")
    return percentile(values, float(name[1:]))


def normalize_interactivity(
    aggregate_output_tokens_per_second: float,
    tpot_ms: float,
    gpu_count: int,
) -> tuple[float, float]:
    """Return (tokens/sec/client, tokens/sec/GPU)."""
    if aggregate_output_tokens_per_second < 0:
        raise ValueError("aggregate throughput must be non-negative")
    if tpot_ms <= 0 or gpu_count <= 0:
        raise ValueError("TPOT and gpu_count must be positive")
    return (
        1000.0 / tpot_ms,
        aggregate_output_tokens_per_second / gpu_count,
    )


def pareto_mask(points: Iterable[tuple[float, float]]) -> list[bool]:
    """Classify points for a maximize/maximize Pareto frontier."""
    values = list(points)
    return [
        not any(
            other_x >= x
            and other_y >= y
            and (other_x > x or other_y > y)
            for other_index, (other_x, other_y) in enumerate(values)
            if other_index != index
        )
        for index, (x, y) in enumerate(values)
    ]


def build_summary(
    context_length: int,
    gpu_count: int,
    tpot_stat: str,
    profiles: Iterable[tuple[str, int, float, float]],
) -> dict[str, Any]:
    """Normalize profile tuples and mark their non-dominated points."""
    points = []
    for mode, concurrency, aggregate_throughput, tpot_ms in profiles:
        per_client, per_gpu = normalize_interactivity(
            aggregate_throughput, tpot_ms, gpu_count
        )
        points.append(
            {
                "mode": mode,
                "concurrency": concurrency,
                "label": f"{mode} c={concurrency}",
                "aggregate_output_token_throughput": aggregate_throughput,
                "tpot_ms": tpot_ms,
                "tokens_per_second_per_client": per_client,
                "tokens_per_second_per_gpu": per_gpu,
            }
        )

    mask = pareto_mask(
        (
            point["tokens_per_second_per_client"],
            point["tokens_per_second_per_gpu"],
        )
        for point in points
    )
    for point, is_pareto in zip(points, mask, strict=True):
        point["is_pareto"] = is_pareto

    return {
        "context_length": context_length,
        "gpu_count": gpu_count,
        "tpot_stat": tpot_stat,
        "objectives": {
            "x": {
                "name": "tokens_per_second_per_client",
                "definition": f"1000 / corrected_{tpot_stat}_tpot_ms",
                "direction": "maximize",
            },
            "y": {
                "name": "tokens_per_second_per_gpu",
                "definition": "output_token_throughput.avg / gpu_count",
                "direction": "maximize",
            },
        },
        "points": points,
        "pareto_points": [point["label"] for point in points if point["is_pareto"]],
    }


def read_profile(spec: str, tpot_stat: str) -> tuple[str, int, float, float]:
    try:
        mode, concurrency_text, path_text = spec.split(":", 2)
        concurrency = int(concurrency_text)
    except ValueError as error:
        raise ValueError(
            f"invalid profile spec {spec!r}; expected MODE:CONCURRENCY:PATH"
        ) from error
    cell = Path(path_text)
    with (cell / "profile_export_aiperf.json").open() as stream:
        profile = json.load(stream)
    with (cell / "workload_manifest.json").open() as stream:
        manifest = json.load(stream)
    requested = {
        (ticket["client_id"], ticket["turn"]): int(ticket["output_tokens"])
        for ticket in manifest["tickets"]
    }
    records = []
    with (cell / "profile_export.jsonl").open() as stream:
        for line in stream:
            record = json.loads(line)
            if record.get("error") is None:
                records.append(record)
    if not records:
        raise ValueError(f"no successful records in {cell}")

    requested_counts = [
        requested[(record["client_id"], record["turn"])] for record in records
    ]
    corrected_tpot = [
        max(0.0, record["latency_ms"] - record["ttft_ms"])
        / max(1, output_tokens - 1)
        for record, output_tokens in zip(records, requested_counts, strict=True)
    ]
    tpot_ms = statistic(corrected_tpot, tpot_stat)
    throughput = sum(requested_counts) / float(profile["duration_seconds"])
    return mode, concurrency, throughput, tpot_ms


def write_plot(summary: dict[str, Any], output_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(10, 7))
    modes = list(dict.fromkeys(point["mode"] for point in summary["points"]))
    color_map = {
        mode: plt.get_cmap("tab10")(index % 10)
        for index, mode in enumerate(modes)
    }

    for mode in modes:
        mode_points = sorted(
            (point for point in summary["points"] if point["mode"] == mode),
            key=lambda point: point["concurrency"],
        )
        axis.plot(
            [point["tokens_per_second_per_client"] for point in mode_points],
            [point["tokens_per_second_per_gpu"] for point in mode_points],
            color=color_map[mode],
            marker="o",
            markersize=7,
            linewidth=1.8,
            label=mode,
            zorder=2,
        )

    pareto_points = [
        point for point in summary["points"] if point["is_pareto"]
    ]
    if pareto_points:
        axis.scatter(
            [point["tokens_per_second_per_client"] for point in pareto_points],
            [point["tokens_per_second_per_gpu"] for point in pareto_points],
            marker="*",
            facecolors="none",
            edgecolors="black",
            linewidths=1.4,
            s=220,
            label="Global Pareto point",
            zorder=3,
        )

    for point in summary["points"]:
        axis.annotate(
            f"c={point['concurrency']}",
            (
                point["tokens_per_second_per_client"],
                point["tokens_per_second_per_gpu"],
            ),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
        )

    axis.set_xlabel(
        f"Interactivity (tokens/sec/client, inverse {summary['tpot_stat']} TPOT)"
    )
    axis.set_ylabel("Output throughput per GPU (tokens/sec/GPU)")
    axis.set_title(
        f"Storage compression Pareto comparison — "
        f"context {summary['context_length']}"
    )
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--context-length", type=int, required=True)
    parser.add_argument("--gpu-count", type=int, required=True)
    parser.add_argument(
        "--tpot-stat", default="p90", choices=("avg", "p50", "p90", "p95", "p99")
    )
    parser.add_argument("--profile", action="append", required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-png", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    profiles = [read_profile(spec, args.tpot_stat) for spec in args.profile]
    summary = build_summary(
        args.context_length, args.gpu_count, args.tpot_stat, profiles
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with args.output_json.open("w") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
    write_plot(summary, args.output_png)
    print(f"Wrote {args.output_json}")
    print(f"Wrote {args.output_png}")


if __name__ == "__main__":
    main()
