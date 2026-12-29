#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Summarize NIXL Prometheus telemetry captured as a series of timestamped scrapes.

Reads a capture file and prints numbers only (rates, per-request times, stalls,
drops). It does not collect data or classify causes; SKILL.md routes from its output.

Usage: nixl_telemetry.py <capture> [--agent NAME] [--block BYTES] [--series N] [--json]

Arguments:
<capture>: text file of repeated Prometheus scrapes. Each scrape starts with a line
  '=== scrape [N] <ISO-8601 time> ===' and may contain sections
  '--- <label> [anything] ---' (one per host). scripts/scrape.sh writes this format.
--agent:  only this agent_name (default: every agent that registered memory,
          moved bytes, or recorded errors; 'nixlbench_discovery_*' agents are
          skipped).
--block:  descriptor size in bytes; adds descriptors per request and post time
          per descriptor.
--series: also print every Nth per-interval row.
--json:   print the summaries as JSON instead of text.

Output: one block per agent ('## <label>/<agent_name>' then 'key = value' lines).
Exit codes: 0 on success; 1 for no scrapes or no matching agent; 2 for usage errors.

Rates and bytes_per_request count TX+RX bytes (one-sided READ is counted as RX on the
initiator); bytes_per_request uses the same intervals as the medians. zero_progress_windows lists >= 2 consecutive
intervals with no completions between active ones: idle or stall, not decided here.
"""
import argparse
import json
import re
import statistics
import sys
from datetime import datetime

SCRAPE = re.compile(r"^=== scrape\b.*?(\d{4}-\d\d-\d\dT[\d:.]+(?:Z|[+-]\d\d:?\d\d)?)")
SECTION = re.compile(r"^--- (\S+)")
SAMPLE = re.compile(r"^([a-zA-Z_:][\w:]*)(?:\{([^}]*)\})?\s+(\S+)")
LABEL = re.compile(r'(\w+)="([^"]*)"')
COUNTERS = {
    "tx": "agent_tx_bytes_total",
    "rx": "agent_rx_bytes_total",
    "txreq": "agent_tx_requests_num_total",
    "rxreq": "agent_rx_requests_num_total",
    "n": "agent_xfer_time_us_count",
    "xs": "agent_xfer_time_us_sum",
    "pn": "agent_xfer_post_time_us_count",
    "ps": "agent_xfer_post_time_us_sum",
    "reg": "agent_memory_registered_total",
    "dereg": "agent_memory_deregistered_total",
    "drop": "agent_telemetry_events_dropped_total",
}
BY_NAME = {v: k for k, v in COUNTERS.items()}
HISTS = {
    "agent_xfer_time_us_bucket": "xh",
    "agent_xfer_post_time_us_bucket": "ph",
}


def ts_of(s):
    s = s.replace("Z", "+00:00")
    if re.search(r"[+-]\d{4}$", s):
        s = s[:-2] + ":" + s[-2:]
    return datetime.fromisoformat(s).timestamp()


def parse(path):
    """Parse scrape dump into (t, {agent_key: counters}) rows."""
    scrapes, cur, section = [], None, ""
    for raw in open(path, errors="replace"):
        line = raw.rstrip("\n")
        m = SCRAPE.match(line)
        if m:
            cur = {}
            scrapes.append((ts_of(m.group(1)), cur))
            section = ""
            continue
        m = SECTION.match(line)
        if m:
            section = m.group(1)
            continue
        if cur is None or not line or line[0] == "#":
            continue
        m = SAMPLE.match(line)
        if not m or not m.group(1).startswith("agent_"):
            continue
        lab = dict(LABEL.findall(m.group(2) or ""))
        name = lab.get("agent_name", "?")
        base = section or lab.get("hostname", "?")
        qual = []
        if "local_rank" in lab:
            qual.append(f'rank={lab["local_rank"]}')
        if "pid" in lab or "agent_instance" in lab:
            qual.append(
                f'pid={lab.get("pid", "?")},inst={lab.get("agent_instance", "?")}'
            )
        key = f"{base}/{name}" + (f'[{",".join(qual)}]' if qual else "")
        a = cur.setdefault(key, {"agent_name": name, "err": {}, "xh": {}, "ph": {}})
        try:
            v = float(m.group(3))
        except ValueError:
            continue
        metric = m.group(1)
        if metric in BY_NAME:
            a[BY_NAME[metric]] = v
        elif metric == "agent_errors_total":
            a["err"][lab.get("status", "?")] = v
        elif metric in HISTS:
            a[HISTS[metric]][lab.get("le", "+Inf")] = v
    if not scrapes:
        sys.exit(
            'no "=== scrape <time> ===" lines found; ' "capture with scripts/scrape.sh"
        )
    return scrapes


def quantile(hist_a, hist_b, q):
    """q-quantile upper bound from the difference of two cumulative histograms."""

    def le_sort_key(le):
        return float("inf") if le == "+Inf" else float(le)

    les = sorted(hist_b, key=le_sort_key)
    diff = [(le, hist_b[le] - hist_a.get(le, 0)) for le in les]
    total = diff[-1][1] if diff else 0
    if total <= 0:
        return None
    for le, c in diff:
        if c >= q * total:
            return le
    return "+Inf"


def med(xs):
    core = xs[1:-1] if len(xs) > 4 else xs
    return statistics.median(core) if core else None


def find_drops(series, ref):
    """Windows of >= 3 consecutive intervals below 70% of the run median rate."""
    out, start = [], None
    for i, (t, r, *_rest) in enumerate(series + [(None, ref, 0, 0, 0)]):
        low = t is not None and r < 0.7 * ref
        if low and start is None:
            start = i
        if not low and start is not None:
            if i - start >= 3:
                win = series[start:i]
                out.append(
                    {
                        "from_s": round(win[0][0], 1),
                        "to_s": round(win[-1][0], 1),
                        "GBps_median": round(statistics.median(w[1] for w in win), 3),
                        "avg_xfer_us_median": round(
                            statistics.median(w[3] for w in win), 2
                        ),
                        "avg_post_us_median": round(
                            statistics.median(w[4] for w in win), 3
                        ),
                    }
                )
            start = None
    return out


def counter(a, k):
    return a.get(k, 0.0)


def moved(a):
    """Bytes in both directions: one-sided READ is counted as RX on the initiator."""
    return counter(a, "tx") + counter(a, "rx")


def find_stalls(intervals):
    """Windows of >= 2 consecutive no-completion intervals between progress."""
    done = [i for i, (_, _, p) in enumerate(intervals) if p]
    if not done:
        return []
    out, start = [], None
    for i in range(done[0], done[-1] + 1):
        ta, tb, progressed = intervals[i]
        if progressed is False and start is None:
            start = i
        if progressed is not False and start is not None:
            if i - start >= 2:
                a, b = intervals[start][0], intervals[i - 1][1]
                out.append(
                    {
                        "from_s": round(a, 1),
                        "to_s": round(b, 1),
                        "duration_s": round(b - a, 1),
                    }
                )
            start = None
    return out


def analyze(scrapes, key, block):
    rows = [(t, s[key]) for t, s in scrapes if key in s]
    t0 = scrapes[0][0]

    def first(pred):
        return next((t - t0 for t, a in rows if pred(a)), None)

    series, intervals, moved_n = [], [], []
    for (ta, a), (tb, b) in zip(rows, rows[1:]):
        dt = tb - ta
        if dt <= 0:
            continue
        dn = counter(b, "n") - counter(a, "n")
        dbytes = moved(b) - moved(a)
        if dn <= 0 or dbytes <= 0:
            intervals.append((ta - t0, tb - t0, False if dn == 0 else None))
            continue
        intervals.append((ta - t0, tb - t0, True))
        moved_n.append((dbytes, dn))
        dpn = counter(b, "pn") - counter(a, "pn")
        ax = (counter(b, "xs") - counter(a, "xs")) / dn
        ap = (counter(b, "ps") - counter(a, "ps")) / dpn if dpn > 0 else 0.0
        series.append((tb - t0, dbytes / dt / 1e9, dn / dt, ax, ap))
    a0, last = rows[0][1], rows[-1][1]
    n, tx = counter(last, "n"), counter(last, "tx")
    core = moved_n[1:-1] if len(moved_n) > 4 else moved_n
    core_n = sum(c[1] for c in core)
    if core_n:
        per_request = round(sum(c[0] for c in core) / core_n)
    else:
        per_request = round(moved(last) / n) if n else None

    def has_registered(a):
        return counter(a, "reg") > 0

    def has_tx_or_xfer(a):
        return moved(a) > 0 or counter(a, "n") > 0

    def has_deregistered(a):
        return counter(a, "dereg") > 0

    res = {
        "agent": key,
        "scrapes": len(rows),
        "active_intervals": len(series),
        "seen_s": round(rows[0][0] - t0, 2),
        "registered_s": first(has_registered),
        "first_tx_s": first(has_tx_or_xfer),
        "last_progress_s": round(series[-1][0], 2) if series else None,
        "deregistered_s": first(has_deregistered),
        "last_seen_s": round(rows[-1][0] - t0, 2),
        "registered_GB": round(max(counter(a, "reg") for _, a in rows) / 1e9, 3),
        "tx_GB": round(tx / 1e9, 3),
        "rx_GB": round(counter(last, "rx") / 1e9, 3),
        "requests": int(n),
        "bytes_per_request": per_request,
        "errors": {k: int(v) for k, v in last["err"].items() if v},
        "dropped_events": int(counter(last, "drop")),
        "zero_progress_windows": find_stalls(intervals),
    }
    if series:
        rates = [s[1] for s in series]
        mean_rate = statistics.mean(rates)
        res.update(
            {
                "GBps_median": round(med(rates), 3),
                "GBps_min": round(min(rates), 3),
                "GBps_max": round(max(rates), 3),
                "GBps_cv": (
                    round(statistics.pstdev(rates) / mean_rate, 3)
                    if len(rates) > 2
                    else None
                ),
                "requests_per_s_median": round(med([s[2] for s in series])),
                "avg_xfer_us_median": round(med([s[3] for s in series]), 3),
                "avg_post_us_median": round(med([s[4] for s in series]), 3),
                "post_share_median": round(
                    med([s[4] / s[3] if s[3] else 0 for s in series]), 3
                ),
                "in_flight_est": round(med([s[2] * s[3] / 1e6 for s in series]), 2),
                "xfer_us_p50_le": quantile(a0["xh"], last["xh"], 0.5),
                "xfer_us_p99_le": quantile(a0["xh"], last["xh"], 0.99),
                "post_us_p50_le": quantile(a0["ph"], last["ph"], 0.5),
                "post_us_p99_le": quantile(a0["ph"], last["ph"], 0.99),
                "drops_below_70pct": find_drops(series, med(rates)),
            }
        )
        if block and res["bytes_per_request"]:
            d = res["bytes_per_request"] / block
            res["descriptors_per_request"] = round(d, 1)
            res["post_us_per_descriptor"] = round(res["avg_post_us_median"] / d, 4)
    for k in ("registered_s", "first_tx_s", "deregistered_s"):
        if res[k] is not None:
            res[k] = round(res[k], 2)
    return res, series


def non_negative_int(s):
    try:
        v = int(s)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"must be an integer >= 0, got {s!r}"
        ) from None
    if v < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {v}")
    return v


def main():
    p = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(__doc__.splitlines()[2:]),
    )
    p.add_argument("capture")
    p.add_argument("--agent")
    p.add_argument("--block", type=non_negative_int, default=0)
    p.add_argument("--series", type=non_negative_int, default=0)
    p.add_argument("--json", action="store_true")
    opts = p.parse_args()
    scrapes = parse(opts.capture)
    want = opts.agent
    block = opts.block
    every = opts.series
    names = {k: a["agent_name"] for _, s in scrapes for k, a in s.items()}
    keys = sorted(names)

    def agent_active(k):
        return any(
            s.get(k, {}).get("reg", 0)
            or s.get(k, {}).get("tx", 0)
            or s.get(k, {}).get("rx", 0)
            or any(s.get(k, {}).get("err", {}).values())
            for _, s in scrapes
        )

    if want:
        keys = [k for k in keys if names[k] == want]
    else:
        keys = [
            k
            for k in keys
            if not names[k].startswith("nixlbench_discovery_") and agent_active(k)
        ]
    if not keys:
        present = ", ".join(sorted(names))
        sys.exit("no matching agents; agents present: " + present)
    results = []
    for key in keys:
        res, series = analyze(scrapes, key, block)
        results.append(res)
        if opts.json:
            continue
        print(f"## {key}")
        for k, v in res.items():
            if k != "agent":
                print(f"  {k} = {v}")
        if every and series:
            print(
                f'  {"t_s":>7} {"GB/s":>7} {"req/s":>9} '
                f'{"xfer_us":>9} {"post_us":>8}'
            )
            for i, (t, r, q, ax, ap) in enumerate(series):
                if i % every == 0:
                    print(f"  {t:7.1f} {r:7.3f} {q:9.0f} {ax:9.2f} {ap:8.3f}")
    if opts.json:
        print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
