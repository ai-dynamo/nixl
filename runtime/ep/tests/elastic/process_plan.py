# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Launch and reap the GPU workers of an elastic test plan."""

import json
import multiprocessing
import time
from datetime import timedelta
from uuid import uuid4

import torch
import torch.distributed as dist


def process_store(args, *, server=False):
    return dist.TCPStore(
        args.master_ip or "127.0.0.1",
        args.master_port,
        world_size=None,
        is_master=server,
        timeout=timedelta(seconds=args.store_timeout_secs),
        wait_for_workers=False,
    )


def _claim_workers(store, first_starts, restarts, count, wait_for):
    key = "claimed-workers"
    wait_for([key])
    # Equal-sized concurrent claims must still have distinguishable CAS results.
    claimant = uuid4().hex
    while True:
        state = store.get(key)
        started, restarted, _ = json.loads(state)
        first = first_starts[started:]
        available = first
        if restarted < len(restarts):
            # The coordinator cannot advance past a phase with an unclaimed return.
            phase = restarts[restarted][0]
            opened = f"phase/{phase}/start"
            if store.check([opened]):
                available = sorted(
                    first + [job for job in restarts[restarted:] if job[0] == phase]
                )
            elif not first:
                wait_for([opened])
                continue
        jobs = available[:count]
        if not jobs:
            return []
        num_first = len(set(first).intersection(jobs))
        claim = json.dumps(
            [started + num_first, restarted + len(jobs) - num_first, claimant]
        ).encode()
        if store.compare_set(key, state, claim) == claim:
            return jobs


def run_process_plan(
    args, plan, world_ranks, max_so, max_su, worker, write_results, store=None
):
    coordinator = args.master_ip is None
    num_local = args.num_processes
    if store is None:
        store = process_store(args, server=coordinator)
    spawn = multiprocessing.get_context("spawn")
    children = {}
    seen = set()
    first_starts, restarts = [], []
    for i, phase in enumerate(plan):
        joining = set(phase).difference(plan[i - 1] if i else ())
        first_starts.extend((i, rank) for rank in sorted(joining - seen))
        restarts.extend((i, rank) for rank in sorted(joining & seen))
        seen.update(phase)

    def wait_for(keys=()):
        # Poll the children as well as the Store so a failed worker wakes the
        # other supervisors even when its peers are blocked inside a collective.
        deadline = time.monotonic() + args.store_timeout_secs
        while True:
            # The Store may close once a client's last ranked worker exits.
            if (keys or any(children.values())) and store.check(["failure"]):
                raise RuntimeError(store.get("failure").decode())
            for process, job in list(children.items()):
                if process.exitcode is None:
                    continue
                process.join()
                code, pid = process.exitcode, process.pid
                process.close()
                del children[process]
                if job is None:
                    if code != 0:
                        raise RuntimeError(
                            f"Unassigned worker {pid} exited with code {code}"
                        )
                    print(
                        f"[runtime ep] Worker {pid} exited without a rank", flush=True
                    )
                    continue
                rank, last_phase = job
                if code != 0 or not store.check(
                    [f"phase/{last_phase}/complete/{rank}"]
                ):
                    raise RuntimeError(
                        f"Worker rank {rank} exited with code {code}; "
                        f"expected successful completion through phase {last_phase}"
                    )
                print(
                    f"[runtime ep] Phase {last_phase} finished: rank {rank} exited (PID {pid})",
                    flush=True,
                )
                store.set(f"phase/{last_phase}/exit/{rank}", "1")
            if (keys and store.check(keys)) or (not keys and not children):
                return
            # A client waiting for its next launch or last child can span many
            # phases. The coordinator enforces a separate deadline per phase.
            if coordinator and time.monotonic() >= deadline:
                missing = [key for key in keys if not store.check([key])]
                raise TimeoutError(f"Coordinator timed out waiting for {missing}")
            time.sleep(0.05)

    admitted = False
    try:
        if coordinator:
            jobs = first_starts[:num_local]
            store.set("claimed-workers", json.dumps([len(jobs), 0, ""]))
        else:
            jobs = _claim_workers(store, first_starts, restarts, num_local, wait_for)
            admitted = bool(jobs)
        for local_rank, (first_phase, rank) in enumerate(jobs):
            # A worker serves one contiguous run of phases on the same GPU.
            last_phase = first_phase
            while last_phase + 1 < len(plan) and rank in plan[last_phase + 1]:
                last_phase += 1
            process = spawn.Process(
                target=worker,
                args=(local_rank, rank, first_phase, plan, max_so, max_su, args),
            )
            process.start()
            children[process] = (rank, last_phase)
            print(
                f"[runtime ep] Started rank {rank} (PID {process.pid}) for phase {first_phase}",
                flush=True,
            )
        for _ in range(len(jobs), num_local):
            # A process with no assigned rank exits without entering the GPU worker.
            process = spawn.Process()
            process.start()
            children[process] = None

        if not coordinator:
            # The last exit record lets the coordinator close the Store.
            wait_for()
            return
        for i, phase in enumerate(plan):
            store.set(f"phase/{i}/start", "1")
            joining = sorted(set(phase).difference(plan[i - 1] if i else ()))
            if joining:
                print(
                    f"[runtime ep] Phase {i}: ready for joining ranks {joining}",
                    flush=True,
                )
            following = plan[i + 1] if i + 1 < len(plan) else ()
            complete = [f"phase/{i}/complete/{rank}" for rank in phase]
            exited = [
                f"phase/{i}/exit/{rank}" for rank in phase if rank not in following
            ]
            wait_for(complete + exited)
        wait_for()

        if args.save_output:
            dimensions = (
                [max_so, max_su] if max_so else json.loads(store.get("geometry"))
            )
            ranks = [
                dict(
                    world_rank=rank,
                    phases=[
                        json.loads(store.get(f"phase/{i}/complete/{rank}"))
                        for i, phase in enumerate(plan)
                        if rank in phase
                    ],
                )
                for rank in world_ranks
            ]
            write_results(
                args.save_output,
                dict(
                    vars(args),
                    maximum_world=dimensions,
                    torch_version=str(torch.__version__),
                ),
                plan,
                ranks,
            )
        print("NIXL runtime ep test passed", flush=True)
    except BaseException as exc:
        # Preserve the first failure, including a local worker's exit status.
        if coordinator or admitted:
            try:
                store.compare_set("failure", "", str(exc))
            except RuntimeError:
                pass  # The Store owner may have already reported the failure and exited.
        raise
    finally:
        for process in children:
            if process.is_alive():
                process.terminate()
        for process in children:
            process.join(timeout=2)
            if process.is_alive():
                process.kill()
                process.join()
            process.close()
