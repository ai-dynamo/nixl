# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Launch and reap the GPU workers of an elastic test plan."""

import json
import multiprocessing
import os
import time
from datetime import timedelta
from uuid import uuid4

import torch
import torch.distributed as dist


def start_gpu_process(process, local_rank):
    """Give a spawned process its GPU before it imports CUDA-dependent modules."""
    key = "CUDA_VISIBLE_DEVICES"
    mask = os.environ.get(key)
    devices = mask.split(",")[: local_rank + 1] if mask is not None else None
    if devices is not None and (
        len(devices) <= local_rank
        or any(not device or device.startswith("-") for device in devices)
    ):
        raise ValueError(f"GPU index {local_rank} is outside {key}={mask!r}")

    os.environ[key] = str(local_rank) if devices is None else devices[local_rank]
    try:
        process.start()
    finally:
        if mask is None:
            del os.environ[key]
        else:
            os.environ[key] = mask


def process_store(args, *, server=False):
    return dist.TCPStore(
        args.master_ip or "127.0.0.1",
        args.master_port,
        world_size=None,
        is_master=server,
        timeout=timedelta(seconds=args.store_timeout_secs),
        wait_for_workers=False,
    )


def _claim_workers(store, count):
    key = "unclaimed-workers"
    # Equal-sized concurrent claims must still have distinguishable CAS results.
    claimant = uuid4().hex
    while True:
        state = store.get(key)
        pending, _ = json.loads(state)
        available = []
        for free_phase, rank, first_phase in pending:
            if free_phase and not store.check([f"phase/{free_phase}/start"]):
                break
            available.append((rank, first_phase))
        if not available:
            return []
        jobs = sorted(available)[:count]
        taken = set(jobs)
        remaining = [
            (free_phase, rank, first_phase)
            for free_phase, rank, first_phase in pending
            if (rank, first_phase) not in taken
        ]
        claim = json.dumps([remaining, claimant]).encode()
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
            pending = []
            last_active = {}
            for i, phase in enumerate(plan):
                for rank in phase:
                    previous = last_active.get(rank, -1)
                    if previous == -1 or previous + 1 != i:
                        # The phase after departure opens once the old worker has exited.
                        pending.append((previous + 1, rank, i))
                    last_active[rank] = i
            store.set("unclaimed-workers", json.dumps([sorted(pending), ""]))
        else:
            wait_for(["phase/0/start"])
        jobs = _claim_workers(store, num_local)
        admitted = bool(jobs)
        for local_rank, (rank, first_phase) in enumerate(jobs):
            # A worker serves one contiguous run of phases on the same GPU.
            last_phase = first_phase
            while last_phase + 1 < len(plan) and rank in plan[last_phase + 1]:
                last_phase += 1
            process = spawn.Process(
                target=worker,
                args=(rank, first_phase, plan, max_so, max_su, args),
            )
            start_gpu_process(process, local_rank)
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
                    maximum_world=[max_so, max_su],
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
