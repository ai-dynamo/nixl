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


def _claim_ranks(store, key, joining, count):
    state = store.get(key)
    # Equal-sized concurrent claims must still have distinguishable CAS results.
    claimant = uuid4().hex
    while True:
        taken = int(state.partition(b":")[0])
        if taken == len(joining):
            return []
        if count > len(joining) - taken:
            raise ValueError(
                f"--num-processes {count} exceeds the {len(joining) - taken} "
                f"remaining joining ranks {joining[taken:]}"
            )
        claim = f"{taken + count}:{claimant}".encode()
        state = store.compare_set(key, state, claim)
        if state == claim:
            return joining[taken : taken + count]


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
            if store.check(["failure"]):
                raise RuntimeError(store.get("failure").decode())
            for rank, (process, last_phase) in list(children.items()):
                if process.exitcode is None:
                    continue
                process.join()
                code, pid = process.exitcode, process.pid
                process.close()
                del children[rank]
                if code != 0 or not store.check(
                    [f"phase/{last_phase}/complete/{rank}"]
                ):
                    raise RuntimeError(
                        f"Worker rank {rank} exited with code {code}; "
                        f"expected successful completion through phase {last_phase}"
                    )
                print(
                    f"Phase {last_phase} finished: rank {rank} exited (PID {pid})",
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
        for i, phase in enumerate(plan):
            joining = sorted(set(phase).difference(plan[i - 1] if i else ()))
            key = f"phase/{i}/claimed"
            if coordinator:
                count = num_local if i == 0 else 0
                if count > len(joining):
                    raise ValueError(
                        f"--num-processes {count} exceeds the {len(joining)} initial ranks"
                    )
                store.set(f"phase/{i}/start", "1")
                ranks = joining[:count]
                if joining:
                    store.set(key, str(count))
                if joining[count:]:
                    print(
                        f"Phase {i}: ready for joining ranks {joining[count:]}",
                        flush=True,
                    )
            elif joining:
                wait_for([key])
                ranks = _claim_ranks(store, key, joining, num_local)
                if not ranks:
                    continue
                admitted = True
            else:
                continue
            for local_rank, rank in enumerate(ranks):
                # A worker serves one contiguous run of phases on the same GPU.
                last_phase = i
                while last_phase + 1 < len(plan) and rank in plan[last_phase + 1]:
                    last_phase += 1
                process = spawn.Process(
                    target=worker,
                    args=(local_rank, rank, i, plan, max_so, max_su, args),
                )
                process.start()
                children[rank] = (process, last_phase)
                print(f"Phase {i}: started rank {rank} (PID {process.pid})", flush=True)

            if coordinator:
                following = plan[i + 1] if i + 1 < len(plan) else ()
                complete = [f"phase/{i}/complete/{rank}" for rank in phase]
                exited = [
                    f"phase/{i}/exit/{rank}" for rank in phase if rank not in following
                ]
                wait_for(complete + exited)
            else:
                # The last exit record lets the coordinator close the Store.
                wait_for()
                return

        if coordinator:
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
            print("Adaptive elastic test passed", flush=True)
        else:
            raise ValueError("The plan has no remaining joining ranks")
    except BaseException as exc:
        # Preserve the first failure, including a local worker's exit status.
        if coordinator or admitted:
            try:
                store.compare_set("failure", "", str(exc))
            except RuntimeError:
                pass  # The Store owner may have already reported the failure and exited.
        raise
    finally:
        for process, _ in children.values():
            if process.is_alive():
                process.terminate()
        for process, _ in children.values():
            process.join(timeout=2)
            if process.is_alive():
                process.kill()
                process.join()
            process.close()
