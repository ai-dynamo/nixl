# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Launch each joining group of a single-node, four-GPU CI plan on its own GPUs."""

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
from contextlib import suppress

import torch.distributed as dist


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--master-port", type=int, required=True)
    parser.add_argument("--plan")
    args, _ = parser.parse_known_args()
    initial = json.loads(args.plan)[0] if args.plan else range(4)
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3").split(",")
    launchers = []

    def launch(ranks, *extra):
        command = [
            sys.executable,
            "tests/elastic/test_elastic_ep.py",
            *sys.argv[1:],
            "--num-processes",
            str(len(ranks)),
            *extra,
        ]
        mask = ",".join(devices[rank] for rank in ranks)
        launchers.append(
            subprocess.Popen(
                command,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=mask),
                start_new_session=True,
            )
        )

    def wait_until(ready):
        while True:
            for proc in launchers:
                if proc.poll():
                    raise subprocess.CalledProcessError(proc.returncode, proc.args)
            if ready():
                return
            time.sleep(0.1)

    def listening():
        with socket.socket() as probe:
            return probe.connect_ex(("127.0.0.1", args.master_port)) == 0

    try:
        launch(sorted(initial))
        wait_until(listening)
        store = dist.TCPStore("127.0.0.1", args.master_port, is_master=False)
        wait_until(lambda: store.check(["test-plan"]))
        plan = json.loads(store.get("test-plan"))[0]
        for i in range(1, len(plan)):
            joining = sorted(set(plan[i]).difference(plan[i - 1]))
            if joining:
                wait_until(lambda: store.check([f"phase/{i}/start"]))
                launch(joining, "--master-ip", "127.0.0.1")
        wait_until(lambda: all(proc.returncode is not None for proc in launchers))
    except BaseException:
        # Include the GPU workers if a launcher fails or the CI timeout expires.
        for proc in launchers:
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
        for proc in launchers:
            proc.wait()
        raise


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda signum, _: sys.exit(128 + signum))
    main()
