from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

BENCHMARK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARK_DIR))

from generate_lmcache_config import build_config
from plot_pareto import normalize_interactivity, pareto_mask, statistic
from random_conversation import make_tickets


class TicketTests(unittest.TestCase):
    def _args(self) -> argparse.Namespace:
        return argparse.Namespace(
            random_seed=12345,
            clients=5,
            turns=4,
            input_tokens_min=16,
            input_tokens_max=32,
            output_tokens_min=8,
            output_tokens_max=24,
        )

    def test_tickets_are_deterministic_and_ordered_per_client(self) -> None:
        first = make_tickets(self._args())
        second = make_tickets(self._args())
        self.assertEqual(first, second)
        self.assertEqual(len(first), 20)
        for client_id in range(5):
            self.assertEqual(
                [ticket.turn for ticket in first if ticket.client_id == client_id],
                [0, 1, 2, 3],
            )


class ConfigTests(unittest.TestCase):
    def test_only_marshal_mode_changes_for_vanilla_and_nvcomp(self) -> None:
        common = {
            "storage_path": "/storage",
            "pool_size": 0,
            "buffer_size": 1024,
            "chunk_size": 256,
        }
        direct = build_config("vanilla", **common)
        nvcomp = build_config("nvcomp", **common)
        direct["extra_config"].pop("nixl_marshal_mode")
        nvcomp["extra_config"].pop("nixl_marshal_mode")
        self.assertEqual(direct, nvcomp)

    def test_kvtc_fields_are_mode_specific(self) -> None:
        config = build_config(
            "kvtc",
            storage_path="/storage",
            pool_size=7,
            buffer_size=2048,
            chunk_size=128,
            kvtc_config_path="/calibration.json",
            kvtc_rank_id="pp000_tp000",
            kvtc_block_size=64,
        )
        extra = config["extra_config"]
        self.assertEqual(extra["nixl_backend"], "GDS_MT")
        self.assertEqual(config["nixl_buffer_device"], "cuda")
        self.assertEqual(extra["nixl_marshal_mode"], "kvtc")
        self.assertEqual(extra["nixl_kvtc_config_path"], "/calibration.json")
        self.assertEqual(extra["nixl_kvtc_rank_id"], "pp000_tp000")
        self.assertEqual(extra["nixl_kvtc_block_size"], 64)
        self.assertEqual(extra["nixl_kvtc_compressor"], "gpu")
        self.assertEqual(extra["nixl_kvtc_layout"], "layer_major")

    def test_posix_modes_use_cpu_pool_without_local_cache_lookup(self) -> None:
        common = {
            "storage_path": "/storage",
            "pool_size": 0,
            "buffer_size": 1024,
            "chunk_size": 256,
            "cpu_buffer_size_gb": 3.0,
        }
        direct = build_config("vanilla-posix", **common)
        kvtc = build_config(
            "kvtc-posix", **common, kvtc_config_path="/calibration.json"
        )
        for config in (direct, kvtc):
            self.assertEqual(config["extra_config"]["nixl_backend"], "POSIX")
            self.assertFalse(config["extra_config"]["use_direct_io"])
            self.assertEqual(config["nixl_buffer_device"], "cpu")
            self.assertNotIn("nixl_buffer_size", config)
            self.assertEqual(config["max_local_cpu_size"], 3.0)
            self.assertEqual(config["store_location"], "NixlStorageBackend")
            self.assertEqual(config["retrieve_locations"], ["NixlStorageBackend"])
        self.assertEqual(kvtc["extra_config"]["nixl_kvtc_compressor"], "cpu")

    def test_gds_modes_keep_direct_io_enabled(self) -> None:
        common = {
            "storage_path": "/storage",
            "pool_size": 0,
            "buffer_size": 1024,
            "chunk_size": 256,
        }
        for mode in ("vanilla", "nvcomp"):
            config = build_config(mode, **common)
            self.assertTrue(config["extra_config"]["use_direct_io"])

    def test_shell_dry_run_generates_all_configs_without_gpu(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            environment = {
                **os.environ,
                "RESULTS_PATH": str(root / "results"),
                "STORAGE_PATH": str(root / "storage"),
                "CONTEXT_LENGTHS": "64",
                "CONCURRENCY": "1",
                "CONVERSATION_CLIENTS": "1",
                "CONVERSATION_TURNS": "1",
            }
            completed = subprocess.run(
                [str(BENCHMARK_DIR / "run_benchmark.sh"), "all", "--dry-run"],
                check=False,
                capture_output=True,
                text=True,
                env=environment,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            for mode, marshal_mode in (
                ("vanilla", "direct"),
                ("nvcomp", "nvcomp"),
                ("kvtc", "kvtc"),
                ("vanilla-posix", "direct"),
                ("kvtc-posix", "kvtc"),
            ):
                path = root / "results" / "configs" / f"lmcache_{mode}.yaml"
                config = json.loads(path.read_text())
                self.assertEqual(
                    config["extra_config"]["nixl_marshal_mode"], marshal_mode
                )


    def test_shell_dry_run_counters_flag_is_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            environment = {
                **os.environ,
                "RESULTS_PATH": str(root / "results"),
                "STORAGE_PATH": str(root / "storage"),
                "CONTEXT_LENGTHS": "64",
                "CONCURRENCY": "1",
                "CONVERSATION_CLIENTS": "1",
                "CONVERSATION_TURNS": "1",
            }
            completed = subprocess.run(
                [str(BENCHMARK_DIR / "run_benchmark.sh"), "gds", "--dry-run", "--counters"],
                check=False,
                capture_output=True,
                text=True,
                env=environment,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn("--counters: would write", completed.stdout)
            self.assertIn("cufile_stats.json", completed.stdout)

            posix = subprocess.run(
                [str(BENCHMARK_DIR / "run_benchmark.sh"), "posix", "--dry-run", "--counters"],
                check=False,
                capture_output=True,
                text=True,
                env=environment,
            )
            self.assertEqual(posix.returncode, 0, posix.stderr)
            self.assertIn("POSIX arms do not use cuFile", posix.stdout)


class ParetoTests(unittest.TestCase):
    def test_interactivity_and_per_gpu_throughput(self) -> None:
        per_client, per_gpu = normalize_interactivity(800.0, 20.0, 4)
        self.assertEqual(per_client, 50.0)
        self.assertEqual(per_gpu, 200.0)
        self.assertEqual(statistic([10.0, 20.0, 30.0], "p90"), 28.0)

    def test_maximize_maximize_frontier(self) -> None:
        self.assertEqual(
            pareto_mask([(10.0, 100.0), (20.0, 80.0), (9.0, 90.0)]),
            [True, True, False],
        )


if __name__ == "__main__":
    unittest.main()
