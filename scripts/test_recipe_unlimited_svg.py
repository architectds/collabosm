#!/usr/bin/env python3
"""Focused offline checks for the pinned L4 Unlimited-SVG recipe."""
from __future__ import annotations

import copy
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RECIPE_ID = "l4/unlimited-svg"
sys.path.insert(0, str(ROOT / "scripts"))
import recipe


class UnlimitedSvgRecipeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = recipe.load(str(ROOT / "recipes.json"))
        cls.gpus, cls.models, cls.recipes = recipe._index(cls.registry)

    def test_pins_and_gpu_contract(self):
        r = self.recipes[RECIPE_ID]
        model = self.models[r["model"]]
        gpu = self.gpus[r["gpu"]]
        self.assertEqual(gpu["accelerator"], "L4")
        self.assertEqual(gpu["shape"], "st")
        self.assertEqual(gpu["vram_gb"], 24)
        self.assertEqual(gpu["min_vram_gib"], 20)
        self.assertEqual(model["engine"], "vllm")
        self.assertEqual(model["repo"], "baidu/Unlimited-SVG")
        self.assertEqual(model["revision"], "63a509cb38ff64917dbc76662bf2fdf4856e47b2")
        self.assertEqual(model["served_id"], "unlimited-svg")
        self.assertTrue(model["vision"])

    def test_launch_env_and_cli_contract(self):
        env = recipe.launch_env(self.registry, RECIPE_ID)
        self.assertEqual(env["ENGINE"], "vllm")
        self.assertEqual(env["ACCELERATOR"], "L4")
        self.assertEqual(env["SHAPE"], "st")
        self.assertEqual(env["MIN_VRAM_GIB"], "20")
        self.assertEqual(env["VLLM_VERSION"], "0.33.0")
        self.assertEqual(env["VLLM_IMAGE_SIZE"], "2048")
        self.assertEqual(env["VLLM_MAX_MODEL_LEN"], "8192")
        self.assertEqual(env["VLLM_MAX_NUM_SEQS"], "16")
        self.assertEqual(env["VLLM_KV_MEM_BYTES"], "2147483648")
        self.assertEqual(env["VLLM_ASYNC_SCHED"], "1")
        self.assertEqual(env["VLLM_CUDAGRAPH_SIZES"], "[1,2,4,8,12,16]")
        for subcmd in ("env", "vmenv"):
            proc = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "recipe.py"), subcmd, RECIPE_ID],
                text=True, capture_output=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("ENGINE", proc.stdout)
            self.assertIn("VLLM_IMAGE_SIZE", proc.stdout)

    def test_vllm_validation_rejects_unpinned_or_bad_util(self):
        bad = copy.deepcopy(self.registry)
        m = next(x for x in bad["models"] if x["id"] == "unlimited-svg")
        m["revision"] = "main"
        self.assertTrue(any("pinned 40-character commit" in i for i in recipe.validate(bad)))
        m["revision"] = "63a509cb38ff64917dbc76662bf2fdf4856e47b2"
        m["vllm"]["gpu_memory_utilization"] = 1.2
        self.assertTrue(any("gpu_memory_utilization" in i for i in recipe.validate(bad)))

    def test_shell_scripts_syntax(self):
        for name in ("vllm_svg.sh", "bootstrap.sh", "serve.sh"):
            proc = subprocess.run(["bash", "-n", str(ROOT / "scripts" / name)], text=True, capture_output=True)
            self.assertEqual(proc.returncode, 0, f"{name}: {proc.stderr}")


if __name__ == "__main__":
    unittest.main()
