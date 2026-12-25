import json
import os
import pty
import re
import select
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "lib"))

import agent_sync
import hf_search
import model_advisor

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


class TestHFPasteParser(unittest.TestCase):
    def test_owner_repo(self):
        r = hf_search.parse_hf_input("SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF")
        self.assertEqual(r["repo"], "SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF")
        self.assertIsNone(r["revision"])
        self.assertIsNone(r["include"])

    def test_owner_repo_quant(self):
        r = hf_search.parse_hf_input("nokeepai/Qwen4-35B-A3B-Unbound-GGUF@IQ4_XS")
        self.assertEqual(r["repo"], "nokeepai/Qwen4-35B-A3B-Unbound-GGUF")
        self.assertEqual(r["quant"], "IQ4_XS")

    def test_hf_url_with_tree_rev(self):
        r = hf_search.parse_hf_input("https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/tree/v1.4/IQ4_XS")
        self.assertEqual(r["repo"], "nokeepai/Qwen4-35B-A3B-Unbound-GGUF")
        self.assertEqual(r["revision"], "v1.4")
        self.assertEqual(r["include"], "IQ4_XS/*.gguf")

    def test_hf_url_with_resolve_file(self):
        r = hf_search.parse_hf_input(
            "https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/resolve/v1.4/IQ4_XS/Qwen4-35B-A3B-Unbound-IQ4_XS-00001-of-00002.gguf"
        )
        self.assertEqual(r["repo"], "nokeepai/Qwen4-35B-A3B-Unbound-GGUF")
        self.assertEqual(r["revision"], "v1.4")
        self.assertEqual(r["filename"], "IQ4_XS/Qwen4-35B-A3B-Unbound-IQ4_XS-00001-of-00002.gguf")

    def test_hf_download_command(self):
        cmd = 'hf download nokeepai/Qwen4-35B-A3B-Unbound-GGUF --revision v1.4 --include "IQ4_XS/*.gguf" --local-dir ./unbound'
        r = hf_search.parse_hf_input(cmd)
        self.assertEqual(r["repo"], "nokeepai/Qwen4-35B-A3B-Unbound-GGUF")
        self.assertEqual(r["revision"], "v1.4")
        self.assertEqual(r["include"], "IQ4_XS/*.gguf")

    def test_plain_search_returns_none(self):
        self.assertIsNone(hf_search.parse_hf_input("qwen coder"))
        self.assertIsNone(hf_search.parse_hf_input("llama 3 8b"))
        self.assertIsNone(hf_search.parse_hf_input(""))

    def test_incomplete_shards_preserved(self):
        files = [
            {"path": "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00001-of-00002.gguf", "size": 15_540_000_000},
        ]
        res = hf_search.build_result({"id": "SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF"}, files, 16.0, 62.0)
        self.assertIsNotNone(res)
        self.assertTrue(res["incomplete_shards"])
        self.assertEqual(res["shards"], 2)
        self.assertEqual(res["shards_present"], 1)
        self.assertEqual(res["best_quant"], "IQ3_XXS")

    def test_strata_flagged(self):
        self.assertTrue(hf_search.is_strata_repo("SC117/Qwen4-35B-A3B-abliterated-Strata"))
        self.assertFalse(hf_search.is_strata_repo("nokeepai/Qwen4-35B-A3B-Unbound-GGUF"))


class TestHermesSettingsEditor(unittest.TestCase):
    def test_read_plan_apply_temp_config(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "config.yaml"
            sample = """# user comment
model:
  default: qwen4-35b-a3b-cloudroom
  provider: lmstudio
  base_url: http://127.0.0.1:1234/v1
agent:
  reasoning_effort: low  # keep comment
  disabled_toolsets:
    - browser
auth:
  api_key: super-secret-value-12345
terminal:
  backend: docker
  docker_network: false
"""
            cfg.write_text(sample, encoding="utf-8")
            st = agent_sync.hermes_settings_read(cfg)
            self.assertEqual(st["model_default"], "qwen4-35b-a3b-cloudroom")
            self.assertEqual(st["agent_reasoning_effort"], "low")
            self.assertEqual(st["agent_disabled_toolsets"], ["browser"])
            self.assertEqual(st["approvals_mode"], "smart")
            self.assertFalse(st["approvals_mode_explicit"])
            self.assertEqual(st["terminal_backend"], "docker")
            self.assertFalse(st["terminal_docker_network"])

            preset = agent_sync.qwen4_hermes_preset(st, use_llama_server=True, ctx=131072)
            plan = agent_sync.hermes_settings_plan(preset, path=cfg)
            self.assertTrue(plan["changed"])
            # Secrets must not appear in diff
            self.assertNotIn("super-secret-value-12345", plan["diff"])
            # Backup + atomic apply
            bak = agent_sync.hermes_settings_apply(plan)
            self.assertIsNotNone(bak)
            self.assertTrue(bak.is_file())
            self.assertTrue(bak.name.startswith("config.yaml.bak-"))

            # Re-read and verify all keys + preserved comment + preserved secret + preserved 'browser' toolset
            st2 = agent_sync.hermes_settings_read(cfg)
            self.assertEqual(st2["model_provider"], "custom")
            self.assertEqual(st2["model_base_url"], "http://127.0.0.1:8080/v1")
            self.assertEqual(st2["model_context_length"], 131072)
            self.assertEqual(st2["agent_reasoning_effort"], "high")
            self.assertEqual(st2["agent_disabled_toolsets"], ["browser", "code_execution"])
            self.assertEqual(st2["approvals_mode"], "manual")
            self.assertTrue(st2["approvals_mode_explicit"])
            raw_after = cfg.read_text(encoding="utf-8")
            self.assertIn("# user comment", raw_after)
            self.assertIn("# keep comment", raw_after)
            self.assertIn("super-secret-value-12345", raw_after)


if __name__ == "__main__":
    unittest.main(verbosity=2)
