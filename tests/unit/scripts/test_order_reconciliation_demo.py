"""Run the shipped standalone workflow demo as a user would."""

import json
import os
from pathlib import Path
import subprocess
import sys


def test_order_reconciliation_demo_is_offline_and_checks_the_pipeline_handoff():
    root = Path(__file__).resolve().parents[3]
    result = subprocess.run(
        [sys.executable, "examples/teams/order_reconciliation.py"],
        cwd=root,
        env={**os.environ, "PYTHONPATH": str(root), "HF_HUB_OFFLINE": "1"},
        capture_output=True,
        text=True,
        check=True,
        timeout=25,
    )
    assert json.loads(result.stdout) == {
        "formation": "pipeline",
        "members": ["analyst", "reviewer"],
        "approved": True,
        "order_ids": ["DEMO-101", "DEMO-102"],
        "total_unshipped_units": 6,
    }
