"""Test of the pipeline demo script in demo mode (fake agents, temporary SQLite)."""
import subprocess
import sys

import config

SCRIPT = config.PROJECT_ROOT / "scripts" / "07_run_pipeline_demo.py"


def test_demo_processes_100_windows_and_row_counts_match(tmp_path):
    done = subprocess.run([sys.executable, str(SCRIPT), "--demo", "--out", str(tmp_path)],
                          cwd=config.PROJECT_ROOT, capture_output=True, text=True, timeout=180)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "+200 rows (expected 200)" in done.stdout
    assert "+100 rows (expected 100)" in done.stdout
    assert "Row counts match." in done.stdout
    assert "Simulation:" in done.stdout
    assert (tmp_path / "network_before.png").exists()
    assert (tmp_path / "network_after.png").exists()