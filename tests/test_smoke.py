"""Smoke tests for the Ball's Problem 18 verification and figure suite."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_results_json_present():
    data_path = ROOT / "results" / "cyl_3d_results_r3.json"
    assert data_path.exists()
    data = json.loads(data_path.read_text(encoding="utf-8"))
    assert "exp2_high_freq_cutoff" in data


def test_make_r3_figs_runs():
    res = subprocess.run(
        [sys.executable, str(ROOT / "src" / "make_r3_figs.py")],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert (ROOT / "figs" / "fig_r3_cutoff.pdf").exists()
    assert (ROOT / "figs" / "fig_r3_rankjump.pdf").exists()
    assert "Generated" in res.stdout


def test_sympy_verification_passes():
    res = subprocess.run(
        [sys.executable, str(ROOT / "verification" / "verify_manuscript_sympy.py")],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "PASS" in res.stdout
