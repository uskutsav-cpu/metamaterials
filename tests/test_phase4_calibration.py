"""Phase 4 tests: system ID round-trip, digital twin, and C++ decentralized HIL binary."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from metamaterials import PhysicsConfig, calibrate_chain, generate_synthetic_calibration_data


def test_calibration_roundtrip() -> None:
    rng = np.random.default_rng(12)
    true_k_e = 1.0 + rng.uniform(-0.05, 0.05, size=6)
    true_tau_max = 1.2 + rng.uniform(-0.05, 0.05, size=6)
    true_db_v = rng.uniform(0.15, 0.35, size=6)
    true_k_t = rng.uniform(0.7, 0.9, size=6)
    true_off = rng.uniform(-0.01, 0.01, size=6)
    true_noise = rng.uniform(0.001, 0.003, size=6)

    raw = generate_synthetic_calibration_data(
        true_k_e, true_tau_max, true_db_v, true_k_t, true_off, true_noise, seed=12
    )
    models, twin_cfg = calibrate_chain(raw, PhysicsConfig(n_units=6, k_e=1.0, tau_max=1.2))
    assert len(models) == 6
    assert np.max(np.abs(twin_cfg.k_e_vector() - true_k_e) / true_k_e) < 0.02
    assert np.max(np.abs(twin_cfg.tau_max_vector() - true_tau_max) / true_tau_max) < 0.05
    assert all(m.k_e_r2 > 0.999 for m in models)


def test_cpp_decentralized_hil_firmware(tmp_path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    fw_dir = repo_root / "firmware"
    build_dir = tmp_path / "fw_build"
    subprocess.run(["cmake", "-S", str(fw_dir), "-B", str(build_dir)], check=True)
    subprocess.run(["cmake", "--build", str(build_dir)], check=True)
    proc = subprocess.run([str(build_dir / "test_hil_sim")], check=True, capture_output=True, text=True)
    assert "HIL Status: PASS" in proc.stdout
