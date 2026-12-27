"""Smoke tests for Phase 3 Modules 4, 5, 6 and batched Task C capacity engine."""

from __future__ import annotations

import numpy as np

from metamaterials import (
    PhysicsConfig,
    TrainConfig,
    make_task_c_dataset,
    train_local_contrastive_batch,
)
from metamaterials.experiments import (
    run_module4_stability,
    run_module5_phase_space,
    run_module6_realism,
)


def test_task_c_batch_smoke() -> None:
    cfg = PhysicsConfig(n_units=10, k_e=1.0, tau_max=2.5)
    ds = make_task_c_dataset(n_units=10, n_targets_list=[1, 2], n_trials=12, seed=0)
    res_p = train_local_contrastive_batch(
        ds[2], cfg, TrainConfig(mode="p", n_epochs=100, gamma=0.2, reg_weight=0.05, k_star=0.2, k_p_init=0.05, alpha_mode="cross_area", weight_clip=1.5)
    )
    res_aa = train_local_contrastive_batch(
        ds[2], cfg, TrainConfig(mode="aa", n_epochs=100, gamma=0.2, reg_weight=0.05, k_star=0.2, k_p_init=0.05, alpha_mode="cross_area", weight_clip=1.5)
    )
    assert res_p["final_mse"].shape == (12,)
    assert res_aa["final_mse"].shape == (12,)
    assert np.median(res_aa["final_mse"]) < np.median(res_p["final_mse"])


def test_module4_5_6_pass(tmp_path) -> None:
    r4 = run_module4_stability(fig_dir=tmp_path)
    r5 = run_module5_phase_space(fig_dir=tmp_path)
    r6 = run_module6_realism(fig_dir=tmp_path, n_epochs=120)
    assert r4["passed"]
    assert r5["passed"]
    assert r6["passed"]
