"""Phase 2 & Module 1 tests: gradient alignment, Task A/B/D, and centralized oracles."""

from __future__ import annotations

import numpy as np

from metamaterials import (
    NetworkParams,
    PhysicsConfig,
    TrainConfig,
    cosine_similarity,
    make_task_a,
    make_task_b,
    make_task_d,
    solve_forward,
    train_centralized_oracle_scipy,
    train_centralized_oracle_torch,
    train_local_contrastive,
)
from metamaterials.learning import compute_local_update


def test_module1_gradient_cosine_similarity() -> None:
    cfg = PhysicsConfig(n_units=2, k_e=1.0, tau_max=2.0)
    tgt = make_task_a(n_units=2, input_angle=0.5, target_angle=0.35).targets[0]
    p = NetworkParams(k_o=np.array([0.2, 0.3]), k_p=np.array([0.15]), k_a=np.zeros(1))
    beta = 1e-3
    rf = solve_forward(p, cfg, clamped_idx=tgt.input_idx, clamped_val=tgt.input_val, solver="auto")
    rc = solve_forward(
        p, cfg, clamped_idx=tgt.input_idx, clamped_val=tgt.input_val,
        nudge_idx=tgt.output_idx, nudge_val=tgt.output_val, nudge_stiffness=beta, solver="auto"
    )
    dp = compute_local_update(rf.theta, rc.theta, p, TrainConfig(mode="p", gamma=1.0 / beta, use_gershgorin_reg=False))
    w = p.pack("p")
    neg_grad = np.zeros_like(w)
    eps = 1e-6
    for j in range(w.size):
        wp, wm = w.copy(), w.copy()
        wp[j] += eps
        wm[j] -= eps
        rp = solve_forward(NetworkParams.unpack(wp, 2, "p"), cfg, clamped_idx=tgt.input_idx, clamped_val=tgt.input_val, solver="auto")
        rm = solve_forward(NetworkParams.unpack(wm, 2, "p"), cfg, clamped_idx=tgt.input_idx, clamped_val=tgt.input_val, solver="auto")
        neg_grad[j] = -0.5 * (
            float(np.sum((rp.theta[tgt.output_idx] - tgt.output_val) ** 2))
            - float(np.sum((rm.theta[tgt.output_idx] - tgt.output_val) ** 2))
        ) / (2.0 * eps)
    assert cosine_similarity(dp.pack("p"), neg_grad) > 0.99


def test_task_a_local_and_oracles() -> None:
    cfg = PhysicsConfig(n_units=2, k_e=1.0, tau_max=2.0)
    task = make_task_a(n_units=2, input_angle=0.5, target_angle=0.3)
    res_loc = train_local_contrastive(task, cfg, TrainConfig(mode="p", n_epochs=250, gamma=0.15, use_gershgorin_reg=False))
    res_sci = train_centralized_oracle_scipy(task, cfg, mode="p", lambda_stab=0.0)
    res_th = train_centralized_oracle_torch(task, cfg, mode="p", lambda_stab=0.0, n_steps=400)
    assert res_loc.final_mse < 1e-4
    assert res_sci.final_mse < 1e-6
    assert res_th.final_mse < 1e-6


def test_task_b_nonreciprocal_vs_reciprocal() -> None:
    cfg = PhysicsConfig(n_units=6, k_e=1.0, tau_max=2.0)
    task = make_task_b(n_units=6, input_angle=0.5, output_mag=0.3)
    tr_p = train_local_contrastive(task, cfg, TrainConfig(mode="p", n_epochs=600, gamma=0.30, reg_weight=0.05, k_star=0.2, k_o_init=0.1, k_p_init=0.01, alpha_mode="cross_area", weight_clip=1.5, solver="overdamped"))
    tr_a = train_local_contrastive(task, cfg, TrainConfig(mode="a", n_epochs=600, gamma=0.30, reg_weight=0.05, k_star=0.2, k_o_init=0.1, k_p_init=0.01, alpha_mode="cross_area", weight_clip=1.5, solver="overdamped"))
    assert tr_p.final_mse > 5e-2
    assert tr_a.final_mse < 1e-3
    assert tr_a.history[-1].max_asym > 0.1
    assert tr_a.history[-1].min_real_eig > 0.0


def test_task_d_stability_control() -> None:
    cfg = PhysicsConfig(n_units=2, k_e=1.0, tau_max=0.8)
    t_mono = make_task_d(stability="monostable", k_e=1.0)
    t_bi = make_task_d(stability="bistable", k_e=1.0)
    tr_m = train_local_contrastive(t_mono, cfg, TrainConfig(mode="a", n_epochs=250, gamma=0.05, k_star=t_mono.k_star, k_o_init=0.1, k_p_init=0.05, alpha_mode="cross_area", solver="overdamped"))
    tr_b = train_local_contrastive(t_bi, cfg, TrainConfig(mode="a", n_epochs=250, gamma=0.05, k_star=t_bi.k_star, k_o_init=0.1, k_p_init=0.05, alpha_mode="cross_area", solver="overdamped"))
    assert all(h.min_real_eig > 0.0 for h in tr_m.history)
    assert tr_b.history[-1].min_real_eig < 0.0
    # Verify physical release behavior
    rel_m = solve_forward(tr_m.params, cfg, theta0=np.array([0.4, 0.4]), solver="rk4")
    rel_b = solve_forward(tr_b.params, cfg, theta0=np.array([0.4, 0.4]), solver="rk4")
    assert np.max(np.abs(rel_m.theta)) < 1e-3
    assert np.min(np.abs(rel_b.theta)) > 0.2
