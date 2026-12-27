"""Phase 1 unit tests: stiffness matrix, reciprocity, bistability, bounds, solver parity."""

from __future__ import annotations

import numpy as np

from metamaterials import (
    NetworkParams,
    PhysicsConfig,
    WIRING_MODES,
    assemble_stiffness_matrix,
    check_bistability,
    check_reciprocity,
    make_initial_params,
    solve_forward,
    solve_forward_ivp,
    solve_forward_rk4,
    solve_linear_static,
)


def test_pack_unpack_roundtrip() -> None:
    for n in (2, 6, 10):
        for mode in WIRING_MODES:
            p = make_initial_params(n, k_o_init=0.12, k_p_init=0.04, k_a_init=0.03, k_pp_init=0.02, k_aa_init=-0.01, mode=mode)
            vec = p.pack(mode)
            p2 = NetworkParams.unpack(vec, n, mode)
            assert np.allclose(p.k_o, p2.k_o)
            assert np.allclose(p.k_p, p2.k_p)
            assert np.allclose(p.k_a, p2.k_a)
            assert np.allclose(p.k_pp, p2.k_pp)
            assert np.allclose(p.k_aa, p2.k_aa)


def test_matrix_structure_and_separation() -> None:
    cfg = PhysicsConfig(n_units=4, k_e=1.5)
    p = NetworkParams(
        k_o=np.array([0.1, 0.2, 0.3, 0.4]),
        k_p=np.array([0.5, 0.4, 0.3]),
        k_a=np.array([0.2, -0.1, 0.05]),
        k_pp=np.array([0.1, 0.15]),
        k_aa=np.array([0.05, -0.02]),
    )
    k_mat = assemble_stiffness_matrix(p, cfg)
    assert np.allclose(np.diag(k_mat), 1.5 + p.k_o)
    assert np.isclose(k_mat[0, 1], -(0.5 - 0.2))
    assert np.isclose(k_mat[1, 0], -(0.5 + 0.2))
    assert np.isclose(k_mat[0, 2], -(0.1 - 0.05))
    assert np.isclose(k_mat[2, 0], -(0.1 + 0.05))


def test_reciprocity_maxwell_betti_rk4_and_ivp() -> None:
    cfg = PhysicsConfig(n_units=6, k_e=1.0, tau_max=2.0, dt=0.01, t_max=30.0)
    rng = np.random.default_rng(0)
    p = NetworkParams(
        k_o=0.1 + rng.uniform(-0.04, 0.04, size=6),
        k_p=0.1 + rng.uniform(-0.03, 0.03, size=5),
        k_a=np.array([0.2, -0.3, 0.1, 0.05, -0.1]),  # must be zeroed by check_reciprocity
        k_pp=0.03 + rng.uniform(-0.01, 0.01, size=4),
        k_aa=np.array([0.1, -0.1, 0.05, -0.05]),
    )
    res_rk4 = check_reciprocity(p, cfg, probe_torque=0.05, solver="rk4")
    res_ivp = check_reciprocity(p, cfg, probe_torque=0.05, solver="ivp")
    assert res_rk4["passed"]
    assert res_ivp["passed"]
    assert res_rk4["matrix_symmetry_error"] == 0.0
    assert res_rk4["maxwell_betti_error"] < 1e-6


def test_bistability_2unit_pair() -> None:
    res = check_bistability(k_e=1.0, k_o=-1.1, k_p=0.3, tau_max=0.8, nudge=1e-4, solver="rk4")
    assert res["passed"]
    assert res["n_negative_real"] == 1
    assert res["err_pos"] < 1e-5
    assert res["err_neg"] < 1e-5


def test_rk4_vs_ivp_and_angular_bounds() -> None:
    cfg = PhysicsConfig(n_units=3, k_e=0.5, tau_max=2.0, theta_max=0.9, dt=0.01, t_max=30.0, vel_tol=1e-7)
    p = NetworkParams(k_o=np.array([-1.0, -1.0, -1.0]), k_p=np.array([0.2, 0.2]), k_a=np.array([0.05, -0.05]))
    r1 = solve_forward_rk4(p, cfg, theta0=np.array([0.05, 0.05, 0.05]))
    r2 = solve_forward_ivp(p, cfg, theta0=np.array([0.05, 0.05, 0.05]))
    # tau_max / k_e = 4.0 > theta_max = 0.9 -> must lock cleanly at hard angular stop
    assert np.allclose(r1.theta, 0.9, atol=1e-5)
    assert np.allclose(r2.theta, 0.9, atol=1e-4)
    assert np.all(r1.at_bound_units)


def test_auto_solver_matches_linear_static_when_unsaturated() -> None:
    cfg = PhysicsConfig(n_units=4, k_e=1.0, tau_max=2.0)
    p = make_initial_params(4, k_o_init=0.2, k_p_init=0.1, k_a_init=0.05, mode="a")
    th_lin = solve_linear_static(p, cfg, clamped_idx=[0], clamped_val=[0.3])
    res_auto = solve_forward(p, cfg, clamped_idx=[0], clamped_val=[0.3], solver="auto")
    res_rk4 = solve_forward(p, cfg, clamped_idx=[0], clamped_val=[0.3], solver="rk4")
    assert np.allclose(th_lin, res_auto.theta, atol=1e-12)
    assert np.allclose(th_lin, res_rk4.theta, atol=1e-5)
