"""Unit and integration tests for Pillars 1-4 deep extensions."""

from __future__ import annotations

import numpy as np

from metamaterials import (
    NetworkParams,
    PhysicsConfig,
    design_flexural_hinge,
    export_cad_bundle,
    make_1d_chain_graph,
    make_2d_square_graph,
    make_2d_triangulated_graph,
    make_task_c_dataset,
    run_continual_learning_cpp,
    run_mechanical_xor_experiment,
    run_multiattractor_string_experiment,
    run_trained_locomotion_experiment,
    solve_forward_cpp_rk4,
    solve_forward_rk4,
    train_batch_cpp_rk4,
    train_graph_local_batch,
)


def test_cpp_rk4_exact_parity_with_python() -> None:
    cfg = PhysicsConfig(n_units=6, k_e=1.0, tau_max=0.85, dt=0.01, t_max=20.0, vel_tol=1e-7, torque_tol=1e-6)
    p = NetworkParams(
        k_o=np.array([-1.2, 0.2, -1.1, 0.3, 0.1, -0.5]),
        k_p=np.array([0.4, 0.3, -0.2, 0.5, 0.2]),
        k_a=np.array([0.25, -0.35, 0.15, -0.2, 0.1]),
        k_pp=np.array([0.1, -0.1, 0.2, 0.05]),
        k_aa=np.array([0.15, 0.05, -0.1, 0.2]),
    )
    py_r = solve_forward_rk4(p, cfg, clamped_idx=[1], clamped_val=[0.45], theta0=np.full(6, 0.05))
    cpp_th, _, _, conv, steps = solve_forward_cpp_rk4(
        p, cfg, clamped_idx=[1], clamped_val=[0.45], theta0=np.full(6, 0.05)
    )
    assert conv
    assert steps == py_r.n_steps
    assert np.max(np.abs(py_r.theta - cpp_th)) < 1e-12


def test_cpp_loop_guard_and_continual_replay() -> None:
    ds = make_task_c_dataset(n_units=8, n_targets_list=[3], n_trials=16, output_range=(-0.22, 0.22), n_outputs_per_target=1, seed=5)[3]
    res = train_batch_cpp_rk4(ds, n_units=8, mode="aa", rule="cross_area_gersh_proj", use_gersh_proj=True, n_epochs=200)
    assert res["final_mse"].shape == (16,)
    assert np.all(np.isfinite(res["final_mse"]))

    c_seq = run_continual_learning_cpp(ds, n_units=8, epochs_per_phase=50, replay_interval=0)
    c_rep = run_continual_learning_cpp(ds, n_units=8, epochs_per_phase=50, replay_interval=2)
    assert float(np.median(c_rep[:, -1, 0])) < float(np.median(c_seq[:, -1, 0]))


def test_2d_lattice_beats_1d_chain() -> None:
    ds16 = make_task_c_dataset(n_units=16, n_targets_list=[3], n_trials=24, output_range=(-0.20, 0.20), seed=19)[3]
    g_1d = make_1d_chain_graph(16, include_nnn=False)
    g_2d_sq = make_2d_square_graph(4, 4)
    g_2d_tri = make_2d_triangulated_graph(4, 4)
    r_1d = train_graph_local_batch(g_1d, ds16, n_epochs=220)
    r_sq = train_graph_local_batch(g_2d_sq, ds16, n_epochs=220)
    r_tri = train_graph_local_batch(g_2d_tri, ds16, n_epochs=220)
    assert np.all(r_tri["min_real_eig"] > 0.0)
    assert float(np.median(r_tri["final_mse"])) < float(np.median(r_sq["final_mse"])) < float(np.median(r_1d["final_mse"]))


def test_nonlinear_xor_locomotion_and_string_mwsp() -> None:
    xor = run_mechanical_xor_experiment()
    assert xor["passed"]
    assert xor["nonlinear_accuracy"] == 1.0
    assert xor["nonlinear_nonreciprocal_mse"] < 1e-6

    loco = run_trained_locomotion_experiment()
    assert loco["passed"]
    assert loco["hopf_epoch"] is not None
    assert loco["trained_steady_speed"] > 0.1

    st = run_multiattractor_string_experiment()
    assert st["passed"]
    assert st["n_distinct_attractors"] >= 8
    assert st["barrier_reduction_pct"] > 40.0


def test_parametric_cad_generator(tmp_path) -> None:
    d = design_flexural_hinge(target_k_e_nm_per_rad=0.08, material_key="pa12_nylon")
    assert abs(d.achieved_k_e_nm_per_rad - 0.08) < 1e-5
    assert d.strain_safety_factor >= 1.59
    bundle = export_cad_bundle(tmp_path, target_k_e_nm_per_rad=0.08)
    assert len(bundle) == 4
    assert (tmp_path / "hinge_unit_cell.scad").exists()
    stl_txt = (tmp_path / "hinge_unit_cell.stl").read_text()
    assert "solid metamaterial_hinge_unit_cell" in stl_txt
    assert stl_txt.count("facet normal") == 36
