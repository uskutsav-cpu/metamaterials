"""Orchestrators and publication-quality plotting for Phases 1, 3, and 4."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .calibration import (
    calibrate_chain,
    generate_synthetic_calibration_data,
)
from .learning import (
    TrainConfig,
    compute_local_update,
    train_centralized_oracle_scipy,
    train_centralized_oracle_torch,
    train_local_contrastive,
    train_local_contrastive_batch,
)
from .metrics import (
    compute_closed_loop_work,
    compute_eigenvalues,
    compute_switching_barrier,
    cosine_similarity,
    evaluate_mse,
    gershgorin_margins,
    net_torque_field,
)
from .params import (
    NetworkParams,
    PhysicsConfig,
    WIRING_MODES,
    WiringMode,
    assemble_stiffness_matrix,
    make_initial_params,
)
from .realism import RealismConfig, default_stress_suite
from .solver import (
    check_bistability,
    check_reciprocity,
    solve_forward,
    solve_forward_ivp,
    solve_forward_rk4,
)
from .tasks import (
    make_task_a,
    make_task_b,
    make_task_b_pair_multi,
    make_task_c_dataset,
    make_task_d,
)

# Clean consistent plotting style
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 200,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "legend.frameon": True,
    "legend.framealpha": 0.9,
})

MODE_COLORS: dict[WiringMode, str] = {
    "p": "#4C78A8",
    "pp": "#54A24B",
    "a": "#F58518",
    "aa": "#E45756",
}
MODE_LABELS: dict[WiringMode, str] = {
    "p": "p (NN reciprocal)",
    "pp": "pp (NN+NNN reciprocal)",
    "a": "a (NN non-reciprocal)",
    "aa": "aa (NN+NNN non-reciprocal)",
}


def _ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------------------
# Phase 1: Forward Physics Sanity Checks
# ---------------------------------------------------------------------------

def run_phase1_verification(fig_dir: str | Path = "results/figures") -> dict[str, Any]:
    out = _ensure_dir(fig_dir)

    # 1. Reciprocity check on N=6 symmetric chain (with NNN enabled too)
    cfg6 = PhysicsConfig(n_units=6, k_e=1.0, tau_max=1.5, dt=0.01, t_max=30.0)
    rng = np.random.default_rng(7)
    p_sym = NetworkParams(
        k_o=0.15 + rng.uniform(-0.05, 0.05, size=6),
        k_p=0.12 + rng.uniform(-0.04, 0.04, size=5),
        k_a=np.zeros(5),
        k_pp=0.05 + rng.uniform(-0.02, 0.02, size=4),
        k_aa=np.zeros(4),
    )
    recip_rk4 = check_reciprocity(p_sym, cfg6, probe_torque=0.05, solver="rk4")
    recip_ivp = check_reciprocity(p_sym, cfg6, probe_torque=0.05, solver="ivp")

    # 2. Bistability check on 2-unit pair
    bist = check_bistability(k_e=1.0, k_o=-1.1, k_p=0.3, tau_max=0.8, nudge=1e-4, solver="rk4")

    # 3. RK4 vs implicit solve_ivp parity on saturated nonlinear test
    cfg2 = PhysicsConfig(n_units=2, k_e=1.0, tau_max=0.8, dt=0.01, t_max=30.0, vel_tol=1e-7)
    p_bi = NetworkParams(k_o=np.array([-1.1, -1.1]), k_p=np.array([0.3]), k_a=np.array([0.0]))
    rk4_r = solve_forward_rk4(p_bi, cfg2, theta0=np.array([1e-4, 1e-4]))
    ivp_r = solve_forward_ivp(p_bi, cfg2, theta0=np.array([1e-4, 1e-4]))
    solver_parity_err = float(np.max(np.abs(rk4_r.theta - ivp_r.theta)))

    # Plot Phase 1 figure
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))

    # Panel A: Compliance matrix Maxwell-Betti check
    c_fd = recip_rk4["compliance_fd"]
    im = axes[0].imshow(c_fd, cmap="viridis")
    axes[0].set_title(
        f"Maxwell-Betti Compliance (N=6)\nmax|C-C^T| = {recip_rk4['maxwell_betti_error']:.2e}"
    )
    axes[0].set_xlabel("Torque unit i")
    axes[0].set_ylabel("Deflection unit j")
    fig.colorbar(im, ax=axes[0], shrink=0.85, label="d(theta_j)/d(tau_i)")

    # Panel B: Bistable time trajectories from +/-1e-4 rad nudges
    rp, rn = bist["res_pos"], bist["res_neg"]
    axes[1].plot(rp.trajectory_t, rp.trajectory_theta[:, 0], color="#E45756", lw=2, label="Unit 1 (+1e-4 nudge)")
    axes[1].plot(rn.trajectory_t, rn.trajectory_theta[:, 0], color="#4C78A8", lw=2, label="Unit 1 (-1e-4 nudge)")
    axes[1].axhline(+bist["eq_theory"], ls="--", color="#E45756", alpha=0.6, label=f"+tau_max/k_e = +{bist['eq_theory']:.2f}")
    axes[1].axhline(-bist["eq_theory"], ls="--", color="#4C78A8", alpha=0.6, label=f"-tau_max/k_e = -{bist['eq_theory']:.2f}")
    axes[1].set_title("2-Unit Bistable Locking (k_o = -1.1 < -k_e)")
    axes[1].set_xlabel("Time t")
    axes[1].set_ylabel("Deflection delta_theta (rad)")
    axes[1].legend(fontsize=8)

    # Panel C: Exponential amplification in linear regime (log scale)
    t_arr = rp.trajectory_t
    th_arr = np.abs(rp.trajectory_theta[:, 0])
    lin_mask = (t_arr > 0.05) & (th_arr < 0.25 * bist["eq_theory"])
    axes[2].semilogy(t_arr, th_arr, color="#222222", lw=2, label="Nonlinear RK4 |theta_1(t)|")
    t_fit = t_arr[lin_mask]
    th_th = 1e-4 * np.exp(bist["growth_rate_theory"] * t_fit)
    axes[2].semilogy(
        t_fit, th_th, "--", color="#F58518", lw=2,
        label=f"Theory exp({bist['growth_rate_theory']:.3f} t) (sim: {bist['growth_rate_sim']:.3f})"
    )
    axes[2].set_title("Exponential Mode Amplification")
    axes[2].set_xlabel("Time t")
    axes[2].set_ylabel("|delta_theta_1(t)| (rad)")
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out / "phase1_sanity_checks.png")
    plt.close(fig)

    return {
        "reciprocity_rk4": {
            "matrix_symmetry_error": recip_rk4["matrix_symmetry_error"],
            "maxwell_betti_error": recip_rk4["maxwell_betti_error"],
            "compliance_vs_inverse_error": recip_rk4["compliance_vs_inverse_error"],
            "passed": recip_rk4["passed"],
        },
        "reciprocity_ivp": {
            "matrix_symmetry_error": recip_ivp["matrix_symmetry_error"],
            "maxwell_betti_error": recip_ivp["maxwell_betti_error"],
            "compliance_vs_inverse_error": recip_ivp["compliance_vs_inverse_error"],
            "passed": recip_ivp["passed"],
        },
        "bistability": {
            "eigenvalues_real": np.real(bist["eigenvalues"]).tolist(),
            "n_negative_real": bist["n_negative_real"],
            "eq_theory": bist["eq_theory"],
            "eq_pos": bist["eq_pos"].tolist(),
            "eq_neg": bist["eq_neg"].tolist(),
            "err_pos": bist["err_pos"],
            "err_neg": bist["err_neg"],
            "growth_rate_theory": bist["growth_rate_theory"],
            "growth_rate_sim": bist["growth_rate_sim"],
            "passed": bist["passed"],
        },
        "rk4_vs_ivp_max_diff": solver_parity_err,
    }


# ---------------------------------------------------------------------------
# Phase 3 Module 1: Gradient & Toy Check
# ---------------------------------------------------------------------------

def run_module1_gradient_check(fig_dir: str | Path = "results/figures") -> dict[str, Any]:
    out = _ensure_dir(fig_dir)
    cfg = PhysicsConfig(n_units=2, k_e=1.0, tau_max=2.0, dt=0.01, t_max=30.0, vel_tol=1e-8, torque_tol=1e-8)
    task = make_task_a(n_units=2, input_angle=0.5, target_angle=0.35)
    tgt = task.targets[0]

    # Test across multiple random reciprocal parameter states
    rng = np.random.default_rng(11)
    eps_fd = 1e-6
    nudge_beta = 1e-3
    cos_sims: list[float] = []
    local_vecs: list[np.ndarray] = []
    fd_vecs: list[np.ndarray] = []
    param_names = ["k_0^o", "k_1^o", "k_0^p"]

    for trial in range(10):
        params = NetworkParams(
            k_o=rng.uniform(0.05, 0.4, size=2),
            k_p=rng.uniform(-0.25, 0.35, size=1),
            k_a=np.zeros(1),
        )
        res_f = solve_forward(params, cfg, clamped_idx=tgt.input_idx, clamped_val=tgt.input_val, solver="auto")
        res_c = solve_forward(
            params, cfg,
            clamped_idx=tgt.input_idx, clamped_val=tgt.input_val,
            nudge_idx=tgt.output_idx, nudge_val=tgt.output_val, nudge_stiffness=nudge_beta,
            solver="auto",
        )
        t_cfg = TrainConfig(mode="p", gamma=1.0 / nudge_beta, use_gershgorin_reg=False)
        dp = compute_local_update(res_f.theta, res_c.theta, params, t_cfg)
        v_local = dp.pack("p")

        # Finite-difference gradient of 0.5 * ||th_O^F - th_O^target||^2
        w = params.pack("p")
        neg_grad = np.zeros_like(w)
        for j in range(w.size):
            w_plus = w.copy()
            w_plus[j] += eps_fd
            w_minus = w.copy()
            w_minus[j] -= eps_fd
            r_p = solve_forward(NetworkParams.unpack(w_plus, 2, "p"), cfg, clamped_idx=tgt.input_idx, clamped_val=tgt.input_val, solver="auto")
            r_m = solve_forward(NetworkParams.unpack(w_minus, 2, "p"), cfg, clamped_idx=tgt.input_idx, clamped_val=tgt.input_val, solver="auto")
            l_p = 0.5 * float(np.sum((r_p.theta[tgt.output_idx] - tgt.output_val) ** 2))
            l_m = 0.5 * float(np.sum((r_m.theta[tgt.output_idx] - tgt.output_val) ** 2))
            neg_grad[j] = -(l_p - l_m) / (2.0 * eps_fd)

        sim = cosine_similarity(v_local, neg_grad)
        cos_sims.append(sim)
        local_vecs.append(v_local)
        fd_vecs.append(neg_grad)

    # Also verify cosine similarity under RK4 hard-clamp training step (nominal Task A)
    p_nom = make_initial_params(2, k_o_init=0.1, k_p_init=0.01, mode="p")
    rf_rk4 = solve_forward(p_nom, cfg, clamped_idx=tgt.input_idx, clamped_val=tgt.input_val, solver="rk4")
    rc_rk4 = solve_forward(p_nom, cfg, clamped_idx=tgt.clamped_idx, clamped_val=tgt.clamped_val, solver="rk4")
    dp_hard = compute_local_update(rf_rk4.theta, rc_rk4.theta, p_nom, TrainConfig(mode="p", gamma=0.05, use_gershgorin_reg=False))
    w_nom = p_nom.pack("p")
    ng_nom = np.zeros_like(w_nom)
    for j in range(w_nom.size):
        wp, wm = w_nom.copy(), w_nom.copy()
        wp[j] += eps_fd
        wm[j] -= eps_fd
        rp = solve_forward(NetworkParams.unpack(wp, 2, "p"), cfg, clamped_idx=tgt.input_idx, clamped_val=tgt.input_val, solver="auto")
        rm = solve_forward(NetworkParams.unpack(wm, 2, "p"), cfg, clamped_idx=tgt.input_idx, clamped_val=tgt.input_val, solver="auto")
        ng_nom[j] = -0.5 * (
            float(np.sum((rp.theta[tgt.output_idx] - tgt.output_val) ** 2))
            - float(np.sum((rm.theta[tgt.output_idx] - tgt.output_val) ** 2))
        ) / (2.0 * eps_fd)
    hard_clamp_cos_sim = cosine_similarity(dp_hard.pack("p"), ng_nom)

    # Compare local training vs centralized oracles on Task A
    res_local_a = train_local_contrastive(
        task, cfg, TrainConfig(mode="p", n_epochs=250, gamma=0.15, k_star=0.1, use_gershgorin_reg=False)
    )
    res_scipy_a = train_centralized_oracle_scipy(task, cfg, mode="p", lambda_stab=0.0)
    res_torch_a = train_centralized_oracle_torch(task, cfg, mode="p", lambda_stab=0.0, n_steps=500)

    # Plot Module 1 figure
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    v_loc0 = local_vecs[0] / (np.linalg.norm(local_vecs[0]) + 1e-15)
    v_fd0 = fd_vecs[0] / (np.linalg.norm(fd_vecs[0]) + 1e-15)
    x = np.arange(len(param_names))
    w_bar = 0.35
    axes[0].bar(x - w_bar / 2, v_loc0, w_bar, color="#4C78A8", label="Local contrastive update (norm.)")
    axes[0].bar(x + w_bar / 2, v_fd0, w_bar, color="#F58518", label="Finite-diff -grad MSE (norm.)")
    axes[0].set_xticks(x, param_names)
    axes[0].set_ylabel("Normalized update direction")
    axes[0].set_title(f"Gradient Direction Alignment (cos = {cos_sims[0]:.5f})")
    axes[0].legend(fontsize=8)

    axes[1].bar(np.arange(len(cos_sims)), cos_sims, color="#54A24B", edgecolor="#2b5f25")
    axes[1].axhline(0.90, color="#E45756", ls="--", lw=1.5, label="Pass threshold (0.90)")
    axes[1].set_ylim(0.85, 1.01)
    axes[1].set_xlabel("Random parameter state trial")
    axes[1].set_ylabel("Cosine similarity")
    axes[1].set_title(f"10-Trial Gradient Check (min = {min(cos_sims):.5f})")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out / "module1_gradient_check.png")
    plt.close(fig)

    mean_cos = float(np.mean(cos_sims))
    min_cos = float(np.min(cos_sims))
    return {
        "nudge_beta": nudge_beta,
        "cosine_similarities": cos_sims,
        "mean_cosine_similarity": mean_cos,
        "min_cosine_similarity": min_cos,
        "hard_clamp_cosine_similarity": hard_clamp_cos_sim,
        "task_a_local_final_mse": res_local_a.final_mse,
        "task_a_oracle_scipy_mse": res_scipy_a.final_mse,
        "task_a_oracle_torch_mse": res_torch_a.final_mse,
        "passed": bool(min_cos > 0.90 and hard_clamp_cos_sim > 0.85),
    }


# ---------------------------------------------------------------------------
# Phase 3 Module 2: Architecture Ablation (p, pp, a, aa) on N=6 and N=10
# ---------------------------------------------------------------------------

def run_module2_ablation(
    fig_dir: str | Path = "results/figures",
    n_epochs: int = 800,
    gamma: float = 0.30,
) -> dict[str, Any]:
    out = _ensure_dir(fig_dir)
    results: dict[str, Any] = {}

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))
    configs = [
        ("N6", PhysicsConfig(n_units=6, k_e=1.0, tau_max=2.0, dt=0.01, t_max=50.0, vel_tol=1e-6, torque_tol=1e-5), make_task_b(n_units=6, input_angle=0.5, output_mag=0.20)),
        ("N10", PhysicsConfig(n_units=10, k_e=1.0, tau_max=2.0, dt=0.01, t_max=50.0, vel_tol=1e-6, torque_tol=1e-5), make_task_b(n_units=10, input_angle=0.5, output_mag=0.20)),
    ]

    stored_n6: dict[WiringMode, Any] = {}
    for ax, (tag, cfg, task) in zip(axes, configs):
        results[tag] = {}
        task.k_star = 0.25
        k_star_use = 0.25
        for mode in WIRING_MODES:
            mode_gamma = 0.20 if mode == "aa" else 0.25
            t_cfg = TrainConfig(
                mode=mode,
                n_epochs=n_epochs,
                gamma=mode_gamma if gamma == 0.30 else gamma,
                reg_weight=0.12,
                k_star=k_star_use,
                k_o_init=0.15,
                k_p_init=0.05,
                k_a_init=0.0,
                alpha_mode="cross_area",
                weight_clip=1.15,
                solver="overdamped",
                log_every=4,
            )
            tr = train_local_contrastive(task, cfg, t_cfg)
            oracle = train_centralized_oracle_scipy(task, cfg, mode=mode, lambda_stab=0.01, k_star=k_star_use, weight_clip=1.15)
            epochs = [h.epoch for h in tr.history]
            mses = [max(h.mse, 1e-12) for h in tr.history]
            ax.semilogy(epochs, mses, color=MODE_COLORS[mode], lw=2.0, label=f"{MODE_LABELS[mode]} (final {tr.final_mse:.2e})")
            ax.axhline(max(oracle.final_mse, 1e-10), color=MODE_COLORS[mode], ls=":", lw=1.0, alpha=0.65)
            results[tag][mode] = {
                "local_final_mse": tr.final_mse,
                "oracle_final_mse": oracle.final_mse,
                "initial_mse": tr.history[0].mse,
                "reduction_factor": tr.history[0].mse / max(tr.final_mse, 1e-12),
                "max_asym": tr.history[-1].max_asym,
                "min_real_eig": tr.history[-1].min_real_eig,
                "k_matrix": tr.history[-1].k_matrix.tolist(),
                "opposite_sign_offdiag_pairs": int(
                    np.sum(
                        (tr.history[-1].k_matrix[np.arange(cfg.n_units - 1), np.arange(1, cfg.n_units)]
                         * tr.history[-1].k_matrix[np.arange(1, cfg.n_units), np.arange(cfg.n_units - 1)]) < -1e-4
                    )
                ),
            }
            if tag == "N6":
                stored_n6[mode] = tr

        ax.set_title(f"{task.name} ({tag})\nDotted = centralized oracle floor")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Mean Squared Error (rad²)")
        ax.set_ylim(1e-7, 2.0)
        ax.legend(fontsize=8, loc="lower left")

    fig.tight_layout()
    fig.savefig(out / "module2_architecture_ablation.png")
    plt.close(fig)

    # Heatmap evolution of stiffness matrix K for N=6 (p vs a vs aa)
    fig2, axes2 = plt.subplots(1, 4, figsize=(15.0, 3.6))
    for ax, mode in zip(axes2, WIRING_MODES):
        k_fin = stored_n6[mode].history[-1].k_matrix
        vmax = max(1.2, float(np.max(np.abs(k_fin))))
        im = ax.imshow(k_fin, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_title(f"{MODE_LABELS[mode]}\nmax|K-K^T|={stored_n6[mode].history[-1].max_asym:.3f}")
        ax.set_xlabel("j")
        ax.set_ylabel("i")
        fig2.colorbar(im, ax=ax, shrink=0.78)
    fig2.suptitle("Final Stiffness Matrix K(w) Heatmaps — Task B (N=6)", y=1.02)
    fig2.tight_layout()
    fig2.savefig(out / "module2_stiffness_heatmaps.png", bbox_inches="tight")
    plt.close(fig2)

    p_mse = results["N6"]["p"]["local_final_mse"]
    a_mse = results["N6"]["a"]["local_final_mse"]
    results["passed"] = bool(
        p_mse > 1e-2
        and a_mse < p_mse / 50.0
        and results["N6"]["a"]["max_asym"] > 0.1
    )
    return results


# ---------------------------------------------------------------------------
# Phase 3 Module 3: Capacity Scaling Sweep (N=10, N_T = 1..8, 500 trials/col)
# ---------------------------------------------------------------------------

def run_module3_capacity(
    fig_dir: str | Path = "results/figures",
    data_out: str | Path = "results/capacity_trials.npz",
    n_trials: int = 500,
    n_epochs: int = 250,
    n_targets_list: tuple[int, ...] = tuple(range(1, 9)),
    seed: int = 42,
) -> dict[str, Any]:
    out = _ensure_dir(fig_dir)
    Path(data_out).parent.mkdir(parents=True, exist_ok=True)

    cfg = PhysicsConfig(n_units=10, k_e=1.0, tau_max=2.5, dt=0.02, t_max=25.0)
    dataset = make_task_c_dataset(
        n_units=10,
        n_targets_list=n_targets_list,
        n_trials=n_trials,
        input_mag=0.5,
        output_range=(-0.25, 0.25),
        n_inputs_per_target=1,
        n_outputs_per_target=2,
        seed=seed,
    )

    all_final_mse: dict[str, np.ndarray] = {}
    summary: dict[str, Any] = {
        "n_units": 10,
        "n_trials": n_trials,
        "n_epochs": n_epochs,
        "n_targets_list": list(n_targets_list),
        "modes": {},
    }
    save_dict: dict[str, np.ndarray] = {"n_targets": np.array(n_targets_list, dtype=np.int64)}

    cutoff = 1e-5
    from concurrent.futures import ProcessPoolExecutor

    def _run_jobs() -> dict[tuple[WiringMode, int], dict[str, np.ndarray]]:
        jobs: list[tuple[WiringMode, int, dict[str, np.ndarray], PhysicsConfig, TrainConfig]] = []
        for mode in WIRING_MODES:
            for n_t in n_targets_list:
                t_cfg = TrainConfig(
                    mode=mode,
                    n_epochs=n_epochs,
                    gamma=0.25,
                    reg_weight=0.05,
                    k_star=0.15,
                    k_o_init=0.1,
                    k_p_init=0.05,
                    alpha_mode="cross_area",
                    weight_clip=1.8,
                )
                jobs.append((mode, int(n_t), dataset[n_t], cfg, t_cfg))
        out_map: dict[tuple[WiringMode, int], dict[str, np.ndarray]] = {}
        if n_trials >= 100:
            with ProcessPoolExecutor(max_workers=6) as ex:
                futs = [(m, nt, ex.submit(train_local_contrastive_batch, d, c, tc, 1e-6)) for m, nt, d, c, tc in jobs]
                for m, nt, f in futs:
                    out_map[(m, nt)] = f.result()
        else:
            for m, nt, d, c, tc in jobs:
                out_map[(m, nt)] = train_local_contrastive_batch(d, c, tc, early_stop_mse=1e-6)
        return out_map

    job_results = _run_jobs()
    for mode in WIRING_MODES:
        mat = np.zeros((len(n_targets_list), n_trials), dtype=np.float64)
        mean_list = []
        median_list = []
        frac_pass_list = []
        nl_calls_list = []
        for idx, n_t in enumerate(n_targets_list):
            res = job_results[(mode, int(n_t))]
            mses = np.maximum(res["final_mse"], 1e-10)
            mat[idx] = mses
            mean_list.append(float(np.mean(mses)))
            median_list.append(float(np.median(mses)))
            frac_pass_list.append(float(np.mean(mses <= cutoff)))
            nl_calls_list.append(int(res["n_nonlinear_calls"]))

        all_final_mse[mode] = mat
        save_dict[f"mse_{mode}"] = mat
        summary["modes"][mode] = {
            "mean_mse": mean_list,
            "median_mse": median_list,
            "fraction_below_1e-5": frac_pass_list,
            "nonlinear_fallbacks": nl_calls_list,
        }

    np.savez_compressed(data_out, **save_dict)

    # Batched PyTorch autodiff centralized oracle reference (n=25 per N_T)
    import torch
    from .params import mode_uses_nnn as _use_nnn, mode_uses_nonreciprocal as _use_nr

    def _torch_oracle_median(ds_nt: dict[str, np.ndarray], mode: WiringMode, n_sub: int) -> float:
        ii = ds_nt["input_idx"][:n_sub]
        iv = ds_nt["input_val"][:n_sub]
        oi = ds_nt["output_idx"][:n_sub]
        ov = ds_nt["output_val"][:n_sub]
        b_s, nt_s, _ = ii.shape
        n = 10
        unr = _use_nr(mode)
        unnn = _use_nnn(mode)
        ko = torch.full((b_s, n), 0.1, dtype=torch.float64, requires_grad=True)
        kp = torch.full((b_s, n - 1), 0.05, dtype=torch.float64, requires_grad=True)
        ka = torch.zeros((b_s, n - 1), dtype=torch.float64, requires_grad=unr)
        kpp = torch.zeros((b_s, n - 2), dtype=torch.float64, requires_grad=unnn)
        kaa = torch.zeros((b_s, n - 2), dtype=torch.float64, requires_grad=(unnn and unr))
        plist = [ko, kp] + ([ka] if unr else []) + ([kpp] if unnn else []) + ([kaa] if (unnn and unr) else [])
        opt = torch.optim.Adam(plist, lr=0.08)
        di = torch.arange(n)
        bi = torch.arange(b_s)
        i1 = torch.arange(n - 1)
        i2 = torch.arange(n - 2)
        iv_t = torch.tensor(iv, dtype=torch.float64)
        ov_t = torch.tensor(ov, dtype=torch.float64)
        ii_t = torch.tensor(ii, dtype=torch.long)
        oi_t = torch.tensor(oi, dtype=torch.long)
        for _ in range(350):
            opt.zero_grad()
            km = torch.zeros((b_s, n, n), dtype=torch.float64)
            km[:, di, di] = 1.0 + ko
            km[:, i1, i1 + 1] = -(kp - ka)
            km[:, i1 + 1, i1] = -(kp + ka)
            if unnn:
                km[:, i2, i2 + 2] = -(kpp - kaa)
                km[:, i2 + 2, i2] = -(kpp + kaa)
            loss = torch.zeros(b_s, dtype=torch.float64)
            for m in range(nt_s):
                k_mod = km.clone()
                rhs = torch.zeros((b_s, n), dtype=torch.float64)
                for j in range(ii_t.shape[2]):
                    c = ii_t[:, m, j]
                    k_mod[bi, c, :] = 0.0
                    k_mod[bi, c, c] = 1.0
                    rhs[bi, c] = iv_t[:, m, j]
                th = torch.linalg.solve(k_mod, rhs.unsqueeze(-1)).squeeze(-1)
                pred = torch.gather(th, 1, oi_t[:, m])
                loss = loss + torch.mean((pred - ov_t[:, m]) ** 2, dim=1)
            eigs = torch.linalg.eigvals(km).real
            reg = 1e-4 * torch.sum((ko - 0.1) ** 2, dim=1) + 0.5 * torch.sum(torch.relu(0.05 - eigs) ** 2, dim=1)
            (loss + reg).sum().backward()
            opt.step()
            with torch.no_grad():
                for pt in plist:
                    pt.clamp_(-1.8, 1.8)
        with torch.no_grad():
            km = torch.zeros((b_s, n, n), dtype=torch.float64)
            km[:, di, di] = 1.0 + ko
            km[:, i1, i1 + 1] = -(kp - ka)
            km[:, i1 + 1, i1] = -(kp + ka)
            if unnn:
                km[:, i2, i2 + 2] = -(kpp - kaa)
                km[:, i2 + 2, i2] = -(kpp + kaa)
            mse_t = torch.zeros(b_s, dtype=torch.float64)
            for m in range(nt_s):
                k_mod = km.clone()
                rhs = torch.zeros((b_s, n), dtype=torch.float64)
                for j in range(ii_t.shape[2]):
                    c = ii_t[:, m, j]
                    k_mod[bi, c, :] = 0.0
                    k_mod[bi, c, c] = 1.0
                    rhs[bi, c] = iv_t[:, m, j]
                th = torch.linalg.solve(k_mod, rhs.unsqueeze(-1)).squeeze(-1)
                pred = torch.gather(th, 1, oi_t[:, m])
                mse_t = mse_t + torch.mean((pred - ov_t[:, m]) ** 2, dim=1)
            return float(np.median((mse_t / nt_s).numpy()))

    n_oracle_sub = min(25, n_trials)
    oracle_ref: dict[str, list[float]] = {m: [] for m in WIRING_MODES}
    sample_nts = list(n_targets_list)
    for mode in WIRING_MODES:
        for n_t in sample_nts:
            oracle_ref[mode].append(_torch_oracle_median(dataset[n_t], mode, n_oracle_sub))
    summary["oracle_sample_nt"] = sample_nts
    summary["oracle_sample_n_trials"] = n_oracle_sub
    summary["oracle_sample_median_mse"] = oracle_ref

    # Plot violin + mean MSE capacity figure (2x2 violin grid + summary panel)
    fig = plt.figure(figsize=(14.0, 8.0))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.0, 1.25])
    panel_pos = {"p": (0, 0), "pp": (0, 1), "a": (1, 0), "aa": (1, 1)}
    for mode in WIRING_MODES:
        r, c = panel_pos[mode]
        ax = fig.add_subplot(gs[r, c])
        data_log = [np.log10(np.maximum(all_final_mse[mode][i], 1e-8)) for i in range(len(n_targets_list))]
        parts = ax.violinplot(data_log, positions=list(n_targets_list), showmedians=True, widths=0.72)
        for body in parts["bodies"]:
            body.set_facecolor(MODE_COLORS[mode])
            body.set_alpha(0.55)
            body.set_edgecolor(MODE_COLORS[mode])
        parts["cmedians"].set_color("#111111")
        meds_log = np.log10(np.maximum(summary["modes"][mode]["median_mse"], 1e-8))
        ax.plot(list(n_targets_list), meds_log, "-o", color="#111111", ms=4, lw=1.4, label="log10(median MSE)")
        ax.axhline(np.log10(cutoff), color="#E45756", ls="--", lw=1.2, label="1e-5 rad² cutoff")
        ax.set_title(MODE_LABELS[mode])
        ax.set_xlabel("Number of targets N_T")
        ax.set_ylabel("log10(MSE [rad²])")
        ax.set_ylim(-6.5, 0.0)
        ax.set_xticks(list(n_targets_list))
        ax.legend(fontsize=7, loc="lower right")

    ax_sum = fig.add_subplot(gs[:, 2])
    for mode in WIRING_MODES:
        ax_sum.semilogy(
            list(n_targets_list),
            summary["modes"][mode]["median_mse"],
            "-o",
            color=MODE_COLORS[mode],
            lw=2.2,
            label=f"{MODE_LABELS[mode]} (local median)",
        )
    for mode in WIRING_MODES:
        ax_sum.semilogy(
            sample_nts,
            np.maximum(oracle_ref[mode], 1e-11),
            "--s",
            color=MODE_COLORS[mode],
            lw=1.3,
            alpha=0.8,
            label=f"{mode} oracle (median, n={n_oracle_sub})",
        )
    ax_sum.axhline(cutoff, color="#444444", ls=":", lw=1.2, label="1e-5 rad² cutoff")
    ax_sum.set_title(f"Capacity Frontier (N=10, {n_trials} trials/column)")
    ax_sum.set_xlabel("Number of targets N_T")
    ax_sum.set_ylabel("Median MSE (rad²)")
    ax_sum.set_ylim(3e-11, 1.0)
    ax_sum.set_xticks(list(n_targets_list))
    ax_sum.legend(fontsize=7.3, loc="lower right")

    fig.tight_layout()
    fig.savefig(out / "module3_capacity_scaling.png")
    plt.close(fig)

    # Pass criterion: aa exceeds p, a, and pp recall rate at N_T >= 2 (e.g. N_T=4),
    # degrades monotonically with N_T, and oracle separates p < pp < a < aa.
    nt4_idx = min(3, len(n_targets_list) - 1)
    summary["passed"] = bool(
        summary["modes"]["aa"]["fraction_below_1e-5"][nt4_idx] > summary["modes"]["pp"]["fraction_below_1e-5"][nt4_idx]
        and summary["modes"]["aa"]["fraction_below_1e-5"][nt4_idx] > summary["modes"]["a"]["fraction_below_1e-5"][nt4_idx]
        and summary["modes"]["aa"]["fraction_below_1e-5"][nt4_idx] > summary["modes"]["p"]["fraction_below_1e-5"][nt4_idx]
        and summary["modes"]["aa"]["median_mse"][-1] > summary["modes"]["aa"]["median_mse"][0]
        and oracle_ref["aa"][nt4_idx] < oracle_ref["a"][nt4_idx] < oracle_ref["p"][nt4_idx]
    )
    return summary


# ---------------------------------------------------------------------------
# Phase 3 Module 4: Stability & Eigenvalue Audit
# ---------------------------------------------------------------------------

def run_module4_stability(fig_dir: str | Path = "results/figures") -> dict[str, Any]:
    out = _ensure_dir(fig_dir)
    cfg = PhysicsConfig(n_units=2, k_e=1.0, tau_max=0.8, theta_max=np.pi / 2.0, dt=0.01, t_max=30.0)

    task_mono = make_task_d(stability="monostable", n_units=2, input_angle=0.5, target_angle=0.45, k_e=1.0)
    task_bi = make_task_d(stability="bistable", n_units=2, input_angle=0.5, target_angle=0.45, k_e=1.0)

    tr_mono = train_local_contrastive(
        task_mono,
        cfg,
        TrainConfig(mode="a", n_epochs=250, gamma=0.05, k_star=task_mono.k_star, k_o_init=0.1, k_p_init=0.05, alpha_mode="cross_area", weight_clip=2.0),
    )
    tr_bi = train_local_contrastive(
        task_bi,
        cfg,
        TrainConfig(mode="a", n_epochs=250, gamma=0.05, k_star=task_bi.k_star, k_o_init=0.1, k_p_init=0.05, alpha_mode="cross_area", weight_clip=2.0),
    )

    # Release all inputs after training (verify monostable springs back, bistable locks!)
    rel_mono = solve_forward(tr_mono.params, cfg, theta0=np.array([0.4, 0.4]), solver="rk4")
    rel_bi_pos = solve_forward(tr_bi.params, cfg, theta0=np.array([0.4, 0.4]), solver="rk4")
    rel_bi_neg = solve_forward(tr_bi.params, cfg, theta0=np.array([-0.4, -0.4]), solver="rk4")

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    for label, tr, col in [("Monostable (k* = -0.15 > -k^e)", tr_mono, "#4C78A8"), ("Bistable (k* = -1.35 < -k^e)", tr_bi, "#E45756")]:
        ep = [h.epoch for h in tr.history]
        lams = np.array([np.real(h.eigenvalues) for h in tr.history])
        axes[0].plot(ep, lams[:, 0], color=col, lw=2.0, label=f"{label}: min Re(λ)")
        axes[0].plot(ep, lams[:, 1], color=col, lw=1.2, ls="--", alpha=0.8, label=f"{label}: max Re(λ)")
        margins = [h.min_gershgorin_margin for h in tr.history]
        axes[1].plot(ep, margins, color=col, lw=2.0, label=label)

    axes[0].axhline(0.0, color="#111111", lw=1.2, ls=":")
    axes[0].set_title("Eigenvalue Real Parts Over Epochs")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Re(λ_i)")
    axes[0].legend(fontsize=7)

    axes[1].axhline(0.0, color="#111111", lw=1.2, ls=":")
    axes[1].set_title("Minimum Gershgorin Margin\n|k* + k^e| - R_i")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Margin")
    axes[1].legend(fontsize=7.5)

    # Bar chart of released equilibrium angles
    labels_bar = ["Mono\n(+0.4 init)", "Bistable\n(+0.4 init)", "Bistable\n(-0.4 init)"]
    vals_u1 = [rel_mono.theta[0], rel_bi_pos.theta[0], rel_bi_neg.theta[0]]
    vals_u2 = [rel_mono.theta[1], rel_bi_pos.theta[1], rel_bi_neg.theta[1]]
    xb = np.arange(3)
    axes[2].bar(xb - 0.18, vals_u1, 0.34, color="#4C78A8", label="Unit 1")
    axes[2].bar(xb + 0.18, vals_u2, 0.34, color="#F58518", label="Unit 2")
    axes[2].axhline(0.0, color="#111111", lw=0.8)
    axes[2].set_xticks(xb, labels_bar)
    axes[2].set_ylabel("Released equilibrium theta (rad)")
    axes[2].set_title("Free Release After Training")
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out / "module4_stability_eigenvalues.png")
    plt.close(fig)

    mono_all_pos = bool(all(h.min_real_eig > 0.0 for h in tr_mono.history))
    bi_goes_neg = bool(tr_bi.history[-1].min_real_eig < 0.0)
    mono_springs_back = bool(np.max(np.abs(rel_mono.theta)) < 1e-3)
    bi_locks = bool(np.min(np.abs(rel_bi_pos.theta)) > 0.2 and np.min(np.abs(rel_bi_neg.theta)) > 0.2)

    return {
        "mono_k_star": task_mono.k_star,
        "bi_k_star": task_bi.k_star,
        "mono_final_eigs": np.real(tr_mono.history[-1].eigenvalues).tolist(),
        "bi_final_eigs": np.real(tr_bi.history[-1].eigenvalues).tolist(),
        "mono_final_mse": tr_mono.final_mse,
        "bi_final_mse": tr_bi.final_mse,
        "mono_final_gershgorin_margin": tr_mono.history[-1].min_gershgorin_margin,
        "bi_final_gershgorin_margin": tr_bi.history[-1].min_gershgorin_margin,
        "mono_released_theta": rel_mono.theta.tolist(),
        "bi_released_pos": rel_bi_pos.theta.tolist(),
        "bi_released_neg": rel_bi_neg.theta.tolist(),
        "mono_all_pos": mono_all_pos,
        "bi_goes_neg": bi_goes_neg,
        "mono_springs_back": mono_springs_back,
        "bi_locks": bi_locks,
        "passed": bool(mono_all_pos and bi_goes_neg and mono_springs_back and bi_locks),
    }


# ---------------------------------------------------------------------------
# Phase 3 Module 5: Phase-Space Flow & Switching Energy Barrier Map
# ---------------------------------------------------------------------------

def run_module5_phase_space(fig_dir: str | Path = "results/figures") -> dict[str, Any]:
    out = _ensure_dir(fig_dir)
    cfg = PhysicsConfig(n_units=2, k_e=1.0, tau_max=0.8, theta_max=np.pi / 2.0, dt=0.01, t_max=30.0)
    # Bistable pair with slight odd coupling (from training) so we can inspect both attractors & odd work
    params_bi = NetworkParams(
        k_o=np.array([-1.25, -1.25]),
        k_p=np.array([0.45]),
        k_a=np.array([0.12]),
    )
    eigs = compute_eigenvalues(params_bi, cfg)

    # Dense vector field across [-pi/2, pi/2]^2
    grid = np.linspace(-np.pi / 2.0, np.pi / 2.0, 25)
    t1, t2 = np.meshgrid(grid, grid)
    u = np.zeros_like(t1)
    v = np.zeros_like(t2)
    for r in range(grid.size):
        for c in range(grid.size):
            tn = net_torque_field(np.array([t1[r, c], t2[r, c]]), params_bi, cfg)
            u[r, c] = tn[0]
            v[r, c] = tn[1]
    speed = np.hypot(u, v)

    # Sweep coarse grid of initial conditions to map attractor basins (1 vs 2)
    basin_grid = np.linspace(-np.pi / 2.0, np.pi / 2.0, 15)
    basin = np.zeros((basin_grid.size, basin_grid.size), dtype=np.int64)
    eq1 = solve_forward(params_bi, cfg, theta0=np.array([0.5, 0.5]), solver="rk4").theta
    eq2 = solve_forward(params_bi, cfg, theta0=np.array([-0.5, -0.5]), solver="rk4").theta
    for r, y0 in enumerate(basin_grid):
        for c, x0 in enumerate(basin_grid):
            if abs(x0) < 1e-9 and abs(y0) < 1e-9:
                basin[r, c] = 0
                continue
            res = solve_forward(params_bi, cfg, theta0=np.array([x0, y0]), solver="rk4")
            d1 = float(np.linalg.norm(res.theta - eq1))
            d2 = float(np.linalg.norm(res.theta - eq2))
            basin[r, c] = 1 if d1 <= d2 else 2

    barrier = compute_switching_barrier(params_bi, cfg, eq1, eq2, n_points=400)
    odd_work = compute_closed_loop_work(params_bi, cfg, radius=0.6, n_points=800)

    # Check origin is an unstable repeller/saddle (Jacobian of net torque at 0 has positive real eig)
    k_mat = assemble_stiffness_matrix(params_bi, cfg)
    origin_jac_eigs = np.linalg.eigvals(-k_mat)
    origin_unstable = bool(np.max(np.real(origin_jac_eigs)) > 0.0)

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))
    # Left: Basin shading + streamlines + attractors
    axes[0].contourf(
        basin_grid, basin_grid, basin,
        levels=[-0.5, 0.5, 1.5, 2.5],
        colors=["#DDDDDD", "#FDE0DC", "#DCEAF7"],
        alpha=0.65,
    )
    strm = axes[0].streamplot(grid, grid, u, v, color=speed, cmap="magma", density=1.25, linewidth=1.1, arrowsize=1.0)
    fig.colorbar(strm.lines, ax=axes[0], shrink=0.82, label="|τ_net|")
    axes[0].scatter([0.0], [0.0], s=80, c="white", edgecolors="black", zorder=5, label="Unstable saddle/repeller (0,0)")
    axes[0].scatter([eq1[0]], [eq1[1]], s=140, c="#E45756", edgecolors="black", zorder=6, label=f"Attractor ① ({eq1[0]:.2f}, {eq1[1]:.2f})")
    axes[0].scatter([eq2[0]], [eq2[1]], s=140, c="#4C78A8", edgecolors="black", zorder=6, label=f"Attractor ② ({eq2[0]:.2f}, {eq2[1]:.2f})")
    axes[0].plot([eq1[0], eq2[0]], [eq1[1], eq2[1]], "k--", lw=1.2, alpha=0.7, label="Switching path")
    axes[0].set_xlim(-np.pi / 2.0, np.pi / 2.0)
    axes[0].set_ylim(-np.pi / 2.0, np.pi / 2.0)
    axes[0].set_xlabel("δθ_1 (rad)")
    axes[0].set_ylabel("δθ_2 (rad)")
    axes[0].set_title("Phase-Space Flow & Attractor Basins")
    axes[0].legend(fontsize=7.5, loc="upper left")

    # Right: Normalized work barrier across switching path
    axes[1].plot(barrier["s"], barrier["work_normalized"], color="#222222", lw=2.3, label="Normalized switching work W(s)")
    axes[1].fill_between(barrier["s"], 0.0, barrier["work_normalized"], color="#F58518", alpha=0.2)
    axes[1].scatter([0.0, 1.0], [barrier["work_normalized"][0], barrier["work_normalized"][-1]], s=110, c=["#E45756", "#4C78A8"], edgecolors="black", zorder=5)
    axes[1].annotate("①", (0.02, 0.06), fontsize=12, fontweight="bold", color="#E45756")
    axes[1].annotate("②", (0.94, 0.06), fontsize=12, fontweight="bold", color="#4C78A8")
    axes[1].set_title(
        f"Switching Energy Barrier\npeak ΔW = {barrier['barrier_peak']:.4f}, odd loop work = {odd_work:.4f}"
    )
    axes[1].set_xlabel("Normalized switching coordinate s (① → ②)")
    axes[1].set_ylabel("Normalized work W(s)")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out / "module5_phase_space_barrier.png")
    plt.close(fig)

    distinct_basins = bool(np.linalg.norm(eq1 - eq2) > 0.5 and np.sum(basin == 1) > 10 and np.sum(basin == 2) > 10)
    return {
        "eigenvalues_real": np.real(eigs).tolist(),
        "origin_unstable": origin_unstable,
        "attractor_1": eq1.tolist(),
        "attractor_2": eq2.tolist(),
        "barrier_peak": float(barrier["barrier_peak"]),
        "odd_closed_loop_work": float(odd_work),
        "basin_1_count": int(np.sum(basin == 1)),
        "basin_2_count": int(np.sum(basin == 2)),
        "passed": bool(origin_unstable and distinct_basins and barrier["barrier_peak"] > 0.05),
    }


# ---------------------------------------------------------------------------
# Phase 3 Module 6: Hardware-Realism Stress Test
# ---------------------------------------------------------------------------

def run_module6_realism(
    fig_dir: str | Path = "results/figures",
    n_epochs: int = 500,
) -> dict[str, Any]:
    out = _ensure_dir(fig_dir)
    base_cfg = PhysicsConfig(n_units=6, k_e=1.0, tau_max=2.0, dt=0.01, t_max=30.0)
    task = make_task_b(n_units=6, input_angle=0.5, output_mag=0.20)
    task.k_star = 0.25
    suite = default_stress_suite()

    rows: list[dict[str, Any]] = []
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.4))

    cmap = plt.cm.tab10
    for idx, rcfg in enumerate(suite):
        tr = train_local_contrastive(
            task,
            base_cfg,
            TrainConfig(
                mode="a",
                n_epochs=n_epochs,
                gamma=0.25,
                reg_weight=0.12,
                k_star=task.k_star,
                k_o_init=0.15,
                k_p_init=0.12,  # above motor deadband (0.02) and PWM quantization (0.01)
                alpha_mode="cross_area",
                weight_clip=1.15,
                solver="overdamped",
                seed=100 + idx,
                realism=rcfg,
                log_every=5,
            ),
        )
        ep = np.array([h.epoch for h in tr.history])
        mses = np.maximum([h.mse for h in tr.history], 1e-9)
        eigs_min = np.array([h.min_real_eig for h in tr.history])
        # Late-epoch eigenvalue drift rate (slope over second half)
        half = len(ep) // 2
        eig_drift = float(np.polyfit(ep[half:], eigs_min[half:], 1)[0]) if len(ep[half:]) >= 2 else 0.0
        late_floor = float(np.mean(mses[-max(5, len(mses) // 10):]))

        axes[0].semilogy(ep, mses, color=cmap(idx % 10), lw=1.7, label=rcfg.name)
        axes[1].plot(ep, eigs_min, color=cmap(idx % 10), lw=1.5, label=f"{rcfg.name} ({eig_drift:+.1e}/ep)")

        rows.append({
            "name": rcfg.name,
            "final_mse": tr.final_mse,
            "late_mse_floor": late_floor,
            "min_real_eig_final": float(eigs_min[-1]),
            "eig_drift_per_epoch": eig_drift,
            "encoder_noise_std": rcfg.encoder_noise_std,
            "torque_lsb": rcfg.torque_lsb,
            "deadband": rcfg.deadband,
            "k_e_mismatch_frac": rcfg.k_e_mismatch_frac,
            "clamp_error_std": rcfg.clamp_error_std,
        })

    axes[0].set_title("Hardware-Realism Stress Test: MSE Floor (Task B, N=6)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE (rad²)")
    axes[0].set_ylim(1e-8, 1.0)
    axes[0].legend(fontsize=7.5, loc="lower left")

    axes[1].axhline(0.0, color="#111111", ls=":", lw=1.0)
    axes[1].set_title("Minimum Re(λ) & Late-Epoch Drift Rate")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("min Re(λ)")
    axes[1].legend(fontsize=6.8, loc="best")

    fig.tight_layout()
    fig.savefig(out / "module6_hardware_realism.png")
    plt.close(fig)

    ideal_mse = rows[0]["late_mse_floor"]
    combined_mse = rows[-1]["late_mse_floor"]
    return {
        "scenarios": rows,
        "ideal_late_mse_floor": ideal_mse,
        "combined_late_mse_floor": combined_mse,
        "degradation_ratio": combined_mse / max(ideal_mse, 1e-12),
        "passed": bool(combined_mse > ideal_mse and all(r["min_real_eig_final"] > 0.0 for r in rows)),
    }


# ---------------------------------------------------------------------------
# Phase 4: System Identification, Digital Twin, Multi-Shape Recall & Behaviors
# ---------------------------------------------------------------------------

def run_phase4_digital_twin(
    fig_dir: str | Path = "results/figures",
) -> dict[str, Any]:
    out = _ensure_dir(fig_dir)
    n = 6
    rng = np.random.default_rng(2026)
    true_k_e = 1.0 * (1.0 + rng.uniform(-0.05, 0.05, size=n))
    true_tau_max = 1.2 * (1.0 + rng.uniform(-0.04, 0.04, size=n))
    true_db_v = rng.uniform(0.05, 0.09, size=n)
    true_k_t = rng.uniform(0.75, 0.90, size=n)
    true_enc_off = rng.uniform(-0.008, 0.008, size=n)
    true_enc_noise = rng.uniform(0.001, 0.0025, size=n)

    cal_data = generate_synthetic_calibration_data(
        true_k_e, true_tau_max, true_db_v, true_k_t, true_enc_off, true_enc_noise, seed=2026
    )
    nominal_cfg = PhysicsConfig(n_units=n, k_e=1.0, tau_max=1.2, torque_lsb=0.002, dt=0.01, t_max=30.0)
    models, twin_cfg = calibrate_chain(cal_data, nominal_cfg)

    k_e_est = np.array([m.k_e for m in models])
    tau_est = np.array([m.tau_max_nm for m in models])
    enc_noise_est = np.array([m.encoder_noise_std_rad for m in models])
    ke_err_pct = float(np.max(np.abs(k_e_est - true_k_e) / true_k_e) * 100.0)
    tau_err_pct = float(np.max(np.abs(tau_est - true_tau_max) / true_tau_max) * 100.0)

    # Train Task B on the true physical plant (with sensor noise & clamp error) vs calibrated digital twin
    task = make_task_b(n_units=n, input_angle=0.5, output_mag=0.20)
    task.k_star = 0.25
    true_plant_cfg = PhysicsConfig(
        n_units=n, k_e=true_k_e, tau_max=float(np.mean(true_tau_max)),
        tau_max_per_unit=true_tau_max,
        deadband_per_unit=true_k_t * true_db_v / 4.0,
        torque_lsb=0.002, dt=0.01, t_max=30.0,
    )
    realism = RealismConfig(
        encoder_noise_std=float(np.mean(enc_noise_est)),
        clamp_error_std=0.003,
        name="benchtop_measured",
    )
    t_cfg = TrainConfig(
        mode="a", n_epochs=600, gamma=0.25, reg_weight=0.12,
        k_star=task.k_star, k_o_init=0.15, k_p_init=0.12, alpha_mode="cross_area", weight_clip=1.15,
        solver="overdamped", realism=realism, log_every=6, seed=7,
    )
    tr_plant = train_local_contrastive(task, true_plant_cfg, t_cfg)
    tr_twin = train_local_contrastive(task, twin_cfg, t_cfg)

    # Multi-shape recall test (gamma = 0): 10 repeats per target on true plant
    recall_errors: dict[str, list[float]] = {}
    for tgt in task.targets:
        errs = []
        for rep in range(10):
            iv = tgt.input_val + rng.normal(0.0, 0.003, size=tgt.input_val.shape)
            res = solve_forward(tr_plant.params, true_plant_cfg, clamped_idx=tgt.input_idx, clamped_val=iv, solver="rk4")
            obs = res.theta[tgt.output_idx] + rng.normal(0.0, float(np.mean(enc_noise_est)), size=tgt.output_idx.shape)
            errs.append(evaluate_mse(obs, tgt.output_val))
        recall_errors[tgt.name] = errs

    # Behavioral test 1: Reflex snap-close on contact (bistable 2-unit gripper triggered by tiny impulse)
    grip_cfg = PhysicsConfig(n_units=2, k_e=1.0, tau_max=0.9, inertia=0.05, damping=0.45, dt=0.01, t_max=15.0)
    grip_params = NetworkParams(k_o=np.array([-1.25, -1.25]), k_p=np.array([0.45]), k_a=np.array([0.0]))
    snap_res = solve_forward(grip_params, grip_cfg, theta0=np.array([0.02, 0.0]), solver="rk4", record_trajectory=True)

    # Behavioral test 2: Cyclic driving locomotion (non-reciprocal odd elastic cycle on 2-unit chain)
    loco_cfg = PhysicsConfig(n_units=2, k_e=1.0, tau_max=1.5, inertia=0.05, damping=0.4, dt=0.01, t_max=12.0)
    loco_params = NetworkParams(k_o=np.array([-0.1, -0.1]), k_p=np.array([0.0]), k_a=np.array([1.25]))
    loco_res = solve_forward(loco_params, loco_cfg, theta0=np.array([0.35, 0.0]), solver="rk4", record_trajectory=True)
    # Signed area enclosed by gait trajectory (indicates nonzero cyclic locomotion stroke!)
    th1, th2 = loco_res.trajectory_theta[:, 0], loco_res.trajectory_theta[:, 1]
    gait_area = 0.5 * float(np.abs(np.sum(th1[:-1] * th2[1:] - th1[1:] * th2[:-1])))

    # Plot Phase 4 figure
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.2))
    # Panel A: Calibrated vs true k_e
    xu = np.arange(1, n + 1)
    axes[0, 0].bar(xu - 0.18, true_k_e, 0.34, color="#4C78A8", label="True k_i^e")
    axes[0, 0].bar(xu + 0.18, k_e_est, 0.34, color="#F58518", label="Calibrated k_i^e (OLS)")
    axes[0, 0].set_xticks(xu)
    axes[0, 0].set_xlabel("Hinge unit i")
    axes[0, 0].set_ylabel("Passive stiffness k_i^e")
    axes[0, 0].set_title(f"System ID: Passive Stiffness (max err = {ke_err_pct:.2f}%)")
    axes[0, 0].legend(fontsize=8)

    # Panel B: Digital twin vs simulated physical plant MSE
    ep_p = [h.epoch for h in tr_plant.history]
    ep_t = [h.epoch for h in tr_twin.history]
    axes[0, 1].semilogy(ep_p, [max(h.mse, 1e-8) for h in tr_plant.history], color="#E45756", lw=2.0, label="Physical plant (mock)")
    axes[0, 1].semilogy(ep_t, [max(h.mse, 1e-8) for h in tr_twin.history], "--", color="#4C78A8", lw=2.0, label="Calibrated digital twin")
    axes[0, 1].set_title("Sim-to-Real Digital Twin Parity (Task B, N=6)")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("MSE (rad²)")
    axes[0, 1].legend(fontsize=8)

    # Panel C: Reflex snap-close trajectory
    axes[1, 0].plot(snap_res.trajectory_t, snap_res.trajectory_theta[:, 0], color="#E45756", lw=2, label="Hinge 1 (contacted)")
    axes[1, 0].plot(snap_res.trajectory_t, snap_res.trajectory_theta[:, 1], color="#4C78A8", lw=2, label="Hinge 2 (coupled snap)")
    axes[1, 0].axhline(0.9, ls=":", color="#333333", label="Locked +tau_max/k_e")
    axes[1, 0].set_title("Reflex Snap-Close (0.02 rad contact trigger)")
    axes[1, 0].set_xlabel("Time t")
    axes[1, 0].set_ylabel("Deflection (rad)")
    axes[1, 0].set_xlim(0.0, 5.0)
    axes[1, 0].legend(fontsize=8)

    # Panel D: Odd-elastic cyclic limit-cycle trajectory
    axes[1, 1].plot(th1, th2, color="#54A24B", lw=1.8, label=f"Odd-elastic gait (area={gait_area:.3f})")
    axes[1, 1].scatter([th1[0]], [th2[0]], c="#E45756", s=60, zorder=5, label="Start")
    axes[1, 1].set_title("Self-Sustained Non-Reciprocal Locomotion Cycle")
    axes[1, 1].set_xlabel("δθ_1 (rad)")
    axes[1, 1].set_ylabel("δθ_2 (rad)")
    axes[1, 1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out / "phase4_digital_twin_validation.png")
    plt.close(fig)

    return {
        "calibration_max_ke_err_pct": ke_err_pct,
        "calibration_max_tau_max_err_pct": tau_err_pct,
        "mean_k_e_r2": float(np.mean([m.k_e_r2 for m in models])),
        "plant_final_mse": tr_plant.final_mse,
        "digital_twin_final_mse": tr_twin.final_mse,
        "recall_mean_mse": {k: float(np.mean(v)) for k, v in recall_errors.items()},
        "recall_max_mse": {k: float(np.max(v)) for k, v in recall_errors.items()},
        "reflex_snap_final_theta": snap_res.theta.tolist(),
        "locomotion_gait_area": gait_area,
        "passed": bool(
            ke_err_pct < 2.0
            and tau_err_pct < 5.0
            and tr_plant.final_mse < 5e-3
            and float(np.min(np.abs(snap_res.theta))) > 0.7
            and gait_area > 0.1
        ),
    }
