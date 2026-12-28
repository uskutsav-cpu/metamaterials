"""Brute-force & deep-physics extension suite (Pillars 1-4).

Orchestrates:
  Ext 1. Local-rule benchmark (5 rules x full inertial C++17 RK4) & Continual Learning / Replay
  Ext 2. Brute-force 2D (N, N_T) capacity phase diagrams + scaling laws + 2D Lattices vs 1D Chains
  Ext 3. Nonlinear Mechanical XOR gate, Inertial Hopf Odd-Elastic Locomotion, and String MWSP
  Ext 4. 2D Monte Carlo Hardware Yield Maps (Encoder bits x Deadband, UART Latency x Packet Drop)
         + Firmware Feed-Forward Deadband & Dither Compensation Sweep
  Ext 5. Parametric Euler-Bernoulli Flexural Hinge CAD & Multi-Material Engineering Suite
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .cad_generator import MATERIALS, export_cad_bundle
from .fast_backend import LocalRuleName, run_continual_learning_cpp, train_batch_cpp_rk4
from .lattice2d import (
    make_1d_chain_graph,
    make_2d_square_graph,
    make_2d_triangulated_graph,
    train_graph_local_batch,
    train_graph_oracle_torch_batch,
)
from .nonlinear_tasks import (
    run_mechanical_xor_experiment,
    run_multiattractor_string_experiment,
    run_trained_locomotion_experiment,
)
from .params import WiringMode
from .tasks import make_task_c_dataset


def _ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------------------
# Ext 1: 5-Rule Local Benchmark & Continual Learning / Catastrophic Forgetting
# ---------------------------------------------------------------------------

def run_ext1_rules_and_continual(
    fig_dir: str | Path = "results/figures",
    n_trials: int = 200,
    n_continual_trials: int = 80,
) -> dict[str, Any]:
    out = _ensure_dir(fig_dir)
    nts = (1, 2, 3, 4, 5, 6)
    ds = make_task_c_dataset(
        n_units=10,
        n_targets_list=nts,
        n_trials=n_trials,
        output_range=(-0.25, 0.25),
        n_inputs_per_target=1,
        n_outputs_per_target=2,
        seed=101,
    )

    rule_specs: list[tuple[str, LocalRuleName, float, bool]] = [
        ("cross_area (unconstrained)", "cross_area", 0.0, False),
        ("cross_area + loop guard", "cross_area_gersh_proj", 0.0, True),
        ("directed_clamped + guard", "directed_clamped", 0.0, True),
        ("delta_mag + guard", "delta_mag", 0.0, True),
        ("two_sided_nudge (β=0.4)", "two_sided_nudge", 0.40, True),
    ]

    rule_summary: dict[str, Any] = {}
    for label, rname, beta, gp in rule_specs:
        meds, means, p95s, recall_1e4 = [], [], [], []
        for nt in nts:
            res = train_batch_cpp_rk4(
                ds[nt],
                n_units=10,
                mode="aa",
                rule=rname,
                use_gersh_proj=gp,
                cosine_lr=True,
                n_epochs=450,
                gamma=0.35,
                reg_weight=0.03,
                k_star=0.20,
                nudge_beta=beta,
                early_stop_mse=1e-6,
            )
            m = res["final_mse"]
            meds.append(float(np.median(m)))
            means.append(float(np.mean(m)))
            p95s.append(float(np.percentile(m, 95)))
            recall_1e4.append(float(np.mean(m <= 1e-4)))
        rule_summary[label] = {
            "median_mse": meds,
            "mean_mse": means,
            "p95_mse": p95s,
            "fraction_below_1e-4": recall_1e4,
        }

    # Continual learning on N_T = 4 sequential target blocks (120 epochs/block = 480 total epochs)
    ds_cl = make_task_c_dataset(
        n_units=10,
        n_targets_list=(4,),
        n_trials=n_continual_trials,
        output_range=(-0.22, 0.22),
        n_inputs_per_target=1,
        n_outputs_per_target=1,
        seed=303,
    )[4]
    ep_block = 110
    curves_seq = run_continual_learning_cpp(
        ds_cl, n_units=10, mode="aa", rule="cross_area_gersh_proj",
        use_gersh_proj=True, epochs_per_phase=ep_block, replay_interval=0,
        gamma=0.32, reg_weight=0.03, k_star=0.20,
    )
    curves_rep = run_continual_learning_cpp(
        ds_cl, n_units=10, mode="aa", rule="cross_area_gersh_proj",
        use_gersh_proj=True, epochs_per_phase=ep_block, replay_interval=3,
        gamma=0.32, reg_weight=0.03, k_star=0.20,
    )
    med_seq = np.median(curves_seq, axis=0)  # (4*ep_block, 4)
    med_rep = np.median(curves_rep, axis=0)

    # Forgetting metric on Target 1: end of Phase 4 vs end of Phase 1
    t1_end_p1_seq = float(med_seq[ep_block - 1, 0])
    t1_end_p4_seq = float(med_seq[-1, 0])
    t1_end_p4_rep = float(med_rep[-1, 0])
    all_end_seq = float(np.mean(med_seq[-1, :]))
    all_end_rep = float(np.mean(med_rep[-1, :]))

    # Plot 3-panel figure
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))
    colors = ["#E45756", "#2B5C8F", "#54A24B", "#F58518", "#B279A2"]
    for (label, _, _, _), col in zip(rule_specs, colors):
        axes[0].semilogy(nts, rule_summary[label]["p95_mse"], "-o", color=col, lw=1.9, ms=4.5, label=f"{label} (95th %ile)")
    axes[0].set_title(f"Local Rules Worst-Case Tail (95th %ile MSE, n={n_trials})")
    axes[0].set_xlabel("Number of targets N_T")
    axes[0].set_ylabel("95th-percentile MSE (rad²)")
    axes[0].legend(fontsize=7.2)

    t_cols = ["#4C78A8", "#F58518", "#54A24B", "#E45756"]
    x_ep = np.arange(1, 4 * ep_block + 1)
    for m in range(4):
        axes[1].semilogy(x_ep, np.maximum(med_seq[:, m], 1e-8), color=t_cols[m], lw=1.8, label=f"Target {m+1}")
        axes[2].semilogy(x_ep, np.maximum(med_rep[:, m], 1e-8), color=t_cols[m], lw=1.8, label=f"Target {m+1}")
    for ax_c, ttl in [
        (axes[1], "Sequential Continual Learning (No Replay)\nCatastrophic Forgetting Across Blocks"),
        (axes[2], "Continual Learning + Periodic Physical Replay\n(1 Replay Step Every 3 Epochs)"),
    ]:
        for b_i in (1, 2, 3):
            ax_c.axvline(b_i * ep_block, color="#333333", ls="--", lw=0.9, alpha=0.6)
        ax_c.set_title(ttl)
        ax_c.set_xlabel("Cumulative Training Epoch")
        ax_c.set_ylabel("Median Per-Target MSE (rad²)")
        ax_c.set_ylim(1e-7, 0.5)
        ax_c.legend(fontsize=8, loc="lower left")

    fig.tight_layout()
    fig.savefig(out / "ext1_local_rules_and_continual.png")
    plt.close(fig)

    guard_eliminates_tail = (
        rule_summary["cross_area + loop guard"]["p95_mse"][-1]
        < rule_summary["cross_area (unconstrained)"]["p95_mse"][-1]
    )
    replay_reduces_forgetting = (t1_end_p4_rep < t1_end_p4_seq) and (all_end_rep < all_end_seq)

    return {
        "n_trials": n_trials,
        "n_targets_list": list(nts),
        "rules": rule_summary,
        "continual": {
            "n_trials": n_continual_trials,
            "epochs_per_phase": ep_block,
            "t1_mse_after_phase1_seq": t1_end_p1_seq,
            "t1_mse_after_phase4_no_replay": t1_end_p4_seq,
            "t1_mse_after_phase4_with_replay": t1_end_p4_rep,
            "mean_4target_mse_no_replay": all_end_seq,
            "mean_4target_mse_with_replay": all_end_rep,
            "replay_improvement_factor": all_end_seq / max(all_end_rep, 1e-12),
        },
        "passed": bool(guard_eliminates_tail and replay_reduces_forgetting),
    }


# ---------------------------------------------------------------------------
# Ext 2: Brute-Force (N, N_T) Capacity Phase Diagrams & 2D Lattices
# ---------------------------------------------------------------------------

def run_ext2_phase_diagram_and_2d(
    fig_dir: str | Path = "results/figures",
    npz_out: str | Path = "results/phase_diagram_N_by_NT.npz",
    n_trials_per_cell: int = 120,
    n_lattice_trials: int = 150,
) -> dict[str, Any]:
    out = _ensure_dir(fig_dir)
    Path(npz_out).parent.mkdir(parents=True, exist_ok=True)

    chain_lengths = [4, 6, 8, 10, 12, 16, 20, 24]
    nt_grid = [1, 2, 3, 4, 5, 6, 8, 10]
    modes_pd: list[WiringMode] = ["p", "a", "aa"]

    # Brute-force C++17 inertial RK4 phase diagram + batched PyTorch oracle scaling law
    median_maps: dict[str, np.ndarray] = {
        m: np.zeros((len(chain_lengths), len(nt_grid)), dtype=np.float64) for m in modes_pd
    }
    pass_rate_maps: dict[str, np.ndarray] = {
        m: np.zeros((len(chain_lengths), len(nt_grid)), dtype=np.float64) for m in modes_pd
    }
    oracle_nt_max: dict[str, list[int]] = {m: [] for m in modes_pd}
    local_nt_max: dict[str, list[int]] = {m: [] for m in modes_pd}
    total_rk4_trials = 0

    for r_i, n_u in enumerate(chain_lengths):
        # Valid n_targets cannot exceed n_u (distinct 1-input choices on chain of length n_u)
        valid_nts = [nt for nt in nt_grid if nt <= n_u]
        ds_n = make_task_c_dataset(
            n_units=n_u,
            n_targets_list=valid_nts,
            n_trials=n_trials_per_cell,
            output_range=(-0.22, 0.22),
            n_inputs_per_target=1,
            n_outputs_per_target=1,
            seed=500 + n_u,
        )
        g_chain_nn = make_1d_chain_graph(n_u, include_nnn=False)
        g_chain_nnn = make_1d_chain_graph(n_u, include_nnn=True)

        for m_mode in modes_pd:
            max_loc = 0
            max_orc = 0
            for c_i, nt in enumerate(nt_grid):
                if nt > n_u:
                    median_maps[m_mode][r_i, c_i] = np.nan
                    pass_rate_maps[m_mode][r_i, c_i] = 0.0
                    continue
                res = train_batch_cpp_rk4(
                    ds_n[nt],
                    n_units=n_u,
                    mode=m_mode,
                    rule="cross_area_gersh_proj",
                    use_gersh_proj=True,
                    cosine_lr=True,
                    n_epochs=320,
                    gamma=0.32,
                    reg_weight=0.03,
                    k_star=0.20,
                    early_stop_mse=1e-5,
                    dt=0.03,
                    t_max=10.0,
                )
                total_rk4_trials += n_trials_per_cell
                mses = res["final_mse"]
                med_val = float(np.median(mses))
                pr_val = float(np.mean(mses <= 1e-4))
                median_maps[m_mode][r_i, c_i] = med_val
                pass_rate_maps[m_mode][r_i, c_i] = pr_val
                if med_val <= 5e-4:
                    max_loc = nt

                # Oracle sample (n=16) for exact algebraic capacity scaling N_T^max(N)
                n_sub = min(16, n_trials_per_cell)
                sub_ds = {k: v[:n_sub] for k, v in ds_n[nt].items()}
                g_use = g_chain_nnn if m_mode == "aa" else g_chain_nn
                o_mse = train_graph_oracle_torch_batch(
                    g_use, sub_ds, nonreciprocal=(m_mode != "p"), n_steps=260
                )
                if float(np.median(o_mse)) <= 1e-5:
                    max_orc = nt

            local_nt_max[m_mode].append(max_loc)
            oracle_nt_max[m_mode].append(max_orc)

    np.savez_compressed(
        npz_out,
        chain_lengths=np.array(chain_lengths),
        nt_grid=np.array(nt_grid),
        median_p=median_maps["p"],
        median_a=median_maps["a"],
        median_aa=median_maps["aa"],
        pass_p=pass_rate_maps["p"],
        pass_a=pass_rate_maps["a"],
        pass_aa=pass_rate_maps["aa"],
    )

    # Equal-node (N = 16) 1D Chain vs 2D Square (4x4) vs 2D Triangulated (4x4) comparison
    nts_lat = [1, 2, 3, 4, 6, 8]
    ds16 = make_task_c_dataset(
        n_units=16,
        n_targets_list=nts_lat,
        n_trials=n_lattice_trials,
        output_range=(-0.22, 0.22),
        n_inputs_per_target=1,
        n_outputs_per_target=2,
        seed=777,
    )
    graphs = [
        make_1d_chain_graph(16, include_nnn=False),
        make_1d_chain_graph(16, include_nnn=True),
        make_2d_square_graph(4, 4),
        make_2d_triangulated_graph(4, 4),
    ]
    lattice_summary: dict[str, Any] = {}
    for g in graphs:
        meds_l, fracs_l, orc_l = [], [], []
        for nt in nts_lat:
            rl = train_graph_local_batch(g, ds16[nt], nonreciprocal=True, n_epochs=380, gamma=0.35)
            meds_l.append(float(np.median(rl["final_mse"])))
            fracs_l.append(float(np.mean(rl["final_mse"] <= 1e-4)))
            sub16 = {k: v[:20] for k, v in ds16[nt].items()}
            om = train_graph_oracle_torch_batch(g, sub16, nonreciprocal=True, n_steps=280)
            orc_l.append(float(np.median(om)))
        lattice_summary[g.name] = {
            "n_edges": g.n_edges,
            "local_median_mse": meds_l,
            "local_fraction_below_1e-4": fracs_l,
            "oracle_median_mse": orc_l,
        }

    # Plot 2x2 Phase Diagram + Scaling Law + 2D Lattice Figure
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.2))
    for ax_hm, m_mode, ttl in [
        (axes[0, 0], "a", "Phase Diagram: NN Non-Reciprocal (a)"),
        (axes[0, 1], "aa", "Phase Diagram: NN+NNN Non-Reciprocal (aa)"),
    ]:
        data_show = np.log10(np.maximum(median_maps[m_mode], 1e-7))
        im = ax_hm.imshow(data_show, aspect="auto", origin="lower", cmap="viridis_r", vmin=-6.0, vmax=-1.0)
        ax_hm.set_xticks(np.arange(len(nt_grid)), [str(x) for x in nt_grid])
        ax_hm.set_yticks(np.arange(len(chain_lengths)), [str(x) for x in chain_lengths])
        ax_hm.set_xlabel("Number of targets N_T")
        ax_hm.set_ylabel("Chain length N")
        ax_hm.set_title(f"{ttl}\nlog10(Median MSE) [{n_trials_per_cell} RK4 trials/cell]")
        fig.colorbar(im, ax=ax_hm, shrink=0.86, label="log10(MSE [rad²])")

    # Panel C: Oracle & local scaling law N_T^max(N)
    m_cols = {"p": "#4C78A8", "a": "#F58518", "aa": "#E45756"}
    for m_mode in modes_pd:
        axes[1, 0].plot(chain_lengths, oracle_nt_max[m_mode], "--s", color=m_cols[m_mode], lw=1.8, label=f"{m_mode} oracle ceiling (≤1e-5)")
        axes[1, 0].plot(chain_lengths, local_nt_max[m_mode], "-o", color=m_cols[m_mode], lw=2.2, label=f"{m_mode} local ceiling (≤5e-4)")
    axes[1, 0].set_title(f"Capacity Scaling Law N_T^max(N) ({total_rk4_trials:,} C++17 RK4 runs)")
    axes[1, 0].set_xlabel("Chain length N")
    axes[1, 0].set_ylabel("Max recalled targets N_T^max")
    axes[1, 0].legend(fontsize=7.8)

    # Panel D: Equal-node N=16 1D vs 2D Lattice topologies
    g_cols = ["#4C78A8", "#F58518", "#54A24B", "#E45756"]
    for g, col in zip(graphs, g_cols):
        ls = lattice_summary[g.name]
        axes[1, 1].semilogy(nts_lat, ls["local_median_mse"], "-o", color=col, lw=2.1, label=f"{g.name} [E={g.n_edges}] (local)")
        axes[1, 1].semilogy(nts_lat, np.maximum(ls["oracle_median_mse"], 1e-10), "--", color=col, lw=1.2, alpha=0.75)
    axes[1, 1].set_title("2D Metamaterial Lattices vs. 1D Chains (N=16 Nodes)\nSolid = local rule, Dashed = oracle")
    axes[1, 1].set_xlabel("Number of targets N_T")
    axes[1, 1].set_ylabel("Median MSE (rad²)")
    axes[1, 1].set_ylim(1e-10, 0.2)
    axes[1, 1].legend(fontsize=7.5)

    fig.tight_layout()
    fig.savefig(out / "ext2_scaling_phase_diagrams_and_2d.png")
    plt.close(fig)

    tri_beats_1d = (
        lattice_summary["2D Triangulated (4x4)"]["local_median_mse"][2]
        < lattice_summary["1D Chain (NN+NNN)"]["local_median_mse"][2]
    )
    sq_beats_1dnnn = (
        lattice_summary["2D Square (4x4)"]["local_median_mse"][3]
        < lattice_summary["1D Chain (NN+NNN)"]["local_median_mse"][3]
    )

    return {
        "total_cpp_rk4_trials": total_rk4_trials,
        "chain_lengths": chain_lengths,
        "nt_grid": nt_grid,
        "oracle_nt_max": oracle_nt_max,
        "local_nt_max": local_nt_max,
        "lattice_n16": lattice_summary,
        "sq_beats_1dnnn_fewer_edges": bool(sq_beats_1dnnn),
        "triangulated_beats_1d": bool(tri_beats_1d),
        "passed": bool(tri_beats_1d and oracle_nt_max["aa"][-1] > oracle_nt_max["p"][-1]),
    }


# ---------------------------------------------------------------------------
# Ext 3: Nonlinear XOR, Hopf Locomotion & Multi-Attractor String MWSP
# ---------------------------------------------------------------------------

def run_ext3_nonlinear_and_dynamical(fig_dir: str | Path = "results/figures") -> dict[str, Any]:
    out = _ensure_dir(fig_dir)
    xor = run_mechanical_xor_experiment()
    loco = run_trained_locomotion_experiment()
    string_res = run_multiattractor_string_experiment()

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8))

    # Panel A: Mechanical XOR truth table
    x_pos = np.arange(4)
    w_b = 0.26
    axes[0, 0].bar(x_pos - w_b, xor["truth_targets"], w_b, color="#222222", label="Target XOR")
    axes[0, 0].bar(x_pos, xor["linear_preds"], w_b, color="#4C78A8", label=f"Best Linear K (MSE={xor['linear_best_mse']:.4f})")
    axes[0, 0].bar(x_pos + w_b, xor["nonlinear_preds"], w_b, color="#E45756", label=f"Nonlinear Saturated (MSE={xor['nonlinear_nonreciprocal_mse']:.2e})")
    axes[0, 0].axhline(0.0, color="#333333", lw=0.8)
    axes[0, 0].set_xticks(x_pos, xor["truth_labels"])
    axes[0, 0].set_ylabel("Readout deflection δθ_4 (rad)")
    axes[0, 0].set_title("Mechanical XOR Logic Gate (Motor Saturation Breaks Linearity)")
    axes[0, 0].legend(fontsize=7.8)

    # Panel B: Trained odd-elastic traveling-wave locomotion CoM displacement
    sr = loco["sim_recip"]
    st = loco["sim_trained"]
    axes[0, 1].plot(st["t"], st["x_com"], color="#E45756", lw=2.3, label=f"Trained non-reciprocal (v={loco['trained_steady_speed']:.3f}/s, Hopf ep={loco['hopf_epoch']})")
    axes[0, 1].plot(sr["t"], sr["x_com"], "--", color="#4C78A8", lw=2.0, label=f"Reciprocal baseline k^a=0 (v={loco['recip_steady_speed']:.4f}/s)")
    axes[0, 1].set_title("Trained Traveling-Wave Locomotion on Frictional Substrate")
    axes[0, 1].set_xlabel("Time t")
    axes[0, 1].set_ylabel("Center-of-mass displacement x_CoM")
    axes[0, 1].legend(fontsize=8)

    # Panel C: Sequential domain nucleation along String MWSP on N=6
    mwsp = string_res["mwsp"]
    for u_i in range(6):
        axes[1, 0].plot(mwsp["s"], mwsp["string_path"][:, u_i], lw=1.9, label=f"Hinge {u_i+1}")
    axes[1, 0].axhline(0.0, color="#333333", ls=":", lw=0.9)
    axes[1, 0].set_title(f"String MWSP Sequential Domain Nucleation (N=6, {string_res['n_distinct_attractors']} Attractors)")
    axes[1, 0].set_xlabel("Normalized transition coordinate s (all -0.8 → all +0.8)")
    axes[1, 0].set_ylabel("Hinge angle δθ_i(s) (rad)")
    axes[1, 0].legend(fontsize=7.5, ncol=2)

    # Panel D: String MWSP barrier vs naive straight-line barrier
    axes[1, 1].plot(mwsp["s"], mwsp["work_linear"], "--", color="#4C78A8", lw=2.1, label=f"Straight-line cut (ΔW = {mwsp['barrier_linear']:.3f})")
    axes[1, 1].plot(mwsp["s"], mwsp["work_string"], "-", color="#E45756", lw=2.4, label=f"Relaxed String MWSP (ΔW = {mwsp['barrier_string']:.3f}, -{mwsp['barrier_reduction_pct']:.1f}%)")
    axes[1, 1].fill_between(mwsp["s"], 0.0, mwsp["work_string"], color="#E45756", alpha=0.18)
    axes[1, 1].set_title("Minimum-Work Switching Pathway vs. Straight-Line Interpolation")
    axes[1, 1].set_xlabel("Normalized transition coordinate s")
    axes[1, 1].set_ylabel("Cumulative switching work W(s)")
    axes[1, 1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out / "ext3_nonlinear_xor_locomotion_string.png")
    plt.close(fig)

    return {
        "xor": {k: v for k, v in xor.items()},
        "locomotion": {k: v for k, v in loco.items() if k not in ("sim_recip", "sim_trained")},
        "string_mwsp": {k: v for k, v in string_res.items() if k != "mwsp"},
        "passed": bool(xor["passed"] and loco["passed"] and string_res["passed"]),
    }


# ---------------------------------------------------------------------------
# Ext 4: Monte Carlo Hardware Yield Maps & Firmware Deadband Compensation
# ---------------------------------------------------------------------------

def run_ext4_hardware_monte_carlo(
    fig_dir: str | Path = "results/figures",
    npz_out: str | Path = "results/hardware_mc_yield.npz",
    n_mc_seeds: int = 40,
) -> dict[str, Any]:
    out = _ensure_dir(fig_dir)
    Path(npz_out).parent.mkdir(parents=True, exist_ok=True)

    # Replicate Task B (N=6: U2(+0.5)->U5(+0.20), U5(+0.5)->U2(-0.20)) across n_mc_seeds independent hardware realizations
    ii = np.tile(np.array([[[1], [4]]], dtype=np.int64), (n_mc_seeds, 1, 1))
    iv = np.tile(np.array([[[0.5], [0.5]]], dtype=np.float64), (n_mc_seeds, 1, 1))
    oi = np.tile(np.array([[[4], [1]]], dtype=np.int64), (n_mc_seeds, 1, 1))
    ov = np.tile(np.array([[[+0.20], [-0.20]]], dtype=np.float64), (n_mc_seeds, 1, 1))
    tset = {"input_idx": ii, "input_val": iv, "output_idx": oi, "output_val": ov}
    yield_threshold = 2.5e-3  # rad^2 (~50 mrad RMS shape accuracy)

    # Grid 1: Encoder bit depth x Motor deadband (% of tau_max=1.2)
    enc_bits = [8, 9, 10, 11, 12, 14]
    db_pcts = [0.0, 0.5, 1.0, 2.0, 3.5, 5.0]
    tau_max = 1.2
    yield_grid1 = np.zeros((len(enc_bits), len(db_pcts)), dtype=np.float64)
    med_grid1 = np.zeros((len(enc_bits), len(db_pcts)), dtype=np.float64)

    for r_i, bits in enumerate(enc_bits):
        # Quantization noise sigma = (2*pi / 2^bits) / sqrt(12)
        sigma_enc = (2.0 * np.pi / (2 ** bits)) / np.sqrt(12.0)
        for c_i, db_p in enumerate(db_pcts):
            db_val = (db_p / 100.0) * tau_max
            res = train_batch_cpp_rk4(
                tset, n_units=6, mode="a", rule="cross_area",
                use_gersh_proj=False, cosine_lr=False, n_epochs=600,
                gamma=0.25, reg_weight=0.12, k_star=0.25, k_o_init=0.15, k_p_init=0.10,
                weight_clip=1.15, early_stop_mse=0.0,
                k_e=1.0, tau_max=tau_max, dt=0.02, t_max=12.0,
                encoder_noise_std=sigma_enc, clamp_error_std=0.002,
                k_e_mismatch_frac=0.05, deadband=db_val, torque_lsb=tau_max / 1024.0,
                seed=1000 + r_i * 31 + c_i,
            )
            m = res["final_mse"]
            yield_grid1[r_i, c_i] = float(np.mean(m <= yield_threshold) * 100.0)
            med_grid1[r_i, c_i] = float(np.median(m))

    # Grid 2: Neighbor UART Latency (steps of dt=2 ms -> 0..20 ms) x Packet Drop Rate (%)
    delay_steps_list = [0, 1, 2, 4, 7, 10]
    drop_pcts = [0.0, 1.0, 3.0, 5.0, 10.0, 20.0]
    yield_grid2 = np.zeros((len(delay_steps_list), len(drop_pcts)), dtype=np.float64)
    med_grid2 = np.zeros((len(delay_steps_list), len(drop_pcts)), dtype=np.float64)

    for r_i, d_st in enumerate(delay_steps_list):
        for c_i, dr_p in enumerate(drop_pcts):
            res = train_batch_cpp_rk4(
                tset, n_units=6, mode="a", rule="cross_area",
                use_gersh_proj=False, cosine_lr=False, n_epochs=600,
                gamma=0.25, reg_weight=0.12, k_star=0.25, k_o_init=0.15, k_p_init=0.10,
                weight_clip=1.15, early_stop_mse=0.0,
                k_e=1.0, tau_max=tau_max, dt=0.02, t_max=12.0,
                encoder_noise_std=0.001, clamp_error_std=0.002, k_e_mismatch_frac=0.05,
                delay_steps=d_st, packet_drop_prob=dr_p / 100.0,
                seed=2000 + r_i * 31 + c_i,
            )
            m = res["final_mse"]
            yield_grid2[r_i, c_i] = float(np.mean(m <= yield_threshold) * 100.0)
            med_grid2[r_i, c_i] = float(np.median(m))

    # Sweep 3: Uncompensated vs. Firmware Deadband Pre-Compensation + Dither across deadband (0%..8%)
    db_sweep_pct = [0.0, 1.0, 2.0, 3.0, 4.5, 6.0, 8.0]
    uncomp_med: list[float] = []
    comp_med: list[float] = []
    lsb = tau_max / 256.0  # 8-bit signed PWM
    for idx_d, db_p in enumerate(db_sweep_pct):
        db_val = (db_p / 100.0) * tau_max
        r_u = train_batch_cpp_rk4(
            tset, n_units=6, mode="a", rule="cross_area",
            use_gersh_proj=False, cosine_lr=False, n_epochs=650,
            gamma=0.25, reg_weight=0.12, k_star=0.25, k_o_init=0.15, k_p_init=0.05,
            weight_clip=1.15, early_stop_mse=0.0, k_e=1.0, tau_max=tau_max, dt=0.02, t_max=12.0,
            encoder_noise_std=0.0015, k_e_mismatch_frac=0.05,
            deadband=db_val, deadband_comp=0.0, dither_amp=0.0, torque_lsb=lsb,
            coulomb_friction=0.002, seed=3000 + idx_d,
        )
        r_c = train_batch_cpp_rk4(
            tset, n_units=6, mode="a", rule="cross_area",
            use_gersh_proj=False, cosine_lr=False, n_epochs=650,
            gamma=0.25, reg_weight=0.12, k_star=0.25, k_o_init=0.15, k_p_init=0.05,
            weight_clip=1.15, early_stop_mse=0.0, k_e=1.0, tau_max=tau_max, dt=0.02, t_max=12.0,
            encoder_noise_std=0.0015, k_e_mismatch_frac=0.05,
            deadband=db_val, deadband_comp=0.98 * db_val, dither_amp=0.65 * lsb, torque_lsb=lsb,
            coulomb_friction=0.002, seed=3000 + idx_d,
        )
        uncomp_med.append(float(np.median(r_u["final_mse"])))
        comp_med.append(float(np.median(r_c["final_mse"])))

    np.savez_compressed(
        npz_out,
        enc_bits=np.array(enc_bits),
        db_pcts=np.array(db_pcts),
        yield_grid1=yield_grid1,
        med_grid1=med_grid1,
        delay_steps=np.array(delay_steps_list),
        drop_pcts=np.array(drop_pcts),
        yield_grid2=yield_grid2,
        med_grid2=med_grid2,
    )

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.5))
    im1 = axes[0].imshow(yield_grid1, aspect="auto", origin="lower", cmap="RdYlGn", vmin=0.0, vmax=100.0)
    axes[0].set_xticks(np.arange(len(db_pcts)), [f"{x:.1f}%" for x in db_pcts])
    axes[0].set_yticks(np.arange(len(enc_bits)), [f"{b}-bit" for b in enc_bits])
    axes[0].set_xlabel("Motor Deadband (% of τ_max)")
    axes[0].set_ylabel("Encoder Resolution")
    axes[0].set_title(f"Benchtop Yield (MSE ≤ 2.5e-3, n={n_mc_seeds}/cell)\nEncoder Bits × Deadband")
    fig.colorbar(im1, ax=axes[0], shrink=0.85, label="Yield (%)")

    im2 = axes[1].imshow(yield_grid2, aspect="auto", origin="lower", cmap="RdYlGn", vmin=0.0, vmax=100.0)
    axes[1].set_xticks(np.arange(len(drop_pcts)), [f"{x:.0f}%" for x in drop_pcts])
    axes[1].set_yticks(np.arange(len(delay_steps_list)), [f"{2*d} ms" for d in delay_steps_list])
    axes[1].set_xlabel("UART Packet Drop Probability")
    axes[1].set_ylabel("Neighbor UART Latency")
    axes[1].set_title(f"Decentralized Comms Yield (n={n_mc_seeds}/cell)\nHold-Last-Packet Resilience")
    fig.colorbar(im2, ax=axes[1], shrink=0.85, label="Yield (%)")

    axes[2].semilogy(db_sweep_pct, uncomp_med, "-s", color="#E45756", lw=2.2, label="Uncompensated Firmware")
    axes[2].semilogy(db_sweep_pct, comp_med, "-o", color="#2B5C8F", lw=2.2, label="Feed-Forward Deadband Comp + Dither")
    axes[2].axhline(yield_threshold, color="#333333", ls="--", lw=1.1, label="2.5e-3 rad² spec")
    axes[2].set_xlabel("Physical Motor Deadband (% of τ_max)")
    axes[2].set_ylabel("Median Post-Training MSE (rad²)")
    axes[2].set_title("Firmware Deadband + Dither Compensation\n(+5% k^e mismatch, Coulomb friction, 8-bit PWM)")
    axes[2].legend(fontsize=7.8)

    fig.tight_layout()
    fig.savefig(out / "ext4_hardware_monte_carlo_yield.png")
    plt.close(fig)

    max_comp_gain = float(np.max(np.array(uncomp_med) / np.maximum(comp_med, 1e-12)))
    return {
        "n_mc_seeds_per_cell": n_mc_seeds,
        "yield_threshold_rad2": yield_threshold,
        "enc_bits": enc_bits,
        "deadband_pcts": db_pcts,
        "yield_enc_vs_deadband_pct": yield_grid1.tolist(),
        "delay_ms": [2 * d for d in delay_steps_list],
        "packet_drop_pcts": drop_pcts,
        "yield_delay_vs_drop_pct": yield_grid2.tolist(),
        "deadband_comp_sweep_pct": db_sweep_pct,
        "uncompensated_median_mse": uncomp_med,
        "compensated_median_mse": comp_med,
        "max_compensation_gain_factor": max_comp_gain,
        "passed": bool(
            max_comp_gain > 5.0
            and float(np.max(yield_grid1[:, 0])) >= 85.0
            and float(yield_grid2[0, 0]) > float(yield_grid2[-1, 0])
        ),
    }


# ---------------------------------------------------------------------------
# Ext 5: Parametric Flexural Hinge CAD & Multi-Material Suite
# ---------------------------------------------------------------------------

def run_ext5_cad_suite(
    fig_dir: str | Path = "results/figures",
    cad_dir: str | Path = "cad",
) -> dict[str, Any]:
    out = _ensure_dir(fig_dir)
    designs = export_cad_bundle(cad_dir, target_k_e_nm_per_rad=0.08, theta_max_rad=float(np.pi / 3.0))

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.4))
    keys = list(MATERIALS.keys())
    labels = [k.replace("_", "\n") for k in keys]
    thick = [designs[k].flexure_thickness_mm for k in keys]
    lengths = [designs[k].flexure_length_mm for k in keys]
    p_cr = [designs[k].euler_buckling_load_n for k in keys]

    x = np.arange(len(keys))
    axes[0].bar(x - 0.18, thick, 0.34, color="#4C78A8", label="Flexure thickness t (mm)")
    axes[0].bar(x + 0.18, lengths, 0.34, color="#F58518", label="Flexure length L (mm)")
    axes[0].set_xticks(x, labels)
    axes[0].set_ylabel("Dimension (mm)")
    axes[0].set_title("Strain-Safe Flexure Dimensions (k^e = 0.08 N·m/rad, ±60°)")
    axes[0].legend(fontsize=8)

    # Top-view technical schematic of PA12 unit cell
    pa = designs["pa12_nylon"]
    ax = axes[1]
    fl = pa.flexure_length_mm
    ft = pa.flexure_thickness_mm
    ll = pa.rigid_link_length_mm / 2.0
    lw = pa.rigid_link_width_mm
    rect_l = plt.Rectangle((-0.5 * fl - ll, -0.5 * lw), ll, lw, fc="#DCEAF7", ec="#2B5C8F", lw=1.8, label="Left rigid link (motor bore)")
    rect_f = plt.Rectangle((-0.5 * fl, -0.5 * ft), fl, ft, fc="#F58518", ec="#9C4D00", lw=1.8, label=f"PA12 flexure ({fl:.1f}×{ft:.2f} mm)")
    rect_r = plt.Rectangle((0.5 * fl, -0.5 * lw), ll, lw, fc="#E8F4E5", ec="#2B5F25", lw=1.8, label="Right rigid link (clamp lug)")
    circ_m = plt.Circle((-0.5 * fl - 0.5 * ll, 0.0), 0.5 * pa.motor_bore_diameter_mm, fc="white", ec="#222222", lw=1.5, ls="--", label="Ø12 mm motor/encoder bore")
    ax.add_patch(rect_l)
    ax.add_patch(rect_f)
    ax.add_patch(rect_r)
    ax.add_patch(circ_m)
    ax.set_xlim(-0.5 * fl - ll - 6.0, 0.5 * fl + ll + 6.0)
    ax.set_ylim(-0.5 * lw - 6.0, 0.5 * lw + 10.0)
    ax.set_aspect("equal")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title(f"Parametric CAD Unit Cell (PA12, SF={pa.strain_safety_factor:.2f}×, P_cr={pa.euler_buckling_load_n:.1f} N)")
    ax.legend(fontsize=7.5, loc="upper right")

    fig.tight_layout()
    fig.savefig(out / "ext5_flexure_cad_designs.png")
    plt.close(fig)

    return {
        "cad_files": [
            str(Path(cad_dir) / "hinge_unit_cell.scad"),
            str(Path(cad_dir) / "hinge_unit_cell.stl"),
            str(Path(cad_dir) / "fabrication_spec.json"),
        ],
        "pa12_thickness_mm": pa.flexure_thickness_mm,
        "pa12_length_mm": pa.flexure_length_mm,
        "pa12_achieved_ke": pa.achieved_k_e_nm_per_rad,
        "pa12_safety_factor": pa.strain_safety_factor,
        "pa12_buckling_load_n": pa.euler_buckling_load_n,
        "all_materials_buckling_n": dict(zip(keys, p_cr)),
        "passed": bool(
            abs(pa.achieved_k_e_nm_per_rad - 0.08) < 1e-4
            and pa.strain_safety_factor >= 1.59
            and (Path(cad_dir) / "hinge_unit_cell.stl").exists()
        ),
    }
