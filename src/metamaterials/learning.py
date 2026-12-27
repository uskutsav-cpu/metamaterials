"""Alternating contrastive learning loop and centralized ground-truth oracles."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.optimize import minimize

from .metrics import compute_eigenvalues, evaluate_mse, gershgorin_margins
from .params import (
    NetworkParams,
    PhysicsConfig,
    WiringMode,
    assemble_active_matrix,
    assemble_stiffness_matrix,
    make_initial_params,
    mode_uses_nnn,
    mode_uses_nonreciprocal,
)
from .realism import RealismConfig, apply_angle_noise, apply_clamp_error, make_realistic_physics_config
from .solver import SolverKind, solve_batch_equilibrium, solve_forward
from .tasks import TaskSpec

AlphaMode = Literal["delta_mag", "wave_arrival", "cross_area"]


@dataclass
class TrainConfig:
    """Hyperparameters for alternating contrastive learning."""

    mode: WiringMode = "a"
    n_epochs: int = 300
    gamma: float = 0.05
    reg_weight: float | None = None  # None -> 2*gamma (exact prompt formula)
    k_star: float = 0.1
    k_o_init: float = 0.1
    k_p_init: float = 0.01
    k_a_init: float = 0.0
    k_pp_init: float = 0.0
    k_aa_init: float = 0.0
    alpha_mode: AlphaMode = "cross_area"
    nudge_beta: float = 0.0  # 0.0 -> hard Dirichlet clamp; >0 -> weak spring nudge
    weight_clip: float = 2.5
    solver: SolverKind = "auto"
    freeze_k_o: bool = False
    use_gershgorin_reg: bool = True
    seed: int = 0
    realism: RealismConfig | None = None
    log_every: int = 1
    shuffle_targets: bool = False


@dataclass
class EpochLog:
    """Per-epoch diagnostics (evaluation with all clamps released except target input)."""

    epoch: int
    mse: float
    per_target_mse: list[float]
    k_matrix: np.ndarray
    eigenvalues: np.ndarray
    min_real_eig: float
    min_gershgorin_margin: float
    params: NetworkParams
    max_asym: float


@dataclass
class TrainResult:
    """Full output of a training run (local or oracle)."""

    params: NetworkParams
    final_mse: float
    history: list[EpochLog] = field(default_factory=list)
    mode: WiringMode = "a"
    method: str = "local_contrastive"
    converged: bool = False


def compute_local_update(
    theta_free: np.ndarray,
    theta_clamped: np.ndarray,
    params: NetworkParams,
    cfg: TrainConfig,
    arrival_times: np.ndarray | None = None,
) -> NetworkParams:
    """Compute one strictly local path-dependent contrastive parameter update.

    Returns delta_params (NetworkParams containing d(k_o), d(k_p), d(k_a), d(k_pp), d(k_aa)).
    """
    n = params.n_units
    gamma = cfg.gamma
    reg = (2.0 * gamma) if cfg.reg_weight is None else cfg.reg_weight
    use_nr = mode_uses_nonreciprocal(cfg.mode)
    use_nnn = mode_uses_nnn(cfg.mode)

    # Self-stiffness update with Gershgorin regularization:
    # Delta k_i^o = -(gamma/2)*[(th_i^C)^2 - (th_i^F)^2] - 2*gamma*(k_i^o - k*)
    if cfg.freeze_k_o:
        dk_o = np.zeros(n, dtype=np.float64)
    else:
        dk_o = -0.5 * gamma * (theta_clamped ** 2 - theta_free ** 2)
        if cfg.use_gershgorin_reg:
            dk_o -= reg * (params.k_o - cfg.k_star)

    diff_mag = np.abs(theta_clamped - theta_free)

    def bond_update(r_idx: np.ndarray, s_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        corr = theta_clamped[r_idx] * theta_clamped[s_idx] - theta_free[r_idx] * theta_free[s_idx]
        dk_p = gamma * corr
        if not use_nr:
            return dk_p, np.zeros_like(dk_p)

        if cfg.alpha_mode == "cross_area":
            # Exact path-dependent signed area between Free and Clamped states
            area = theta_free[r_idx] * theta_clamped[s_idx] - theta_clamped[r_idx] * theta_free[s_idx]
            dk_a = gamma * area
        elif cfg.alpha_mode == "wave_arrival" and arrival_times is not None:
            dt_arr = arrival_times[s_idx] - arrival_times[r_idx]
            alpha = np.where(np.abs(dt_arr) > 1e-12, np.sign(dt_arr), 0.0)
            dk_a = alpha * gamma * corr
        else:
            # Purely local stimulus-direction estimator from |th^C - th^F| gradient
            dd = diff_mag[s_idx] - diff_mag[r_idx]
            alpha = np.where(np.abs(dd) > 1e-12, np.sign(dd), 0.0)
            dk_a = alpha * gamma * corr
        return dk_p, dk_a

    i1 = np.arange(n - 1)
    dk_p, dk_a = bond_update(i1, i1 + 1)

    if use_nnn and n >= 3:
        i2 = np.arange(n - 2)
        dk_pp, dk_aa = bond_update(i2, i2 + 2)
    else:
        dk_pp = np.zeros(max(0, n - 2), dtype=np.float64)
        dk_aa = np.zeros(max(0, n - 2), dtype=np.float64)

    return NetworkParams(k_o=dk_o, k_p=dk_p, k_a=dk_a, k_pp=dk_pp, k_aa=dk_aa)


def _eval_task_mse(
    params: NetworkParams,
    phys_cfg: PhysicsConfig,
    task: TaskSpec,
    solver: SolverKind,
) -> tuple[float, list[float]]:
    per_target: list[float] = []
    for tgt in task.targets:
        res = solve_forward(
            params,
            phys_cfg,
            clamped_idx=tgt.input_idx,
            clamped_val=tgt.input_val,
            solver=solver,
        )
        pred = res.theta[tgt.output_idx]
        per_target.append(evaluate_mse(pred, tgt.output_val))
    return float(np.mean(per_target)), per_target


def train_local_contrastive(
    task: TaskSpec,
    phys_cfg: PhysicsConfig,
    train_cfg: TrainConfig,
    init_params: NetworkParams | None = None,
) -> TrainResult:
    """Run the alternating Free/Clamped local contrastive learning loop."""
    if task.n_units != phys_cfg.n_units:
        raise ValueError(f"task.n_units ({task.n_units}) != phys_cfg.n_units ({phys_cfg.n_units})")

    rng = np.random.default_rng(train_cfg.seed)
    realism = train_cfg.realism
    plant_cfg = (
        make_realistic_physics_config(phys_cfg, realism, rng=rng)
        if realism is not None
        else phys_cfg
    )

    if init_params is None:
        params = make_initial_params(
            phys_cfg.n_units,
            k_o_init=train_cfg.k_o_init,
            k_p_init=train_cfg.k_p_init,
            k_a_init=train_cfg.k_a_init,
            k_pp_init=train_cfg.k_pp_init,
            k_aa_init=train_cfg.k_aa_init,
            mode=train_cfg.mode,
        )
    else:
        params = init_params.copy()
        params.zero_inactive(train_cfg.mode)

    # Effective solver: force rk4 if wave_arrival needs arrival timestamps
    step_solver: SolverKind = "rk4" if train_cfg.alpha_mode == "wave_arrival" else train_cfg.solver
    eval_solver: SolverKind = "auto" if train_cfg.solver == "overdamped" else train_cfg.solver

    history: list[EpochLog] = []
    # Log initial epoch 0 state
    mse0, per0 = _eval_task_mse(params, plant_cfg, task, eval_solver)
    k0 = assemble_stiffness_matrix(params, plant_cfg)
    e0 = compute_eigenvalues(params, plant_cfg)
    m0 = gershgorin_margins(params, plant_cfg, train_cfg.k_star, mode=train_cfg.mode)
    history.append(
        EpochLog(
            epoch=0,
            mse=mse0,
            per_target_mse=per0,
            k_matrix=k0,
            eigenvalues=e0,
            min_real_eig=float(np.min(np.real(e0))),
            min_gershgorin_margin=float(np.min(m0)),
            params=params.copy(),
            max_asym=float(np.max(np.abs(k0 - k0.T))),
        )
    )

    n_targets = len(task.targets)
    w_clip = train_cfg.weight_clip

    for epoch in range(1, train_cfg.n_epochs + 1):
        order = rng.permutation(n_targets) if train_cfg.shuffle_targets else np.arange(n_targets)
        for m in order:
            tgt = task.targets[int(m)]
            in_val = tgt.input_val
            out_val = tgt.output_val
            if realism is not None and realism.clamp_error_std > 0.0:
                in_val = apply_clamp_error(in_val, realism.clamp_error_std, rng)
                out_val = apply_clamp_error(out_val, realism.clamp_error_std, rng)

            # Free phase: impose only input angles
            res_f = solve_forward(
                params,
                plant_cfg,
                clamped_idx=tgt.input_idx,
                clamped_val=in_val,
                solver=step_solver,
            )

            # Clamped phase: impose inputs and clamp (or nudge) outputs
            if train_cfg.nudge_beta > 0.0:
                res_c = solve_forward(
                    params,
                    plant_cfg,
                    clamped_idx=tgt.input_idx,
                    clamped_val=in_val,
                    nudge_idx=tgt.output_idx,
                    nudge_val=out_val,
                    nudge_stiffness=train_cfg.nudge_beta,
                    theta0=res_f.theta,
                    solver=step_solver,
                )
            else:
                cl_idx = np.concatenate([tgt.input_idx, tgt.output_idx])
                cl_val = np.concatenate([in_val, out_val])
                res_c = solve_forward(
                    params,
                    plant_cfg,
                    clamped_idx=cl_idx,
                    clamped_val=cl_val,
                    theta0=res_f.theta,
                    solver=step_solver,
                )

            th_f = res_f.theta
            th_c = res_c.theta
            if realism is not None and realism.encoder_noise_std > 0.0:
                th_f = apply_angle_noise(th_f, realism.encoder_noise_std, rng)
                th_c = apply_angle_noise(th_c, realism.encoder_noise_std, rng)

            delta = compute_local_update(
                th_f, th_c, params, train_cfg, arrival_times=res_f.arrival_times
            )

            params.k_o = np.clip(params.k_o + delta.k_o, -w_clip, w_clip)
            params.k_p = np.clip(params.k_p + delta.k_p, -w_clip, w_clip)
            params.k_a = np.clip(params.k_a + delta.k_a, -w_clip, w_clip)
            if params.k_pp.size > 0:
                params.k_pp = np.clip(params.k_pp + delta.k_pp, -w_clip, w_clip)
                params.k_aa = np.clip(params.k_aa + delta.k_aa, -w_clip, w_clip)
            params.zero_inactive(train_cfg.mode)

        if epoch % train_cfg.log_every == 0 or epoch == train_cfg.n_epochs:
            mse_e, per_e = _eval_task_mse(params, plant_cfg, task, eval_solver)
            k_e = assemble_stiffness_matrix(params, plant_cfg)
            eig_e = compute_eigenvalues(params, plant_cfg)
            m_e = gershgorin_margins(params, plant_cfg, train_cfg.k_star, mode=train_cfg.mode)
            history.append(
                EpochLog(
                    epoch=epoch,
                    mse=mse_e,
                    per_target_mse=per_e,
                    k_matrix=k_e,
                    eigenvalues=eig_e,
                    min_real_eig=float(np.min(np.real(eig_e))),
                    min_gershgorin_margin=float(np.min(m_e)),
                    params=params.copy(),
                    max_asym=float(np.max(np.abs(k_e - k_e.T))),
                )
            )

    # Final audit with exact nonlinear solver (adequate horizon even for soft eigenvalues)
    if train_cfg.solver == "overdamped":
        from dataclasses import replace as _dc_replace
        audit_cfg = _dc_replace(plant_cfg, dt=min(plant_cfg.dt, 0.01), t_max=max(plant_cfg.t_max, 50.0))
        mse_f, per_f = _eval_task_mse(params, audit_cfg, task, "rk4")
        k_f = assemble_stiffness_matrix(params, plant_cfg)
        e_f = compute_eigenvalues(params, plant_cfg)
        m_f = gershgorin_margins(params, plant_cfg, train_cfg.k_star, mode=train_cfg.mode)
        history[-1] = EpochLog(
            epoch=history[-1].epoch,
            mse=mse_f,
            per_target_mse=per_f,
            k_matrix=k_f,
            eigenvalues=e_f,
            min_real_eig=float(np.min(np.real(e_f))),
            min_gershgorin_margin=float(np.min(m_f)),
            params=params.copy(),
            max_asym=float(np.max(np.abs(k_f - k_f.T))),
        )
    final_mse = history[-1].mse
    return TrainResult(
        params=params,
        final_mse=final_mse,
        history=history,
        mode=train_cfg.mode,
        method=f"local_contrastive({train_cfg.alpha_mode})",
        converged=bool(final_mse < 1e-3),
    )


def _assemble_active_batch(
    k_o: np.ndarray,
    k_p: np.ndarray,
    k_a: np.ndarray,
    k_pp: np.ndarray,
    k_aa: np.ndarray,
) -> np.ndarray:
    b, n = k_o.shape
    k_act = np.zeros((b, n, n), dtype=np.float64)
    idx = np.arange(n)
    k_act[:, idx, idx] = k_o
    i1 = np.arange(n - 1)
    k_act[:, i1, i1 + 1] = -(k_p - k_a)
    k_act[:, i1 + 1, i1] = -(k_p + k_a)
    if n >= 3 and k_pp.shape[1] == n - 2:
        i2 = np.arange(n - 2)
        k_act[:, i2, i2 + 2] = -(k_pp - k_aa)
        k_act[:, i2 + 2, i2] = -(k_pp + k_aa)
    return k_act


def train_local_contrastive_batch(
    target_set: dict[str, np.ndarray],
    phys_cfg: PhysicsConfig,
    train_cfg: TrainConfig,
    early_stop_mse: float = 1e-6,
) -> dict[str, np.ndarray]:
    """Vectorized batched alternating contrastive learning for Task C capacity sweeps.

    Runs all B trials simultaneously through solve_batch_equilibrium (exact linear
    solve when strictly stable & unsaturated, automatically routing saturated or
    unstable trials through batched nonlinear RK4).

    Args:
        target_set: Dict from make_task_c_dataset()[N_T].
    Returns:
        Dict with keys 'final_mse' (B,), 'mean_mse_curve' (E,), 'min_real_eig' (B,),
        'n_nonlinear_calls' (scalar), 'k_o', 'k_p', 'k_a', 'k_pp', 'k_aa'.
    """
    in_idx = target_set["input_idx"]   # (B, N_T, n_in)
    in_val = target_set["input_val"]   # (B, N_T, n_in)
    out_idx = target_set["output_idx"] # (B, N_T, n_out)
    out_val = target_set["output_val"] # (B, N_T, n_out)
    b, n_t, _ = in_idx.shape
    n = phys_cfg.n_units
    n_nn = n - 1
    n_nnn = max(0, n - 2)

    use_nr = mode_uses_nonreciprocal(train_cfg.mode)
    use_nnn = mode_uses_nnn(train_cfg.mode)
    gamma = train_cfg.gamma
    reg = (2.0 * gamma) if train_cfg.reg_weight is None else train_cfg.reg_weight
    w_clip = train_cfg.weight_clip

    k_o = np.full((b, n), train_cfg.k_o_init, dtype=np.float64)
    k_p = np.full((b, n_nn), train_cfg.k_p_init, dtype=np.float64)
    k_a = np.full((b, n_nn), train_cfg.k_a_init if use_nr else 0.0, dtype=np.float64)
    k_pp = np.full((b, n_nnn), train_cfg.k_pp_init if use_nnn else 0.0, dtype=np.float64)
    k_aa = np.full((b, n_nnn), train_cfg.k_aa_init if (use_nnn and use_nr) else 0.0, dtype=np.float64)

    mean_curve = np.zeros(train_cfg.n_epochs, dtype=np.float64)
    k_e_vec = phys_cfg.k_e_vector()
    tau_max_vec = phys_cfg.tau_max_vector()
    th_max = phys_cfg.theta_max
    diag_idx = np.arange(n)
    b_arange = np.arange(b)
    n_nl_total = 0

    # Group trials by identical clamped index patterns to enable pure batched linear algebra.
    # For random indices, we can still batch via masked augmented K or direct per-trial solve:
    # Augmented Dirichlet penalty / exact Schur-complement masking handles heterogeneous clamps in one call!
    def batch_solve_hetero(
        k_act_b: np.ndarray,
        cl_idx_b: np.ndarray,
        cl_val_b: np.ndarray,
    ) -> np.ndarray:
        nonlocal n_nl_total
        # Construct exact reduced linear system using identity-row replacement (zero fill, exact!)
        k_full = k_act_b.copy()
        k_full[:, diag_idx, diag_idx] += k_e_vec[None, :]
        # Check stability of full matrix cheaply via Gershgorin margin
        row_sum = np.sum(np.abs(k_full), axis=2) - np.abs(k_full[:, diag_idx, diag_idx])
        gersh_ok = np.min(k_full[:, diag_idx, diag_idx] - row_sum, axis=1) > 1e-3

        rhs = np.zeros((b, n), dtype=np.float64)
        # Replace clamped rows with e_i^T theta = val_i (exact Dirichlet BC!)
        m_cl = cl_idx_b.shape[1]
        for j in range(m_cl):
            ci = cl_idx_b[:, j]
            k_full[b_arange, ci, :] = 0.0
            k_full[b_arange, ci, ci] = 1.0
            rhs[b_arange, ci] = np.clip(cl_val_b[:, j], -th_max, th_max)

        # Solve all in one batched call; fallback to nonlinear RK4 for any unstable/saturated/bounded trial
        theta_b = np.linalg.solve(k_full, rhs[..., None])[..., 0]
        tau_cmd = -np.einsum("bij,bj->bi", k_act_b, theta_b)
        bad = (
            (~gersh_ok)
            | np.any(np.abs(tau_cmd) >= tau_max_vec[None, :] - 1e-9, axis=1)
            | np.any(np.abs(theta_b) >= th_max - 1e-9, axis=1)
            | (~np.all(np.isfinite(theta_b), axis=1))
        )
        if np.any(bad):
            # Re-verify eigenvalues before triggering RK4 (Gershgorin is conservative!)
            bad_idx = np.flatnonzero(bad)
            sat_or_bnd = (
                np.any(np.abs(tau_cmd[bad_idx]) >= tau_max_vec[None, :] - 1e-9, axis=1)
                | np.any(np.abs(theta_b[bad_idx]) >= th_max - 1e-9, axis=1)
                | (~np.all(np.isfinite(theta_b[bad_idx]), axis=1))
            )
            eig_needed = bad_idx[~sat_or_bnd]
            real_bad = list(bad_idx[sat_or_bnd])
            if eig_needed.size > 0:
                eigs_chk = np.linalg.eigvals(k_full[eig_needed])
                neg_mask = np.any(np.real(eigs_chk) <= 1e-4, axis=1)
                if np.any(neg_mask):
                    real_bad.extend(eig_needed[neg_mask].tolist())
            if real_bad:
                n_nl_total += len(real_bad)
                idx_arr = np.asarray(real_bad, dtype=np.int64)
                nb = idx_arr.size
                k_act_neg = -k_act_b[idx_arr]
                ci_nl = cl_idx_b[idx_arr]
                cv_nl = np.clip(cl_val_b[idx_arr], -th_max, th_max)
                nb_arange = np.arange(nb)
                cmask = np.zeros((nb, n), dtype=bool)
                cval_full = np.zeros((nb, n), dtype=np.float64)
                for j in range(ci_nl.shape[1]):
                    cmask[nb_arange, ci_nl[:, j]] = True
                    cval_full[nb_arange, ci_nl[:, j]] = cv_nl[:, j]
                th_nl = np.where(cmask, cval_full, 0.0)
                tm = tau_max_vec[None, :]
                db = phys_cfg.deadband_vector()[None, :]
                has_db = bool(np.any(db > 0.0))
                alpha_od = 0.12
                for _ in range(80):
                    tc = np.matmul(k_act_neg, th_nl[..., None])[..., 0]
                    if has_db:
                        tc = np.sign(tc) * np.maximum(0.0, np.abs(tc) - db)
                    t_sat = np.clip(tc, -tm, tm)
                    tn = np.where(cmask, 0.0, -k_e_vec[None, :] * th_nl + t_sat)
                    th_nl = np.where(cmask, cval_full, np.clip(th_nl + alpha_od * tn, -th_max, th_max))
                    if np.max(np.abs(tn)) < 1e-4:
                        break
                theta_b[idx_arr] = th_nl
        return theta_b

    active_mask = np.ones(b, dtype=bool)
    final_mse = np.zeros(b, dtype=np.float64)

    for ep in range(train_cfg.n_epochs):
        if not np.any(active_mask):
            mean_curve[ep:] = float(np.mean(final_mse))
            break

        for m in range(n_t):
            k_act_b = _assemble_active_batch(k_o, k_p, k_a, k_pp, k_aa)
            ii = in_idx[:, m, :]
            iv = in_val[:, m, :]
            oi = out_idx[:, m, :]
            ov = out_val[:, m, :]
            cl_i = np.concatenate([ii, oi], axis=1)
            cl_v = np.concatenate([iv, ov], axis=1)

            th_f = batch_solve_hetero(k_act_b, ii, iv)
            th_c = batch_solve_hetero(k_act_b, cl_i, cl_v)

            # Update only active trials (already converged trials freeze cleanly)
            act = active_mask[:, None]
            if not train_cfg.freeze_k_o:
                dk_o = -0.5 * gamma * (th_c ** 2 - th_f ** 2)
                if train_cfg.use_gershgorin_reg:
                    dk_o -= reg * (k_o - train_cfg.k_star)
                k_o = np.where(act, np.clip(k_o + dk_o, -w_clip, w_clip), k_o)

            diff_mag = np.abs(th_c - th_f)
            # NN bonds
            corr1 = th_c[:, :-1] * th_c[:, 1:] - th_f[:, :-1] * th_f[:, 1:]
            k_p = np.where(act, np.clip(k_p + gamma * corr1, -w_clip, w_clip), k_p)
            if use_nr:
                if train_cfg.alpha_mode == "cross_area":
                    area1 = th_f[:, :-1] * th_c[:, 1:] - th_c[:, :-1] * th_f[:, 1:]
                    k_a = np.where(act, np.clip(k_a + gamma * area1, -w_clip, w_clip), k_a)
                else:
                    dd1 = diff_mag[:, 1:] - diff_mag[:, :-1]
                    alpha1 = np.where(np.abs(dd1) > 1e-12, np.sign(dd1), 0.0)
                    k_a = np.where(act, np.clip(k_a + alpha1 * gamma * corr1, -w_clip, w_clip), k_a)

            # NNN bonds
            if use_nnn and n_nnn > 0:
                corr2 = th_c[:, :-2] * th_c[:, 2:] - th_f[:, :-2] * th_f[:, 2:]
                k_pp = np.where(act, np.clip(k_pp + gamma * corr2, -w_clip, w_clip), k_pp)
                if use_nr:
                    if train_cfg.alpha_mode == "cross_area":
                        area2 = th_f[:, :-2] * th_c[:, 2:] - th_c[:, :-2] * th_f[:, 2:]
                        k_aa = np.where(act, np.clip(k_aa + gamma * area2, -w_clip, w_clip), k_aa)
                    else:
                        dd2 = diff_mag[:, 2:] - diff_mag[:, :-2]
                        alpha2 = np.where(np.abs(dd2) > 1e-12, np.sign(dd2), 0.0)
                        k_aa = np.where(act, np.clip(k_aa + alpha2 * gamma * corr2, -w_clip, w_clip), k_aa)

        # Evaluate MSE across all targets after epoch
        k_act_b = _assemble_active_batch(k_o, k_p, k_a, k_pp, k_aa)
        mse_sum = np.zeros(b, dtype=np.float64)
        for m in range(n_t):
            th_eval = batch_solve_hetero(k_act_b, in_idx[:, m, :], in_val[:, m, :])
            pred = np.take_along_axis(th_eval, out_idx[:, m, :], axis=1)
            mse_sum += np.mean((pred - out_val[:, m, :]) ** 2, axis=1)
        final_mse = mse_sum / n_t
        mean_curve[ep] = float(np.mean(final_mse))
        if early_stop_mse > 0.0:
            active_mask = active_mask & (final_mse > early_stop_mse)

    k_full_fin = _assemble_active_batch(k_o, k_p, k_a, k_pp, k_aa)
    k_full_fin[:, diag_idx, diag_idx] += k_e_vec[None, :]
    eigs_fin = np.linalg.eigvals(k_full_fin)
    min_real = np.min(np.real(eigs_fin), axis=1)

    return {
        "final_mse": final_mse,
        "mean_mse_curve": mean_curve,
        "min_real_eig": min_real,
        "n_nonlinear_calls": np.array(n_nl_total, dtype=np.int64),
        "k_o": k_o,
        "k_p": k_p,
        "k_a": k_a,
        "k_pp": k_pp,
        "k_aa": k_aa,
    }


def train_centralized_oracle_scipy(
    task: TaskSpec,
    phys_cfg: PhysicsConfig,
    mode: WiringMode = "a",
    lambda_stab: float = 0.05,
    k_star: float | None = None,
    weight_clip: float = 2.5,
    maxiter: int = 300,
    init_params: NetworkParams | None = None,
    seed: int = 0,
    use_nonlinear_eval: bool = False,
) -> TrainResult:
    """Centralized omniscient baseline via scipy L-BFGS-B minimizing MSE + lambda_stab * R(K)."""
    n = phys_cfg.n_units
    k_s = task.k_star if k_star is None else k_star
    if init_params is None:
        p0 = make_initial_params(n, k_o_init=k_s, k_p_init=0.05, mode=mode)
    else:
        p0 = init_params.copy()
        p0.zero_inactive(mode)
    w0 = p0.pack(mode)
    bounds = [(-weight_clip, weight_clip)] * w0.size
    rng = np.random.default_rng(seed)

    def objective(w_vec: np.ndarray) -> float:
        p = NetworkParams.unpack(w_vec, n, mode)
        k_mat = assemble_stiffness_matrix(p, phys_cfg)
        eigs = np.linalg.eigvals(k_mat)
        min_re = float(np.min(np.real(eigs)))

        loss = 0.0
        for tgt in task.targets:
            if use_nonlinear_eval:
                res = solve_forward(
                    p, phys_cfg, clamped_idx=tgt.input_idx, clamped_val=tgt.input_val, solver="auto"
                )
                pred = res.theta[tgt.output_idx]
            else:
                if task.stability == "monostable" and min_re <= 1e-3:
                    return 1e3 + float(np.sum(np.maximum(0.0, 0.05 - np.real(eigs)) ** 2)) * 100.0
                k_mod = k_mat.copy()
                rhs = np.zeros(n, dtype=np.float64)
                for ii, iv in zip(tgt.input_idx, tgt.input_val):
                    k_mod[ii, :] = 0.0
                    k_mod[ii, ii] = 1.0
                    rhs[ii] = iv
                try:
                    th = np.linalg.solve(k_mod, rhs)
                except np.linalg.LinAlgError:
                    return 1e6
                pred = th[tgt.output_idx]
                tau_cmd = -(assemble_active_matrix(p) @ th)
                if np.any(np.abs(tau_cmd) > phys_cfg.tau_max_vector()) or np.any(np.abs(th) > phys_cfg.theta_max):
                    pred = np.clip(pred, -phys_cfg.theta_max, phys_cfg.theta_max)
            loss += float(np.sum((pred - tgt.output_val) ** 2))

        reg = float(np.sum((p.k_o - k_s) ** 2))
        if task.stability == "monostable":
            # Penalize eigenvalues approaching or crossing zero
            reg += float(np.sum(np.maximum(0.0, 0.05 - np.real(eigs)) ** 2)) * 20.0
        else:
            # Encourage at least one negative real eigenvalue
            reg += float(max(0.0, min_re + 0.05) ** 2) * 20.0
        return loss + lambda_stab * reg

    # Multi-start (initial + small random perturbation) picks best global solution
    best_opt = None
    starts = [w0, np.clip(w0 + rng.normal(0.0, 0.05, size=w0.size), -weight_clip, weight_clip)]
    for s_vec in starts:
        opt = minimize(
            objective,
            s_vec,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": maxiter, "ftol": 1e-12},
        )
        if best_opt is None or opt.fun < best_opt.fun:
            best_opt = opt

    p_best = NetworkParams.unpack(best_opt.x, n, mode)
    final_mse, per_mse = _eval_task_mse(p_best, phys_cfg, task, "auto")
    k_fin = assemble_stiffness_matrix(p_best, phys_cfg)
    e_fin = compute_eigenvalues(p_best, phys_cfg)
    m_fin = gershgorin_margins(p_best, phys_cfg, k_s, mode=mode)
    log = EpochLog(
        epoch=int(best_opt.nit),
        mse=final_mse,
        per_target_mse=per_mse,
        k_matrix=k_fin,
        eigenvalues=e_fin,
        min_real_eig=float(np.min(np.real(e_fin))),
        min_gershgorin_margin=float(np.min(m_fin)),
        params=p_best.copy(),
        max_asym=float(np.max(np.abs(k_fin - k_fin.T))),
    )
    return TrainResult(
        params=p_best,
        final_mse=final_mse,
        history=[log],
        mode=mode,
        method="centralized_oracle_scipy",
        converged=bool(final_mse < 1e-3),
    )


def train_centralized_oracle_torch(
    task: TaskSpec,
    phys_cfg: PhysicsConfig,
    mode: WiringMode = "a",
    lambda_stab: float = 0.02,
    k_star: float | None = None,
    n_steps: int = 800,
    lr: float = 0.05,
    weight_clip: float = 2.5,
) -> TrainResult:
    """Centralized omniscient baseline using PyTorch autodiff through equilibrium solve."""
    import torch

    n = phys_cfg.n_units
    n_nn = n - 1
    n_nnn = max(0, n - 2)
    k_s = task.k_star if k_star is None else k_star
    k_e_t = torch.tensor(phys_cfg.k_e_vector(), dtype=torch.float64)
    use_nr = mode_uses_nonreciprocal(mode)
    use_nnn = mode_uses_nnn(mode)

    k_o = torch.full((n,), k_s, dtype=torch.float64, requires_grad=True)
    k_p = torch.full((n_nn,), 0.05, dtype=torch.float64, requires_grad=True)
    opt_params = [k_o, k_p]
    if use_nr:
        k_a = torch.zeros((n_nn,), dtype=torch.float64, requires_grad=True)
        opt_params.append(k_a)
    else:
        k_a = torch.zeros((n_nn,), dtype=torch.float64)
    if use_nnn and n_nnn > 0:
        k_pp = torch.zeros((n_nnn,), dtype=torch.float64, requires_grad=True)
        opt_params.append(k_pp)
        if use_nr:
            k_aa = torch.zeros((n_nnn,), dtype=torch.float64, requires_grad=True)
            opt_params.append(k_aa)
        else:
            k_aa = torch.zeros((n_nnn,), dtype=torch.float64)
    else:
        k_pp = torch.zeros((n_nnn,), dtype=torch.float64)
        k_aa = torch.zeros((n_nnn,), dtype=torch.float64)

    optimizer = torch.optim.Adam(opt_params, lr=lr)

    def build_k() -> torch.Tensor:
        k_mat = torch.diag(k_e_t + k_o)
        for i in range(n_nn):
            k_mat[i, i + 1] = -(k_p[i] - k_a[i])
            k_mat[i + 1, i] = -(k_p[i] + k_a[i])
        if use_nnn and n_nnn > 0:
            for i in range(n_nnn):
                k_mat[i, i + 2] = -(k_pp[i] - k_aa[i])
                k_mat[i + 2, i] = -(k_pp[i] + k_aa[i])
        return k_mat

    for _ in range(n_steps):
        optimizer.zero_grad()
        k_mat = build_k()
        loss = torch.zeros((), dtype=torch.float64)
        for tgt in task.targets:
            ci = tgt.input_idx
            oi = tgt.output_idx
            free_mask = np.ones(n, dtype=bool)
            free_mask[ci] = False
            fi = np.flatnonzero(free_mask)
            k_ff = k_mat[np.ix_(fi, fi)]
            k_fc = k_mat[np.ix_(fi, ci)]
            iv = torch.tensor(tgt.input_val, dtype=torch.float64)
            rhs = -(k_fc @ iv)
            th_f = torch.linalg.solve(k_ff, rhs)
            pos_map = {int(u): idx for idx, u in enumerate(fi)}
            pred = torch.stack([th_f[pos_map[int(u)]] for u in oi])
            ov = torch.tensor(tgt.output_val, dtype=torch.float64)
            loss = loss + torch.sum((pred - ov) ** 2)

        reg = torch.sum((k_o - k_s) ** 2)
        eigs_re = torch.linalg.eigvals(k_mat).real
        if task.stability == "monostable":
            reg = reg + 20.0 * torch.sum(torch.relu(0.05 - eigs_re) ** 2)
        else:
            reg = reg + 20.0 * (torch.relu(torch.min(eigs_re) + 0.05) ** 2)
        total = loss + lambda_stab * reg
        total.backward()
        optimizer.step()
        with torch.no_grad():
            for p_t in opt_params:
                p_t.clamp_(-weight_clip, weight_clip)

    p_best = NetworkParams(
        k_o=k_o.detach().numpy(),
        k_p=k_p.detach().numpy(),
        k_a=k_a.detach().numpy(),
        k_pp=k_pp.detach().numpy(),
        k_aa=k_aa.detach().numpy(),
    )
    final_mse, per_mse = _eval_task_mse(p_best, phys_cfg, task, "auto")
    k_fin = assemble_stiffness_matrix(p_best, phys_cfg)
    e_fin = compute_eigenvalues(p_best, phys_cfg)
    m_fin = gershgorin_margins(p_best, phys_cfg, k_s, mode=mode)
    return TrainResult(
        params=p_best,
        final_mse=final_mse,
        history=[
            EpochLog(
                epoch=n_steps,
                mse=final_mse,
                per_target_mse=per_mse,
                k_matrix=k_fin,
                eigenvalues=e_fin,
                min_real_eig=float(np.min(np.real(e_fin))),
                min_gershgorin_margin=float(np.min(m_fin)),
                params=p_best.copy(),
                max_asym=float(np.max(np.abs(k_fin - k_fin.T))),
            )
        ],
        mode=mode,
        method="centralized_oracle_torch",
        converged=bool(final_mse < 1e-3),
    )
