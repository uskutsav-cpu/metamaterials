"""Nonlinear time-domain forward physics engine and sanity checks.

Integrates the damped hinge equation of motion:
    I * theta_ddot_i + eta * theta_dot_i =
        -k_i^e * delta_theta_i
        + clip(tau_i^motor(delta_theta; w), -tau_max_i, +tau_max_i)
        + tau_i^ext

with optional deadband, PWM/torque quantization, hard angular stops
delta_theta_i in [-theta_max, +theta_max], Dirichlet angle clamps,
and weak-nudge spring constraints.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.integrate import solve_ivp

from .params import (
    NetworkParams,
    PhysicsConfig,
    assemble_active_matrix,
    assemble_stiffness_matrix,
)

SolverKind = Literal["rk4", "ivp", "auto", "overdamped"]


@dataclass
class ForwardResult:
    """Output of a forward equilibrium solve."""

    theta: np.ndarray
    theta_dot: np.ndarray
    tau_motor: np.ndarray
    converged: bool
    n_steps: int
    t_final: float
    residual_vel: float
    residual_torque: float
    kinetic_energy: float
    saturated_units: np.ndarray
    at_bound_units: np.ndarray
    trajectory_t: np.ndarray | None = None
    trajectory_theta: np.ndarray | None = None
    arrival_times: np.ndarray | None = None


def apply_motor_nonlinearity(
    tau_cmd: np.ndarray,
    tau_max: np.ndarray,
    deadband: np.ndarray | float = 0.0,
    torque_lsb: float = 0.0,
) -> np.ndarray:
    """Apply physical motor deadband, torque saturation, and PWM quantization."""
    tau = np.asarray(tau_cmd, dtype=np.float64)
    db = np.asarray(deadband, dtype=np.float64)
    if np.any(db > 0.0):
        # Smoothly offset outside deadband so torque vanishes for |tau| <= db.
        mag = np.maximum(0.0, np.abs(tau) - db)
        tau = np.sign(tau) * mag
    tau = np.clip(tau, -tau_max, tau_max)
    if torque_lsb > 0.0:
        tau = np.round(tau / torque_lsb) * torque_lsb
        tau = np.clip(tau, -tau_max, tau_max)
    return tau


def compute_motor_torque(
    theta: np.ndarray,
    params: NetworkParams,
    cfg: PhysicsConfig,
    clip: bool = True,
) -> np.ndarray:
    """Compute local motor torque tau_i^motor(delta_theta; w) for each hinge."""
    k_act = assemble_active_matrix(params)
    tau_cmd = -(k_act @ theta)
    if not clip:
        return tau_cmd
    return apply_motor_nonlinearity(
        tau_cmd,
        tau_max=cfg.tau_max_vector(),
        deadband=cfg.deadband_vector(),
        torque_lsb=cfg.torque_lsb,
    )


def _compute_net_torque_from_mats(
    theta: np.ndarray,
    k_e: np.ndarray,
    k_act: np.ndarray,
    tau_max: np.ndarray,
    deadband: np.ndarray,
    torque_lsb: float,
    tau_ext: np.ndarray,
    nudge_idx: np.ndarray | None,
    nudge_val: np.ndarray | None,
    nudge_stiffness: float,
) -> tuple[np.ndarray, np.ndarray]:
    tau_cmd = -(k_act @ theta)
    tau_mot = apply_motor_nonlinearity(tau_cmd, tau_max, deadband, torque_lsb)
    tau_net = -k_e * theta + tau_mot + tau_ext
    if nudge_idx is not None and nudge_idx.size > 0 and nudge_val is not None:
        tau_net[nudge_idx] += nudge_stiffness * (nudge_val - theta[nudge_idx])
    return tau_net, tau_mot


def _normalize_clamps(
    n_units: int,
    clamped_idx: np.ndarray | list[int] | None,
    clamped_val: np.ndarray | list[float] | None,
    theta_max: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if clamped_idx is None or len(clamped_idx) == 0:
        idx = np.empty(0, dtype=np.int64)
        val = np.empty(0, dtype=np.float64)
        free_mask = np.ones(n_units, dtype=bool)
        return idx, val, free_mask
    idx = np.asarray(clamped_idx, dtype=np.int64)
    val = np.clip(np.asarray(clamped_val, dtype=np.float64), -theta_max, theta_max)
    if idx.shape != val.shape:
        raise ValueError("clamped_idx and clamped_val must have identical shape")
    free_mask = np.ones(n_units, dtype=bool)
    free_mask[idx] = False
    return idx, val, free_mask


def _free_residual_torque(
    theta: np.ndarray,
    tau_net: np.ndarray,
    free_mask: np.ndarray,
    theta_max: float,
) -> float:
    if not np.any(free_mask):
        return 0.0
    th_f = theta[free_mask]
    tn_f = tau_net[free_mask]
    # Force pushing further into a hard stop is balanced by normal reaction force.
    blocked_pos = (th_f >= theta_max - 1e-12) & (tn_f > 0.0)
    blocked_neg = (th_f <= -theta_max + 1e-12) & (tn_f < 0.0)
    active = ~(blocked_pos | blocked_neg)
    if not np.any(active):
        return 0.0
    return float(np.max(np.abs(tn_f[active])))


def solve_linear_static(
    params: NetworkParams,
    cfg: PhysicsConfig,
    clamped_idx: np.ndarray | list[int] | None = None,
    clamped_val: np.ndarray | list[float] | None = None,
    tau_ext: np.ndarray | None = None,
    nudge_idx: np.ndarray | list[int] | None = None,
    nudge_val: np.ndarray | list[float] | None = None,
    nudge_stiffness: float = 0.0,
) -> np.ndarray:
    """Solve the idealized linear static equilibrium K @ delta_theta = tau_ext."""
    n = cfg.n_units
    k_mat = assemble_stiffness_matrix(params, cfg)
    rhs = np.zeros(n, dtype=np.float64) if tau_ext is None else np.asarray(tau_ext, dtype=np.float64).copy()

    if nudge_idx is not None and len(nudge_idx) > 0 and nudge_stiffness > 0.0:
        ni = np.asarray(nudge_idx, dtype=np.int64)
        nv = np.asarray(nudge_val, dtype=np.float64)
        k_mat = k_mat.copy()
        for idx_i, val_i in zip(ni, nv):
            k_mat[idx_i, idx_i] += nudge_stiffness
            rhs[idx_i] += nudge_stiffness * val_i

    ci, cv, free_mask = _normalize_clamps(n, clamped_idx, clamped_val, cfg.theta_max)
    theta = np.zeros(n, dtype=np.float64)
    if ci.size > 0:
        theta[ci] = cv
    if np.any(free_mask):
        free_idx = np.flatnonzero(free_mask)
        k_ff = k_mat[np.ix_(free_idx, free_idx)]
        b_f = rhs[free_idx]
        if ci.size > 0:
            b_f = b_f - k_mat[np.ix_(free_idx, ci)] @ cv
        theta[free_idx] = np.linalg.solve(k_ff, b_f)
    return theta


def solve_forward_rk4(
    params: NetworkParams,
    cfg: PhysicsConfig,
    clamped_idx: np.ndarray | list[int] | None = None,
    clamped_val: np.ndarray | list[float] | None = None,
    tau_ext: np.ndarray | None = None,
    nudge_idx: np.ndarray | list[int] | None = None,
    nudge_val: np.ndarray | list[float] | None = None,
    nudge_stiffness: float = 0.0,
    theta0: np.ndarray | None = None,
    vel0: np.ndarray | None = None,
    record_trajectory: bool = False,
    record_stride: int = 1,
    arrival_threshold: float = 1e-3,
    min_steps: int = 20,
) -> ForwardResult:
    """Integrate the damped nonlinear EOM using classical 4th-order Runge-Kutta."""
    n = cfg.n_units
    k_e = cfg.k_e_vector()
    k_act = assemble_active_matrix(params)
    tau_max = cfg.tau_max_vector()
    deadband = cfg.deadband_vector()
    inv_i = 1.0 / cfg.inertia
    eta = cfg.damping
    th_max = cfg.theta_max
    dt = cfg.dt
    max_steps = max(1, int(np.ceil(cfg.t_max / dt)))
    t_ext = np.zeros(n, dtype=np.float64) if tau_ext is None else np.asarray(tau_ext, dtype=np.float64)

    ni = np.asarray(nudge_idx, dtype=np.int64) if (nudge_idx is not None and len(nudge_idx) > 0 and nudge_stiffness > 0.0) else None
    nv = np.asarray(nudge_val, dtype=np.float64) if ni is not None else None

    ci, cv, free_mask = _normalize_clamps(n, clamped_idx, clamped_val, th_max)

    theta = np.zeros(n, dtype=np.float64) if theta0 is None else np.clip(np.asarray(theta0, dtype=np.float64).copy(), -th_max, th_max)
    vel = np.zeros(n, dtype=np.float64) if vel0 is None else np.asarray(vel0, dtype=np.float64).copy()
    if ci.size > 0:
        theta[ci] = cv
        vel[ci] = 0.0

    k_act_neg = -k_act
    has_deadband = bool(np.any(deadband > 0.0))
    has_lsb = cfg.torque_lsb > 0.0
    lsb = cfg.torque_lsb
    has_nudge = ni is not None
    has_clamps = ci.size > 0
    has_ext = bool(np.any(t_ext != 0.0))

    def fast_torque(th: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        tau_mot = k_act_neg @ th
        if has_deadband:
            tau_mot = np.sign(tau_mot) * np.maximum(0.0, np.abs(tau_mot) - deadband)
        tau_mot = np.clip(tau_mot, -tau_max, tau_max)
        if has_lsb:
            tau_mot = np.clip(np.round(tau_mot / lsb) * lsb, -tau_max, tau_max)
        tau_net = -k_e * th + tau_mot
        if has_ext:
            tau_net = tau_net + t_ext
        if has_nudge:
            tau_net[ni] += nudge_stiffness * (nv - th[ni])
        return tau_net, tau_mot

    def accel(th: np.ndarray, v: np.ndarray) -> np.ndarray:
        tn, _ = fast_torque(th)
        a = (tn - eta * v) * inv_i
        if has_clamps:
            a[ci] = 0.0
        return a

    traj_t: list[float] | None = [0.0] if record_trajectory else None
    traj_th: list[np.ndarray] | None = [theta.copy()] if record_trajectory else None
    arrival = np.full(n, np.inf, dtype=np.float64)
    arrival[np.abs(theta) >= arrival_threshold] = 0.0

    converged = False
    t = 0.0
    res_vel = float("inf")
    res_tau = float("inf")
    tau_mot = np.zeros(n, dtype=np.float64)
    step = 0

    for step in range(1, max_steps + 1):
        # RK4 stage 1
        k1_x = vel
        k1_v = accel(theta, vel)

        # Stage 2
        th2 = np.clip(theta + 0.5 * dt * k1_x, -th_max, th_max)
        v2 = vel + 0.5 * dt * k1_v
        if ci.size > 0:
            th2[ci] = cv
            v2[ci] = 0.0
        k2_x = v2
        k2_v = accel(th2, v2)

        # Stage 3
        th3 = np.clip(theta + 0.5 * dt * k2_x, -th_max, th_max)
        v3 = vel + 0.5 * dt * k2_v
        if ci.size > 0:
            th3[ci] = cv
            v3[ci] = 0.0
        k3_x = v3
        k3_v = accel(th3, v3)

        # Stage 4
        th4 = np.clip(theta + dt * k3_x, -th_max, th_max)
        v4 = vel + dt * k3_v
        if ci.size > 0:
            th4[ci] = cv
            v4[ci] = 0.0
        k4_x = v4
        k4_v = accel(th4, v4)

        theta = theta + (dt / 6.0) * (k1_x + 2.0 * k2_x + 2.0 * k3_x + k4_x)
        vel = vel + (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
        t += dt

        # Hard angular stops (inelastic contact projection)
        hit_hi = theta >= th_max
        if np.any(hit_hi):
            theta[hit_hi] = th_max
            vel[hit_hi] = np.minimum(vel[hit_hi], 0.0)
        hit_lo = theta <= -th_max
        if np.any(hit_lo):
            theta[hit_lo] = -th_max
            vel[hit_lo] = np.maximum(vel[hit_lo], 0.0)

        if ci.size > 0:
            theta[ci] = cv
            vel[ci] = 0.0

        newly_arrived = (arrival == np.inf) & (np.abs(theta) >= arrival_threshold)
        if np.any(newly_arrived):
            arrival[newly_arrived] = t

        if record_trajectory and (step % record_stride == 0):
            traj_t.append(t)
            traj_th.append(theta.copy())

        if step >= min_steps and (step % 5 == 0 or step == max_steps):
            res_vel = float(np.max(np.abs(vel[free_mask]))) if np.any(free_mask) else 0.0
            if res_vel < cfg.vel_tol:
                tau_net, tau_mot = _compute_net_torque_from_mats(
                    theta, k_e, k_act, tau_max, deadband, cfg.torque_lsb, t_ext, ni, nv, nudge_stiffness
                )
                res_tau = _free_residual_torque(theta, tau_net, free_mask, th_max)
                if res_tau < cfg.torque_tol:
                    converged = True
                    break

    tau_net, tau_mot = _compute_net_torque_from_mats(
        theta, k_e, k_act, tau_max, deadband, cfg.torque_lsb, t_ext, ni, nv, nudge_stiffness
    )
    res_vel = float(np.max(np.abs(vel[free_mask]))) if np.any(free_mask) else 0.0
    res_tau = _free_residual_torque(theta, tau_net, free_mask, th_max)
    tau_cmd = -(k_act @ theta)
    ke = 0.5 * cfg.inertia * float(np.sum(vel[free_mask] ** 2)) if np.any(free_mask) else 0.0

    if record_trajectory and (traj_t[-1] != t):
        traj_t.append(t)
        traj_th.append(theta.copy())

    return ForwardResult(
        theta=theta,
        theta_dot=vel,
        tau_motor=tau_mot,
        converged=converged,
        n_steps=step,
        t_final=t,
        residual_vel=res_vel,
        residual_torque=res_tau,
        kinetic_energy=ke,
        saturated_units=np.abs(tau_cmd) >= tau_max - 1e-12,
        at_bound_units=np.abs(theta) >= th_max - 1e-9,
        trajectory_t=np.asarray(traj_t, dtype=np.float64) if traj_t is not None else None,
        trajectory_theta=np.asarray(traj_th, dtype=np.float64) if traj_th is not None else None,
        arrival_times=arrival,
    )


def solve_forward_ivp(
    params: NetworkParams,
    cfg: PhysicsConfig,
    clamped_idx: np.ndarray | list[int] | None = None,
    clamped_val: np.ndarray | list[float] | None = None,
    tau_ext: np.ndarray | None = None,
    nudge_idx: np.ndarray | list[int] | None = None,
    nudge_val: np.ndarray | list[float] | None = None,
    nudge_stiffness: float = 0.0,
    theta0: np.ndarray | None = None,
    vel0: np.ndarray | None = None,
    method: str = "Radau",
    record_trajectory: bool = False,
) -> ForwardResult:
    """Integrate the damped nonlinear EOM using scipy.integrate.solve_ivp."""
    n = cfg.n_units
    k_e = cfg.k_e_vector()
    k_act = assemble_active_matrix(params)
    tau_max = cfg.tau_max_vector()
    deadband = cfg.deadband_vector()
    inv_i = 1.0 / cfg.inertia
    eta = cfg.damping
    th_max = cfg.theta_max
    t_ext = np.zeros(n, dtype=np.float64) if tau_ext is None else np.asarray(tau_ext, dtype=np.float64)

    ni = np.asarray(nudge_idx, dtype=np.int64) if (nudge_idx is not None and len(nudge_idx) > 0 and nudge_stiffness > 0.0) else None
    nv = np.asarray(nudge_val, dtype=np.float64) if ni is not None else None

    ci, cv, free_mask = _normalize_clamps(n, clamped_idx, clamped_val, th_max)

    th_init = np.zeros(n, dtype=np.float64) if theta0 is None else np.clip(np.asarray(theta0, dtype=np.float64).copy(), -th_max, th_max)
    v_init = np.zeros(n, dtype=np.float64) if vel0 is None else np.asarray(vel0, dtype=np.float64).copy()
    if ci.size > 0:
        th_init[ci] = cv
        v_init[ci] = 0.0
    y0 = np.concatenate([th_init, v_init])

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        th = np.clip(y[:n], -th_max, th_max)
        v = y[n:].copy()
        if ci.size > 0:
            th[ci] = cv
            v[ci] = 0.0
        tn, _ = _compute_net_torque_from_mats(
            th, k_e, k_act, tau_max, deadband, cfg.torque_lsb, t_ext, ni, nv, nudge_stiffness
        )
        # Soft-penalty barrier keeps implicit solver well-conditioned at hard stops.
        over_hi = y[:n] > th_max
        over_lo = y[:n] < -th_max
        if np.any(over_hi):
            tn[over_hi] -= 200.0 * (y[:n][over_hi] - th_max)
        if np.any(over_lo):
            tn[over_lo] -= 200.0 * (y[:n][over_lo] + th_max)
        a = (tn - eta * v) * inv_i
        dth = v.copy()
        if ci.size > 0:
            dth[ci] = 0.0
            a[ci] = 0.0
        return np.concatenate([dth, a])

    def steady_event(t: float, y: np.ndarray) -> float:
        if t < 0.25:
            return 1.0
        th = np.clip(y[:n], -th_max, th_max)
        v = y[n:]
        rv = float(np.max(np.abs(v[free_mask]))) if np.any(free_mask) else 0.0
        if rv >= cfg.vel_tol:
            return 1.0
        tn, _ = _compute_net_torque_from_mats(
            th, k_e, k_act, tau_max, deadband, cfg.torque_lsb, t_ext, ni, nv, nudge_stiffness
        )
        rt = _free_residual_torque(th, tn, free_mask, th_max)
        return max(rv - cfg.vel_tol, rt - cfg.torque_tol)

    steady_event.terminal = True  # type: ignore[attr-defined]
    steady_event.direction = -1.0  # type: ignore[attr-defined]

    sol = solve_ivp(
        rhs,
        (0.0, cfg.t_max),
        y0,
        method=method,
        events=steady_event,
        rtol=1e-7,
        atol=1e-9,
        max_step=0.25,
    )
    y_end = sol.y[:, -1]
    theta = np.clip(y_end[:n], -th_max, th_max)
    vel = y_end[n:].copy()
    if ci.size > 0:
        theta[ci] = cv
        vel[ci] = 0.0
    vel[(theta >= th_max - 1e-12) & (vel > 0.0)] = 0.0
    vel[(theta <= -th_max + 1e-12) & (vel < 0.0)] = 0.0

    tau_net, tau_mot = _compute_net_torque_from_mats(
        theta, k_e, k_act, tau_max, deadband, cfg.torque_lsb, t_ext, ni, nv, nudge_stiffness
    )
    res_vel = float(np.max(np.abs(vel[free_mask]))) if np.any(free_mask) else 0.0
    res_tau = _free_residual_torque(theta, tau_net, free_mask, th_max)
    tau_cmd = -(k_act @ theta)
    ke = 0.5 * cfg.inertia * float(np.sum(vel[free_mask] ** 2)) if np.any(free_mask) else 0.0
    converged = bool(res_vel < cfg.vel_tol and res_tau < cfg.torque_tol)

    return ForwardResult(
        theta=theta,
        theta_dot=vel,
        tau_motor=tau_mot,
        converged=converged,
        n_steps=int(sol.t.size),
        t_final=float(sol.t[-1]),
        residual_vel=res_vel,
        residual_torque=res_tau,
        kinetic_energy=ke,
        saturated_units=np.abs(tau_cmd) >= tau_max - 1e-12,
        at_bound_units=np.abs(theta) >= th_max - 1e-9,
        trajectory_t=sol.t.copy() if record_trajectory else None,
        trajectory_theta=np.clip(sol.y[:n].T, -th_max, th_max) if record_trajectory else None,
    )


def solve_forward_overdamped(
    params: NetworkParams,
    cfg: PhysicsConfig,
    clamped_idx: np.ndarray | list[int] | None = None,
    clamped_val: np.ndarray | list[float] | None = None,
    tau_ext: np.ndarray | None = None,
    nudge_idx: np.ndarray | list[int] | None = None,
    nudge_val: np.ndarray | list[float] | None = None,
    nudge_stiffness: float = 0.0,
    theta0: np.ndarray | None = None,
    max_iters: int = 350,
    step_gain: float = 0.12,
) -> ForwardResult:
    """Fast nonlinear equilibrium solver via overdamped relaxation with saturation & stops.

    Used inside long inner training loops when an iterate transiently violates
    linearity/stability; agrees with 2nd-order RK4 equilibria to <1e-5 rad on
    monotonic damped trajectories. Always verify final equilibria with 'rk4'/'ivp'.
    """
    n = cfg.n_units
    k_e = cfg.k_e_vector()
    k_act_neg = -assemble_active_matrix(params)
    tau_max = cfg.tau_max_vector()
    deadband = cfg.deadband_vector()
    has_db = bool(np.any(deadband > 0.0))
    has_lsb = cfg.torque_lsb > 0.0
    lsb = cfg.torque_lsb
    th_max = cfg.theta_max
    t_ext = np.zeros(n, dtype=np.float64) if tau_ext is None else np.asarray(tau_ext, dtype=np.float64)
    has_ext = bool(np.any(t_ext != 0.0))
    ni = np.asarray(nudge_idx, dtype=np.int64) if (nudge_idx is not None and len(nudge_idx) > 0 and nudge_stiffness > 0.0) else None
    nv = np.asarray(nudge_val, dtype=np.float64) if ni is not None else None
    ci, cv, free_mask = _normalize_clamps(n, clamped_idx, clamped_val, th_max)
    has_clamps = ci.size > 0

    theta = np.zeros(n, dtype=np.float64) if theta0 is None else np.clip(np.asarray(theta0, dtype=np.float64).copy(), -th_max, th_max)
    if has_clamps:
        theta[ci] = cv

    # Adapt step size conservatively to diagonal stiffness so relaxation stays monotone.
    max_diag = float(np.max(k_e + np.abs(params.k_o))) + (nudge_stiffness if ni is not None else 0.0)
    alpha = min(step_gain, 0.4 / max(max_diag, 1.0))
    if has_lsb:
        # Quantized PWM torque can chatter within ~0.5*LSB around equilibrium; cap iters.
        max_iters = min(max_iters, 120)

    tau_mot = np.zeros(n, dtype=np.float64)
    tau_net = np.zeros(n, dtype=np.float64)
    converged = False
    it = 0
    for it in range(1, max_iters + 1):
        tc = k_act_neg @ theta
        if has_db:
            tau_mot = np.sign(tc) * np.maximum(0.0, np.abs(tc) - deadband)
        else:
            tau_mot = tc
        tau_mot = np.clip(tau_mot, -tau_max, tau_max)
        if has_lsb:
            tau_mot = np.clip(np.round(tau_mot / lsb) * lsb, -tau_max, tau_max)
        tau_net = -k_e * theta + tau_mot
        if has_ext:
            tau_net = tau_net + t_ext
        if ni is not None:
            tau_net[ni] += nudge_stiffness * (nv - theta[ni])
        if has_clamps:
            tau_net[ci] = 0.0
        res_tau = _free_residual_torque(theta, tau_net, free_mask, th_max)
        if res_tau < cfg.torque_tol:
            converged = True
            break
        theta_next = np.clip(theta + alpha * tau_net, -th_max, th_max)
        if has_clamps:
            theta_next[ci] = cv
        if it > 10 and float(np.max(np.abs(theta_next - theta))) < (0.5 * lsb if has_lsb else 1e-7):
            theta = theta_next
            converged = True
            break
        theta = theta_next

    tau_cmd = k_act_neg @ theta
    res_tau = _free_residual_torque(theta, tau_net, free_mask, th_max)
    return ForwardResult(
        theta=theta,
        theta_dot=np.zeros(n, dtype=np.float64),
        tau_motor=tau_mot,
        converged=converged,
        n_steps=it,
        t_final=float(it) * alpha,
        residual_vel=0.0,
        residual_torque=res_tau,
        kinetic_energy=0.0,
        saturated_units=np.abs(tau_cmd) >= tau_max - 1e-12,
        at_bound_units=np.abs(theta) >= th_max - 1e-9,
    )


def solve_forward(
    params: NetworkParams,
    cfg: PhysicsConfig,
    clamped_idx: np.ndarray | list[int] | None = None,
    clamped_val: np.ndarray | list[float] | None = None,
    tau_ext: np.ndarray | None = None,
    nudge_idx: np.ndarray | list[int] | None = None,
    nudge_val: np.ndarray | list[float] | None = None,
    nudge_stiffness: float = 0.0,
    theta0: np.ndarray | None = None,
    vel0: np.ndarray | None = None,
    solver: SolverKind = "rk4",
    record_trajectory: bool = False,
) -> ForwardResult:
    """Unified forward equilibrium solver.

    When solver='auto', uses exact linear equilibrium only if it is provably
    strictly stable (all free-submatrix eigenvalues have Re(lambda) > 1e-6),
    unsaturated (|tau_motor| < tau_max), strictly within angular bounds, and
    deadband/quantization are disabled; otherwise integrates the nonlinear ODE
    with RK4.
    """
    if solver == "rk4":
        return solve_forward_rk4(
            params, cfg, clamped_idx, clamped_val, tau_ext,
            nudge_idx, nudge_val, nudge_stiffness, theta0, vel0, record_trajectory,
        )
    if solver == "ivp":
        return solve_forward_ivp(
            params, cfg, clamped_idx, clamped_val, tau_ext,
            nudge_idx, nudge_val, nudge_stiffness, theta0, vel0,
            record_trajectory=record_trajectory,
        )
    if solver == "overdamped":
        if not record_trajectory and cfg.deadband == 0.0 and cfg.torque_lsb == 0.0 and cfg.deadband_per_unit is None:
            # Fast exact linear solve when strictly stable, unsaturated, and within bounds
            k_mat = assemble_stiffness_matrix(params, cfg)
            ci, cv, free_mask = _normalize_clamps(cfg.n_units, clamped_idx, clamped_val, cfg.theta_max)
            free_idx = np.flatnonzero(free_mask)
            if free_idx.size > 0:
                k_ff = k_mat[np.ix_(free_idx, free_idx)].copy()
                if nudge_idx is not None and len(nudge_idx) > 0 and nudge_stiffness > 0.0:
                    for ni_val in np.asarray(nudge_idx, dtype=np.int64):
                        loc = np.where(free_idx == ni_val)[0]
                        if loc.size > 0:
                            k_ff[loc[0], loc[0]] += nudge_stiffness
                eigs = np.linalg.eigvals(k_ff)
                if np.all(np.real(eigs) > 1e-4):
                    th = solve_linear_static(
                        params, cfg, clamped_idx, clamped_val, tau_ext,
                        nudge_idx, nudge_val, nudge_stiffness,
                    )
                    tau_cmd = compute_motor_torque(th, params, cfg, clip=False)
                    if (
                        np.all(np.abs(th) < cfg.theta_max - 1e-9)
                        and np.all(np.abs(tau_cmd) < cfg.tau_max_vector() - 1e-9)
                    ):
                        return ForwardResult(
                            theta=th, theta_dot=np.zeros(cfg.n_units), tau_motor=tau_cmd,
                            converged=True, n_steps=1, t_final=0.0,
                            residual_vel=0.0, residual_torque=0.0, kinetic_energy=0.0,
                            saturated_units=np.zeros(cfg.n_units, dtype=bool),
                            at_bound_units=np.zeros(cfg.n_units, dtype=bool),
                        )
        return solve_forward_overdamped(
            params, cfg, clamped_idx, clamped_val, tau_ext,
            nudge_idx, nudge_val, nudge_stiffness, theta0,
        )
    if solver == "auto":
        if not record_trajectory and cfg.deadband == 0.0 and cfg.torque_lsb == 0.0 and cfg.deadband_per_unit is None:
            k_mat = assemble_stiffness_matrix(params, cfg)
            ci, cv, free_mask = _normalize_clamps(cfg.n_units, clamped_idx, clamped_val, cfg.theta_max)
            free_idx = np.flatnonzero(free_mask)
            if free_idx.size == 0:
                th = np.zeros(cfg.n_units, dtype=np.float64)
                if ci.size > 0:
                    th[ci] = cv
                tm = compute_motor_torque(th, params, cfg, clip=True)
                return ForwardResult(
                    theta=th, theta_dot=np.zeros(cfg.n_units), tau_motor=tm,
                    converged=True, n_steps=0, t_final=0.0,
                    residual_vel=0.0, residual_torque=0.0, kinetic_energy=0.0,
                    saturated_units=np.abs(compute_motor_torque(th, params, cfg, clip=False)) >= cfg.tau_max_vector(),
                    at_bound_units=np.abs(th) >= cfg.theta_max - 1e-9,
                )
            k_ff = k_mat[np.ix_(free_idx, free_idx)].copy()
            if nudge_idx is not None and len(nudge_idx) > 0 and nudge_stiffness > 0.0:
                for ni in np.asarray(nudge_idx, dtype=np.int64):
                    loc = np.where(free_idx == ni)[0]
                    if loc.size > 0:
                        k_ff[loc[0], loc[0]] += nudge_stiffness
            eigs = np.linalg.eigvals(k_ff)
            if np.all(np.real(eigs) > 1e-4):
                th = solve_linear_static(
                    params, cfg, clamped_idx, clamped_val, tau_ext,
                    nudge_idx, nudge_val, nudge_stiffness,
                )
                tau_cmd = compute_motor_torque(th, params, cfg, clip=False)
                if (
                    np.all(np.abs(th) < cfg.theta_max - 1e-9)
                    and np.all(np.abs(tau_cmd) < cfg.tau_max_vector() - 1e-9)
                ):
                    return ForwardResult(
                        theta=th, theta_dot=np.zeros(cfg.n_units), tau_motor=tau_cmd,
                        converged=True, n_steps=1, t_final=0.0,
                        residual_vel=0.0, residual_torque=0.0, kinetic_energy=0.0,
                        saturated_units=np.zeros(cfg.n_units, dtype=bool),
                        at_bound_units=np.zeros(cfg.n_units, dtype=bool),
                    )
        return solve_forward_rk4(
            params, cfg, clamped_idx, clamped_val, tau_ext,
            nudge_idx, nudge_val, nudge_stiffness, theta0, vel0, record_trajectory,
        )
    raise ValueError(f"Unknown solver: {solver!r}")


def solve_batch_equilibrium(
    k_act_batch: np.ndarray,
    cfg: PhysicsConfig,
    clamped_idx: np.ndarray,
    clamped_val_batch: np.ndarray,
    dt_fallback: float = 0.02,
    max_fallback_steps: int = 1200,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast nonlinear-verified equilibrium solve for a batch of B networks sharing clamped_idx.

    Uses batched linear solve when provably stable, strictly unsaturated, and
    within angular bounds; automatically integrates any saturated/unstable/bounded
    batch elements using vectorized batched RK4.

    Args:
        k_act_batch: Shape (B, N, N) active stiffness matrices.
        cfg: Shared PhysicsConfig.
        clamped_idx: Shape (M,) integer indices shared across batch.
        clamped_val_batch: Shape (B, M) clamped angles.

    Returns:
        theta_batch: Shape (B, N) equilibrium angles.
        used_nonlinear: Shape (B,) bool mask where RK4 nonlinear solver was used.
    """
    batch, n, _ = k_act_batch.shape
    k_e = cfg.k_e_vector()
    tau_max = cfg.tau_max_vector()
    th_max = cfg.theta_max

    k_full = k_act_batch.copy()
    diag_i = np.arange(n)
    k_full[:, diag_i, diag_i] += k_e[None, :]

    ci = np.asarray(clamped_idx, dtype=np.int64)
    cv = np.clip(np.asarray(clamped_val_batch, dtype=np.float64), -th_max, th_max)
    free_mask = np.ones(n, dtype=bool)
    free_mask[ci] = False
    free_idx = np.flatnonzero(free_mask)

    theta = np.zeros((batch, n), dtype=np.float64)
    if ci.size > 0:
        theta[:, ci] = cv

    used_nl = np.zeros(batch, dtype=bool)
    if free_idx.size == 0:
        return theta, used_nl

    k_ff = k_full[:, free_idx, :][:, :, free_idx]
    rhs = np.zeros((batch, free_idx.size), dtype=np.float64)
    if ci.size > 0:
        k_fc = k_full[:, free_idx, :][:, :, ci]
        rhs = -np.einsum("bij,bj->bi", k_fc, cv)

    # Check stability cheaply via Gershgorin margin first; compute eigvals only when needed.
    diag_ff = np.diagonal(k_ff, axis1=1, axis2=2)
    off_sum = np.sum(np.abs(k_ff), axis=2) - np.abs(diag_ff)
    gersh_min = np.min(diag_ff - off_sum, axis=1)

    need_eig = gersh_min <= 1e-4
    unstable = np.zeros(batch, dtype=bool)
    if np.any(need_eig):
        eigs = np.linalg.eigvals(k_ff[need_eig])
        unstable[need_eig] = np.any(np.real(eigs) <= 1e-4, axis=1)

    stable_idx = np.flatnonzero(~unstable)
    if stable_idx.size > 0:
        try:
            sol_f = np.linalg.solve(k_ff[stable_idx], rhs[stable_idx, :, None])[..., 0]
        except np.linalg.LinAlgError:
            sol_f = np.zeros((stable_idx.size, free_idx.size), dtype=np.float64)
            unstable[stable_idx] = True
            stable_idx = np.empty(0, dtype=np.int64)
        if stable_idx.size > 0:
            theta[np.ix_(stable_idx, free_idx)] = sol_f
            tau_cmd = -np.einsum("bij,bj->bi", k_act_batch[stable_idx], theta[stable_idx])
            viol_sat = np.any(np.abs(tau_cmd) >= tau_max[None, :] - 1e-9, axis=1)
            viol_bnd = np.any(np.abs(theta[stable_idx]) >= th_max - 1e-9, axis=1)
            viol_nan = ~np.all(np.isfinite(theta[stable_idx]), axis=1)
            bad_local = viol_sat | viol_bnd | viol_nan
            if np.any(bad_local):
                unstable[stable_idx[bad_local]] = True

    nl_idx = np.flatnonzero(unstable)
    if nl_idx.size > 0:
        used_nl[nl_idx] = True
        k_act_nl = k_act_batch[nl_idx]
        cv_nl = cv[nl_idx] if ci.size > 0 else np.empty((nl_idx.size, 0))
        th = np.zeros((nl_idx.size, n), dtype=np.float64)
        if ci.size > 0:
            th[:, ci] = cv_nl
        vel = np.zeros((nl_idx.size, n), dtype=np.float64)
        inv_i = 1.0 / cfg.inertia
        eta = cfg.damping
        dt = dt_fallback
        db = cfg.deadband_vector()[None, :]
        tm = tau_max[None, :]

        def acc_b(th_b: np.ndarray, v_b: np.ndarray) -> np.ndarray:
            tc = -np.einsum("bij,bj->bi", k_act_nl, th_b)
            if np.any(db > 0.0):
                tc = np.sign(tc) * np.maximum(0.0, np.abs(tc) - db)
            t_sat = np.clip(tc, -tm, tm)
            tn = -k_e[None, :] * th_b + t_sat
            a = (tn - eta * v_b) * inv_i
            if ci.size > 0:
                a[:, ci] = 0.0
            return a

        for step in range(1, max_fallback_steps + 1):
            k1x, k1v = vel, acc_b(th, vel)
            th2 = np.clip(th + 0.5 * dt * k1x, -th_max, th_max)
            v2 = vel + 0.5 * dt * k1v
            if ci.size > 0:
                th2[:, ci] = cv_nl
                v2[:, ci] = 0.0
            k2x, k2v = v2, acc_b(th2, v2)
            th3 = np.clip(th + 0.5 * dt * k2x, -th_max, th_max)
            v3 = vel + 0.5 * dt * k2v
            if ci.size > 0:
                th3[:, ci] = cv_nl
                v3[:, ci] = 0.0
            k3x, k3v = v3, acc_b(th3, v3)
            th4 = np.clip(th + dt * k3x, -th_max, th_max)
            v4 = vel + dt * k3v
            if ci.size > 0:
                th4[:, ci] = cv_nl
                v4[:, ci] = 0.0
            k4x, k4v = v4, acc_b(th4, v4)

            th = th + (dt / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
            vel = vel + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)

            hi = th >= th_max
            th[hi] = th_max
            vel[hi] = np.minimum(vel[hi], 0.0)
            lo = th <= -th_max
            th[lo] = -th_max
            vel[lo] = np.maximum(vel[lo], 0.0)
            if ci.size > 0:
                th[:, ci] = cv_nl
                vel[:, ci] = 0.0

            if step >= 20 and step % 20 == 0:
                if np.max(np.abs(vel[:, free_idx])) < 1e-5:
                    break

        theta[nl_idx] = th

    return theta, used_nl


def check_reciprocity(
    params: NetworkParams,
    cfg: PhysicsConfig,
    probe_torque: float = 1e-3,
    solver: SolverKind = "rk4",
) -> dict[str, float | bool | np.ndarray]:
    """Verify K = K^T and Maxwell-Betti symmetry via forward-solver finite differences."""
    p_sym = params.copy()
    p_sym.k_a[:] = 0.0
    p_sym.k_aa[:] = 0.0
    k_mat = assemble_stiffness_matrix(p_sym, cfg)
    sym_err = float(np.max(np.abs(k_mat - k_mat.T)))

    # Use tight steady-state tolerances so finite-difference compliance matches K^-1 cleanly.
    from dataclasses import replace
    probe_cfg = replace(cfg, vel_tol=min(cfg.vel_tol, 1e-8), torque_tol=min(cfg.torque_tol, 1e-8))

    n = cfg.n_units
    compliance_fd = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        tau_pos = np.zeros(n, dtype=np.float64)
        tau_neg = np.zeros(n, dtype=np.float64)
        tau_pos[i] = probe_torque
        tau_neg[i] = -probe_torque
        res_pos = solve_forward(p_sym, probe_cfg, tau_ext=tau_pos, solver=solver)
        res_neg = solve_forward(p_sym, probe_cfg, tau_ext=tau_neg, solver=solver)
        compliance_fd[:, i] = (res_pos.theta - res_neg.theta) / (2.0 * probe_torque)

    compliance_exact = np.linalg.inv(k_mat)
    maxwell_betti_err = float(np.max(np.abs(compliance_fd - compliance_fd.T)))
    compliance_vs_inv_err = float(np.max(np.abs(compliance_fd - compliance_exact)))

    return {
        "matrix_symmetry_error": sym_err,
        "maxwell_betti_error": maxwell_betti_err,
        "compliance_vs_inverse_error": compliance_vs_inv_err,
        "compliance_fd": compliance_fd,
        "compliance_exact": compliance_exact,
        "passed": bool(sym_err < 1e-12 and maxwell_betti_err < 1e-5 and compliance_vs_inv_err < 1e-4),
    }


def check_bistability(
    k_e: float = 1.0,
    k_o: float = -1.1,
    k_p: float = 0.3,
    tau_max: float = 0.8,
    theta_max: float = float(np.pi / 2.0),
    nudge: float = 1e-4,
    solver: SolverKind = "rk4",
) -> dict[str, object]:
    """Run Phase 1 bistability check on a 2-unit pair with one negative real eigenvalue."""
    cfg = PhysicsConfig(
        n_units=2,
        k_e=k_e,
        inertia=0.05,
        damping=0.5,
        tau_max=tau_max,
        theta_max=theta_max,
        dt=0.01,
        t_max=30.0,
        vel_tol=1e-7,
        torque_tol=1e-6,
    )
    params = NetworkParams(
        k_o=np.array([k_o, k_o], dtype=np.float64),
        k_p=np.array([k_p], dtype=np.float64),
        k_a=np.array([0.0], dtype=np.float64),
    )
    k_mat = assemble_stiffness_matrix(params, cfg)
    eigs = np.linalg.eigvals(k_mat)
    n_neg_real = int(np.sum((np.real(eigs) < 0.0) & (np.abs(np.imag(eigs)) < 1e-10)))

    # Theoretical linear exponential growth rate of the unstable mode: I r^2 + eta r + lambda_min = 0
    lam_min = float(np.min(np.real(eigs)))
    growth_rate_theory = (
        (-cfg.damping + np.sqrt(cfg.damping ** 2 - 4.0 * cfg.inertia * lam_min))
        / (2.0 * cfg.inertia)
    )

    res_pos = solve_forward(
        params, cfg, theta0=np.array([nudge, nudge]), solver=solver, record_trajectory=True
    )
    res_neg = solve_forward(
        params, cfg, theta0=np.array([-nudge, -nudge]), solver=solver, record_trajectory=True
    )

    eq_theory = min(tau_max / k_e, theta_max)
    err_pos = float(np.max(np.abs(res_pos.theta - np.array([eq_theory, eq_theory]))))
    err_neg = float(np.max(np.abs(res_neg.theta + np.array([eq_theory, eq_theory]))))

    # Fit empirical exponential growth rate in linear unsaturated regime
    t_arr = res_pos.trajectory_t
    th_arr = res_pos.trajectory_theta[:, 0]
    mask = (th_arr > 2.0 * nudge) & (th_arr < 0.2 * eq_theory)
    growth_rate_sim = float(np.polyfit(t_arr[mask], np.log(th_arr[mask]), 1)[0]) if np.sum(mask) >= 5 else float("nan")

    passed = bool(
        n_neg_real == 1
        and res_pos.converged
        and res_neg.converged
        and err_pos < 1e-4
        and err_neg < 1e-4
        and np.all(res_pos.saturated_units)
        and np.all(res_neg.saturated_units)
        and abs(growth_rate_sim - growth_rate_theory) / max(growth_rate_theory, 1e-6) < 0.05
    )

    return {
        "eigenvalues": eigs,
        "n_negative_real": n_neg_real,
        "eq_theory": eq_theory,
        "eq_pos": res_pos.theta,
        "eq_neg": res_neg.theta,
        "err_pos": err_pos,
        "err_neg": err_neg,
        "growth_rate_theory": float(growth_rate_theory),
        "growth_rate_sim": growth_rate_sim,
        "res_pos": res_pos,
        "res_neg": res_neg,
        "passed": passed,
    }
