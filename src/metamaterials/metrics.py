"""Diagnostics: eigenvalues, Gershgorin margins, cosine similarity, MSE, energy barrier."""

from __future__ import annotations

import numpy as np

from .params import NetworkParams, PhysicsConfig, WiringMode, assemble_stiffness_matrix, mode_uses_nnn
from .solver import compute_motor_torque


def compute_eigenvalues(params: NetworkParams, cfg: PhysicsConfig) -> np.ndarray:
    """Return eigenvalues of K(w), sorted by ascending real part."""
    k_mat = assemble_stiffness_matrix(params, cfg)
    eigs = np.linalg.eigvals(k_mat)
    order = np.argsort(np.real(eigs))
    return eigs[order]


def gershgorin_disks(
    params: NetworkParams,
    cfg: PhysicsConfig,
    include_nnn: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Gershgorin disk centers c_i and radii R_i of K(w)."""
    n = cfg.n_units
    centers = cfg.k_e_vector() + params.k_o
    radii = np.zeros(n, dtype=np.float64)
    for i in range(n):
        r = 0.0
        if i - 1 >= 0:
            r += abs(float(params.k_p[i - 1] + params.k_a[i - 1]))
        if i < n - 1:
            r += abs(float(params.k_p[i] - params.k_a[i]))
        if include_nnn and n >= 3 and params.k_pp.size == n - 2:
            if i - 2 >= 0:
                r += abs(float(params.k_pp[i - 2] + params.k_aa[i - 2]))
            if i < n - 2:
                r += abs(float(params.k_pp[i] - params.k_aa[i]))
        radii[i] = r
    return centers, radii


def gershgorin_margins(
    params: NetworkParams,
    cfg: PhysicsConfig,
    k_star: float,
    mode: WiringMode | None = None,
) -> np.ndarray:
    """Compute Gershgorin stability margin |k* + k_i^e| - R_i per unit."""
    include_nnn = True if mode is None else mode_uses_nnn(mode)
    _, radii = gershgorin_disks(params, cfg, include_nnn=include_nnn)
    return np.abs(k_star + cfg.k_e_vector()) - radii


def evaluate_mse(
    predicted: np.ndarray,
    target: np.ndarray,
) -> float:
    """Mean squared angular error (rad^2)."""
    diff = np.asarray(predicted, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    return float(np.mean(diff ** 2))


def cosine_similarity(a: np.ndarray, b: np.ndarray, eps: float = 1e-15) -> float:
    """Cosine similarity between two 1D vectors."""
    va = np.asarray(a, dtype=np.float64).ravel()
    vb = np.asarray(b, dtype=np.float64).ravel()
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na < eps or nb < eps:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def net_torque_field(
    theta: np.ndarray,
    params: NetworkParams,
    cfg: PhysicsConfig,
) -> np.ndarray:
    """Net restoring + clipped motor torque tau_net(theta) with zero external load."""
    return -cfg.k_e_vector() * theta + compute_motor_torque(theta, params, cfg, clip=True)


def compute_switching_barrier(
    params: NetworkParams,
    cfg: PhysicsConfig,
    theta_start: np.ndarray,
    theta_end: np.ndarray,
    n_points: int = 400,
) -> dict[str, np.ndarray | float]:
    """Compute normalized switching work W(s) = -integral tau_net(theta) . d(theta) along path."""
    s = np.linspace(0.0, 1.0, n_points)
    path = (1.0 - s[:, None]) * theta_start[None, :] + s[:, None] * theta_end[None, :]
    dpath = path[1:] - path[:-1]
    work = np.zeros(n_points, dtype=np.float64)
    for idx in range(n_points - 1):
        mid = 0.5 * (path[idx] + path[idx + 1])
        tau_mid = net_torque_field(mid, params, cfg)
        work[idx + 1] = work[idx] - float(np.dot(tau_mid, dpath[idx]))
    w_min_ends = min(float(work[0]), float(work[-1]))
    w_max = float(np.max(work))
    barrier = w_max - float(work[0])
    w_span = max(w_max - min(float(np.min(work)), w_min_ends), 1e-12)
    return {
        "s": s,
        "path": path,
        "work": work,
        "work_normalized": (work - work[0]) / w_span,
        "barrier": barrier,
        "barrier_peak": w_max - w_min_ends,
    }


def compute_closed_loop_work(
    params: NetworkParams,
    cfg: PhysicsConfig,
    radius: float = 0.6,
    n_points: int = 800,
) -> float:
    """Compute closed-loop odd-elastic work integral oint tau_net . d(theta) on a 2-unit pair."""
    if cfg.n_units != 2:
        raise ValueError("Closed-loop work helper expects a 2-unit pair")
    ang = np.linspace(0.0, 2.0 * np.pi, n_points + 1)
    pts = np.stack([radius * np.cos(ang), radius * np.sin(ang)], axis=1)
    total = 0.0
    for idx in range(n_points):
        mid = 0.5 * (pts[idx] + pts[idx + 1])
        d = pts[idx + 1] - pts[idx]
        total += float(np.dot(net_torque_field(mid, params, cfg), d))
    return total
