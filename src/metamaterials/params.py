"""State space, physical parameters, and stiffness matrix assembly K(w)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

WiringMode = Literal["p", "a", "pp", "aa"]
WIRING_MODES: tuple[WiringMode, ...] = ("p", "a", "pp", "aa")


def mode_uses_nonreciprocal(mode: WiringMode) -> bool:
    return mode in ("a", "aa")


def mode_uses_nnn(mode: WiringMode) -> bool:
    return mode in ("pp", "aa")


@dataclass
class PhysicsConfig:
    """Physical parameters for an N-unit hinge metamaterial chain.

    Attributes:
        n_units: Chain length N.
        k_e: Passive elastic skeleton stiffness (scalar or length-N array).
        inertia: Effective rotational inertia I per hinge unit.
        damping: Viscous damping coefficient eta per hinge unit.
        tau_max: Hard motor torque saturation magnitude (N*m, dimensionless units).
        theta_max: Hard angular deflection bound |delta_theta_i| <= theta_max (rad).
        deadband: Optional motor torque deadband magnitude (0 for ideal simulator).
        torque_lsb: Optional PWM/torque quantization step (0 for ideal simulator).
        dt: Time step for RK4 integration.
        t_max: Maximum integration horizon before stopping.
        vel_tol: Steady-state velocity tolerance ||theta_dot||_inf < vel_tol.
        torque_tol: Steady-state residual torque tolerance on free units.
    """

    n_units: int
    k_e: float | np.ndarray = 1.0
    inertia: float = 0.05
    damping: float = 0.5
    tau_max: float = 1.0
    theta_max: float = float(np.pi / 2.0)
    deadband: float = 0.0
    torque_lsb: float = 0.0
    dt: float = 0.01
    t_max: float = 40.0
    vel_tol: float = 1e-6
    torque_tol: float = 1e-5
    tau_max_per_unit: np.ndarray | None = None
    deadband_per_unit: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.n_units < 2:
            raise ValueError(f"n_units must be >= 2, got {self.n_units}")
        k_e_arr = np.asarray(self.k_e, dtype=np.float64)
        if k_e_arr.ndim == 0:
            if float(k_e_arr) <= 0.0:
                raise ValueError(f"k_e must be > 0, got {k_e_arr}")
        elif k_e_arr.shape != (self.n_units,) or np.any(k_e_arr <= 0.0):
            raise ValueError("Per-unit k_e must have shape (n_units,) and all entries > 0")
        if self.inertia <= 0.0 or self.damping <= 0.0:
            raise ValueError("inertia and damping must be > 0")
        if self.tau_max <= 0.0 or self.theta_max <= 0.0:
            raise ValueError("tau_max and theta_max must be > 0")

    def k_e_vector(self) -> np.ndarray:
        """Return passive stiffness as a float64 array of shape (N,)."""
        arr = np.asarray(self.k_e, dtype=np.float64)
        if arr.ndim == 0:
            return np.full(self.n_units, float(arr), dtype=np.float64)
        return arr.copy()

    def tau_max_vector(self) -> np.ndarray:
        """Return per-unit torque saturation magnitude of shape (N,)."""
        if self.tau_max_per_unit is not None:
            arr = np.asarray(self.tau_max_per_unit, dtype=np.float64)
            if arr.shape != (self.n_units,):
                raise ValueError("tau_max_per_unit must have shape (n_units,)")
            return arr.copy()
        return np.full(self.n_units, float(self.tau_max), dtype=np.float64)

    def deadband_vector(self) -> np.ndarray:
        """Return per-unit motor deadband magnitude of shape (N,)."""
        if self.deadband_per_unit is not None:
            arr = np.asarray(self.deadband_per_unit, dtype=np.float64)
            if arr.shape != (self.n_units,):
                raise ValueError("deadband_per_unit must have shape (n_units,)")
            return arr.copy()
        return np.full(self.n_units, float(self.deadband), dtype=np.float64)


@dataclass
class NetworkParams:
    """Trainable local stiffness parameter vector w for an N-unit chain.

    Matrix convention (with out-of-range bond indices treated as 0):
        K_ii       = k_i^e + k_i^o
        K_{i,i+1}  = -(k_i^p - k_i^a),   K_{i+1,i} = -(k_i^p + k_i^a)
        K_{i,i+2}  = -(k_i^pp - k_i^aa), K_{i+2,i} = -(k_i^pp + k_i^aa)

    So tau_i^motor = -(K_active @ delta_theta)_i:
        tau_i^motor = -k_i^o * th_i
                      + (k_{i-1}^p + k_{i-1}^a) * th_{i-1}
                      + (k_i^p     - k_i^a)     * th_{i+1}
                      + (k_{i-2}^pp + k_{i-2}^aa) * th_{i-2}
                      + (k_i^pp     - k_i^aa)     * th_{i+2}
    """

    k_o: np.ndarray
    k_p: np.ndarray
    k_a: np.ndarray
    k_pp: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    k_aa: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))

    def __post_init__(self) -> None:
        self.k_o = np.asarray(self.k_o, dtype=np.float64).copy()
        self.k_p = np.asarray(self.k_p, dtype=np.float64).copy()
        self.k_a = np.asarray(self.k_a, dtype=np.float64).copy()
        n = self.k_o.shape[0]
        if self.k_o.ndim != 1 or n < 2:
            raise ValueError("k_o must be 1D with length >= 2")
        if self.k_p.shape != (n - 1,) or self.k_a.shape != (n - 1,):
            raise ValueError("k_p and k_a must have shape (N-1,)")
        n_nnn = max(0, n - 2)
        if self.k_pp.size == 0 and n_nnn > 0:
            self.k_pp = np.zeros(n_nnn, dtype=np.float64)
        else:
            self.k_pp = np.asarray(self.k_pp, dtype=np.float64).copy()
        if self.k_aa.size == 0 and n_nnn > 0:
            self.k_aa = np.zeros(n_nnn, dtype=np.float64)
        else:
            self.k_aa = np.asarray(self.k_aa, dtype=np.float64).copy()
        if self.k_pp.shape != (n_nnn,) or self.k_aa.shape != (n_nnn,):
            raise ValueError(f"k_pp and k_aa must have shape ({n_nnn},)")

    @property
    def n_units(self) -> int:
        return int(self.k_o.shape[0])

    def copy(self) -> NetworkParams:
        return NetworkParams(
            k_o=self.k_o.copy(),
            k_p=self.k_p.copy(),
            k_a=self.k_a.copy(),
            k_pp=self.k_pp.copy(),
            k_aa=self.k_aa.copy(),
        )

    def pack(self, mode: WiringMode = "aa") -> np.ndarray:
        """Flatten active parameters for the specified wiring mode."""
        parts = [self.k_o, self.k_p]
        if mode_uses_nonreciprocal(mode):
            parts.append(self.k_a)
        if mode_uses_nnn(mode) and self.k_pp.size > 0:
            parts.append(self.k_pp)
            if mode_uses_nonreciprocal(mode):
                parts.append(self.k_aa)
        return np.concatenate(parts)

    @classmethod
    def unpack(cls, vec: np.ndarray, n_units: int, mode: WiringMode = "aa") -> NetworkParams:
        """Reconstruct NetworkParams from a flattened vector."""
        vec = np.asarray(vec, dtype=np.float64)
        n_nn = n_units - 1
        n_nnn = max(0, n_units - 2)
        idx = 0
        k_o = vec[idx : idx + n_units]
        idx += n_units
        k_p = vec[idx : idx + n_nn]
        idx += n_nn
        if mode_uses_nonreciprocal(mode):
            k_a = vec[idx : idx + n_nn]
            idx += n_nn
        else:
            k_a = np.zeros(n_nn, dtype=np.float64)
        if mode_uses_nnn(mode) and n_nnn > 0:
            k_pp = vec[idx : idx + n_nnn]
            idx += n_nnn
            if mode_uses_nonreciprocal(mode):
                k_aa = vec[idx : idx + n_nnn]
                idx += n_nnn
            else:
                k_aa = np.zeros(n_nnn, dtype=np.float64)
        else:
            k_pp = np.zeros(n_nnn, dtype=np.float64)
            k_aa = np.zeros(n_nnn, dtype=np.float64)
        if idx != vec.size:
            raise ValueError(f"Expected vector length {idx} for N={n_units}, mode={mode!r}, got {vec.size}")
        return cls(k_o=k_o, k_p=k_p, k_a=k_a, k_pp=k_pp, k_aa=k_aa)

    def zero_inactive(self, mode: WiringMode) -> None:
        """Zero out couplings not enabled by the wiring mode (in-place)."""
        if not mode_uses_nonreciprocal(mode):
            self.k_a[:] = 0.0
            self.k_aa[:] = 0.0
        if not mode_uses_nnn(mode):
            self.k_pp[:] = 0.0
            self.k_aa[:] = 0.0

    def to_dict(self) -> dict[str, list[float]]:
        return {
            "k_o": self.k_o.tolist(),
            "k_p": self.k_p.tolist(),
            "k_a": self.k_a.tolist(),
            "k_pp": self.k_pp.tolist(),
            "k_aa": self.k_aa.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, list[float]]) -> NetworkParams:
        return cls(
            k_o=np.asarray(data["k_o"], dtype=np.float64),
            k_p=np.asarray(data["k_p"], dtype=np.float64),
            k_a=np.asarray(data["k_a"], dtype=np.float64),
            k_pp=np.asarray(data.get("k_pp", []), dtype=np.float64),
            k_aa=np.asarray(data.get("k_aa", []), dtype=np.float64),
        )


def make_initial_params(
    n_units: int,
    k_o_init: float = 0.1,
    k_p_init: float = 0.01,
    k_a_init: float = 0.0,
    k_pp_init: float = 0.0,
    k_aa_init: float = 0.0,
    mode: WiringMode = "aa",
) -> NetworkParams:
    """Create a symmetric, stable initial parameter set."""
    n_nn = n_units - 1
    n_nnn = max(0, n_units - 2)
    params = NetworkParams(
        k_o=np.full(n_units, k_o_init, dtype=np.float64),
        k_p=np.full(n_nn, k_p_init, dtype=np.float64),
        k_a=np.full(n_nn, k_a_init, dtype=np.float64),
        k_pp=np.full(n_nnn, k_pp_init if mode_uses_nnn(mode) else 0.0, dtype=np.float64),
        k_aa=np.full(n_nnn, k_aa_init if (mode_uses_nnn(mode) and mode_uses_nonreciprocal(mode)) else 0.0, dtype=np.float64),
    )
    params.zero_inactive(mode)
    return params


def assemble_active_matrix(params: NetworkParams) -> np.ndarray:
    """Assemble the N x N active motor-controlled stiffness matrix K_active(w)."""
    n = params.n_units
    k_act = np.zeros((n, n), dtype=np.float64)
    idx = np.arange(n)
    k_act[idx, idx] = params.k_o

    # Nearest-neighbor (d = 1)
    i1 = np.arange(n - 1)
    k_act[i1, i1 + 1] = -(params.k_p - params.k_a)
    k_act[i1 + 1, i1] = -(params.k_p + params.k_a)

    # Next-nearest-neighbor (d = 2)
    if n >= 3 and params.k_pp.size == n - 2:
        i2 = np.arange(n - 2)
        k_act[i2, i2 + 2] = -(params.k_pp - params.k_aa)
        k_act[i2 + 2, i2] = -(params.k_pp + params.k_aa)

    return k_act


def assemble_stiffness_matrix(params: NetworkParams, cfg: PhysicsConfig) -> np.ndarray:
    """Assemble the full N x N stiffness matrix K(w) = diag(k_e) + K_active(w)."""
    if params.n_units != cfg.n_units:
        raise ValueError(f"params.n_units ({params.n_units}) != cfg.n_units ({cfg.n_units})")
    k_mat = assemble_active_matrix(params)
    k_mat[np.diag_indices(cfg.n_units)] += cfg.k_e_vector()
    return k_mat


def count_parameters(n_units: int, mode: WiringMode) -> int:
    """Return number of trainable scalar parameters for (n_units, mode)."""
    n_nn = n_units - 1
    n_nnn = max(0, n_units - 2)
    total = n_units + n_nn  # k_o, k_p
    if mode_uses_nonreciprocal(mode):
        total += n_nn  # k_a
    if mode_uses_nnn(mode):
        total += n_nnn  # k_pp
        if mode_uses_nonreciprocal(mode):
            total += n_nnn  # k_aa
    return total
