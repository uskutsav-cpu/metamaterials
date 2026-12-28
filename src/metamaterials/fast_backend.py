"""ctypes bridge for the multithreaded C++17 RK4 & local-learning backend."""

from __future__ import annotations

import ctypes
import platform
import subprocess
from pathlib import Path
from typing import Literal

import numpy as np

from .params import NetworkParams, PhysicsConfig, WiringMode, assemble_active_matrix

LocalRuleName = Literal[
    "cross_area",
    "cross_area_gersh_proj",
    "two_sided_nudge",
    "directed_clamped",
    "delta_mag",
]

MODE_TO_CODE: dict[WiringMode, int] = {"p": 0, "a": 1, "pp": 2, "aa": 3}
RULE_TO_ID: dict[LocalRuleName, int] = {
    "cross_area": 0,
    "cross_area_gersh_proj": 1,
    "two_sided_nudge": 2,
    "directed_clamped": 3,
    "delta_mag": 4,
}

_LIB_CACHE: ctypes.CDLL | None = None


def get_fast_lib() -> ctypes.CDLL:
    """Compile (if needed) and load the C++17 shared library."""
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE

    ext_dir = Path(__file__).resolve().parent / "cpp_ext"
    src_cpp = ext_dir / "fast_sim.cpp"
    suffix = ".dylib" if platform.system() == "Darwin" else ".so"
    lib_path = ext_dir / f"_libfast_sim{suffix}"

    if (not lib_path.exists()) or (src_cpp.stat().st_mtime > lib_path.stat().st_mtime):
        cmd = [
            "c++",
            "-O3",
            "-std=c++17",
            "-shared",
            "-fPIC",
            "-pthread",
            str(src_cpp),
            "-o",
            str(lib_path),
        ]
        subprocess.run(cmd, check=True)

    lib = ctypes.CDLL(str(lib_path))
    dbl_p = ctypes.POINTER(ctypes.c_double)
    i64_p = ctypes.POINTER(ctypes.c_int64)
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    i32_p = ctypes.POINTER(ctypes.c_int)

    lib.mm_rk4_solve_single.argtypes = [
        ctypes.c_int,
        dbl_p, dbl_p, dbl_p, dbl_p,
        u8_p, dbl_p, u8_p, dbl_p, ctypes.c_double, dbl_p,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, ctypes.c_double, ctypes.c_uint64,
        dbl_p, dbl_p, dbl_p, i32_p,
    ]
    lib.mm_rk4_solve_single.restype = ctypes.c_int

    lib.mm_train_batch_rk4.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        i64_p, dbl_p, i64_p, dbl_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, ctypes.c_double, ctypes.c_uint64, ctypes.c_int,
        dbl_p, dbl_p, dbl_p, dbl_p, dbl_p, dbl_p,
    ]
    lib.mm_train_batch_rk4.restype = None

    lib.mm_continual_learning_rk4.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        i64_p, dbl_p, i64_p, dbl_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_int,
        dbl_p,
    ]
    lib.mm_continual_learning_rk4.restype = None

    _LIB_CACHE = lib
    return lib


def solve_forward_cpp_rk4(
    params: NetworkParams,
    cfg: PhysicsConfig,
    clamped_idx: np.ndarray | list[int] | None = None,
    clamped_val: np.ndarray | list[float] | None = None,
    tau_ext: np.ndarray | None = None,
    nudge_idx: np.ndarray | list[int] | None = None,
    nudge_val: np.ndarray | list[float] | None = None,
    nudge_stiffness: float = 0.0,
    theta0: np.ndarray | None = None,
    coulomb_friction: float = 0.0,
    deadband_comp: float = 0.0,
    dither_amp: float = 0.0,
    delay_steps: int = 0,
    packet_drop_prob: float = 0.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, int]:
    """Run one exact 2nd-order inertial RK4 solve in compiled C++17."""
    lib = get_fast_lib()
    n = cfg.n_units
    k_e = np.ascontiguousarray(cfg.k_e_vector(), dtype=np.float64)
    tau_max = np.ascontiguousarray(cfg.tau_max_vector(), dtype=np.float64)
    deadband = np.ascontiguousarray(cfg.deadband_vector(), dtype=np.float64)
    k_act_neg = np.ascontiguousarray(-assemble_active_matrix(params), dtype=np.float64)

    cl_mask = np.zeros(n, dtype=np.uint8)
    cl_val = np.zeros(n, dtype=np.float64)
    if clamped_idx is not None and len(clamped_idx) > 0:
        ci = np.asarray(clamped_idx, dtype=np.int64)
        cl_mask[ci] = 1
        cl_val[ci] = np.asarray(clamped_val, dtype=np.float64)

    nd_mask = np.zeros(n, dtype=np.uint8)
    nd_val = np.zeros(n, dtype=np.float64)
    if nudge_idx is not None and len(nudge_idx) > 0 and nudge_stiffness > 0.0:
        ni = np.asarray(nudge_idx, dtype=np.int64)
        nd_mask[ni] = 1
        nd_val[ni] = np.asarray(nudge_val, dtype=np.float64)

    t_ext = np.zeros(n, dtype=np.float64) if tau_ext is None else np.ascontiguousarray(tau_ext, dtype=np.float64)
    theta = np.zeros(n, dtype=np.float64) if theta0 is None else np.ascontiguousarray(theta0.copy(), dtype=np.float64)
    vel = np.zeros(n, dtype=np.float64)
    tau_mot = np.zeros(n, dtype=np.float64)
    steps_c = ctypes.c_int(0)

    dbl_p = ctypes.POINTER(ctypes.c_double)
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    conv = lib.mm_rk4_solve_single(
        n,
        k_e.ctypes.data_as(dbl_p),
        tau_max.ctypes.data_as(dbl_p),
        deadband.ctypes.data_as(dbl_p),
        k_act_neg.ctypes.data_as(dbl_p),
        cl_mask.ctypes.data_as(u8_p),
        cl_val.ctypes.data_as(dbl_p),
        nd_mask.ctypes.data_as(u8_p),
        nd_val.ctypes.data_as(dbl_p),
        float(nudge_stiffness),
        t_ext.ctypes.data_as(dbl_p),
        float(cfg.inertia),
        float(cfg.damping),
        float(cfg.theta_max),
        float(cfg.dt),
        float(cfg.t_max),
        float(cfg.vel_tol),
        float(cfg.torque_tol),
        float(cfg.torque_lsb),
        float(coulomb_friction),
        float(deadband_comp),
        float(dither_amp),
        int(delay_steps),
        float(packet_drop_prob),
        int(seed),
        theta.ctypes.data_as(dbl_p),
        vel.ctypes.data_as(dbl_p),
        tau_mot.ctypes.data_as(dbl_p),
        ctypes.byref(steps_c),
    )
    return theta, vel, tau_mot, bool(conv), int(steps_c.value)


def train_batch_cpp_rk4(
    target_set: dict[str, np.ndarray],
    n_units: int,
    mode: WiringMode = "aa",
    rule: LocalRuleName = "cross_area_gersh_proj",
    use_gersh_proj: bool = True,
    cosine_lr: bool = True,
    n_epochs: int = 400,
    gamma: float = 0.25,
    reg_weight: float = 0.05,
    k_star: float = 0.20,
    k_o_init: float = 0.15,
    k_p_init: float = 0.06,
    weight_clip: float = 1.8,
    nudge_beta: float = 0.0,
    early_stop_mse: float = 1e-6,
    k_e: float = 1.0,
    tau_max: float = 2.5,
    inertia: float = 0.05,
    damping: float = 0.5,
    theta_max: float = float(np.pi / 2.0),
    dt: float = 0.025,
    t_max: float = 12.0,
    vel_tol: float = 2e-5,
    torque_tol: float = 1e-4,
    encoder_noise_std: float = 0.0,
    clamp_error_std: float = 0.0,
    k_e_mismatch_frac: float = 0.0,
    deadband: float = 0.0,
    deadband_comp: float = 0.0,
    dither_amp: float = 0.0,
    torque_lsb: float = 0.0,
    coulomb_friction: float = 0.0,
    delay_steps: int = 0,
    packet_drop_prob: float = 0.0,
    seed: int = 42,
    n_threads: int = 0,
) -> dict[str, np.ndarray]:
    """Run multithreaded 2nd-order inertial RK4 training across B trials."""
    lib = get_fast_lib()
    ii = np.ascontiguousarray(target_set["input_idx"], dtype=np.int64)
    iv = np.ascontiguousarray(target_set["input_val"], dtype=np.float64)
    oi = np.ascontiguousarray(target_set["output_idx"], dtype=np.int64)
    ov = np.ascontiguousarray(target_set["output_val"], dtype=np.float64)
    b, n_t, n_in = ii.shape
    n_out = oi.shape[2]

    n_nn = n_units - 1
    n_nnn = max(1, n_units - 2)
    final_mse = np.zeros(b, dtype=np.float64)
    k_o = np.zeros((b, n_units), dtype=np.float64)
    k_p = np.zeros((b, n_nn), dtype=np.float64)
    k_a = np.zeros((b, n_nn), dtype=np.float64)
    k_pp = np.zeros((b, n_nnn), dtype=np.float64)
    k_aa = np.zeros((b, n_nnn), dtype=np.float64)

    dbl_p = ctypes.POINTER(ctypes.c_double)
    i64_p = ctypes.POINTER(ctypes.c_int64)

    lib.mm_train_batch_rk4(
        int(b), int(n_units), int(n_t), int(n_in), int(n_out),
        ii.ctypes.data_as(i64_p),
        iv.ctypes.data_as(dbl_p),
        oi.ctypes.data_as(i64_p),
        ov.ctypes.data_as(dbl_p),
        int(MODE_TO_CODE[mode]),
        int(RULE_TO_ID[rule]),
        int(bool(use_gersh_proj)),
        int(bool(cosine_lr)),
        int(n_epochs),
        float(gamma), float(reg_weight), float(k_star),
        float(k_o_init), float(k_p_init), float(weight_clip), float(nudge_beta), float(early_stop_mse),
        float(k_e), float(tau_max), float(inertia), float(damping), float(theta_max),
        float(dt), float(t_max), float(vel_tol), float(torque_tol),
        float(encoder_noise_std), float(clamp_error_std), float(k_e_mismatch_frac),
        float(deadband), float(deadband_comp), float(dither_amp), float(torque_lsb), float(coulomb_friction),
        int(delay_steps), float(packet_drop_prob),
        int(seed), int(n_threads),
        final_mse.ctypes.data_as(dbl_p),
        k_o.ctypes.data_as(dbl_p),
        k_p.ctypes.data_as(dbl_p),
        k_a.ctypes.data_as(dbl_p),
        k_pp.ctypes.data_as(dbl_p),
        k_aa.ctypes.data_as(dbl_p),
    )

    return {
        "final_mse": final_mse,
        "k_o": k_o,
        "k_p": k_p,
        "k_a": k_a,
        "k_pp": k_pp[:, : max(0, n_units - 2)],
        "k_aa": k_aa[:, : max(0, n_units - 2)],
    }


def run_continual_learning_cpp(
    target_set: dict[str, np.ndarray],
    n_units: int = 10,
    mode: WiringMode = "aa",
    rule: LocalRuleName = "cross_area_gersh_proj",
    use_gersh_proj: bool = True,
    epochs_per_phase: int = 150,
    replay_interval: int = 0,
    gamma: float = 0.25,
    reg_weight: float = 0.05,
    k_star: float = 0.20,
    k_o_init: float = 0.15,
    k_p_init: float = 0.06,
    weight_clip: float = 1.8,
    k_e: float = 1.0,
    tau_max: float = 2.5,
    n_threads: int = 0,
) -> np.ndarray:
    """Run sequential block continual learning and return (B, total_epochs, N_T) MSE tensor."""
    lib = get_fast_lib()
    ii = np.ascontiguousarray(target_set["input_idx"], dtype=np.int64)
    iv = np.ascontiguousarray(target_set["input_val"], dtype=np.float64)
    oi = np.ascontiguousarray(target_set["output_idx"], dtype=np.int64)
    ov = np.ascontiguousarray(target_set["output_val"], dtype=np.float64)
    b, n_t, n_in = ii.shape
    n_out = oi.shape[2]
    total_ep = n_t * epochs_per_phase
    curves = np.zeros((b, total_ep, n_t), dtype=np.float64)

    dbl_p = ctypes.POINTER(ctypes.c_double)
    i64_p = ctypes.POINTER(ctypes.c_int64)
    lib.mm_continual_learning_rk4(
        int(b), int(n_units), int(n_t), int(n_in), int(n_out),
        ii.ctypes.data_as(i64_p),
        iv.ctypes.data_as(dbl_p),
        oi.ctypes.data_as(i64_p),
        ov.ctypes.data_as(dbl_p),
        int(MODE_TO_CODE[mode]),
        int(RULE_TO_ID[rule]),
        int(bool(use_gersh_proj)),
        int(epochs_per_phase),
        int(replay_interval),
        float(gamma), float(reg_weight), float(k_star),
        float(k_o_init), float(k_p_init), float(weight_clip),
        float(k_e), float(tau_max), int(n_threads),
        curves.ctypes.data_as(dbl_p),
    )
    return curves
