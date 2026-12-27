"""Phase 4 per-unit system identification and digital-twin builder.

Fits each hinge's passive stiffness k_i^e from force-gauge sweeps across [-pi/3, +pi/3],
motor deadband voltage, torque-per-amp constant K_t, hard saturation torque tau_max,
and encoder zero offset / baseline noise sigma_theta.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .params import PhysicsConfig


@dataclass
class UnitCalibrationRaw:
    """Raw benchtop calibration measurements for a single hinge unit i."""

    unit_id: int
    # Passive hinge force-gauge sweep across +/- pi/3 rad
    hinge_angles_rad: np.ndarray
    hinge_torques_nm: np.ndarray
    # Motor static stall sweep: voltage (V), current (A), measured torque (N*m)
    motor_voltages_v: np.ndarray
    motor_currents_a: np.ndarray
    motor_torques_nm: np.ndarray
    # Zeroed encoder rest readings on flat alignment jig
    encoder_rest_rad: np.ndarray


@dataclass
class CalibrationData:
    """Full-chain raw calibration dataset."""

    units: list[UnitCalibrationRaw]


@dataclass
class CalibratedUnitModel:
    """Identified physical parameters for a single hinge unit."""

    unit_id: int
    k_e: float
    k_e_r2: float
    deadband_v: float
    k_t_nm_per_a: float
    tau_max_nm: float
    deadband_torque_nm: float
    encoder_offset_rad: float
    encoder_noise_std_rad: float


def fit_single_unit(raw: UnitCalibrationRaw) -> CalibratedUnitModel:
    """Identify mechanical, motor, and encoder parameters for one hinge unit."""
    # 1. Passive stiffness k_i^e via ordinary least squares through origin (+ intercept check)
    th = np.asarray(raw.hinge_angles_rad, dtype=np.float64)
    tq = np.asarray(raw.hinge_torques_nm, dtype=np.float64)
    slope, intercept = np.polyfit(th, tq, 1)
    pred_tq = slope * th + intercept
    ss_res = float(np.sum((tq - pred_tq) ** 2))
    ss_tot = float(np.sum((tq - np.mean(tq)) ** 2)) + 1e-18
    r2 = 1.0 - ss_res / ss_tot

    # 2. Motor saturation torque tau_max (95th percentile plateau of high-drive tail)
    v = np.asarray(raw.motor_voltages_v, dtype=np.float64)
    cur = np.asarray(raw.motor_currents_a, dtype=np.float64)
    mtq = np.asarray(raw.motor_torques_nm, dtype=np.float64)
    abs_v = np.abs(v)
    abs_cur = np.abs(cur)
    abs_tq = np.abs(mtq)

    tau_max = float(np.percentile(abs_tq, 98))
    # Active (non-zero, unsaturated) region for K_t and deadband estimation
    active_mask = (abs_tq > 0.05 * tau_max) & (abs_tq < 0.85 * tau_max)
    if np.sum(active_mask) >= 3:
        # K_t from torque vs current
        k_t = float(np.dot(abs_cur[active_mask], abs_tq[active_mask]) / (np.dot(abs_cur[active_mask], abs_cur[active_mask]) + 1e-18))
        # Deadband voltage = x-intercept of |tau| vs |V| linear fit in active region
        kv, b_v = np.polyfit(abs_v[active_mask], abs_tq[active_mask], 1)
        deadband_v = float(max(0.0, -b_v / kv)) if kv > 1e-12 else 0.0
        # Corresponding deadband in torque units estimated from active slope * deadband_v
        deadband_tq = float(max(0.0, -b_v)) if kv > 1e-12 else 0.0
    else:
        k_t = 0.0
        deadband_v = 0.0
        deadband_tq = 0.0

    # 3. Encoder zero offset and baseline RMS noise
    rest = np.asarray(raw.encoder_rest_rad, dtype=np.float64)
    offset = float(np.mean(rest))
    noise_std = float(np.std(rest, ddof=1)) if rest.size > 1 else 0.0

    return CalibratedUnitModel(
        unit_id=raw.unit_id,
        k_e=float(max(1e-6, slope)),
        k_e_r2=r2,
        deadband_v=deadband_v,
        k_t_nm_per_a=k_t,
        tau_max_nm=tau_max,
        deadband_torque_nm=deadband_tq,
        encoder_offset_rad=offset,
        encoder_noise_std_rad=noise_std,
    )


def calibrate_chain(
    data: CalibrationData,
    base_cfg: PhysicsConfig,
) -> tuple[list[CalibratedUnitModel], PhysicsConfig]:
    """Fit all units and construct a calibrated PhysicsConfig digital twin."""
    models = [fit_single_unit(u) for u in data.units]
    if len(models) != base_cfg.n_units:
        raise ValueError(f"Expected {base_cfg.n_units} calibrated units, got {len(models)}")
    k_e_vec = np.array([m.k_e for m in models], dtype=np.float64)
    tau_max_vec = np.array([m.tau_max_nm for m in models], dtype=np.float64)
    deadband_vec = np.array([m.deadband_torque_nm for m in models], dtype=np.float64)
    twin_cfg = PhysicsConfig(
        n_units=base_cfg.n_units,
        k_e=k_e_vec,
        inertia=base_cfg.inertia,
        damping=base_cfg.damping,
        tau_max=float(np.mean(tau_max_vec)),
        theta_max=base_cfg.theta_max,
        deadband=float(np.mean(deadband_vec)),
        torque_lsb=base_cfg.torque_lsb,
        dt=base_cfg.dt,
        t_max=base_cfg.t_max,
        vel_tol=base_cfg.vel_tol,
        torque_tol=base_cfg.torque_tol,
        tau_max_per_unit=tau_max_vec,
        deadband_per_unit=deadband_vec,
    )
    return models, twin_cfg


def generate_synthetic_calibration_data(
    true_k_e: np.ndarray,
    true_tau_max: np.ndarray,
    true_deadband_v: np.ndarray,
    true_k_t: np.ndarray,
    true_enc_offset: np.ndarray,
    true_enc_noise: np.ndarray,
    r_motor_ohm: float = 4.0,
    seed: int = 123,
) -> CalibrationData:
    """Generate realistic synthetic benchtop force-gauge, motor, and encoder sweeps."""
    rng = np.random.default_rng(seed)
    n = len(true_k_e)
    units: list[UnitCalibrationRaw] = []
    hinge_angles = np.linspace(-np.pi / 3.0, np.pi / 3.0, 25)
    voltages = np.linspace(-10.0, 10.0, 81)

    for i in range(n):
        hinge_tq = true_k_e[i] * hinge_angles + rng.normal(0.0, 0.005, size=hinge_angles.shape)
        eff_v = np.sign(voltages) * np.maximum(0.0, np.abs(voltages) - true_deadband_v[i])
        currents = eff_v / r_motor_ohm + rng.normal(0.0, 0.003, size=voltages.shape)
        motor_tq = np.clip(
            true_k_t[i] * np.maximum(0.0, np.abs(eff_v) / r_motor_ohm) * np.sign(voltages),
            -true_tau_max[i],
            true_tau_max[i],
        ) + rng.normal(0.0, 0.003, size=voltages.shape)
        rest = true_enc_offset[i] + rng.normal(0.0, true_enc_noise[i], size=200)
        units.append(
            UnitCalibrationRaw(
                unit_id=i,
                hinge_angles_rad=hinge_angles.copy(),
                hinge_torques_nm=hinge_tq,
                motor_voltages_v=voltages.copy(),
                motor_currents_a=currents,
                motor_torques_nm=motor_tq,
                encoder_rest_rad=rest,
            )
        )
    return CalibrationData(units=units)
