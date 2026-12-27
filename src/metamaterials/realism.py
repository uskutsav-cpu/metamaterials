"""Hardware-realism perturbations for Phase 3 Module 6 stress tests."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .params import PhysicsConfig


@dataclass
class RealismConfig:
    """Hardware non-idealities mimicking a physical benchtop hinge chain."""

    encoder_noise_std: float = 0.0   # sigma_theta (rad)
    torque_lsb: float = 0.0          # PWM / torque quantization step
    deadband: float = 0.0            # motor deadband magnitude
    k_e_mismatch_frac: float = 0.0   # e.g. 0.05 for +/-5% per-hinge k^e variation
    clamp_error_std: float = 0.0     # jig / human clamping placement noise (rad)
    name: str = "ideal"


def make_realistic_physics_config(
    base_cfg: PhysicsConfig,
    realism: RealismConfig,
    rng: np.random.Generator | None = None,
) -> PhysicsConfig:
    """Apply unit-to-unit passive stiffness mismatch, deadband, and PWM quantization."""
    gen = np.random.default_rng(0) if rng is None else rng
    k_e_vec = base_cfg.k_e_vector()
    if realism.k_e_mismatch_frac > 0.0:
        offsets = gen.uniform(
            -realism.k_e_mismatch_frac,
            +realism.k_e_mismatch_frac,
            size=base_cfg.n_units,
        )
        k_e_vec = k_e_vec * (1.0 + offsets)
    return replace(
        base_cfg,
        k_e=k_e_vec,
        deadband=max(base_cfg.deadband, realism.deadband),
        torque_lsb=max(base_cfg.torque_lsb, realism.torque_lsb),
    )


def apply_angle_noise(
    theta: np.ndarray,
    sigma_theta: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Inject additive Gaussian encoder noise."""
    if sigma_theta <= 0.0:
        return theta
    return theta + rng.normal(0.0, sigma_theta, size=theta.shape)


def apply_clamp_error(
    angles: np.ndarray,
    sigma_clamp: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Inject repeatability error from removable clamping jigs or manual stops."""
    if sigma_clamp <= 0.0:
        return angles
    return angles + rng.normal(0.0, sigma_clamp, size=angles.shape)


def apply_hardware_realism(
    base_cfg: PhysicsConfig,
    realism: RealismConfig,
    seed: int = 0,
) -> PhysicsConfig:
    """Convenience wrapper returning a perturbed PhysicsConfig with fixed seed."""
    return make_realistic_physics_config(base_cfg, realism, rng=np.random.default_rng(seed))


def default_stress_suite() -> list[RealismConfig]:
    """Progressive perturbation sweep from ideal simulation to full benchtop realism."""
    return [
        RealismConfig(name="ideal"),
        RealismConfig(encoder_noise_std=1e-3, name="encoder_1mrad"),
        RealismConfig(encoder_noise_std=5e-3, name="encoder_5mrad"),
        RealismConfig(torque_lsb=0.01, name="pwm_quant_0.01"),
        RealismConfig(deadband=0.02, name="deadband_0.02"),
        RealismConfig(k_e_mismatch_frac=0.05, name="ke_mismatch_5pct"),
        RealismConfig(clamp_error_std=0.01, name="clamp_err_10mrad"),
        RealismConfig(
            encoder_noise_std=5e-3,
            torque_lsb=0.01,
            deadband=0.02,
            k_e_mismatch_frac=0.05,
            clamp_error_std=0.01,
            name="combined_benchtop",
        ),
    ]
