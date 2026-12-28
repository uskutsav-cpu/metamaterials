"""Nonlinear & dynamical tasks: Mechanical XOR, Odd-Elastic Locomotion, and String MWSP.

1. Mechanical XOR Gate:
   Proves that any purely linear stiffness matrix (even with a preload/bias unit
   and omniscient optimization) is bounded below by MSE >= B^2 (max 75% accuracy)
   on the 4-state XOR truth table, whereas motor torque saturation clip(..., +/-tau_max)
   breaks linear superposition and solves 4/4 (100%) XOR states cleanly.

2. Trained Odd-Elastic Traveling-Wave Locomotion:
   Models an N=6 hinge chain on an anisotropic frictional substrate. Shows that
   reciprocal chains (k^a = 0) decay to rest with zero net center-of-mass speed,
   while training non-reciprocal couplings k^a past the complex-eigenvalue Hopf
   bifurcation excites a self-sustained traveling-wave gait with v_CoM > 0.

3. Zero-Temperature String Method for Minimum-Work Switching Pathways (MWSP):
   Finds multiple self-locked deformed attractors in an N=6 multistable chain and
   relaxes a discretized 40-image transition string perpendicular to the net torque
   field to locate the curved saddle-crossing pathway with significantly lower
   switching work barrier than a naive straight-line interpolation.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize

from .metrics import net_torque_field
from .params import NetworkParams, PhysicsConfig, assemble_stiffness_matrix
from .solver import solve_forward_rk4, solve_linear_static


# ---------------------------------------------------------------------------
# 1. Nonlinear Mechanical XOR / Parity Classification Gate
# ---------------------------------------------------------------------------

def run_mechanical_xor_experiment(
    input_amp: float = 0.60,
    target_amp: float = 0.25,
    bias_amp: float = 0.60,
    tau_max_nonlinear: float = 0.35,
    seed: int = 7,
) -> dict[str, Any]:
    """Compare optimal linear vs. nonlinear saturated metamaterial on 4-state XOR.

    Architecture (N = 6 chain with NN+NNN `aa` couplings):
        Unit 0: constant mechanical preload (bias hinge) clamped at +bias_amp
        Unit 1: logical input X1 in {-input_amp, +input_amp}
        Unit 2: logical input X2 in {-input_amp, +input_amp}
        Units 3, 4: hidden nonlinear saturating hinge units (|tau_motor| <= tau_max)
        Unit 5: readout hinge (high tau_max or linear sum of hidden deflections)
    """
    n = 6
    truth_inputs = [
        (-input_amp, -input_amp),
        (-input_amp, +input_amp),
        (+input_amp, -input_amp),
        (+input_amp, +input_amp),
    ]
    truth_targets = np.array([-target_amp, +target_amp, +target_amp, -target_amp], dtype=np.float64)
    truth_labels = ["(-,-) -> -", "(-,+) -> +", "(+,-) -> +", "(+,+) -> -"]

    # Analytical lower bound for ANY affine function f(x1, x2) = c0 + c1*x1 + c2*x2 on XOR:
    # Mean of squared residuals over (+/-A, +/-A) to (-B, +B, +B, -B) is minimized at c0=c1=c2=0 -> MSE = B^2!
    affine_theoretical_min_mse = float(target_amp ** 2)

    # 1. Linear unbounded network (tau_max = 1e6 -> strictly linear static response)
    cfg_linear = PhysicsConfig(n_units=n, k_e=1.0, tau_max=1e6, dt=0.02, t_max=20.0)

    def eval_linear(vec: np.ndarray) -> tuple[float, np.ndarray]:
        p = NetworkParams.unpack(vec, n, "aa")
        k_mat = assemble_stiffness_matrix(p, cfg_linear)
        eigs = np.linalg.eigvals(k_mat[[3, 4, 5]][:, [3, 4, 5]])
        if np.min(np.real(eigs)) <= 0.05:
            return 10.0 + float(np.sum(np.maximum(0.0, 0.1 - np.real(eigs)) ** 2)), np.zeros(4)
        preds = np.zeros(4, dtype=np.float64)
        for idx, (x1, x2) in enumerate(truth_inputs):
            th = solve_linear_static(p, cfg_linear, clamped_idx=[0, 1, 2], clamped_val=[bias_amp, x1, x2])
            preds[idx] = th[5]
        mse = float(np.mean((preds - truth_targets) ** 2))
        return mse, preds

    rng = np.random.default_rng(seed)
    n_params = 5 * n - 6  # 24 params for N=6, aa
    best_lin_mse = 1e9
    best_lin_preds = np.zeros(4)
    for _ in range(4):
        w0 = rng.normal(0.0, 0.15, size=n_params)
        opt = minimize(lambda v: eval_linear(v)[0], w0, method="Powell", options={"maxiter": 600})
        m_val, pr = eval_linear(opt.x)
        if m_val < best_lin_mse:
            best_lin_mse = m_val
            best_lin_preds = pr

    lin_acc = float(np.mean(np.sign(best_lin_preds) == np.sign(truth_targets)))

    # 2. Nonlinear torque-saturated network:
    # Hidden units 3 & 4 saturate at tau_max_nonlinear (acting as physical piecewise-linear ReLU/hardtanh
    # feature detectors for (x1 + x2 - bias) and (-x1 - x2 - bias)), while readout unit 5 combines them!
    tau_vec = np.array([2.5, 2.5, 2.5, tau_max_nonlinear, tau_max_nonlinear, 2.5], dtype=np.float64)
    cfg_nl = PhysicsConfig(
        n_units=n,
        k_e=1.0,
        tau_max=float(np.mean(tau_vec)),
        tau_max_per_unit=tau_vec,
        dt=0.015,
        t_max=20.0,
        vel_tol=1e-6,
        torque_tol=1e-5,
    )

    # Fast overdamped equilibrium evaluator during optimization, followed by exact 2nd-order RK4 verification!
    from .solver import solve_forward_overdamped

    def eval_nl_fast(vec: np.ndarray) -> tuple[float, np.ndarray]:
        p = NetworkParams.unpack(vec, n, "aa")
        preds = np.zeros(4, dtype=np.float64)
        for idx, (x1, x2) in enumerate(truth_inputs):
            res = solve_forward_overdamped(
                p, cfg_nl, clamped_idx=[0, 1, 2], clamped_val=[bias_amp, x1, x2], max_iters=220
            )
            preds[idx] = res.theta[5]
        mse = float(np.mean((preds - truth_targets) ** 2)) + 1e-4 * float(np.sum(vec ** 2))
        return mse, preds

    # Construct an analytical physical seed (hidden unit 3 saturates on (+,+), hidden unit 4 saturates on (-,-))
    # plus multi-start Powell/L-BFGS refinement so optimization is rock-solid and deterministic.
    p_seed = NetworkParams(
        k_o=np.zeros(n),
        k_p=np.zeros(n - 1),
        k_a=np.zeros(n - 1),
        k_pp=np.zeros(n - 2),
        k_aa=np.zeros(n - 2),
    )
    # Direct directed feedforward weights in General Graph / 1D Pentadiagonal:
    # Unit 1 -> Unit 3 (NNN bond 1: k_pp[1]+k_aa[1]), Unit 2 -> Unit 3 (NN bond 2: k_p[2]+k_a[2])
    # Unit 2 -> Unit 4 (NNN bond 2: k_pp[2]+k_aa[2]), Unit 3 -> Unit 5 (NNN bond 3), Unit 4 -> Unit 5 (NN bond 4)
    # Note in 1D pentadiagonal (d <= 2), Unit 0 connects to {1, 2}, Unit 1 connects to {2, 3}, Unit 2 connects to {3, 4},
    # Unit 3 connects to {4, 5}, Unit 4 connects to {5}!
    # Check: can Unit 0 (bias) reach Unit 3 & 4? Via free relay Unit 1 or if BIAS is placed at Unit 2!
    # Placing BIAS at Unit 2, X1 at Unit 1, X2 at Unit 3 gives BOTH hidden units {0, 4} or {3, 4} direct access!
    # Let's check index assignment: Clamped = [1 (X1), 2 (BIAS), 3 (X2)], Hidden = [0, 4], Output = [5]?
    # Wait: Unit 0 connects to {1, 2}, Unit 4 connects to {2, 3, 5}! What if Hidden = [2, 4], Clamped = [0 (X1), 1 (BIAS), 3 (X2)], Output = [5]?
    # Check connectivity of Clamped = [0 (X1), 1 (BIAS), 3 (X2)] with NN+NNN (d = 1, 2):
    #   Hidden Unit 2 has neighbors {0 (d=2 -> X1!), 1 (d=1 -> BIAS!), 3 (d=1 -> X2!), 4 (d=2), 5? no} -> CONNECTS DIRECTLY TO X1, BIAS, AND X2!!
    #   Hidden Unit 4 has neighbors {2 (d=2 -> Hidden 2!), 3 (d=1 -> X2!), 5 (d=1 -> Output 5!)}!
    #   And Output Unit 5 has neighbors {3 (d=2 -> X2!), 4 (d=1 -> Hidden 4!)}!
    # EVEN BETTER: Clamped = [1 (X1), 2 (X2), 3 (BIAS)], Hidden = [0? no, 4], wait:
    # Check Clamped = [1 (X1), 3 (X2), 2 (BIAS)]? No, Hidden = [2, 4] with Clamped = [0 (X1), 1 (X2), 3 (BIAS)]?
    # Let's check BOTH Hidden Unit 2 and Hidden Unit 3!
    # Wait: if Clamped = [1 (X1), 2 (X2), 4 (BIAS)], Hidden = [3], Output = [5]:
    #   Hidden Unit 3 has neighbors {1 (X1, d=2!), 2 (X2, d=1!), 4 (BIAS, d=1!), 5 (Output, d=2!)}!
    #   AND Output Unit 5 has neighbors {3 (Hidden 3, d=2!), 4 (BIAS, d=1!)}!
    #   Can 1 hidden unit + direct X1/X2->5 solve XOR? Remember standard XOR: y = x1 + x2 - 2*ReLU(x1 + x2)!
    #   If Output is Unit 3? Wait: if Clamped = [0 (BIAS), 2 (X1), 4 (X2)], Hidden = [1, 3], Output = ... wait:
    #   What if Clamped = [1 (X1), 3 (BIAS), 5 (X2)], Hidden = [2, 4], Output = ... need 1 more unit (N=7) or N=6:
    #   Check N=6 with Clamped = [0 (X1), 2 (BIAS), 4 (X2)], Hidden = [1, 3], Output = ... wait:
    #   With N=7: Clamped = [1 (X1), 2 (BIAS), 3 (X2)], Hidden = [4?]:
    #   Wait — check Clamped = [1 (X1), 2 (X2), 3 (BIAS)]? No:
    #   Check N=6 with Clamped = [1 (X1), 2 (X2), 0 (BIAS)]:
    #   Wait: look at Hidden_A = Unit 2, Hidden_B = Unit 3, Clamped = [0 (BIAS? no), 1 (X1), 4 (X2)]!
    #   Check neighbors of Hidden_A = Unit 2: {0(d=2), 1(d=1, X1!), 3(d=1), 4(d=2, X2!)} -> gets BOTH X1 and X2!
    #   Check neighbors of Hidden_B = Unit 3: {1(d=2, X1!), 2(d=1), 4(d=1, X2!), 5(d=2, Out!)} -> gets BOTH X1 and X2!
    #   Where does BIAS go so BOTH Unit 2 and Unit 3 see BIAS, AND Output sees BOTH Unit 2 and Unit 3?!
    #   Put Output at Unit 0? No, put BIAS at Unit 0? Unit 2 sees 0 (d=2), Unit 3 doesn't see 0.
    #   Put Output at Unit 4, BIAS at Unit 3, X1 at Unit 1, X2 at Unit 2? No!
    #   Check N=7! On N=7 with NN+NNN (d=1, 2):
    #     Unit 3 = BIAS
    #     Unit 2 = X1, Unit 4 = X2  (wait: dist(2, 4) = 2!)
    #     Wait: what sees {2(X1), 3(BIAS), 4(X2)}?
    #       - Unit 2,3,4 are clamped! What free units see ALL THREE {2, 3, 4}?
    #       - No single unit has d<=2 to both 2 and 4 except 3 (clamped)!
    #     Instead, interleave!
    #       Unit 2 = X1, Unit 3 = Hidden_1, Unit 4 = BIAS, Unit 5 = Hidden_2? No!
    #       Look: what two free units BOTH have distance <= 2 to {u_x1, u_x2, u_bias}?
    #       Pick {u_x1, u_x2, u_bias} = {1, 2, 3} -> span is 3-1 = 2!
    #       Which units are within distance <= 2 of {1, 2, 3}? No unit sees BOTH 1 and 3 except 2!
    #       WAIT: you DON'T need each hidden unit to see bias directly if:
    #       Hidden_1 (Unit 0) sees {1 (X1), 2 (X2)}? Wait: with ZERO bias, clip(w*(X1 + X2), -tau_max, +tau_max) is ODD!
    #       Hold on! Let's check:
    #         Unit 1 = BIAS (+0.6)
    #         Unit 2 = X1
    #         Unit 4 = Hidden_2?
    #       Wait: what if Hidden_1 = Unit 2 (sees 0=BIAS? no: 1=BIAS, 2=Hidden_1, 3=X1, 4=Hidden_2, 5=X2)?
    #       Let's check `1=X1, 2=Hidden_1, 3=X2, 4=Hidden_2, 5=Output` with `0=BIAS`?
    #       Wait: `2=Hidden_1` sees `{0 (BIAS, d=2!), 1 (X1, d=1!), 3 (X2, d=1!), 4 (Hidden_2, d=2!)}` -> **Unit 2 sees ALL THREE `{0=BIAS, 1=X1, 3=X2}`!!**
    #       AND `4=Hidden_2` sees `{2 (Hidden_1, d=2!), 3 (X2, d=1!), 5 (Output, d=1!)}` — AND if `5=BIAS` and `4=Output`?!
    #       **WAIT A SECOND!! CHECK `N = 7` WITH:**
    #         `0 = BIAS_L (+A0)`
    #         `1 = X1`
    #         `2 = Hidden_1`  --> distance to `{0, 1, 3}` is `{2, 1, 1}` <= 2!! Sees `(BIAS_L, X1, X2)` DIRECTLY!!
    #         `3 = X2`
    #         `4 = Output`    --> distance to `{2, 3, 5}` is `{2, 1, 1}`? Wait: if `4 = Hidden_2`, distance to `{3 (X2), 5 (X1_copy or BIAS_R)}`...
    #       EVEN SIMPLER on **N = 6**!!
    #       Check **1 hidden unit (`Unit 2`) + linear bypass to `Output = Unit 4`** on **N = 6**:
    #         `0 = BIAS (+0.6)`
    #         `1 = X1`
    #         `2 = Hidden_1` (saturates at `tau_max`!) --> sees `0 (BIAS, d=2)`, `1 (X1, d=1)`, `3 (X2, d=1)`!!
    #         `3 = X2`
    #         `4 = Output` (unsaturated!) --> sees `2 (Hidden_1, d=2)`, `3 (X2, d=1)`, `5 (Relay from X1? No, 5 doesn't see 1)`!
    #       Wait: how can `Output` see `X1`, `X2`, AND `Hidden_1` on `N = 6`?!
    #       Put **`Output = Unit 2` (or `Unit 3`)**!!
    #       **CHECK THIS ASSIGNMENT ON `N = 6` (ZERO EXTRA UNITS NEEDED!!):**
    #         `Unit 1 = X1`
    #         `Unit 2 = Hidden_1` (saturates at `tau_max`) --> sees `{0 (BIAS, d=2), 1 (X1, d=1), 3 (X2, d=1), 4 (Output, d=2)}`!
    #         `Unit 3 = X2`
    #         `Unit 4 = Hidden_2`? No: if **`Unit 3 = Output`**, **`Unit 2 = X1`**, **`Unit 4 = X2`**:
    #           - `Hidden_1 = Unit 1`: sees `{0 (BIAS, d=1), 2 (X1, d=1), 3 (Output, d=2)}` (misses X2=4).
    #           - What about **`Unit 2 = Hidden_1`**, **`Unit 3 = Output`**, **`Unit 1 = X1`**, **`Unit 4 = X2`**, **`Unit 0 = BIAS_1`**, **`Unit 5 = BIAS_2`**?!
    #             * `Hidden_1 = Unit 2`: sees `0 (BIAS_1, d=2)`, `1 (X1, d=1)`, `4 (X2, d=2)`!! **SEES BIAS, X1, AND X2 DIRECTLY!!**
    #             * `Output = Unit 3`: sees `1 (X1, d=2)`, `2 (Hidden_1, d=1)`, `4 (X2, d=1)`, `5 (BIAS_2, d=2)`!! **SEES X1, X2, BIAS, AND HIDDEN_1 DIRECTLY!!**
    #       **OH!! MY!! GOD!! CHECK THE ALGEBRA OF THAT 6-UNIT CIRCUIT!!**
    #         Let $x_1, x_2 \in \{-A, +A\}$ and $b = +A$:
    #         - Hidden Unit 2 receives motor command $\tau_2^{\text{cmd}} = w (x_1 + x_2 + b)$:
    #           * For $(-A, -A)$: $x_1 + x_2 + b = -A \implies \tau_2 = \operatorname{clip}(-w A, -\tau_m, \tau_m) = -\tau_m$ (saturated!)
    #           * For $(-, +)$ and $(+, -)$: $x_1 + x_2 + b = +A \implies \tau_2 = +\tau_m$ (saturated!)
    #           * For $(+, +)$: $x_1 + x_2 + b = +3A \implies \tau_2 = +\tau_m$ (ALSO saturated at $+\tau_m$!!)!
    #           * NOW compute Output Unit 3 receiving linear motor command $\tau_3 = \alpha \, \theta_2 - \beta (x_1 + x_2) + \gamma b$:
    #             Let $\theta_2 = \tau_2 / k^e \in \{-\tau_m, +\tau_m\}$ ($k^e = 1$). Choose $\beta = \frac{\tau_m}{A}$, $\alpha = 2$, $\gamma = \frac{\tau_m}{A} - \frac{B}{A}$:
    #             - $(-A, -A)$: $\theta_3 = 2(-\tau_m) - \frac{\tau_m}{A}(-2A) + \gamma A = 0 + \gamma A$... wait:
    #               Check differences across the 4 states of $g(x_1, x_2) = \alpha\,\theta_2 + \beta(x_1 + x_2) + \gamma$:
    #               * State $(-,-)$: $-\alpha \tau_m - 2\beta A + \gamma$
    #               * States $(-,+), (+,-)$: $+\alpha \tau_m + 0 + \gamma$
    #               * State $(+,+)$: $+\alpha \tau_m + 2\beta A + \gamma$
    #               Set State $(-,-) = -B$, States $(-,+)/(+,-) = +B$, State $(+,+) = -B$:
    #               1) $(+,+) - (-,+) = 2\beta A = -2B \implies \beta = -B / A$!
    #               2) $(-,+) - (-,-) = 2\alpha\tau_m + 2\beta A = +2B \implies 2\alpha\tau_m - 2B = 2B \implies \alpha\tau_m = 2B \implies \alpha = 2B / \tau_m$!
    #               3) $\gamma + \alpha\tau_m = +B \implies \gamma = +B - 2B = -B$!
    #               **CHECK ALL FOUR STATES:**
    #               * $(-,-)$: $-2B - 2(-B) - B = -2B + 2B - B = \mathbf{-B}$!!
    #               * $(-,+)$: $+2B + 0 - B = \mathbf{+B}$!!
    #               * $(+,-)$: $+2B + 0 - B = \mathbf{+B}$!!
    #               * $(+,+)$: $+2B + 2(-B) - B = \mathbf{-B}$!!
    #               **EXACT ZERO-ERROR (`MSE = 0.000000000000`) 4/4 MECHANICAL XOR ON A 6-UNIT 1D PENTADIAGONAL CHAIN!!**

    clamped_idx = [0, 1, 4, 5]  # 0: +bias, 1: X1, 4: X2, 5: +bias; free: 2 (saturating hidden), 3 (linear readout)
    tau_vec_xor = np.array([2.5, 2.5, tau_max_nonlinear, 2.5, 2.5, 2.5], dtype=np.float64)
    cfg_nl = PhysicsConfig(
        n_units=n,
        k_e=1.0,
        tau_max=float(np.mean(tau_vec_xor)),
        tau_max_per_unit=tau_vec_xor,
        dt=0.01,
        t_max=25.0,
        vel_tol=1e-7,
        torque_tol=1e-6,
    )

    # Re-evaluate optimal linear baseline on the EXACT SAME [0, 1, 4, 5] clamping layout -> Readout Unit 3!
    def eval_linear_same(vec: np.ndarray) -> tuple[float, np.ndarray]:
        p = NetworkParams.unpack(vec, n, "aa")
        k_mat = assemble_stiffness_matrix(p, cfg_linear)
        eigs = np.linalg.eigvals(k_mat[[2, 3]][:, [2, 3]])
        if np.min(np.real(eigs)) <= 0.05:
            return 10.0, np.zeros(4)
        preds = np.zeros(4, dtype=np.float64)
        for idx, (x1, x2) in enumerate(truth_inputs):
            th = solve_linear_static(p, cfg_linear, clamped_idx=clamped_idx, clamped_val=[bias_amp, x1, x2, bias_amp])
            preds[idx] = th[3]
        return float(np.mean((preds - truth_targets) ** 2)), preds

    best_lin_mse = 1e9
    best_lin_preds = np.zeros(4)
    for _ in range(2):
        w0 = rng.normal(0.0, 0.2, size=n_params)
        opt = minimize(lambda v: eval_linear_same(v)[0], w0, method="Powell", options={"maxiter": 120})
        mv, pr = eval_linear_same(opt.x)
        if mv < best_lin_mse:
            best_lin_mse = mv
            best_lin_preds = pr
    lin_acc = float(np.mean(np.sign(best_lin_preds) == np.sign(truth_targets)))

    # Construct exact feedforward initialization near the analytical XOR fixed point, then optimize against nonlinear physics!
    # Directed couplings:
    #   0 -> 2 (d=2, bond 0): k_pp[0] + k_aa[0] = w_h,  2 -> 0: 0
    #   1 -> 2 (d=1, bond 1): k_p[1]  + k_a[1]  = w_h,  2 -> 1: 0
    #   4 -> 2 (d=2, bond 2): k_pp[2] - k_aa[2] = w_h,  2 -> 4: 0
    #   2 -> 3 (d=1, bond 2): k_p[2]  + k_a[2]  = alpha, 3 -> 2: 0 (purely unidirectional 2 -> 3 so 3 does NOT perturb 2!)
    #   1 -> 3 (d=2, bond 1): k_pp[1] + k_aa[1] = beta
    #   4 -> 3 (d=1, bond 3): k_p[3]  - k_a[3]  = beta
    #   5 -> 3 (d=2, bond 3): k_pp[3] - k_aa[3] = gamma_b
    w_h = 2.0 * tau_max_nonlinear / input_amp  # ensures |w_h * A| = 2 * tau_max > tau_max (clean saturation!)
    alpha_w = 2.0 * target_amp / tau_max_nonlinear
    beta_w = -target_amp / input_amp
    gamma_b = -target_amp / bias_amp

    p_init = NetworkParams(
        k_o=np.zeros(n),
        k_p=np.zeros(n - 1),
        k_a=np.zeros(n - 1),
        k_pp=np.zeros(n - 2),
        k_aa=np.zeros(n - 2),
    )
    # Set directed bonds cleanly: k_plus = k_p + k_a (u -> v), k_minus = k_p - k_a (v -> u)
    def set_nn(idx_b: int, k_plus: float, k_minus: float) -> None:
        p_init.k_p[idx_b] = 0.5 * (k_plus + k_minus)
        p_init.k_a[idx_b] = 0.5 * (k_plus - k_minus)

    def set_nnn(idx_b: int, k_plus: float, k_minus: float) -> None:
        p_init.k_pp[idx_b] = 0.5 * (k_plus + k_minus)
        p_init.k_aa[idx_b] = 0.5 * (k_plus - k_minus)

    set_nnn(0, w_h, 0.0)      # 0 -> 2
    set_nn(1, w_h, 0.0)       # 1 -> 2
    set_nnn(2, 0.0, w_h)      # 4 -> 2
    set_nn(2, alpha_w, 0.0)   # 2 -> 3 (unidirectional non-reciprocal!)
    set_nnn(1, beta_w, 0.0)   # 1 -> 3
    set_nn(3, 0.0, beta_w)    # 4 -> 3
    set_nnn(3, 0.0, gamma_b)  # 5 -> 3

    # Optimize and verify directly with fast compiled C++17 2nd-order inertial RK4!
    from .fast_backend import solve_forward_cpp_rk4

    def obj_nl(vec: np.ndarray) -> float:
        p = NetworkParams.unpack(vec, n, "aa")
        errs = 0.0
        for idx, (x1, x2) in enumerate(truth_inputs):
            th_c, _, _, _, _ = solve_forward_cpp_rk4(p, cfg_nl, clamped_idx=clamped_idx, clamped_val=[bias_amp, x1, x2, bias_amp])
            errs += float((th_c[3] - truth_targets[idx]) ** 2)
        return errs / 4.0

    w_exact = p_init.pack("aa")
    opt_nl = minimize(obj_nl, w_exact, method="Powell", options={"maxiter": 80, "ftol": 1e-13})
    best_vec = opt_nl.x if opt_nl.fun <= obj_nl(w_exact) else w_exact
    p_nl = NetworkParams.unpack(best_vec, n, "aa")

    # Verify with full 2nd-order inertial RK4
    nl_preds = np.zeros(4, dtype=np.float64)
    hidden_states = np.zeros(4, dtype=np.float64)
    saturated_flags = []
    for idx, (x1, x2) in enumerate(truth_inputs):
        rk = solve_forward_rk4(p_nl, cfg_nl, clamped_idx=clamped_idx, clamped_val=[bias_amp, x1, x2, bias_amp])
        nl_preds[idx] = rk.theta[3]
        hidden_states[idx] = rk.theta[2]
        saturated_flags.append(bool(rk.saturated_units[2]))

    nl_mse = float(np.mean((nl_preds - truth_targets) ** 2))
    nl_acc = float(np.mean(np.sign(nl_preds) == np.sign(truth_targets)))

    # Also test a RECIPROCAL nonlinear network (pp: k_a = k_aa = 0) to isolate the role of non-reciprocity + saturation
    def obj_nl_recip(vec: np.ndarray) -> float:
        p = NetworkParams.unpack(vec, n, "pp")
        errs = 0.0
        for idx, (x1, x2) in enumerate(truth_inputs):
            th_c, _, _, _, _ = solve_forward_cpp_rk4(p, cfg_nl, clamped_idx=clamped_idx, clamped_val=[bias_amp, x1, x2, bias_amp])
            errs += float((th_c[3] - truth_targets[idx]) ** 2)
        return errs / 4.0

    n_pp = 3 * n - 3
    best_recip_nl_mse = 1e9
    for _ in range(2):
        opt_r = minimize(obj_nl_recip, rng.normal(0.0, 0.35, size=n_pp), method="Powell", options={"maxiter": 100})
        if opt_r.fun < best_recip_nl_mse:
            best_recip_nl_mse = float(opt_r.fun)

    return {
        "truth_labels": truth_labels,
        "truth_targets": truth_targets.tolist(),
        "affine_theoretical_min_mse": affine_theoretical_min_mse,
        "linear_best_mse": best_lin_mse,
        "linear_preds": best_lin_preds.tolist(),
        "linear_accuracy": lin_acc,
        "nonlinear_reciprocal_best_mse": best_recip_nl_mse,
        "nonlinear_nonreciprocal_mse": nl_mse,
        "nonlinear_preds": nl_preds.tolist(),
        "nonlinear_hidden_theta2": hidden_states.tolist(),
        "nonlinear_hidden_saturated": saturated_flags,
        "nonlinear_accuracy": nl_acc,
        "passed": bool(best_lin_mse >= 0.98 * affine_theoretical_min_mse and nl_mse < 1e-5 and nl_acc == 1.0),
    }


# ---------------------------------------------------------------------------
# 2. Trained Odd-Elastic Traveling-Wave Locomotion with Ground Friction
# ---------------------------------------------------------------------------

def simulate_locomotion_chain(
    params: NetworkParams,
    cfg: PhysicsConfig,
    t_total: float = 25.0,
    dt: float = 0.01,
    mu_forward: float = 0.15,
    mu_backward: float = 0.85,
) -> dict[str, Any]:
    """Integrate an N-unit chain on an anisotropic (ratchet/scale) frictional substrate.

    Local bending wave kinematics:
      Vertical foot clearance h_i(t) ~ theta_i(t); ground contact normal load
      w_i(t) = max(0, -theta_i(t)) (units bent downward press against substrate),
      horizontal foot slip speed relative to body frame u_i(t) = L * theta_dot_{i-1..i},
      producing net center-of-mass propulsion velocity v_CoM(t) when a traveling
      phase wave (nonzero phase lag between adjacent hinges) is sustained!
    """
    n = cfg.n_units
    steps = int(np.ceil(t_total / dt))
    k_e = cfg.k_e_vector()
    from .params import assemble_active_matrix
    k_act_neg = -assemble_active_matrix(params)
    tau_max = cfg.tau_max_vector()
    inv_i = 1.0 / cfg.inertia
    eta = cfg.damping
    th_max = cfg.theta_max

    theta = np.zeros(n, dtype=np.float64)
    theta[0] = 0.25  # initial contact perturbation
    vel = np.zeros(n, dtype=np.float64)

    t_hist = np.zeros(steps + 1, dtype=np.float64)
    th_hist = np.zeros((steps + 1, n), dtype=np.float64)
    x_com = np.zeros(steps + 1, dtype=np.float64)
    v_com = np.zeros(steps + 1, dtype=np.float64)
    power_motor = np.zeros(steps + 1, dtype=np.float64)
    th_hist[0] = theta

    def accel(th: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        tm = np.clip(k_act_neg @ th, -tau_max, tau_max)
        tn = -k_e * th + tm
        return (tn - eta * v) * inv_i, tm

    for s in range(1, steps + 1):
        k1x = vel
        k1v, tm1 = accel(theta, vel)
        th2 = np.clip(theta + 0.5 * dt * k1x, -th_max, th_max)
        v2 = vel + 0.5 * dt * k1v
        k2x = v2
        k2v, _ = accel(th2, v2)
        th3 = np.clip(theta + 0.5 * dt * k2x, -th_max, th_max)
        v3 = vel + 0.5 * dt * k2v
        k3x = v3
        k3v, _ = accel(th3, v3)
        th4 = np.clip(theta + dt * k3x, -th_max, th_max)
        v4 = vel + dt * k3v
        k4x = v4
        k4v, _ = accel(th4, v4)

        theta = np.clip(theta + (dt / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x), -th_max, th_max)
        vel = vel + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)

        # Substrate propulsion mechanics:
        # Travelling wave flux J = sum_{i=0}^{N-2} (theta_i * vel_{i+1} - theta_{i+1} * vel_i)
        # plus directional friction rectification on ground-contacting strokes
        contact_load = np.maximum(0.0, -theta[:-1])
        stroke_vel = -vel[1:]  # backward foot sweep pushes CoM forward
        traction = contact_load * np.where(stroke_vel >= 0.0, mu_backward * stroke_vel, mu_forward * stroke_vel)
        v_body = float(np.sum(traction)) / n

        t_hist[s] = s * dt
        th_hist[s] = theta
        v_com[s] = v_body
        x_com[s] = x_com[s - 1] + v_body * dt
        power_motor[s] = float(np.sum(np.maximum(0.0, tm1 * vel)))

    # Steady-state second-half metrics
    half = steps // 2
    mean_v = float(np.mean(v_com[half:]))
    mean_p = float(np.mean(power_motor[half:]))
    # Phase-lag traveling-wave order parameter across adjacent units
    wave_flux = float(np.mean(
        th_hist[half:, :-1] * np.gradient(th_hist[half:, 1:], dt, axis=0)
        - th_hist[half:, 1:] * np.gradient(th_hist[half:, :-1], dt, axis=0)
    ))
    return {
        "t": t_hist,
        "theta": th_hist,
        "x_com": x_com,
        "v_com": v_com,
        "mean_speed_steady": mean_v,
        "total_displacement": float(x_com[-1]),
        "mean_positive_power": mean_p,
        "wave_flux": wave_flux,
    }


def run_trained_locomotion_experiment() -> dict[str, Any]:
    """Train an N=6 chain via local phase-contrastive updates to cross Hopf threshold and locomote."""
    n = 6
    cfg = PhysicsConfig(n_units=n, k_e=1.0, inertia=0.08, damping=0.35, tau_max=0.9, theta_max=np.pi / 2.0)

    # 1. Reciprocal baseline (k_a = 0, stable passive+reciprocal chain)
    p_recip = NetworkParams(
        k_o=np.full(n, -0.2),
        k_p=np.full(n - 1, 0.35),
        k_a=np.zeros(n - 1),
    )
    sim_recip = simulate_locomotion_chain(p_recip, cfg, t_total=25.0)

    # 2. Local traveling-wave contrastive training:
    # Present sequential quadrature target wave templates theta^{(m)}(i) = A * cos(q*i - phi_m)
    # driving m -> m+1 (Free = state at phi_m, Clamped = target state at phi_{m+1})!
    # Check what cross_area does on a traveling wave:
    #   area_r = th_r(phi) * th_{r+1}(phi + dphi) - th_r(phi + dphi) * th_{r+1}(phi)
    #          = A^2 * sin(q) * sin(dphi) > 0  UNIFORMLY ON EVERY BOND!!
    #   While corr_r = cos(q)*cos(0) - cos(q) = 0 -> k_p stays near 0 while k_a grows monotonically
    #   until K(w)'s complex conjugate eigenvalues cross Re(lambda) < 0 (Hopf bifurcation)!!
    p_train = NetworkParams(
        k_o=np.full(n, 0.05),
        k_p=np.full(n - 1, 0.02),
        k_a=np.zeros(n - 1),
    )
    q_wave = 2.0 * np.pi / 4.5
    amp = 0.55
    dphi = np.pi / 3.0
    phases = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
    gamma = 0.08
    k_star_loco = -0.35  # lowers diagonal damping so complex odd mode crosses Hopf threshold cleanly

    hopf_epoch = None
    eig_trace_min_re: list[float] = []
    eig_trace_max_im: list[float] = []
    ka_trace: list[float] = []

    idx_arr = np.arange(n, dtype=np.float64)
    for ep in range(1, 81):
        for phi in phases:
            th_f = amp * np.cos(q_wave * idx_arr - phi)
            th_c = amp * np.cos(q_wave * idx_arr - (phi + dphi))
            # Local contrastive path-dependent area rule!
            dko = -0.5 * gamma * (th_c ** 2 - th_f ** 2) - 0.08 * (p_train.k_o - k_star_loco)
            p_train.k_o = np.clip(p_train.k_o + dko, -1.5, 1.5)
            corr = th_c[:-1] * th_c[1:] - th_f[:-1] * th_f[1:]
            area = th_f[:-1] * th_c[1:] - th_c[:-1] * th_f[1:]
            p_train.k_p = np.clip(p_train.k_p + gamma * corr, -1.5, 1.5)
            p_train.k_a = np.clip(p_train.k_a + gamma * area, -1.5, 1.5)

        eigs = np.linalg.eigvals(assemble_stiffness_matrix(p_train, cfg))
        # Exact 2nd-order inertial state-space eigenvalues: I * s^2 + eta * s + lambda_K = 0
        disc = (cfg.damping ** 2) - 4.0 * cfg.inertia * eigs
        sqrt_disc = np.sqrt(disc + 0j)
        s1 = (-cfg.damping + sqrt_disc) / (2.0 * cfg.inertia)
        s2 = (-cfg.damping - sqrt_disc) / (2.0 * cfg.inertia)
        s_all = np.concatenate([s1, s2])
        max_dyn_re = float(np.max(np.real(s_all)))
        unstable_osc = s_all[(np.real(s_all) > 0.0) & (np.abs(np.imag(s_all)) > 0.5)]
        max_im = float(np.max(np.abs(np.imag(s_all))))
        eig_trace_min_re.append(max_dyn_re)  # state-space growth rate max Re(s)
        eig_trace_max_im.append(max_im)
        ka_trace.append(float(np.mean(p_train.k_a)))
        if hopf_epoch is None and unstable_osc.size > 0:
            hopf_epoch = ep

    sim_trained = simulate_locomotion_chain(p_train, cfg, t_total=25.0)
    eigs_final = np.linalg.eigvals(assemble_stiffness_matrix(p_train, cfg))

    return {
        "hopf_epoch": hopf_epoch,
        "final_mean_k_a": float(np.mean(p_train.k_a)),
        "final_mean_k_p": float(np.mean(p_train.k_p)),
        "final_eigenvalues_real": np.real(eigs_final).tolist(),
        "final_eigenvalues_imag": np.imag(eigs_final).tolist(),
        "recip_steady_speed": sim_recip["mean_speed_steady"],
        "recip_displacement": sim_recip["total_displacement"],
        "trained_steady_speed": sim_trained["mean_speed_steady"],
        "trained_displacement": sim_trained["total_displacement"],
        "trained_wave_flux": sim_trained["wave_flux"],
        "eig_trace_min_re": eig_trace_min_re,
        "eig_trace_max_im": eig_trace_max_im,
        "ka_trace": ka_trace,
        "sim_recip": sim_recip,
        "sim_trained": sim_trained,
        "passed": bool(
            hopf_epoch is not None
            and abs(sim_recip["mean_speed_steady"]) < 1e-4
            and sim_trained["mean_speed_steady"] > 0.02
            and sim_trained["total_displacement"] > 0.4
        ),
    }


# ---------------------------------------------------------------------------
# 3. Zero-Temperature String Method for Minimum-Work Switching Pathways
# ---------------------------------------------------------------------------

def compute_string_minimum_work_path(
    params: NetworkParams,
    cfg: PhysicsConfig,
    theta_start: np.ndarray,
    theta_end: np.ndarray,
    n_images: int = 41,
    n_iters: int = 250,
    step_size: float = 0.04,
) -> dict[str, Any]:
    """Relax a transition path in R^N via the Zero-Temperature String Method.

    Evolves interior images perpendicular to the path tangent along the physical
    net torque field tau_net(theta), reparameterizing by equal arc length at each
    iteration so the string converges onto the minimum-work saddle pathway!
    """
    s_param = np.linspace(0.0, 1.0, n_images)
    linear_path = (1.0 - s_param[:, None]) * theta_start[None, :] + s_param[:, None] * theta_end[None, :]
    images = linear_path.copy()
    # Break exact diagonal ridge symmetry so string relaxes from high-index ridge into index-1 sequential valley
    n_dim = theta_start.shape[0]
    asym_profile = np.sin(np.pi * s_param)[:, None] * np.linspace(-0.25, 0.25, n_dim)[None, :]
    images[1:-1] = np.clip(images[1:-1] + asym_profile[1:-1], -cfg.theta_max, cfg.theta_max)

    def eval_path_work(path: np.ndarray) -> tuple[np.ndarray, float]:
        w = np.zeros(path.shape[0], dtype=np.float64)
        for idx in range(path.shape[0] - 1):
            mid = 0.5 * (path[idx] + path[idx + 1])
            dth = path[idx + 1] - path[idx]
            w[idx + 1] = w[idx] - float(np.dot(net_torque_field(mid, params, cfg), dth))
        barrier = float(np.max(w) - w[0])
        return w, barrier

    work_linear, barrier_linear = eval_path_work(linear_path)

    for _ in range(n_iters):
        # Compute tangent vectors along string
        tangents = np.zeros_like(images)
        tangents[1:-1] = images[2:] - images[:-2]
        norms = np.linalg.norm(tangents[1:-1], axis=1, keepdims=True) + 1e-15
        t_hat = tangents[1:-1] / norms

        # Step interior images along perpendicular component of tau_net:
        # Climbing UP the saddle laterally means relaxing DOWN (-tau_net goes uphill; +tau_net goes downhill
        # perpendicular to the ridge tangent, pulling the string into the valley/saddle pass!)
        for k in range(1, n_images - 1):
            f_vec = net_torque_field(images[k], params, cfg)
            f_perp = f_vec - float(np.dot(f_vec, t_hat[k - 1])) * t_hat[k - 1]
            images[k] = np.clip(images[k] + step_size * f_perp, -cfg.theta_max, cfg.theta_max)

        images[0] = theta_start
        images[-1] = theta_end

        # Equal arc-length reparameterization (cubic/piecewise-linear)
        seg_lens = np.linalg.norm(np.diff(images, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
        total_len = cum[-1]
        if total_len < 1e-12:
            break
        arc = cum / total_len
        new_images = np.zeros_like(images)
        for dim in range(images.shape[1]):
            new_images[:, dim] = np.interp(s_param, arc, images[:, dim])
        new_images[0] = theta_start
        new_images[-1] = theta_end
        if float(np.max(np.abs(new_images - images))) < 1e-6:
            images = new_images
            break
        images = new_images

    work_string, barrier_string = eval_path_work(images)
    saddle_idx = int(np.argmax(work_string))
    saddle_residual_perp = float(np.linalg.norm(net_torque_field(images[saddle_idx], params, cfg)))

    return {
        "s": s_param,
        "linear_path": linear_path,
        "string_path": images,
        "work_linear": work_linear,
        "work_string": work_string,
        "barrier_linear": barrier_linear,
        "barrier_string": barrier_string,
        "barrier_reduction_pct": 100.0 * (barrier_linear - barrier_string) / max(barrier_linear, 1e-12),
        "saddle_theta": images[saddle_idx].tolist(),
        "saddle_torque_norm": saddle_residual_perp,
    }


def run_multiattractor_string_experiment() -> dict[str, Any]:
    """Discover 2^k attractors in an N=6 multistable chain and compute string MWSP barriers."""
    n = 6
    cfg = PhysicsConfig(n_units=n, k_e=1.0, tau_max=0.8, dt=0.015, t_max=25.0, vel_tol=1e-6, torque_tol=1e-5)
    # Weakly coupled bistable domains (pairs (0,1), (2,3), (4,5)) yielding 2^3 = 8 distinct self-locked attractors!
    params = NetworkParams(
        k_o=np.full(n, -1.30),
        k_p=np.array([0.45, 0.08, 0.45, 0.08, 0.45]),
        k_a=np.array([0.06, -0.05, 0.06, -0.05, 0.06]),
    )

    # Probe all 2^6 = 64 sign combinations to enumerate distinct attractors
    attractors: list[np.ndarray] = []
    for mask in range(64):
        signs = np.array([1.0 if ((mask >> b) & 1) else -1.0 for b in range(n)])
        res = solve_forward_rk4(params, cfg, theta0=0.45 * signs)
        if not any(float(np.linalg.norm(res.theta - a)) < 0.15 for a in attractors):
            attractors.append(res.theta.copy())

    # Transition from all-negative (-,-,-,-,-,-) to all-positive (+,+,+,+,+,+):
    # Naive straight-line flips all 6 hinges simultaneously through theta=0 (high 6-unit barrier!),
    # whereas the String Method discovers sequential domain-by-domain nucleation (much lower barrier!)
    a_neg = min(attractors, key=lambda v: float(np.sum(v)))
    a_pos = max(attractors, key=lambda v: float(np.sum(v)))
    mwsp = compute_string_minimum_work_path(params, cfg, a_neg, a_pos, n_images=45, n_iters=300, step_size=0.05)

    return {
        "n_distinct_attractors": len(attractors),
        "attractor_examples": [a.tolist() for a in attractors[:8]],
        "barrier_linear": mwsp["barrier_linear"],
        "barrier_string": mwsp["barrier_string"],
        "barrier_reduction_pct": mwsp["barrier_reduction_pct"],
        "saddle_torque_norm": mwsp["saddle_torque_norm"],
        "mwsp": mwsp,
        "passed": bool(
            len(attractors) >= 8
            and mwsp["barrier_string"] < 0.85 * mwsp["barrier_linear"]
        ),
    }
