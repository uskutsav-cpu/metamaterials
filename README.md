# Physical Contrastive Learning in Non-Reciprocal Elastic Metamaterials

End-to-end simulation, local physical learning engine, centralized ground-truth oracle baselines, six-module verification/ablation/stress-test suite, decentralized C++17 microcontroller firmware, and calibrated sim-to-real digital-twin pipeline for motorized flexural-hinge metamaterial chains.

---

## Architecture & Repository Layout

```text
metamaterials/
├── docs/
│   ├── MATHEMATICAL_FORMULATION.md    # Phase 1 full equations, Gershgorin disks, path-dependent rule
│   └── BENCHTOP_PROTOCOL.md           # Phase 4 BOM, decentralized UART/SPI topology, calibration & recall protocol
├── src/metamaterials/
│   ├── params.py                      # PhysicsConfig, NetworkParams, WiringMode (p, a, pp, aa), K(w) assembly
│   ├── solver.py                      # Nonlinear damped ODE solver (RK4, implicit Radau IVP, overdamped eq), sanity checks
│   ├── tasks.py                       # Task A (monostable), Task B (conflicting non-reciprocal), Task C (capacity), Task D (stability)
│   ├── learning.py                    # Alternating Free/Clamped loop, local path-dependent rule, Gershgorin k_i^o update, SciPy & PyTorch oracles
│   ├── metrics.py                     # Eigenvalue spectra, Gershgorin margins, cosine similarity, switching work barrier, odd loop work
│   ├── realism.py                     # Module 6 hardware non-idealities (encoder noise, PWM quantization, deadband, +/-5% k^e mismatch, clamp jitter)
│   ├── calibration.py                 # Phase 4 per-unit system ID (OLS k_i^e, deadband, K_t, tau_max, encoder zeroing) -> digital twin
│   └── experiments.py                 # Reproducible orchestrators & publication figure generators for Phases 1, 3, and 4
├── firmware/
│   ├── include/unit_cell.hpp          # Portable C++17 strictly local hinge controller & contrastive learning rule
│   ├── arduino/hinge_node.ino         # Ready-to-flash Arduino/ESP32 sketch (AS5600 encoder, H-bridge PWM, neighbor UARTs, TX-only logger)
│   ├── test_hil_sim.cpp               # Host-compilable multi-node HIL simulator verifying strictly local neighbor message passing
│   └── CMakeLists.txt
├── scripts/
│   ├── run_phase1_checks.py           # Phase 1 Maxwell-Betti reciprocity & 2-unit bistability checks
│   ├── run_phase3_suite.py            # Phase 3 six-module verification, ablation, 500-trial capacity & stress-test suite
│   └── run_phase4_digital_twin.py     # Phase 4 synthetic system ID, digital-twin parity, recall (gamma=0), reflex & locomotion
├── tests/                             # 14 automated pytest unit & integration tests (including C++ HIL compilation check)
└── results/                           # Verified JSON summaries, 500-trial NPZ archive, and publication PNG figures
```

---

## Phase 1: Mathematical Formulation & Nonlinear Forward Physics Engine

Each hinge unit $i \in \{1, \dots, N\}$ evolves under the damped nonlinear equation of motion with motor torque saturation $\pm\tau_{\max}$ and hard angular stops $\delta\theta_i \in [-\theta_{\max}, +\theta_{\max}]$:

$$I \ddot{\theta}_i + \eta \dot{\theta}_i = -k_i^e \delta\theta_i + \operatorname{clip}\!\left(\tau_i^{\text{motor}}(\delta\boldsymbol{\theta}; \mathbf{w}),\, -\tau_{\max},\, +\tau_{\max}\right) + \tau_i^{\text{ext}}$$

where $K(\mathbf{w}) = \operatorname{diag}(\mathbf{k}^e) + K_{\text{active}}(\mathbf{w})$ separates passive flexural stiffness $k_i^e > 0$ from active motor couplings $(k_i^o, k_i^p, k_i^a, k_i^{pp}, k_i^{aa})$, and $\tau_i^{\text{motor}} = -(K_{\text{active}}(\mathbf{w})\,\delta\boldsymbol{\theta})_i$. Full derivations are in [`docs/MATHEMATICAL_FORMULATION.md`](docs/MATHEMATICAL_FORMULATION.md).

### Verified Sanity-Check Results ([`results/phase1_summary.json`](results/phase1_summary.json))

- **Reciprocity & Maxwell-Betti Symmetry** ($N = 6$, $k_i^a = k_i^{aa} = 0$): $\|K - K^T\|_\infty = 0.0$; finite-difference compliance asymmetry $\|C - C^T\|_\infty = 5.84 \times 10^{-8}$ (RK4) and $6.53 \times 10^{-8}$ (implicit Radau `solve_ivp`), matching $K^{-1}$ to $< 9.1 \times 10^{-8}$.
- **2-Unit Bistable Exponential Amplification & Locking** ($k^e = 1.0, k_i^o = -1.1 < -k^e, k_0^p = 0.3, \tau_{\max} = 0.8$): spectrum $\lambda = \{-0.400, +0.200\}$ (one negative real eigenvalue); $\pm 10^{-4}\text{ rad}$ nudges amplify at $r_{\text{sim}} = 0.744562643\text{ s}^{-1}$ vs. analytical $r_{\text{theory}} = 0.744562647\text{ s}^{-1}$ (9-digit agreement) and lock at $\delta\boldsymbol{\theta}^{\text{eq}} = \pm(0.800000, 0.800000)\text{ rad} = \pm\tau_{\max}/k^e$ (error $3.52 \times 10^{-8}\text{ rad}$).
- **RK4 vs. Implicit `solve_ivp` Parity**: max equilibrium discrepancy $9.42 \times 10^{-10}\text{ rad}$.

![Phase 1 Sanity Checks](results/figures/phase1_sanity_checks.png)

---

## Phase 2 & Phase 3: Local Contrastive Learning, Centralized Oracles & Six-Module Verification Matrix

During each alternating epoch and target $m \in \{1, \dots, N_T\}$, the network relaxes to a **Free** equilibrium $\delta\boldsymbol{\theta}^F$ (inputs $\mathcal{I}^{(m)}$ clamped) and a **Clamped** equilibrium $\delta\boldsymbol{\theta}^C$ (inputs $\mathcal{I}^{(m)}$ and outputs $\mathcal{O}^{(m)}$ clamped or weakly nudged), then applies strictly local updates:

$$\Delta k_i^o = -\frac{\gamma}{2}\left[(\delta\theta_i^C)^2 - (\delta\theta_i^F)^2\right] - 2\gamma_{\text{reg}}(k_i^o - k^*)$$
$$\Delta k_r^p = +\gamma\left(\delta\theta_r^C \delta\theta_s^C - \delta\theta_r^F \delta\theta_s^F\right), \qquad \Delta k_r^a = +\gamma\left(\delta\theta_r^F \delta\theta_s^C - \delta\theta_r^C \delta\theta_s^F\right)$$

(alongside selectable discrete direction-tracking estimators `delta_mag` and `wave_arrival` with $\alpha_r \in \{+1, -1\}$), benchmarked directly against omniscient **SciPy L-BFGS-B** and **PyTorch autodiff** centralized solvers.

### Summary of All Six Test Modules ([`results/phase3_summary.json`](results/phase3_summary.json))

| Module | Setup | Measured Result | Status |
| :--- | :--- | :--- | :--- |
| **1. Gradient & Toy Check** | $N=2$, reciprocal (`p`), 10 random states | Weak-nudge cosine similarity vs. $-\nabla_{\mathbf{w}}\text{MSE}$: **min = `0.99999993`**, **mean = `0.99999997`** (hard-clamp `0.9455` > `0.90`). Task A MSE: local `3.44e-16`, SciPy `1.04e-15`, PyTorch `1.11e-24` | **PASS** |
| **2. Architecture Ablation** | $N=6$ and $N=10$ conflicting swapped-I/O Task B (`p`, `pp`, `a`, `aa`) | **$N=6$**: `p = 2.51e+00`, `pp = 1.58e+00` vs. **`a = 2.68e-08`**, **`aa = 1.12e-10`** ($\min\operatorname{Re}\lambda > +0.074$, opposite-sign off-diagonals). **$N=10$**: `p = 2.51e+00`, `pp = 4.20e-02` vs. **`a = 4.17e-08`**, **`aa = 1.23e-10`** | **PASS** |
| **3. Capacity Scaling Sweep** | $N=10$, $N_T \in \{1,\dots,8\}$, **500 random trials/column** (`16,000` local runs + PyTorch oracle) | Oracle median ceilings: `p` fails at $N_T=1$ (`1.6e-2`); `pp` ceiling $N_T=1$ (`2.3e-8`); `a` ceiling $N_T=3$ (`1.1e-5`); `aa` holds $\le 5.9\times 10^{-8}$ through $N_T=8$. Local recall fraction ($\le 10^{-5}\text{ rad}^2$) at $N_T=4$: **`aa = 18.6%`** vs. `pp = 4.4%`, `a = 0.4%`, `p = 0.0%` | **PASS** |
| **4. Stability & Eigenvalue Audit** | Identical target trained with $k^* = -0.15 > -k^e$ vs. $k^* = -1.35 < -k^e$ | Monostable keeps $\operatorname{Re}(\lambda) \in [+0.654, +1.045] > 0$ at every epoch and springs back to `< 6.2e-7 rad`; bistable crosses smoothly to $[-0.345, -0.245] < 0$ and self-locks at $\pm 0.800\text{ rad}$ | **PASS** |
| **5. Phase-Space & Barrier Map** | Bistable 2-unit sweep over $[-\pi/2, \pi/2]^2$ | Unstable saddle at $\mathbf{0}$ ($\lambda = \{-0.684, +0.184\}$), balanced attractor basins ①/② (`112` grid states each at $\pm(0.80, 0.80)\text{ rad}$), switching work barrier $\Delta W = 0.2616$, nonzero odd closed-loop work `0.2675` | **PASS** |
| **6. Hardware-Realism Stress Test** | Progressive injection of $\sigma_\theta$, PWM LSB, deadband, $\pm 5\%\ k^e$ mismatch, clamp jitter | Late-epoch MSE floors separate cleanly across 4.5 decades: ideal `2.13e-7`, $\pm 5\%\ k^e$ mismatch `3.62e-7` (self-compensated!), 1 mrad encoder `2.94e-6`, clamp jitter `2.07e-5`, 5 mrad encoder `2.89e-5`, PWM quantization `5.00e-4`, combined benchtop `9.66e-3` (`45,332x` floor ratio), all keeping $\min\operatorname{Re}\lambda > 0$ | **PASS** |

### Diagnostic Figures

![Module 1 Gradient Check](results/figures/module1_gradient_check.png)

![Module 2 Architecture Ablation](results/figures/module2_architecture_ablation.png)

![Module 2 Stiffness Matrix Heatmaps](results/figures/module2_stiffness_heatmaps.png)

![Module 3 Capacity Scaling](results/figures/module3_capacity_scaling.png)

![Module 4 Stability and Eigenvalues](results/figures/module4_stability_eigenvalues.png)

![Module 5 Phase Space and Barrier](results/figures/module5_phase_space_barrier.png)

![Module 6 Hardware Realism Stress Test](results/figures/module6_hardware_realism.png)

---

## Phase 4: Decentralized Firmware, System Identification & Sim-to-Real Digital Twin

> **Scope Note**: Physical benchtop fabrication (machining flexural hinges, force-gauge sweeps, air-table mounting) requires physical lab hardware; [`docs/BENCHTOP_PROTOCOL.md`](docs/BENCHTOP_PROTOCOL.md) provides the complete BOM, wiring diagram, calibration procedure, and recall protocol, while [`firmware/`](firmware/) and [`src/metamaterials/calibration.py`](src/metamaterials/calibration.py) implement and verify the decentralized embedded software and sim-to-real calibration pipeline in Hardware-in-the-Loop (HIL) simulation.

- **Strictly Decentralized C++17 Firmware ([`firmware/include/unit_cell.hpp`](firmware/include/unit_cell.hpp), [`firmware/test_hil_sim.cpp`](firmware/test_hil_sim.cpp))**: Each microcontroller node exchanges only local `NeighborPacket` structs with immediate neighbors $i \pm 1$ (and $i \pm 2$ in `pp`/`aa` mode), computing real-time saturated motor torques and path-dependent contrastive weight updates in 32-bit float with **zero central gradient computation**. On Task B ($N = 6$), the compiled C++ HIL chain reaches **`6.66e-8 rad²` MSE** and evolves opposite-sign off-diagonals on Bond $(2, 3)$ (`K[2,3] = +0.3453`, `K[3,2] = -0.4367`).
- **System Identification & Digital Twin ([`results/phase4_summary.json`](results/phase4_summary.json))**: Force-gauge OLS fits recover per-unit $k_i^e$ to **`0.15%` max error** ($R^2 = 0.99995$) and motor saturation $\tau_{\max, i}$ to **`0.70%` max error**. Training Task B under measured noise/deadband/quantization yields matching physical-plant (`5.17e-4 rad²`) and digital-twin (`3.21e-4 rad²`) MSE trajectories, multi-shape recall ($\gamma = 0$, 10 repeats/target) mean error $\le 1.07 \times 10^{-3}\text{ rad}^2$, autonomous bistable reflex snap-close (`0.02 rad` contact trigger $\to +0.900\text{ rad}$ lock), and nonzero odd-elastic cyclic locomotion gait area (`0.1191 rad²`).

![Phase 4 Digital Twin Validation](results/figures/phase4_digital_twin_validation.png)

---

## Quickstart & Reproducibility

```bash
# 1. Install package in editable mode
python3 -m pip install -e ".[oracle,dev]"

# 2. Run automated pytest suite (14 tests, including C++ HIL build & check)
pytest

# 3. Reproduce Phase 1, Phase 3 (use --quick for 25-trial smoke run, or --trials 500 for full sweep), and Phase 4
python3 scripts/run_phase1_checks.py
python3 scripts/run_phase3_suite.py --trials 500
python3 scripts/run_phase4_digital_twin.py

# 4. Build & run standalone C++17 decentralized HIL firmware test directly
cmake -S firmware -B firmware/build && cmake --build firmware/build
./firmware/build/test_hil_sim
```

## Primary Scientific Reference

- Y. Du, R. van Mastrigt, J. Veenstra, and C. Coulais, *"Metamaterials that learn to change shape"*, Nature Physics **22**, 784–790 (2026) / [arXiv:2501.11958](https://arxiv.org/abs/2501.11958).
