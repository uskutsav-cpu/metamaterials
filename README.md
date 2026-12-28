# Physical Contrastive Learning in Non-Reciprocal Elastic Metamaterials

End-to-end simulation, multithreaded C++17 2nd-order inertial RK4 physics engine, local physical learning rules, centralized ground-truth oracle baselines, six-module verification/ablation/stress-test suite, brute-force $(N, N_T)$ capacity phase diagrams & 2D metamaterial lattices, nonlinear mechanical XOR / Hopf locomotion / String minimum-work switching pathways, Monte Carlo hardware-tolerance yield maps, decentralized C++17 microcontroller firmware with deadband+dither compensation, and parametric OpenSCAD/STL flexural-hinge CAD generator.

---

## Architecture & Repository Layout

```text
metamaterials/
├── cad/
│   ├── hinge_unit_cell.scad           # Auto-generated parametric OpenSCAD modular flexural unit cell
│   ├── hinge_unit_cell.stl            # Watertight 3D-printable ASCII STL mesh (PA12 Nylon spec)
│   └── fabrication_spec.json          # Euler-Bernoulli flexure designs (TPU-95A, PA12, PP, 1095 Steel)
├── docs/
│   ├── MATHEMATICAL_FORMULATION.md    # Phase 1 full equations, Gershgorin disks, path-dependent rule
│   └── BENCHTOP_PROTOCOL.md           # Phase 4 BOM, UART/SPI topology, Monte Carlo tolerances & CAD specs
├── src/metamaterials/
│   ├── cpp_ext/fast_sim.cpp           # Multithreaded C++17 2nd-order inertial RK4 & 5-rule batch trainer
│   ├── fast_backend.py                # Auto-compiling ctypes bridge (3.47e-18 rad parity with Python RK4)
│   ├── params.py                      # PhysicsConfig, NetworkParams, WiringMode (p, a, pp, aa), K(w) assembly
│   ├── solver.py                      # Nonlinear damped ODE solver (RK4, implicit Radau IVP, overdamped eq)
│   ├── tasks.py                       # Task A (monostable), Task B (conflicting non-reciprocal), Task C, Task D
│   ├── learning.py                    # Alternating Free/Clamped loop, local rules, SciPy & PyTorch oracles
│   ├── lattice2d.py                   # Arbitrary-graph & 2D Square / Triangulated non-reciprocal lattices
│   ├── nonlinear_tasks.py             # Mechanical XOR gate, trained inertial Hopf locomotion, String MWSP
│   ├── cad_generator.py               # Euler-Bernoulli strain-safe flexure solver & OpenSCAD/STL exporter
│   ├── metrics.py                     # Eigenvalues, Gershgorin margins, cosine similarity, work barriers
│   ├── realism.py                     # Hardware non-idealities (encoder noise, PWM LSB, deadband, mismatch)
│   ├── calibration.py                 # Phase 4 per-unit system ID -> calibrated digital twin
│   ├── experiments.py                 # Orchestrators & figure generators for Phases 1, 3, and 4
│   └── deep_extensions.py             # Brute-force & deep-physics extension suites (Extensions 1-5)
├── firmware/
│   ├── include/unit_cell.hpp          # Portable C++17 decentralized hinge MCU controller (+ deadband comp & dither)
│   ├── arduino/hinge_node.ino         # Ready-to-flash Arduino/ESP32 sketch (AS5600, H-bridge, neighbor UARTs)
│   ├── test_hil_sim.cpp               # Bit-accurate C++17 multi-node HIL verifier (ideal + impaired benchtop)
│   └── CMakeLists.txt
├── scripts/
│   ├── run_phase1_checks.py           # Phase 1 Maxwell-Betti reciprocity & 2-unit bistability checks
│   ├── run_phase3_suite.py            # Phase 3 six-module verification, ablation, 500-trial capacity & realism
│   ├── run_phase4_digital_twin.py     # Phase 4 system ID, digital-twin parity, recall (gamma=0) & behaviors
│   └── run_deep_extensions.py         # Extensions 1-5: 30,000+ C++17 RK4 runs, 2D lattices, XOR/Hopf/String, MC, CAD
├── tests/                             # 19 automated pytest unit & integration tests (100% passing)
└── results/                           # Verified JSON summaries, compressed NPZ archives, and 14 publication PNGs
```

---

## Phase 1: Mathematical Formulation & Nonlinear Forward Physics Engine

Each hinge unit $i \in \{1, \dots, N\}$ evolves under the damped nonlinear equation of motion with motor torque saturation $\pm\tau_{\max}$ and hard angular stops $\delta\theta_i \in [-\theta_{\max}, +\theta_{\max}]$:

$$I \ddot{\theta}_i + \eta \dot{\theta}_i = -k_i^e \delta\theta_i + \operatorname{clip}\!\left(\tau_i^{\text{motor}}(\delta\boldsymbol{\theta}; \mathbf{w}),\, -\tau_{\max},\, +\tau_{\max}\right) + \tau_i^{\text{ext}}$$

where $K(\mathbf{w}) = \operatorname{diag}(\mathbf{k}^e) + K_{\text{active}}(\mathbf{w})$ separates passive flexural stiffness $k_i^e > 0$ from active motor couplings $(k_i^o, k_i^p, k_i^a, k_i^{pp}, k_i^{aa})$, and $\tau_i^{\text{motor}} = -(K_{\text{active}}(\mathbf{w})\,\delta\boldsymbol{\theta})_i$. Full derivations are in [`docs/MATHEMATICAL_FORMULATION.md`](docs/MATHEMATICAL_FORMULATION.md).

### Verified Sanity-Check Results ([`results/phase1_summary.json`](results/phase1_summary.json))

- **Reciprocity & Maxwell-Betti Symmetry** ($N = 6$, $k_i^a = k_i^{aa} = 0$): $\|K - K^T\|_\infty = 0.0$; finite-difference compliance asymmetry $\|C - C^T\|_\infty = 5.84 \times 10^{-8}$ (RK4) and $6.53 \times 10^{-8}$ (implicit Radau `solve_ivp`).
- **2-Unit Bistable Exponential Amplification & Locking** ($k^e = 1.0, k_i^o = -1.1 < -k^e, k_0^p = 0.3, \tau_{\max} = 0.8$): spectrum $\lambda = \{-0.400, +0.200\}$; $\pm 10^{-4}\text{ rad}$ nudges amplify at $r_{\text{sim}} = 0.744562643\text{ s}^{-1}$ vs. analytical $0.744562647\text{ s}^{-1}$ (9-digit match) and lock at $\pm(0.800000, 0.800000)\text{ rad} = \pm\tau_{\max}/k^e$ ($3.52 \times 10^{-8}\text{ rad}$ error).
- **Solver Parity**: RK4 vs. implicit Radau `solve_ivp` max discrepancy $9.42 \times 10^{-10}\text{ rad}$; compiled C++17 RK4 vs. Python RK4 max discrepancy **$3.47 \times 10^{-18}\text{ rad}$** (identical step count).

![Phase 1 Sanity Checks](results/figures/phase1_sanity_checks.png)

---

## Phase 2 & Phase 3: Local Contrastive Learning, Centralized Oracles & Six-Module Verification Matrix

During each alternating epoch and target $m \in \{1, \dots, N_T\}$, the network relaxes to a **Free** equilibrium $\delta\boldsymbol{\theta}^F$ and a **Clamped** equilibrium $\delta\boldsymbol{\theta}^C$, then applies strictly local updates:

$$\Delta k_i^o = -\frac{\gamma}{2}\left[(\delta\theta_i^C)^2 - (\delta\theta_i^F)^2\right] - 2\gamma_{\text{reg}}(k_i^o - k^*)$$
$$\Delta k_r^p = +\gamma\left(\delta\theta_r^C \delta\theta_s^C - \delta\theta_r^F \delta\theta_s^F\right), \qquad \Delta k_r^a = +\gamma\left(\delta\theta_r^F \delta\theta_s^C - \delta\theta_r^C \delta\theta_s^F\right)$$

benchmarked against omniscient **SciPy L-BFGS-B** and **PyTorch autodiff** centralized solvers ([`results/phase3_summary.json`](results/phase3_summary.json)):

| Module | Setup | Measured Result | Status |
| :--- | :--- | :--- | :--- |
| **1. Gradient & Toy Check** | $N=2$, reciprocal (`p`), 10 random states | Weak-nudge cosine similarity vs. $-\nabla_{\mathbf{w}}\text{MSE}$: **min = `0.99999993`**, **mean = `0.99999997`** (hard-clamp `0.9455` > `0.90`). Task A MSE: local `3.44e-16`, SciPy `1.04e-15`, PyTorch `1.11e-24` | **PASS** |
| **2. Architecture Ablation** | $N=6$ & $N=10$ conflicting Task B (`p`, `pp`, `a`, `aa`) | **$N=6$**: `p = 2.51e+00`, `pp = 1.58e+00` vs. **`a = 2.68e-08`**, **`aa = 1.12e-10`**. **$N=10$**: `p = 2.51e+00`, `pp = 4.20e-02` vs. **`a = 4.17e-08`**, **`aa = 1.23e-10`** ($\min\operatorname{Re}\lambda > +0.072$, opposite-sign off-diagonals) | **PASS** |
| **3. Capacity Scaling Sweep** | $N=10$, $N_T \in \{1,\dots,8\}$, **500 trials/column** (`16,000` runs + PyTorch oracle) | Oracle median ceilings: `p` fails at $N_T=1$ (`1.6e-2`); `pp` ceiling $N_T=1$ (`2.3e-8`); `a` ceiling $N_T=3$ (`1.1e-5`); `aa` holds $\le 5.9\times 10^{-8}$ through $N_T=8$. Local recall ($\le 10^{-5}\text{ rad}^2$) at $N_T=4$: **`aa = 18.6%`** vs. `pp = 4.4%`, `a = 0.4%`, `p = 0.0%` | **PASS** |
| **4. Stability & Eigenvalue Audit** | $k^* = -0.15 > -k^e$ vs. $k^* = -1.35 < -k^e$ | Monostable keeps $\operatorname{Re}(\lambda) \in [+0.654, +1.045] > 0$ and springs back to `< 6.2e-7 rad`; bistable crosses smoothly to $[-0.345, -0.245] < 0$ and self-locks at $\pm 0.800\text{ rad}$ | **PASS** |
| **5. Phase-Space & Barrier Map** | Bistable 2-unit sweep over $[-\pi/2, \pi/2]^2$ | Unstable saddle at $\mathbf{0}$ ($\lambda = \{-0.684, +0.184\}$), balanced basins ①/② (`112` grid states each at $\pm 0.80\text{ rad}$), switching work barrier $\Delta W = 0.2616$, odd loop work `0.2675` | **PASS** |
| **6. Hardware-Realism Stress Test** | Progressive injection of $\sigma_\theta$, PWM LSB, deadband, $\pm 5\%\ k^e$ mismatch, clamp jitter | Late-epoch MSE floors span 4.5 decades: ideal `2.13e-7`, $\pm 5\%\ k^e$ mismatch `3.62e-7` (self-compensated), 1 mrad encoder `2.94e-6`, clamp jitter `2.07e-5`, 5 mrad encoder `2.89e-5`, PWM quantization `5.00e-4`, combined benchtop `9.66e-3` (`45,332x` floor ratio) | **PASS** |

![Module 1 Gradient Check](results/figures/module1_gradient_check.png)
![Module 2 Architecture Ablation](results/figures/module2_architecture_ablation.png)
![Module 2 Stiffness Matrix Heatmaps](results/figures/module2_stiffness_heatmaps.png)
![Module 3 Capacity Scaling](results/figures/module3_capacity_scaling.png)
![Module 4 Stability and Eigenvalues](results/figures/module4_stability_eigenvalues.png)
![Module 5 Phase Space and Barrier](results/figures/module5_phase_space_barrier.png)
![Module 6 Hardware Realism Stress Test](results/figures/module6_hardware_realism.png)

---

## Phase 4: Decentralized C++17 Firmware, System ID Digital Twin & Benchtop Protocol

- **Strictly Decentralized C++17 Firmware ([`firmware/include/unit_cell.hpp`](firmware/include/unit_cell.hpp), [`firmware/test_hil_sim.cpp`](firmware/test_hil_sim.cpp))**: Nodes exchange only local `NeighborPacket` structs with $i \pm 1$ ($i \pm 2$ for `pp`/`aa`) with **zero central gradient bus**. Ideal C++17 HIL achieves **`6.66e-8 rad²` MSE** on Task B ($N=6$); on a severely impaired plant (`0.030 N·m` deadband, `0.005 N·m` PWM LSB, `3-step` UART latency, `5%` random packet drops, `1.5 mrad` encoder noise), firmware feed-forward deadband compensation + anti-stiction dither + hold-last-packet recovery reduces MSE **`20.5×`** (`4.00e-2` $\to$ `1.96e-3 rad²`).
- **System ID & Digital Twin ([`results/phase4_summary.json`](results/phase4_summary.json))**: Recovers per-hinge $k_i^e$ to **`0.15%` max error** ($R^2 = 0.99995$) and $\tau_{\max, i}$ to **`0.70%` max error**; digital twin (`3.21e-4 rad²`) tracks simulated physical plant (`5.17e-4 rad²`), multi-shape recall ($\gamma = 0$) achieves mean error $\le 1.07 \times 10^{-3}\text{ rad}^2$, bistable reflex snap-close locks at `+0.900 rad`, and odd-elastic cyclic locomotion encloses gait area `0.1191 rad²`. Full hardware build instructions are in [`docs/BENCHTOP_PROTOCOL.md`](docs/BENCHTOP_PROTOCOL.md).

![Phase 4 Digital Twin Validation](results/figures/phase4_digital_twin_validation.png)

---

## Brute-Force & Deep-Physics Extensions ([`results/deep_extensions_summary.json`](results/deep_extensions_summary.json))

Powered by the multithreaded C++17 2nd-order inertial RK4 backend ([`src/metamaterials/cpp_ext/fast_sim.cpp`](src/metamaterials/cpp_ext/fast_sim.cpp), >`30,000` full inertial RK4 trajectories/sec):

1. **5-Rule Local Benchmark, Bond-Local Loop Guard & Continual Learning (`Ext 1`)**:
   - Capping positive symmetric feedback $(k_i^p)^2 - (k_i^a)^2 \le c^2$ per bond while leaving non-reciprocal odd gain $|k_i^a|$ unrestricted cuts the 95th-percentile worst-case MSE tail across all $N_T = 1\dots 6$ (`0.0124` vs. `0.0267` at $N_T=4$, `n = 200` C++17 RK4 trials/point).
   - Sequential continual learning across 4 target blocks exhibits catastrophic forgetting (`6.22e-3 rad²` mean 4-target MSE); interleaving **1 physical replay step every 3 epochs** improves retention **`8.71×`** (`7.13e-4 rad²`).
2. **Brute-Force $(N, N_T)$ Scaling Phase Diagrams (`20,520` C++17 RK4 Runs) & 2D Lattices (`Ext 2`)**:
   - Maps median MSE and $N_T^{\max}(N)$ across $N \in \{4, 6, 8, 10, 12, 16, 20, 24\} \times N_T \in \{1,\dots,10\}$.
   - On equal-node $N = 16$ networks (`n = 150` trials/point), a **$4\times 4$ 2D Square lattice** (`E = 24` bonds) outperforms a 1D `NN+NNN` chain (`E = 29` bonds) despite having *fewer* bonds, and a **$4\times 4$ 2D Triangulated lattice** (`E = 35`) lowers local median MSE by **`28.5×`** at $N_T=1$ (`2.65e-4` vs. `7.56e-3`) and **`2.3–2.7×`** across $N_T = 2\dots 6$ by eliminating 1D chain bottlenecks.
3. **Nonlinear Mechanical XOR, Inertial Hopf Locomotion & Multi-Attractor String MWSP (`Ext 3`)**:
   - **Mechanical XOR Gate**: Any linear stiffness matrix $K$ (even with bias units and omniscient optimization) is bounded below by $\text{MSE} \ge B^2 = 0.0625$ (`50%` accuracy); nonlinear motor torque saturation $\operatorname{clip}(\tau_2^{\text{motor}}, \pm\tau_{\max})$ + non-reciprocal readout achieves **`4.44e-28 rad²` MSE (`100%` 4/4 XOR accuracy)** verified by full 2nd-order inertial RK4.
   - **Trained Traveling-Wave Locomotion**: Local quadrature wave training drives $k_i^a$ across the 2nd-order inertial Hopf bifurcation at **epoch `5`**, generating sustained center-of-mass propulsion **`v_CoM = 0.524 /s`** (`x_CoM = 12.20`) on an anisotropic frictional substrate vs. exact **`0.000 /s`** for reciprocal $k_i^a = 0$.
   - **Zero-Temperature String MWSP**: Enumerates **`8` distinct self-locked attractors** ($2^3$) on an $N = 6$ bistable chain and relaxes a 45-image transition string into a 3-stage sequential domain-nucleation pathway, reducing the switching work barrier by **`62.5%`** (`0.852` $\to$ `0.320`).
4. **3,440-Run Monte Carlo Hardware-Tolerance Yield Maps & Firmware Compensation (`Ext 4`)**:
   - Proves uncompensated motor deadband $\ge 2\%\ \tau_{\max}$ collapses yield to $0\%$ regardless of encoder bit depth (`8–14 bit`), decentralized hold-last-packet recovery tolerates **`20%` random UART packet loss** at $\le 2\text{ ms}$ latency (`87.5%` yield), and feed-forward deadband + dither compensation maintains a **`7.1×` lower median MSE** across `1%–8%` deadband under simultaneous Coulomb friction, 8-bit PWM, and $\pm 5\%\ k^e$ mismatch.
5. **Parametric Flexural Hinge CAD & STL Generator (`Ext 5`, [`cad/`](cad/))**:
   - Solves exact Euler-Bernoulli living-hinge dimensions ($k^e = \frac{E w t^3}{12 L}$) across TPU-95A, PA12 SLS Nylon, Polypropylene, and 1095 Spring Steel (`0.0800 N·m/rad`, $\pm 60^\circ$, `1.60×` yield-strain safety factor, `51.5 N` buckling load) and exports [`cad/hinge_unit_cell.scad`](cad/hinge_unit_cell.scad) and [`cad/hinge_unit_cell.stl`](cad/hinge_unit_cell.stl).

![Ext 1 Local Rules and Continual Learning](results/figures/ext1_local_rules_and_continual.png)
![Ext 2 Scaling Phase Diagrams and 2D Lattices](results/figures/ext2_scaling_phase_diagrams_and_2d.png)
![Ext 3 Nonlinear XOR Locomotion and String MWSP](results/figures/ext3_nonlinear_xor_locomotion_string.png)
![Ext 4 Hardware Monte Carlo Yield Maps](results/figures/ext4_hardware_monte_carlo_yield.png)
![Ext 5 Flexure CAD Designs](results/figures/ext5_flexure_cad_designs.png)

---

## Quickstart & Reproducibility

```bash
# 1. Install package in editable mode
python3 -m pip install -e ".[oracle,dev]"

# 2. Run full automated pytest suite (19 tests, including C++17 RK4 parity & HIL firmware build)
pytest

# 3. Reproduce Phases 1, 3, 4, and Deep Brute-Force Extensions (1-5)
python3 scripts/run_phase1_checks.py
python3 scripts/run_phase3_suite.py --trials 500
python3 scripts/run_phase4_digital_twin.py
python3 scripts/run_deep_extensions.py

# 4. Build & run standalone C++17 decentralized HIL firmware benchmark
cmake -S firmware -B firmware/build && cmake --build firmware/build
./firmware/build/test_hil_sim
```

## Primary Scientific Reference

- Y. Du, R. van Mastrigt, J. Veenstra, and C. Coulais, *"Metamaterials that learn to change shape"*, Nature Physics **22**, 784–790 (2026) / [arXiv:2501.11958](https://arxiv.org/abs/2501.11958).
