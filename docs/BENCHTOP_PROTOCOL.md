# Phase 4: Physical Benchtop Experiment & Sim-to-Real Protocol

This protocol mirrors the decentralized simulation architecture strictly in hardware: **no central PC computes gradients or sends weight updates**. A logger PC is attached passively (TX-only CSV stream) strictly for observation and plotting against the Phase 1 calibrated digital twin.

## 1. Modular Unit Cell Fabrication

### Recommended Bill of Materials (per hinge unit cell)

| Subsystem | Recommended Component | Notes |
| :--- | :--- | :--- |
| Compliant flexural hinge | 3D-printed TPU/nylon living hinge or thin spring-steel flexure | Known passive rotational stiffness $k_i^e$ over $\pm\pi/3\text{ rad}$ |
| Rigid links | CNC acetal/aluminum or carbon-filled PLA arms | High stiffness ($>100\times k_i^e$) to isolate bending at hinges |
| Actuator | Coreless brushed DC motor + planetary gearhead | Back-drivable gear ratio (~30:1–100:1) to keep friction low |
| Angle sensor | Concentric 12-bit magnetic encoder (e.g., AS5600) or optical encoder | Zeroed on flat alignment jig; resolution $\approx 1.5\text{ mrad}$ |
| H-bridge driver | DRV8833 or TB6612FNG | Driven by high-frequency PWM ($\ge 20\text{ kHz}$) to suppress coil whine |
| Local MCU | ESP32-S3 or Teensy 4.x | 2–4 hardware UARTs for strictly local $i\pm 1$ (and $i\pm 2$) links |
| Shared power bus | 6–12 V regulated rail + local bulk cap ($470\ \mu\text{F}$) per node | Common ground across chain |

### Strictly Local Wiring Topology

```text
NN (p / a modes):
  [Node 0] <--UART--> [Node 1] <--UART--> [Node 2] <--UART--> ... <--UART--> [Node N-1]
     |                   |                   |                                   |
     +-------------------+-------------------+--- (TX-only passive logger) ------+--> PC (observer only)

NNN (pp / aa modes):
  Add secondary UART / SPI jumper links strictly between (i, i+2).
```

- Each node runs [`firmware/include/unit_cell.hpp`](../firmware/include/unit_cell.hpp) (template sketch in [`firmware/arduino/hinge_node.ino`](../firmware/arduino/hinge_node.ino)).
- Real-time torque loop: ~1 kHz local exchange of `NeighborPacket { sender_id, theta, diff_mag, k_p_bond, k_a_bond, k_pp_bond, k_aa_bond }`.
- No node ever knows global index topology beyond `has_left`, `has_right`, `has_left2`, `has_right2`.

## 2. Individual Unit Calibration (System Identification)

Before assembling the chain, characterize every hinge unit independently and pass the CSV dataset into `metamaterials.calibration.calibrate_chain`:

1. **Passive Hinge Stiffness $k_i^e$**: Mount a calibrated force gauge perpendicular to the rigid link at known lever arm $L$; sweep deflection $\delta\theta_i \in [-\pi/3, +\pi/3]\text{ rad}$ (20–30 points across both directions). Fit slope $k_i^e$ via OLS and confirm linearity ($R^2 > 0.99$).
2. **Motor Deadband, $K_t$, and $\tau_{\max}$**: Lock the hinge at $\delta\theta_i = 0$ with a reaction torque transducer / load cell. Sweep voltage across $[-V_{\max}, +V_{\max}]$ while logging current $I$ and torque $\tau$:
   - $\tau_{\max, i}$: saturation plateau (98th percentile of $|\tau|$ at high drive).
   - $K_{t, i}$: slope of $|\tau|$ vs $|I|$ in the unsaturated active region ($5\%\text{–}85\%\ \tau_{\max}$).
   - Deadband $V_{\text{db}, i}$: horizontal intercept of $|\tau|$ vs $|V|$ linear fit.
3. **Encoder Zeroing & Noise Floor $\sigma_\theta$**: Seat each hinge on a precision flat alignment jig ($\delta\theta_i = 0$), record $\ge 200$ rest samples, store the mean as `enc_offset`, and store the standard deviation as baseline noise $\sigma_\theta$.
4. **Build Digital Twin**: Populate `UnitConfig` fields in firmware and pass the resulting `PhysicsConfig` into `src/metamaterials/solver.py` to generate exact digital-twin predictions.

## 3. Benchtop Training & Measurement Protocol

1. **Low-Friction Boundary Setup**: Mount the chain horizontally on an air table, low-friction PTFE slider pads, or suspended vertical-axis cables so gravity and Coulomb friction stay well below $5\%$ of passive elastic torques.
2. **Repeatable Free/Clamped Execution**:
   - Use dowel-pinned mechanical stops, CNC-machined removable clamping jigs, or overhead fiducial camera tracking (AprilTags / ArUco) to position inputs $\mathcal{I}^{(m)}$ and targets $\mathcal{O}^{(m)}$ accurately.
   - Minimizing manual placement jitter is critical: Phase 3 Module 6 directly quantifies how clamping error ($\sigma_{\text{clamp}}$) creates late-epoch MSE drift.
3. **Alternating Contrastive Cycle**:
   - Latch Free phase: apply only $\delta\theta_{\mathcal{I}}^{(m)}$, wait for settling ($\|\dot{\boldsymbol{\theta}}\|_\infty < 10^{-3}\text{ rad/s}$), press `PIN_BTN_FREE` (or hardware sync line).
   - Latch Clamped phase: add target clamps $\delta\theta_{\mathcal{O}}^{\text{target},(m)}$, wait for settling, trigger `PIN_BTN_CLAMP` to run the local update inside every MCU simultaneously.
4. **Passive Data Capture**: Record streamed CSV columns `unit_id,theta_free,theta_clamped,k_o,k_p,k_a,tau_motor` for offline MSE and eigenvalue reconstruction against the digital twin.

## 4. End-to-End Functional Verification

1. **Multi-Shape Recall ($\gamma = 0$)**: Set learning rate to zero, apply each trained input stimulus sequentially without retraining, and log steady-state angular error across 5–10 repeats per target.
2. **Self-Sustained Shape Locking (Bistable Chains)**: Release all external clamps and verify the chain remains locked in deformed attractors ① and ②.
3. **Switching Force / Work Barrier**: Push the chain slowly across the transition path with an inline load cell; integrate $\int F\,dx = \int \tau\,d\theta$ and compare directly against the Module 5 barrier curve and the Zero-Temperature String Method Minimum-Work Switching Pathway (MWSP).
4. **Physical Behaviors**:
   - *Reflex snap-close*: Tap a bistable gripper past its unstable saddle point to verify autonomous snap-lock.
   - *Cyclic locomotion*: Test non-reciprocal odd-elastic chains trained past the 2nd-order inertial Hopf threshold ($I s^2 + \eta s + \lambda_K = 0, \operatorname{Re}(s) > 0$) on an anisotropic ratchet/frictional substrate and measure steady-state center-of-mass propulsion velocity $v_{\text{CoM}}$.
   - *Mechanical XOR logic*: Clamp preload/bias units $(0, 5)$ and binary input units $(1, 4)$ on an $N=6$ chain with torque-saturated hidden Hinge $2$ ($\tau_{\max}$) and readout Hinge $3$.

## 5. Quantitative Fabrication Tolerances & Firmware Compensation Specs

Derived from 3,440 multithreaded C++17 Monte Carlo RK4 hardware-yield runs ([`results/deep_extensions_summary.json`](../results/deep_extensions_summary.json)) and bit-accurate C++17 HIL testing ([`firmware/test_hil_sim.cpp`](../firmware/test_hil_sim.cpp)):

- **Actuator Deadband Is the Primary Bottleneck**: Without firmware compensation, motor deadband $\ge 2.0\%\ \tau_{\max}$ collapses benchtop yield ($\text{MSE} \le 2.5\times 10^{-3}\text{ rad}^2$) to $0\%$ even with a 14-bit optical encoder. Enable `deadband_comp = 0.95..0.98 * deadband` and zero-mean PWM anti-stiction dither `dither_amp >= 0.5 * torque_lsb` in [`firmware/include/unit_cell.hpp`](../firmware/include/unit_cell.hpp) (`20.5×` HIL MSE improvement; flat `7.1×` gain across `1%–8%` deadband under simultaneous 8-bit PWM, Coulomb friction, and $\pm 5\%\ k^e$ mismatch).
- **Encoder Resolution**: 10-bit to 12-bit magnetic encoders (e.g., AS5600, 12-bit) achieve $85\%\text{–}92.5\%$ uncompensated zero-deadband yield; upgrading beyond 12-bit provides diminishing returns relative to deadband and clamp-jig repeatability.
- **Neighbor UART Latency & Packet Drops**: Hold-last-valid-packet recovery tolerates up to **$20\%$ random packet loss** ($87.5\%$ yield at $\le 2\text{ ms}$ latency), whereas loop latency $> 4\text{–}8\text{ ms}$ degrades phase margin and drops yield below $50\%$. Run local UART buses at $\ge 230.4\text{ kbps}$ with a $1\text{ kHz}$ torque loop ($\Delta t \le 1\text{–}2\text{ ms}$).
- **Parametric Flexural Hinge CAD ([`cad/`](../cad/))**: Auto-generated OpenSCAD ([`cad/hinge_unit_cell.scad`](../cad/hinge_unit_cell.scad)), watertight STL ([`cad/hinge_unit_cell.stl`](../cad/hinge_unit_cell.stl)), and multi-material datasheet ([`cad/fabrication_spec.json`](../cad/fabrication_spec.json)) hit $k^e = 0.0800\text{ N}\cdot\text{m/rad}$ across $\pm 60^\circ$ with a $1.60\times$ yield-strain safety factor (PA12 SLS Nylon: $L = 15.32\text{ mm}, w = 16.0\text{ mm}, t = 0.823\text{ mm}, P_{\text{cr}} = 51.5\text{ N}$).

