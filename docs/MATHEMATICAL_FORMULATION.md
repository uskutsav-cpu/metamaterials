# Mathematical Formulation & Forward Physics Specification

This document specifies the exact mathematical model implemented across `src/metamaterials/` and mirrored in the decentralized microcontroller firmware (`firmware/include/unit_cell.hpp`).

## 1. State Space, Passive Skeleton, and Local Parameters

Consider a 1D chain of $N$ motorized flexural hinge units indexed $i \in \{1, \dots, N\}$ (0-indexed $i \in \{0, \dots, N-1\}$ in code).

- **State vector**: hinge angular deflections $\delta\boldsymbol{\theta} = (\delta\theta_1, \dots, \delta\theta_N)^T \in [-\theta_{\max}, +\theta_{\max}]^N$ and angular velocities $\dot{\boldsymbol{\theta}} \in \mathbb{R}^N$.
- **Passive elastic skeleton**: diagonal positive stiffness matrix $K_{\text{passive}} = \text{diag}(k_1^e, \dots, k_N^e)$, with uniform nominal value $k_i^e = k^e > 0$ (and per-unit measured values in Phase 3 Module 6 and Phase 4 digital twins).
- **Trainable local parameter vector** $\mathbf{w}$:
  - On-site active self-stiffness: $k_i^o$ for $i = 1, \dots, N$
  - Nearest-neighbor (NN) reciprocal (symmetric) coupling: $k_i^p$ for bond $(i, i+1)$, $i = 1, \dots, N-1$
  - Nearest-neighbor (NN) non-reciprocal (antisymmetric / odd) coupling: $k_i^a$ for bond $(i, i+1)$, $i = 1, \dots, N-1$
  - Next-nearest-neighbor (NNN) reciprocal coupling: $k_i^{pp}$ for bond $(i, i+2)$, $i = 1, \dots, N-2$
  - Next-nearest-neighbor (NNN) non-reciprocal coupling: $k_i^{aa}$ for bond $(i, i+2)$, $i = 1, \dots, N-2$

### Wiring Architectures (Ablation Modes)

| Mode | Active Parameters | Off-diagonal Range | Parameter Count ($N$ units) |
| :--- | :--- | :--- | :--- |
| `p` | $k^o, k^p$ | NN ($d=1$), symmetric | $2N - 1$ |
| `a` | $k^o, k^p, k^a$ | NN ($d=1$), asymmetric | $3N - 2$ |
| `pp` | $k^o, k^p, k^{pp}$ | NN + NNN ($d=1,2$), symmetric | $3N - 3$ |
| `aa` | $k^o, k^p, k^a, k^{pp}, k^{aa}$ | NN + NNN ($d=1,2$), asymmetric | $5N - 6$ |

## 2. Global Stiffness Matrix $K(\mathbf{w})$

We separate the passive skeleton from the active motor-controlled matrix:

$$K(\mathbf{w}) = K_{\text{passive}} + K_{\text{active}}(\mathbf{w})$$

with entries (setting out-of-range bond indices to zero):

$$K_{ii} = k_i^e + k_i^o$$
$$K_{i, i+1} = -(k_i^p - k_i^a), \qquad K_{i+1, i} = -(k_i^p + k_i^a)$$
$$K_{i, i+2} = -(k_i^{pp} - k_i^{aa}), \qquad K_{i+2, i} = -(k_i^{pp} + k_i^{aa})$$

### Key Structural Properties

1. **Exact Reciprocity**: When $k_i^a = k_i^{aa} = 0$, $K = K^T$, so the linear compliance matrix $C = K^{-1}$ satisfies Maxwell-Betti symmetry $\partial \delta\theta_j / \partial \tau_i^{\text{ext}} = \partial \delta\theta_i / \partial \tau_j^{\text{ext}}$.
2. **Active Motor Torque (strictly local)**:
   $$\tau_i^{\text{motor}}(\delta\boldsymbol{\theta}; \mathbf{w}) = -\left(K_{\text{active}}(\mathbf{w})\,\delta\boldsymbol{\theta}\right)_i$$
   $$= -k_i^o \delta\theta_i + (k_{i-1}^p + k_{i-1}^a)\delta\theta_{i-1} + (k_i^p - k_i^a)\delta\theta_{i+1} + (k_{i-2}^{pp} + k_{i-2}^{aa})\delta\theta_{i-2} + (k_i^{pp} - k_i^{aa})\delta\theta_{i+2}$$
   Each unit requires only its own deflection and messages from neighbors $i \pm 1$ (and $i \pm 2$ for `pp`/`aa`).
3. **Gershgorin Disks & Stability Margin**: Row $i$ of $K(\mathbf{w})$ defines a Gershgorin disk centered at $c_i = k_i^e + k_i^o$ with radius:
   $$R_i = |k_{i-1}^p + k_{i-1}^a| + |k_i^p - k_i^a| + |k_{i-2}^{pp} + k_{i-2}^{aa}| + |k_i^{pp} - k_i^{aa}|$$
   When $k_i^o$ is regularized toward target $k^*$, the NN Gershgorin stability margin is:
   $$M_i = |k^* + k_i^e| - \left(|k_{i-1}^p + k_{i-1}^a| + |k_i^p - k_i^a|\right)$$
   (and analogously subtracting the two NNN terms for `pp`/`aa`). Every eigenvalue lies in $\bigcup_i \mathcal{D}(c_i, R_i)$, so $k^* > -k^e$ with $M_i > 0$ guarantees $\operatorname{Re}(\lambda_i) > 0$ (monostable), while $k^* < -k^e$ drives real eigenvalue(s) negative (bistable/multistable).

## 3. Nonlinear Time-Domain Forward Dynamics

Each hinge unit evolves under the damped second-order ODE with physical motor torque saturation and hard angular stops:

$$I \ddot{\theta}_i + \eta \dot{\theta}_i = -k_i^e \delta\theta_i + \operatorname{clip}\!\left(\tau_i^{\text{motor}}(\delta\boldsymbol{\theta}; \mathbf{w}),\, -\tau_{\max},\, +\tau_{\max}\right) + \tau_i^{\text{ext}}$$

subject to $\delta\theta_i \in [-\theta_{\max}, +\theta_{\max}]$ (with inelastic stop projection: outward velocity is zeroed when a unit sits against a stop).

- **Boundary constraints** (Dirichlet displacement clamps for inputs $\mathcal{I}$ and/or outputs $\mathcal{O}$): clamped units are held at their prescribed deflections ($\delta\theta_i = \delta\theta_i^{\text{clamp}}, \dot{\theta}_i = 0$). For weak-nudge gradient checks (Test Module 1), outputs are instead driven by a finite-stiffness spring torque $\tau_o^{\text{ext}} = \beta (\delta\theta_o^{\text{target}} - \delta\theta_o)$ with small $\beta > 0$.
- **Steady-state criterion**: integration runs via fixed-step RK4 or implicit Radau/BDF (`scipy.integrate.solve_ivp`) until $\|\dot{\boldsymbol{\theta}}\|_\infty < 10^{-6}$ (and residual torque on free units falls below tolerance, or hard stop equilibrium holds).
- **Nonlinear bistable equilibria**: for a unit with $k_i^o < -k_i^e$ and negative real eigenvalue, infinitesimal perturbations amplify exponentially until saturation locks at:
  $$\delta\theta_i^{\text{eq}} = \pm \min\!\left(\frac{\tau_{\max}}{k_i^e},\, \theta_{\max}\right)$$
  yielding a well-defined switching barrier between attractors.

## 4. Local Path-Dependent Contrastive Learning Rules

In the reciprocal case ($k^a = k^{aa} = 0$), the linear elastic energy is:

$$E(\delta\boldsymbol{\theta}) = \frac{1}{2}\delta\boldsymbol{\theta}^T K \delta\boldsymbol{\theta} = \frac{1}{2}\sum_{i=1}^{N} (k_i^e + k_i^o)(\delta\theta_i)^2 - \sum_{i=1}^{N-1} k_i^p \delta\theta_i \delta\theta_{i+1} - \sum_{i=1}^{N-2} k_i^{pp} \delta\theta_i \delta\theta_{i+2}$$

Contrastive learning minimizes the energy contrast $C = E^C - E^F$ between the clamped equilibrium $\delta\boldsymbol{\theta}^C$ and the free equilibrium $\delta\boldsymbol{\theta}^F$ (which equals $\beta \nabla_{\mathbf{w}} \text{MSE}$ up to $O(\beta^2)$ in the weak-nudge limit!).

### Self-Stiffness Update with Gershgorin Regularization

$$\Delta k_i^o = -\frac{\gamma}{2}\left[(\delta\theta_i^C)^2 - (\delta\theta_i^F)^2\right] - 2\gamma(k_i^o - k^*)$$

### Coupling Updates with Direction-Tracking Sign $\alpha_i \in \{+1, -1\}$

For any bond $(r, s)$ with $s = r + d$ ($d = 1$ for $(k_r^p, k_r^a)$, $d = 2$ for $(k_r^{pp}, k_r^{aa})$), define the local contrastive correlation:

$$c_{rs} = \delta\theta_r^C \delta\theta_s^C - \delta\theta_r^F \delta\theta_s^F$$

The **directed couplings** on bond $(r, s)$ are $k_r^+ = k_r^p + k_r^a$ (driving $r \to s$, stored in $K_{s,r}$) and $k_r^- = k_r^p - k_r^a$ (driving $s \to r$, stored in $K_{r,s}$).

- **Reciprocal modes (`p`, `pp`)**:
  $$\Delta k_r^p = +\gamma \, c_{rs}, \qquad \Delta k_r^a = 0$$
- **Non-reciprocal modes (`a`, `aa`) — local direction-tracked rule**:
  $$\Delta k_r^p = +\gamma \, c_{rs}, \qquad \Delta k_r^a = +\alpha_r \gamma \, c_{rs}$$
  where the strictly local direction sign $\alpha_r \in \{+1, -1\}$ tracks whether the stimulus propagates left-to-right ($r \to s$, $\alpha_r = +1$) or right-to-left ($s \to r$, $\alpha_r = -1$).

  The default strictly local estimator is `cross_area`, the exact continuous path-dependent signed area enclosed between the free and clamped deformation states on bond $(r, s)$:
  $$\Delta k_r^a = +\gamma \left(\delta\theta_r^F \delta\theta_s^C - \delta\theta_r^C \delta\theta_s^F\right)$$
  Two discrete direction-tracking estimators ($\alpha_r \in \{+1, -1\}$) are also implemented for comparison and ablation:
  - `delta_mag`: $\alpha_r = \operatorname{sign}\!\left(|\delta\theta_s^C - \delta\theta_s^F| - |\delta\theta_r^C - \delta\theta_r^F|\right)$ (strictly local contrast-magnitude gradient from clamped inputs toward nudged/clamped outputs).
  - `wave_arrival`: $\alpha_r = \operatorname{sign}(t_s^{\text{arrive}} - t_r^{\text{arrive}})$ (causal arrival-time order of the free-phase deformation wave crossing a local deflection threshold).

  Notice the effect of $\alpha_r$:
  - When $\alpha_r = +1$: $\Delta k_r^+ = +2\gamma c_{rs}$ and $\Delta k_r^- = 0$ (only forward coupling $r \to s$ adapts).
  - When $\alpha_r = -1$: $\Delta k_r^+ = 0$ and $\Delta k_r^- = +2\gamma c_{rs}$ (only backward coupling $s \to r$ adapts).
  - Across conflicting bidirectional targets (e.g., Unit $2 \to$ Unit $5$ positive and Unit $5 \to$ Unit $2$ negative), the symmetric parts cancel ($k_r^p \approx 0$) while the antisymmetric parts reinforce ($k_r^a > 0$), naturally evolving **opposite-sign off-diagonals** $K_{r,s} = +k_r^a$ and $K_{s,r} = -k_r^a$.

### Centralized Ground-Truth Baseline (Oracle)

To separate fundamental capacity limits from local-rule limitations, `learning.py` provides two centralized baselines minimizing:

$$\mathcal{L}(\mathbf{w}) = \sum_{m=1}^{N_T} \left\|\delta\boldsymbol{\theta}_{\mathcal{O}}^{F,(m)}(\mathbf{w}) - \delta\boldsymbol{\theta}_{\mathcal{O}}^{\text{target},(m)}\right\|^2 + \lambda_{\text{stab}} \mathcal{R}(K(\mathbf{w}))$$

1. **PyTorch autodiff** (Adam / L-BFGS) differentiating directly through the equilibrium solve (with differentiable smooth saturation surrogate or exact equilibrium implicit differentiation).
2. **SciPy L-BFGS-B** optimizing directly against the exact nonlinear forward solver / equilibrium objective with stability penalty $\mathcal{R}(K) = \sum_i (k_i^o - k^*)^2 + \sum_i \max(0, \epsilon_{\text{stab}} - \operatorname{Re}(\lambda_i))^2$ (for monostable targets).

## 5. Effective Potential / Switching Barrier (Module 5)

For a non-reciprocal or reciprocal bistable unit pair $(1, 2)$, the normalized work integral along a switching path $\Gamma(s)$ from equilibrium ① to equilibrium ② is:

$$W(\Gamma(s)) = -\int_{\Gamma(0)}^{\Gamma(s)} \boldsymbol{\tau}^{\text{net}}(\delta\boldsymbol{\theta})\cdot d(\delta\boldsymbol{\theta})$$

where $\tau_i^{\text{net}}(\delta\boldsymbol{\theta}) = -k_i^e \delta\theta_i + \operatorname{clip}(\tau_i^{\text{motor}}(\delta\boldsymbol{\theta}; \mathbf{w}), -\tau_{\max}, +\tau_{\max})$. For reciprocal systems ($k^a = 0$), $W$ is path-independent and equals the exact potential energy $U(\delta\boldsymbol{\theta})$; for non-reciprocal systems ($k^a \ne 0$), $W$ along the minimum-torque/straight switching path quantifies the physical switching work barrier separating attractors ① and ②, and closed loops enclose nonzero odd-elastic work $\oint \boldsymbol{\tau}^{\text{net}} \cdot d(\delta\boldsymbol{\theta}) \ne 0$.
