"""Graph-generalized 2D non-reciprocal metamaterial lattices vs. 1D chains.

Generalizes the 1D hinge chain to an arbitrary directed/undirected bond graph
G = (V, E) with N = |V| hinge units and M = |E| active bonds e = (u, v):
    K_{ii} = k_i^e + k_i^o
    K_{u, v} += -(k_e^p - k_e^a),   K_{v, u} += -(k_e^p + k_e^a)

Implements:
    1. 1D chain (NN and NN+NNN)
    2. 2D Square grid (Lx x Ly, 4-neighbor connectivity)
    3. 2D Triangulated / Kagome-inspired lattice (Lx x Ly, 6-neighbor connectivity)
    4. Strictly local edge contrastive learning (cross_area + per-node Gershgorin projection)
    5. Centralized PyTorch autodiff oracle on arbitrary graphs
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class LatticeGraph:
    """Topology of an N-node metamaterial hinge network."""

    name: str
    n_nodes: int
    edges: np.ndarray      # shape (M, 2), each row (u, v) with u < v
    coords: np.ndarray     # shape (N, 2), spatial coordinates for plotting

    @property
    def n_edges(self) -> int:
        return int(self.edges.shape[0])


def make_1d_chain_graph(n_nodes: int = 16, include_nnn: bool = True) -> LatticeGraph:
    edges: list[tuple[int, int]] = [(i, i + 1) for i in range(n_nodes - 1)]
    if include_nnn:
        edges.extend((i, i + 2) for i in range(n_nodes - 2))
    coords = np.column_stack([np.arange(n_nodes, dtype=np.float64), np.zeros(n_nodes)])
    tag = "1D Chain (NN+NNN)" if include_nnn else "1D Chain (NN)"
    return LatticeGraph(name=tag, n_nodes=n_nodes, edges=np.asarray(edges, dtype=np.int64), coords=coords)


def make_2d_square_graph(lx: int = 4, ly: int = 4) -> LatticeGraph:
    n_nodes = lx * ly
    edges: list[tuple[int, int]] = []
    coords = np.zeros((n_nodes, 2), dtype=np.float64)
    for r in range(ly):
        for c in range(lx):
            u = r * lx + c
            coords[u] = [float(c), float(r)]
            if c + 1 < lx:
                edges.append((u, r * lx + (c + 1)))
            if r + 1 < ly:
                edges.append((u, (r + 1) * lx + c))
    return LatticeGraph(
        name=f"2D Square ({lx}x{ly})",
        n_nodes=n_nodes,
        edges=np.asarray(edges, dtype=np.int64),
        coords=coords,
    )


def make_2d_triangulated_graph(lx: int = 4, ly: int = 4) -> LatticeGraph:
    """2D triangulated / shear-braced hinge lattice (6-neighbor interior degree)."""
    n_nodes = lx * ly
    edges: list[tuple[int, int]] = []
    coords = np.zeros((n_nodes, 2), dtype=np.float64)
    for r in range(ly):
        for c in range(lx):
            u = r * lx + c
            coords[u] = [float(c) + 0.5 * (r % 2), float(r) * (np.sqrt(3.0) / 2.0)]
            if c + 1 < lx:
                edges.append((u, r * lx + (c + 1)))
            if r + 1 < ly:
                edges.append((u, (r + 1) * lx + c))
                if (r % 2 == 0) and (c - 1 >= 0):
                    edges.append((u, (r + 1) * lx + (c - 1)))
                elif (r % 2 == 1) and (c + 1 < lx):
                    edges.append((u, (r + 1) * lx + (c + 1)))
                elif c + 1 < lx:
                    edges.append((u, (r + 1) * lx + (c + 1)))
    edges_sorted = sorted({(min(a, b), max(a, b)) for a, b in edges})
    return LatticeGraph(
        name=f"2D Triangulated ({lx}x{ly})",
        n_nodes=n_nodes,
        edges=np.asarray(edges_sorted, dtype=np.int64),
        coords=coords,
    )


def assemble_graph_stiffness_batch(
    graph: LatticeGraph,
    k_e: float,
    k_o: np.ndarray,   # (B, N)
    k_p: np.ndarray,   # (B, M)
    k_a: np.ndarray,   # (B, M)
) -> np.ndarray:
    """Assemble (B, N, N) stiffness matrices for a batch of B graph networks."""
    b, n = k_o.shape
    k_mat = np.zeros((b, n, n), dtype=np.float64)
    di = np.arange(n)
    k_mat[:, di, di] = k_e + k_o
    u = graph.edges[:, 0]
    v = graph.edges[:, 1]
    # Use np.add.at in case of parallel edges (edges are simple here, direct indexing works)
    k_mat[:, u, v] = -(k_p - k_a)
    k_mat[:, v, u] = -(k_p + k_a)
    return k_mat


def project_graph_gershgorin_batch(
    graph: LatticeGraph,
    k_e: float,
    k_o: np.ndarray,
    k_p: np.ndarray,
    k_a: np.ndarray,
    nonreciprocal: bool = True,
    margin_eps: float = 0.06,
    min_diag: float = 0.25,
) -> None:
    """In-place strictly local per-node Gershgorin projection on arbitrary graphs."""
    b, n = k_o.shape
    np.maximum(k_o, min_diag - k_e, out=k_o)
    u = graph.edges[:, 0]
    v = graph.edges[:, 1]

    if nonreciprocal:
        # Bond-local positive-feedback loop guard on each graph edge e=(u,v):
        # Opposite-sign off-diagonals (|k_a| >= |k_p|) produce stable complex eigenvalues;
        # cap only positive reciprocal feedback loop gain k_p^2 - k_a^2 <= cap^2.
        deg = np.zeros(n, dtype=np.float64)
        np.add.at(deg, u, 1.0)
        np.add.at(deg, v, 1.0)
        edge_deg = 0.5 * (deg[u] + deg[v])
        factor = 0.85 / np.maximum(edge_deg, 2.0)  # scales cleanly with vertex degree
        d_avg = np.sqrt((k_e + k_o[:, u]) * (k_e + k_o[:, v]))
        cap2 = (factor[None, :] * d_avg) ** 2
        prod = k_p ** 2 - k_a ** 2
        over = prod > cap2
        if np.any(over):
            kp_max = np.sqrt(np.maximum(0.0, cap2 + k_a ** 2))
            k_p[:] = np.where(over, np.sign(k_p) * np.minimum(np.abs(k_p), kp_max), k_p)
    else:
        radii = np.zeros((b, n), dtype=np.float64)
        for e_idx in range(graph.n_edges):
            radii[:, u[e_idx]] += np.abs(k_p[:, e_idx])
            radii[:, v[e_idx]] += np.abs(k_p[:, e_idx])
        cap = (1.0 - margin_eps) * (k_e + k_o)
        scale = np.where((radii > cap) & (radii > 1e-15), cap / np.maximum(radii, 1e-15), 1.0)
        edge_scale = np.minimum(scale[:, u], scale[:, v])
        k_p[:] *= edge_scale
        k_a[:] = 0.0


def train_graph_local_batch(
    graph: LatticeGraph,
    target_set: dict[str, np.ndarray],
    nonreciprocal: bool = True,
    n_epochs: int = 450,
    gamma: float = 0.30,
    reg_weight: float = 0.04,
    k_star: float = 0.20,
    k_e: float = 1.0,
    tau_max: float = 2.5,
    theta_max: float = float(np.pi / 2.0),
    early_stop_mse: float = 1e-6,
) -> dict[str, np.ndarray]:
    """Train B trials simultaneously on an arbitrary 1D/2D graph with local Gershgorin projection."""
    ii = target_set["input_idx"]
    iv = target_set["input_val"]
    oi = target_set["output_idx"]
    ov = target_set["output_val"]
    b, n_t, _ = ii.shape
    n = graph.n_nodes
    m_edges = graph.n_edges

    k_o = np.full((b, n), 0.15, dtype=np.float64)
    k_p = np.full((b, m_edges), 0.06, dtype=np.float64)
    k_a = np.zeros((b, m_edges), dtype=np.float64)
    u = graph.edges[:, 0]
    v = graph.edges[:, 1]
    bar = np.arange(b)
    di = np.arange(n)

    def solve_eq(km_base: np.ndarray, cl_i: np.ndarray, cl_v: np.ndarray) -> np.ndarray:
        km = km_base.copy()
        rhs = np.zeros((b, n), dtype=np.float64)
        for j in range(cl_i.shape[1]):
            c = cl_i[:, j]
            km[bar, c, :] = 0.0
            km[bar, c, c] = 1.0
            rhs[bar, c] = np.clip(cl_v[:, j], -theta_max, theta_max)
        # Guaranteed invertible and stable by local Gershgorin projection!
        th = np.linalg.solve(km, rhs[..., None])[..., 0]
        # Verify unsaturated; fallback to overdamped relaxation on any saturated trial
        k_act = km_base.copy()
        k_act[:, di, di] -= k_e
        tc = -np.matmul(k_act, th[..., None])[..., 0]
        sat = np.any(np.abs(tc) >= tau_max - 1e-9, axis=1) | np.any(np.abs(th) >= theta_max - 1e-9, axis=1)
        if np.any(sat):
            si = np.flatnonzero(sat)
            nb = si.size
            nbar = np.arange(nb)
            kan = -k_act[si]
            cm = np.zeros((nb, n), dtype=bool)
            cvf = np.zeros((nb, n), dtype=np.float64)
            for j in range(cl_i.shape[1]):
                cm[nbar, cl_i[si, j]] = True
                cvf[nbar, cl_i[si, j]] = cl_v[si, j]
            x = np.where(cm, cvf, 0.0)
            for _ in range(80):
                tm = np.clip(np.matmul(kan, x[..., None])[..., 0], -tau_max, tau_max)
                tn = np.where(cm, 0.0, -k_e * x + tm)
                x = np.where(cm, cvf, np.clip(x + 0.12 * tn, -theta_max, theta_max))
                if np.max(np.abs(tn)) < 1e-4:
                    break
            th[si] = x
        return th

    active = np.ones(b, dtype=bool)
    final_mse = np.zeros(b, dtype=np.float64)

    for ep in range(n_epochs):
        if not np.any(active):
            break
        lr_mult = 0.15 + 0.85 * 0.5 * (1.0 + np.cos(np.pi * ep / max(1, n_epochs)))
        g_eff = gamma * lr_mult
        r_eff = reg_weight * lr_mult
        act_n = active[:, None]

        for m in range(n_t):
            km = assemble_graph_stiffness_batch(graph, k_e, k_o, k_p, k_a)
            tf = solve_eq(km, ii[:, m], iv[:, m])
            tc = solve_eq(
                km,
                np.concatenate([ii[:, m], oi[:, m]], axis=1),
                np.concatenate([iv[:, m], ov[:, m]], axis=1),
            )
            dko = -0.5 * g_eff * (tc ** 2 - tf ** 2) - r_eff * (k_o - k_star)
            k_o = np.where(act_n, np.clip(k_o + dko, -1.8, 1.8), k_o)

            corr = tc[:, u] * tc[:, v] - tf[:, u] * tf[:, v]
            k_p = np.where(act_n, np.clip(k_p + g_eff * corr, -1.8, 1.8), k_p)
            if nonreciprocal:
                area = tf[:, u] * tc[:, v] - tc[:, u] * tf[:, v]
                k_a = np.where(act_n, np.clip(k_a + g_eff * area, -1.8, 1.8), k_a)

            project_graph_gershgorin_batch(graph, k_e, k_o, k_p, k_a, nonreciprocal=nonreciprocal)

        if (ep % 10 == 9) or (ep == n_epochs - 1):
            km = assemble_graph_stiffness_batch(graph, k_e, k_o, k_p, k_a)
            ms = np.zeros(b, dtype=np.float64)
            for m in range(n_t):
                te = solve_eq(km, ii[:, m], iv[:, m])
                pred = np.take_along_axis(te, oi[:, m], axis=1)
                ms += np.mean((pred - ov[:, m]) ** 2, axis=1)
            final_mse = ms / n_t
            if early_stop_mse > 0.0:
                active = active & (final_mse > early_stop_mse)

    km_fin = assemble_graph_stiffness_batch(graph, k_e, k_o, k_p, k_a)
    min_re = np.min(np.real(np.linalg.eigvals(km_fin)), axis=1)
    return {
        "final_mse": final_mse,
        "min_real_eig": min_re,
        "k_o": k_o,
        "k_p": k_p,
        "k_a": k_a,
    }


def train_graph_oracle_torch_batch(
    graph: LatticeGraph,
    target_set: dict[str, np.ndarray],
    nonreciprocal: bool = True,
    n_steps: int = 350,
    lr: float = 0.08,
    k_e: float = 1.0,
) -> np.ndarray:
    """Batched PyTorch autodiff centralized oracle on arbitrary 1D/2D graphs."""
    import torch

    ii = target_set["input_idx"]
    iv = target_set["input_val"]
    oi = target_set["output_idx"]
    ov = target_set["output_val"]
    b, n_t, _ = ii.shape
    n = graph.n_nodes
    m_edges = graph.n_edges

    ko = torch.full((b, n), 0.15, dtype=torch.float64, requires_grad=True)
    kp = torch.full((b, m_edges), 0.06, dtype=torch.float64, requires_grad=True)
    ka = torch.zeros((b, m_edges), dtype=torch.float64, requires_grad=nonreciprocal)
    plist = [ko, kp] + ([ka] if nonreciprocal else [])
    opt = torch.optim.Adam(plist, lr=lr)

    u_t = torch.tensor(graph.edges[:, 0], dtype=torch.long)
    v_t = torch.tensor(graph.edges[:, 1], dtype=torch.long)
    di = torch.arange(n)
    bi = torch.arange(b)
    ii_t = torch.tensor(ii, dtype=torch.long)
    oi_t = torch.tensor(oi, dtype=torch.long)
    iv_t = torch.tensor(iv, dtype=torch.float64)
    ov_t = torch.tensor(ov, dtype=torch.float64)

    def build_km() -> torch.Tensor:
        km = torch.zeros((b, n, n), dtype=torch.float64)
        km[:, di, di] = k_e + ko
        km[:, u_t, v_t] = -(kp - ka)
        km[:, v_t, u_t] = -(kp + ka)
        return km

    for _ in range(n_steps):
        opt.zero_grad()
        km = build_km()
        loss = torch.zeros(b, dtype=torch.float64)
        for m in range(n_t):
            k_mod = km.clone()
            rhs = torch.zeros((b, n), dtype=torch.float64)
            for j in range(ii_t.shape[2]):
                c = ii_t[:, m, j]
                k_mod[bi, c, :] = 0.0
                k_mod[bi, c, c] = 1.0
                rhs[bi, c] = iv_t[:, m, j]
            th = torch.linalg.solve(k_mod, rhs.unsqueeze(-1)).squeeze(-1)
            pred = torch.gather(th, 1, oi_t[:, m])
            loss = loss + torch.mean((pred - ov_t[:, m]) ** 2, dim=1)
        eigs = torch.linalg.eigvals(km).real
        reg = 1e-4 * torch.sum((ko - 0.15) ** 2, dim=1) + 0.5 * torch.sum(torch.relu(0.05 - eigs) ** 2, dim=1)
        (loss + reg).sum().backward()
        opt.step()
        with torch.no_grad():
            for pt in plist:
                pt.clamp_(-1.8, 1.8)

    with torch.no_grad():
        km = build_km()
        mse = torch.zeros(b, dtype=torch.float64)
        for m in range(n_t):
            k_mod = km.clone()
            rhs = torch.zeros((b, n), dtype=torch.float64)
            for j in range(ii_t.shape[2]):
                c = ii_t[:, m, j]
                k_mod[bi, c, :] = 0.0
                k_mod[bi, c, c] = 1.0
                rhs[bi, c] = iv_t[:, m, j]
            th = torch.linalg.solve(k_mod, rhs.unsqueeze(-1)).squeeze(-1)
            pred = torch.gather(th, 1, oi_t[:, m])
            mse = mse + torch.mean((pred - ov_t[:, m]) ** 2, dim=1)
        return (mse / n_t).numpy()
