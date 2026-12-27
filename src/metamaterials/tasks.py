"""Task suite: Task A (monostable), Task B (non-reciprocal), Task C (capacity), Task D (stability)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

StabilityGoal = Literal["monostable", "bistable"]


@dataclass
class TargetPair:
    """One stimulus-response target m: input clamp set I -> output target set O."""

    input_idx: np.ndarray
    input_val: np.ndarray
    output_idx: np.ndarray
    output_val: np.ndarray
    name: str = ""

    def __post_init__(self) -> None:
        self.input_idx = np.asarray(self.input_idx, dtype=np.int64)
        self.input_val = np.asarray(self.input_val, dtype=np.float64)
        self.output_idx = np.asarray(self.output_idx, dtype=np.int64)
        self.output_val = np.asarray(self.output_val, dtype=np.float64)
        if self.input_idx.shape != self.input_val.shape:
            raise ValueError("input_idx and input_val must have identical shapes")
        if self.output_idx.shape != self.output_val.shape:
            raise ValueError("output_idx and output_val must have identical shapes")
        if np.intersect1d(self.input_idx, self.output_idx).size > 0:
            raise ValueError("Input and output unit sets must be disjoint")

    @property
    def clamped_idx(self) -> np.ndarray:
        return np.concatenate([self.input_idx, self.output_idx])

    @property
    def clamped_val(self) -> np.ndarray:
        return np.concatenate([self.input_val, self.output_val])


@dataclass
class TaskSpec:
    """Collection of target pairs with an explicit stability objective."""

    name: str
    n_units: int
    targets: list[TargetPair]
    stability: StabilityGoal = "monostable"
    k_star: float = 0.1
    description: str = ""


def make_task_a(n_units: int = 2, input_angle: float = 0.4, target_angle: float = 0.25) -> TaskSpec:
    """Task A: Single-target monostable recall.

    Default N=2 maps Unit 1 (+0.4 rad) -> Unit 2 (+0.25 rad);
    for N>2 maps Unit 1 -> Unit N (or Unit 2 -> Unit N-1).
    """
    if n_units == 2:
        inp, out = [0], [1]
    else:
        inp, out = [0], [n_units - 1]
    return TaskSpec(
        name="Task A: Single-Target Monostable",
        n_units=n_units,
        targets=[
            TargetPair(
                input_idx=np.array(inp),
                input_val=np.array([input_angle]),
                output_idx=np.array(out),
                output_val=np.array([target_angle]),
                name="T1",
            )
        ],
        stability="monostable",
        k_star=0.1,
        description=f"Single monostable input-output target on N={n_units} chain",
    )


def make_task_b(
    n_units: int = 6,
    input_angle: float = 0.5,
    output_mag: float = 0.3,
) -> TaskSpec:
    """Task B: Conflicting non-reciprocal targets (N_T = 2).

    Swaps input and output roles with opposite response signs:
        Target 1: Unit 2 (+) -> Unit 5 (+)  (0-indexed: 1 -> 4 on N=6)
        Target 2: Unit 5 (+) -> Unit 2 (-)  (0-indexed: 4 -> 1 on N=6)
    For general N != 6, places the pair symmetrically inside the chain.
    """
    if n_units == 2:
        u1, u2 = 0, 1
    elif n_units == 6:
        u1, u2 = 1, 4  # 1-indexed Units 2 and 5 (3 hops)
    elif n_units == 10:
        u1, u2 = 3, 6  # 1-indexed Units 4 and 7 (centered 3-hop interior segment)
    else:
        u1 = max(0, n_units // 4)
        u2 = min(n_units - 1, n_units - 1 - u1)
        if u2 <= u1:
            u1, u2 = 0, n_units - 1

    return TaskSpec(
        name="Task B: Conflicting Non-Reciprocal",
        n_units=n_units,
        targets=[
            TargetPair(
                input_idx=np.array([u1]),
                input_val=np.array([input_angle]),
                output_idx=np.array([u2]),
                output_val=np.array([+output_mag]),
                name=f"Unit {u1+1}(+)->Unit {u2+1}(+)",
            ),
            TargetPair(
                input_idx=np.array([u2]),
                input_val=np.array([input_angle]),
                output_idx=np.array([u1]),
                output_val=np.array([-output_mag]),
                name=f"Unit {u2+1}(+)->Unit {u1+1}(-)",
            ),
        ],
        stability="monostable",
        k_star=0.2,
        description=(
            f"Swapped I/O conflicting targets on N={n_units}: "
            f"Unit {u1+1}->{u2+1} (+{output_mag:.2f}), Unit {u2+1}->{u1+1} (-{output_mag:.2f})"
        ),
    )


def make_task_b_pair_multi(
    n_units: int = 10,
    input_angle: float = 0.5,
    output_mag: float = 0.3,
) -> TaskSpec:
    """Extended conflicting non-reciprocal task for N=10 ablation (NN + NNN advantage)."""
    return TaskSpec(
        name="Task B-10: Conflicting Non-Reciprocal (N=10)",
        n_units=n_units,
        targets=[
            TargetPair(
                input_idx=np.array([1]),
                input_val=np.array([input_angle]),
                output_idx=np.array([5, 8]),
                output_val=np.array([+output_mag, -0.5 * output_mag]),
                name="U2->U6(+),U9(-)",
            ),
            TargetPair(
                input_idx=np.array([5]),
                input_val=np.array([input_angle]),
                output_idx=np.array([1, 8]),
                output_val=np.array([-output_mag, +output_mag]),
                name="U6->U2(-),U9(+)",
            ),
            TargetPair(
                input_idx=np.array([8]),
                input_val=np.array([input_angle]),
                output_idx=np.array([1, 5]),
                output_val=np.array([+0.5 * output_mag, -output_mag]),
                name="U9->U2(+),U6(-)",
            ),
        ],
        stability="monostable",
        k_star=0.25,
        description="Three-way non-reciprocal cyclic conflict on N=10 chain",
    )


def make_task_c_dataset(
    n_units: int = 10,
    n_targets_list: tuple[int, ...] | list[int] = tuple(range(1, 9)),
    n_trials: int = 500,
    input_mag: float = 0.5,
    output_range: tuple[float, float] = (-0.35, 0.35),
    n_inputs_per_target: int = 1,
    n_outputs_per_target: int = 2,
    seed: int = 42,
) -> dict[int, dict[str, np.ndarray]]:
    """Generate Task C random feasible multi-target sets for capacity scaling.

    For each N_T in n_targets_list, creates n_trials independent target sets on an
    N-unit chain. Each target chooses distinct (input, output) unit subsets across
    the chain (avoiding duplicate input unit sets within a trial) and samples
    feasible unsaturated output angles in output_range.

    Returns a dict mapping N_T -> {
        "input_idx": (n_trials, N_T, n_in),
        "input_val": (n_trials, N_T, n_in),
        "output_idx": (n_trials, N_T, n_out),
        "output_val": (n_trials, N_T, n_out),
    }
    """
    rng = np.random.default_rng(seed)
    dataset: dict[int, dict[str, np.ndarray]] = {}
    lo, hi = output_range

    for n_t in n_targets_list:
        in_idx_all = np.zeros((n_trials, n_t, n_inputs_per_target), dtype=np.int64)
        in_val_all = np.zeros((n_trials, n_t, n_inputs_per_target), dtype=np.float64)
        out_idx_all = np.zeros((n_trials, n_t, n_outputs_per_target), dtype=np.int64)
        out_val_all = np.zeros((n_trials, n_t, n_outputs_per_target), dtype=np.float64)

        for tr in range(n_trials):
            used_inputs: set[tuple[int, ...]] = set()
            for m in range(n_t):
                while True:
                    perm = rng.choice(n_units, size=n_inputs_per_target + n_outputs_per_target, replace=False)
                    ii = tuple(sorted(int(x) for x in perm[:n_inputs_per_target]))
                    if ii not in used_inputs:
                        used_inputs.add(ii)
                        oi = perm[n_inputs_per_target:]
                        break
                in_idx_all[tr, m] = ii
                signs = rng.choice([-1.0, 1.0], size=n_inputs_per_target)
                in_val_all[tr, m] = signs * input_angle_safe(input_mag)
                out_idx_all[tr, m] = np.sort(oi)
                # Ensure nonzero targets so trivial zero weights cannot cheat.
                vals = rng.uniform(lo, hi, size=n_outputs_per_target)
                small = np.abs(vals) < 0.08
                if np.any(small):
                    vals[small] = np.where(vals[small] >= 0.0, 0.12, -0.12)
                out_val_all[tr, m] = vals

        dataset[int(n_t)] = {
            "input_idx": in_idx_all,
            "input_val": in_val_all,
            "output_idx": out_idx_all,
            "output_val": out_val_all,
        }

    return dataset


def input_angle_safe(val: float) -> float:
    return float(val)


def make_task_d(
    stability: StabilityGoal = "monostable",
    n_units: int = 2,
    input_angle: float = 0.5,
    target_angle: float = 0.45,
    k_e: float = 1.0,
) -> TaskSpec:
    """Task D: Identical target paired with monostable (k* > -k^e) or bistable (k* < -k^e) goal."""
    if stability == "monostable":
        k_star = -k_e + 0.85  # e.g. -0.15 for k_e=1.0 -> k^e + k* = +0.85 > 0
        desc = "Monostable: springs back to 0 when released (k* > -k^e)"
    elif stability == "bistable":
        k_star = -k_e - 0.35  # e.g. -1.35 for k_e=1.0 -> k^e + k* = -0.35 < 0
        desc = "Bistable/multistable: locks into deformed attractor when released (k* < -k^e)"
    else:
        raise ValueError(f"Unknown stability goal: {stability!r}")

    out_idx = [n_units - 1]
    return TaskSpec(
        name=f"Task D: {stability.capitalize()} Target",
        n_units=n_units,
        targets=[
            TargetPair(
                input_idx=np.array([0]),
                input_val=np.array([input_angle]),
                output_idx=np.array(out_idx),
                output_val=np.array([target_angle]),
                name=f"D-{stability}",
            )
        ],
        stability=stability,
        k_star=k_star,
        description=desc,
    )
