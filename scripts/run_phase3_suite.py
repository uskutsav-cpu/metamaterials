"""Run all six Phase 3 verification, ablation, and stress-test modules."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from metamaterials.experiments import (
    run_module1_gradient_check,
    run_module2_ablation,
    run_module3_capacity,
    run_module4_stability,
    run_module5_phase_space,
    run_module6_realism,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 verification suite.")
    parser.add_argument("--quick", action="store_true", help="Run reduced trial count for smoke tests.")
    parser.add_argument("--trials", type=int, default=500, help="Trials per N_T in Module 3 (default: 500).")
    parser.add_argument("--modules", type=str, default="1,2,3,4,5,6", help="Comma-separated module IDs.")
    args = parser.parse_args()

    selected = {int(x.strip()) for x in args.modules.split(",") if x.strip()}
    root = Path(__file__).resolve().parents[1]
    fig_dir = root / "results" / "figures"
    n_trials = 25 if args.quick else args.trials
    summary: dict[str, object] = {}

    if 1 in selected:
        t0 = time.perf_counter()
        summary["module1_gradient"] = run_module1_gradient_check(fig_dir)
        print(f"[Module 1] done in {time.perf_counter()-t0:.2f}s | passed={summary['module1_gradient']['passed']} | min_cos={summary['module1_gradient']['min_cosine_similarity']:.5f}")

    if 2 in selected:
        t0 = time.perf_counter()
        summary["module2_ablation"] = run_module2_ablation(fig_dir, n_epochs=250 if args.quick else 800)
        print(f"[Module 2] done in {time.perf_counter()-t0:.2f}s | passed={summary['module2_ablation']['passed']} | N6 p={summary['module2_ablation']['N6']['p']['local_final_mse']:.3e}, a={summary['module2_ablation']['N6']['a']['local_final_mse']:.3e}")

    if 3 in selected:
        t0 = time.perf_counter()
        summary["module3_capacity"] = run_module3_capacity(
            fig_dir=fig_dir,
            data_out=root / "results" / "capacity_trials.npz",
            n_trials=n_trials,
            n_epochs=200 if args.quick else 500,
        )
        print(f"[Module 3] done in {time.perf_counter()-t0:.2f}s | passed={summary['module3_capacity']['passed']} | trials={n_trials}")

    if 4 in selected:
        t0 = time.perf_counter()
        summary["module4_stability"] = run_module4_stability(fig_dir)
        print(f"[Module 4] done in {time.perf_counter()-t0:.2f}s | passed={summary['module4_stability']['passed']}")

    if 5 in selected:
        t0 = time.perf_counter()
        summary["module5_phase_space"] = run_module5_phase_space(fig_dir)
        print(f"[Module 5] done in {time.perf_counter()-t0:.2f}s | passed={summary['module5_phase_space']['passed']} | barrier={summary['module5_phase_space']['barrier_peak']:.4f}")

    if 6 in selected:
        t0 = time.perf_counter()
        summary["module6_realism"] = run_module6_realism(fig_dir, n_epochs=150 if args.quick else 500)
        print(f"[Module 6] done in {time.perf_counter()-t0:.2f}s | passed={summary['module6_realism']['passed']} | deg_ratio={summary['module6_realism']['degradation_ratio']:.1f}x")

    out_json = root / "results" / "phase3_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    if out_json.exists() and selected != {1, 2, 3, 4, 5, 6}:
        existing = json.loads(out_json.read_text())
        existing.update(summary)
        summary = existing
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved Phase 3 summary to {out_json}")


if __name__ == "__main__":
    main()
