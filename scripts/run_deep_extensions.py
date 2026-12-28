"""Run all 5 brute-force & deep-physics extension suites and generate figures."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from metamaterials.deep_extensions import (
    run_ext1_rules_and_continual,
    run_ext2_phase_diagram_and_2d,
    run_ext3_nonlinear_and_dynamical,
    run_ext4_hardware_monte_carlo,
    run_ext5_cad_suite,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run deep brute-force metamaterial extension suite.")
    parser.add_argument("--quick", action="store_true", help="Reduced trial count for fast smoke testing.")
    parser.add_argument("--only", type=str, default="1,2,3,4,5", help="Comma-separated extension IDs (1-5).")
    args = parser.parse_args()

    selected = {int(x.strip()) for x in args.only.split(",") if x.strip()}
    root = Path(__file__).resolve().parents[1]
    fig_dir = root / "results" / "figures"
    summary: dict[str, object] = {}

    if 1 in selected:
        t0 = time.perf_counter()
        summary["ext1_rules_continual"] = run_ext1_rules_and_continual(
            fig_dir=fig_dir,
            n_trials=25 if args.quick else 200,
            n_continual_trials=15 if args.quick else 80,
        )
        print(f"[Ext 1] done in {time.perf_counter()-t0:.2f}s | passed={summary['ext1_rules_continual']['passed']}", flush=True)

    if 2 in selected:
        t0 = time.perf_counter()
        summary["ext2_phase_diagram_2d"] = run_ext2_phase_diagram_and_2d(
            fig_dir=fig_dir,
            npz_out=root / "results" / "phase_diagram_N_by_NT.npz",
            n_trials_per_cell=16 if args.quick else 120,
            n_lattice_trials=24 if args.quick else 150,
        )
        print(
            f"[Ext 2] done in {time.perf_counter()-t0:.2f}s | passed={summary['ext2_phase_diagram_2d']['passed']} "
            f"| rk4_runs={summary['ext2_phase_diagram_2d']['total_cpp_rk4_trials']}",
            flush=True,
        )

    if 3 in selected:
        t0 = time.perf_counter()
        summary["ext3_nonlinear_dynamical"] = run_ext3_nonlinear_and_dynamical(fig_dir=fig_dir)
        print(f"[Ext 3] done in {time.perf_counter()-t0:.2f}s | passed={summary['ext3_nonlinear_dynamical']['passed']}", flush=True)

    if 4 in selected:
        t0 = time.perf_counter()
        summary["ext4_hardware_monte_carlo"] = run_ext4_hardware_monte_carlo(
            fig_dir=fig_dir,
            npz_out=root / "results" / "hardware_mc_yield.npz",
            n_mc_seeds=10 if args.quick else 40,
        )
        print(
            f"[Ext 4] done in {time.perf_counter()-t0:.2f}s | passed={summary['ext4_hardware_monte_carlo']['passed']} "
            f"| max_comp_gain={summary['ext4_hardware_monte_carlo']['max_compensation_gain_factor']:.1f}x",
            flush=True,
        )

    if 5 in selected:
        t0 = time.perf_counter()
        summary["ext5_cad_suite"] = run_ext5_cad_suite(fig_dir=fig_dir, cad_dir=root / "cad")
        print(f"[Ext 5] done in {time.perf_counter()-t0:.2f}s | passed={summary['ext5_cad_suite']['passed']}", flush=True)

    out_json = root / "results" / "deep_extensions_summary.json"
    if out_json.exists() and selected != {1, 2, 3, 4, 5}:
        existing = json.loads(out_json.read_text())
        existing.update(summary)
        summary = existing
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved deep extensions summary to {out_json}", flush=True)
    assert all(v["passed"] for v in summary.values()), "One or more deep extension checks failed!"


if __name__ == "__main__":
    main()
