"""Run Phase 1 forward-physics sanity checks and save results/figures."""

from __future__ import annotations

import json
from pathlib import Path

from metamaterials.experiments import run_phase1_verification


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    res = run_phase1_verification(fig_dir=root / "results" / "figures")
    out_json = root / "results" / "phase1_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    assert res["reciprocity_rk4"]["passed"], "RK4 reciprocity check failed!"
    assert res["reciprocity_ivp"]["passed"], "IVP reciprocity check failed!"
    assert res["bistability"]["passed"], "Bistability check failed!"
    print("\nPhase 1 checks PASSED.")


if __name__ == "__main__":
    main()
