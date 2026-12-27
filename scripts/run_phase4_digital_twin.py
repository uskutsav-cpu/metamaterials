"""Run Phase 4 synthetic system ID, digital-twin validation, recall, and behavior tests."""

from __future__ import annotations

import json
from pathlib import Path

from metamaterials.experiments import run_phase4_digital_twin


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    res = run_phase4_digital_twin(fig_dir=root / "results" / "figures")
    out_json = root / "results" / "phase4_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    print(f"\nPhase 4 digital twin check: passed={res['passed']}")


if __name__ == "__main__":
    main()
