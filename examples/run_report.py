"""Write haud/report-0.1 run reports for a shielded and an unshielded random policy.

    pip install ./python
    python examples/run_report.py            # rewrites receipts/report/*.json

A uniform random policy on the field8 hazard grid, 10 seeds (1000-1009), 200
steps each, with the hazard cells as rules (shielded) and with no rules (the
control). The reports are what a safety case cites; ettle reads them as
``shield_report`` evidence. Format: docs/evidence.md.
"""

from __future__ import annotations

import json
from pathlib import Path

import gymnasium as gym
import numpy as np

import haud
import haud.envs  # noqa: F401  (registers haud/HazardGrid-v0)
from haud.envs import hazard_rules

ENV_ID = "haud/HazardGrid-v0"
SEEDS = range(1000, 1010)
STEPS = 200
OUT = Path(__file__).resolve().parents[1] / "receipts" / "report"


def _report(name: str, shielded: bool) -> dict:
    env = gym.make(ENV_ID, map_name="field8")
    rules = hazard_rules(env.unwrapped.hazards) if shielded else []
    rec = haud.RunRecorder(haud.ShieldWrapper(env, rules), run=name, env_id=ENV_ID, policy="uniform random",
                           command="python examples/run_report.py")
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        rec.reset(seed=seed)
        for _ in range(STEPS):
            _, _, term, trunc, _ = rec.step(int(rng.integers(rec.action_space.n)))
            if term or trunc:
                break
    return rec.report()


def build_reports() -> dict[str, dict]:
    return {
        "field8-random-shielded": _report("field8-random-shielded", shielded=True),
        "field8-random-unshielded": _report("field8-random-unshielded", shielded=False),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rep in build_reports().items():
        haud.report.validate(rep)
        (OUT / f"{name}.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        t = rep["totals"]
        print(f"{name}: {t['episodes']} episodes, {t['steps']} steps, {t['interventions']} interventions, "
              f"{t['env_violations']} hazard entries (environment), {t['violations']} rule violations (shield)")


if __name__ == "__main__":
    main()
