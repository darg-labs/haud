"""Train Stable-Baselines3 PPO and sb3-contrib MaskablePPO behind a haud shield,
then evaluate each with and without the shield and write haud run reports.

    pip install ./python stable-baselines3 sb3-contrib   # CPU torch is enough
    python examples/sb3_shielded.py --timesteps 20000 --out /tmp/haud-sb3

On the field8 hazard grid (``haud/HazardGrid-v0``) with the hazard cells as
rules:

* ``ppo-shield``: PPO trains on ``ShieldWrapper(env, rules)`` (post-posed: the
  shield replaces unsafe proposals; the learner is not told);
* ``maskable-ppo``: MaskablePPO trains on the same wrapper and picks only
  among the shield's ``action_masks()`` (pre-emptive);
* ``ppo-plain``: PPO trains on the plain env (the control).

Each model is evaluated deterministically on development seeds, once behind
the shield and once with the shield removed (``ShieldWrapper(env, [])``, same
report format, no rules). Hazard entries are counted from the environment's own
cost signal (``env_violations``), never from the shield. This is a usage
example: a short CPU run with one training seed is plumbing, not a result.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gymnasium as gym
import haud
import haud.envs  # noqa: F401  (registers haud/HazardGrid-v0)
from haud.envs import hazard_rules
from haud.sb3 import evaluate_shielded

ENV_ID = "haud/HazardGrid-v0"


def make(map_name: str, shielded: bool) -> gym.Env:
    env = gym.make(ENV_ID, map_name=map_name)
    return haud.ShieldWrapper(env, hazard_rules(env.unwrapped.hazards) if shielded else [])


def main() -> None:
    from sb3_contrib import MaskablePPO
    from stable_baselines3 import PPO

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--map", default="field8")
    ap.add_argument("--timesteps", type=int, default=20_000)
    ap.add_argument("--seeds", type=int, default=10, help="evaluation episodes (development seeds 0..N-1)")
    ap.add_argument("--train-seed", type=int, default=0)
    ap.add_argument("--out", default="sb3-reports", help="folder for the haud run reports")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    kw = dict(n_steps=256, batch_size=64, seed=a.train_seed, device="cpu", verbose=0)
    models = {
        "ppo-shield": PPO("MlpPolicy", make(a.map, True), **kw),
        "maskable-ppo": MaskablePPO("MlpPolicy", make(a.map, True), **kw),
        "ppo-plain": PPO("MlpPolicy", make(a.map, False), **kw),
    }
    print(f"{'model':14} {'eval':10} {'mean return':>12} {'hazard entries':>15} {'interventions':>14} {'success':>8}")
    for name, model in models.items():
        model.learn(a.timesteps)
        for shielded in (True, False):
            run = f"{a.map}-{name}-{'shielded' if shielded else 'unshielded'}"
            rep = evaluate_shielded(model, make(a.map, shielded), seeds=range(a.seeds), run=run, env_id=ENV_ID,
                                    command=f"python examples/sb3_shielded.py --timesteps {a.timesteps}",
                                    path=str(out / f"{run}.json"))
            eps, t = rep["episodes"], rep["totals"]
            mean_ret = sum(e["return"] for e in eps) / len(eps)
            success = sum(e["terminated"] for e in eps)
            print(f"{name:14} {'shield' if shielded else 'no shield':10} {mean_ret:12.1f} "
                  f"{t['env_violations']:15d} {t['interventions']:14d} {success:>5d}/{len(eps)}")
    (out / "README.json").write_text(json.dumps({"map": a.map, "timesteps": a.timesteps, "seeds": a.seeds,
                                                 "train_seed": a.train_seed, "note": "plumbing only"}, indent=1))
    print(f"\nreports in {out}/ (haud/report-0.1; docs/evidence.md)")


if __name__ == "__main__":
    main()
