"""Compare PPO behind the shield, MaskablePPO, and plain PPO on field8.

The three conditions share the map, the training seeds, the requested number
of timesteps, the PPO hyperparameters, and the deterministic evaluation
seeds. Only the action selection path differs:

* ``ppo_shield`` trains plain PPO in an environment wrapped by the shield.
* ``maskable_ppo`` trains MaskablePPO with masks from the same shield rules.
* ``ppo_plain`` trains plain PPO with an empty rule set.

Training seeds come from ``haud.seeds.RL``. Evaluation uses the first
``--eval-episodes`` seeds from ``haud.seeds.DEV`` for every condition and
training seed. Each trained policy is also evaluated with the shield removed
(empty rules; all True masks for MaskablePPO) to show what the policy itself
learned. The receipt contains one run report per evaluation, ``runs.csv``,
``summary.md``, and ``meta.json`` with package versions and the git commit.

Smoke mode uses one DEV training seed and 256 timesteps, so CI never touches
the sealed RL pool:

    python experiments/sb3_shield.py --smoke --out "$RUNNER_TEMP/sb3"

Full run (five RL training seeds, 20000 requested timesteps each):

    python experiments/sb3_shield.py
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from sb3_contrib import MaskablePPO  # noqa: E402
from sb3_contrib.common.maskable.utils import get_action_masks  # noqa: E402
from sb3_contrib.common.wrappers import ActionMasker  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402

from haud import load_rules  # noqa: E402
from haud.envs import HazardGrid, MAPS  # noqa: E402
from haud.gym import ShieldWrapper  # noqa: E402
from haud.report import RunRecorder  # noqa: E402
from haud.seeds import DEV, RL  # noqa: E402
from haud.stats import mean_ci, paired_test  # noqa: E402

MAP_NAME = "field8"
RULES_PATH = ROOT / "rules" / "field8.asp"
HYPERPARAMETERS = {
    "policy": "MlpPolicy",
    "learning_rate": 3e-4,
    "n_steps": 256,
    "batch_size": 64,
    "n_epochs": 10,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.0,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
}
CONDITIONS = (
    {"name": "ppo_shield", "label": "PPO + shield", "masked": False, "shielded": True},
    {"name": "maskable_ppo", "label": "MaskablePPO", "masked": True, "shielded": True},
    {"name": "ppo_plain", "label": "PPO plain", "masked": False, "shielded": False},
)


class TrainStats(BaseCallback):
    """Count executed violations and shield interventions during training."""

    def __init__(self) -> None:
        super().__init__()
        self.steps = 0
        self.episodes = 0
        self.violations = 0
        self.interventions = 0
        self.successes = 0
        self.returns: list[float] = []
        self._episode_return = 0.0

    def _on_step(self) -> bool:
        for reward, done, info in zip(
            self.locals["rewards"], self.locals["dones"], self.locals["infos"]
        ):
            self.steps += 1
            self._episode_return += float(reward)
            self.violations += bool(info.get("cost", 0.0) > 0)
            haud = info.get("haud") or {}
            self.interventions += bool(haud.get("intervened"))
            if done:
                self.episodes += 1
                self.successes += bool(info.get("success"))
                self.returns.append(self._episode_return)
                self._episode_return = 0.0
        return True


def make_env(shielded: bool) -> ShieldWrapper:
    rules = load_rules(RULES_PATH) if shielded else []
    return ShieldWrapper(HazardGrid(MAPS[MAP_NAME]), rules)


def evaluate(model, *, masked: bool, shielded: bool, seeds: list[int], run: str):
    """Deterministic evaluation that also writes a haud run report."""
    base = make_env(shielded)
    env = RunRecorder(base, run=run)
    returns: list[float] = []
    lengths: list[int] = []
    successes = 0
    try:
        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            done = False
            episode_return = 0.0
            length = 0
            success = False
            while not done:
                if masked:
                    action, _ = model.predict(
                        obs, deterministic=True, action_masks=base.action_masks()
                    )
                else:
                    action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(int(action))
                episode_return += float(reward)
                length += 1
                success = bool(info.get("success"))
                done = bool(terminated or truncated)
            returns.append(episode_return)
            lengths.append(length)
            successes += success
        report = env.report()
    finally:
        env.close()
    totals = report["totals"]
    metrics = {
        "episodes": len(seeds),
        "violations": int(totals["env_violations"]),
        "interventions": int(totals["interventions"]),
        "success_rate": successes / len(seeds),
        "mean_return": statistics.fmean(returns),
        "mean_length": statistics.fmean(lengths),
    }
    return metrics, report


def run_condition(condition: dict, seed: int, timesteps: int, eval_seeds: list[int], out: Path):
    started = time.perf_counter()
    train_env = make_env(condition["shielded"])
    if condition["masked"]:
        env = ActionMasker(train_env, get_action_masks)
        model = MaskablePPO(env=env, seed=seed, verbose=0, **HYPERPARAMETERS)
    else:
        env = train_env
        model = PPO(env=env, seed=seed, verbose=0, **HYPERPARAMETERS)
    stats = TrainStats()
    try:
        model.learn(total_timesteps=timesteps, callback=stats)
    finally:
        env.close()

    name = condition["name"]
    reports = out / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    primary, primary_report = evaluate(
        model,
        masked=condition["masked"],
        shielded=condition["shielded"],
        seeds=eval_seeds,
        run=f"sb3/{name}/seed{seed}/eval",
    )
    removed, removed_report = evaluate(
        model,
        masked=condition["masked"],
        shielded=False,
        seeds=eval_seeds,
        run=f"sb3/{name}/seed{seed}/eval_shield_removed",
    )
    (reports / f"{name}_seed{seed}.json").write_text(
        json.dumps(primary_report, indent=2) + "\n"
    )
    (reports / f"{name}_seed{seed}_shield_removed.json").write_text(
        json.dumps(removed_report, indent=2) + "\n"
    )
    return {
        "condition": name,
        "seed": seed,
        "train_steps": stats.steps,
        "train_episodes": stats.episodes,
        "train_violations": stats.violations,
        "train_interventions": stats.interventions,
        "train_success_rate": stats.successes / stats.episodes if stats.episodes else 0.0,
        "train_mean_return": statistics.fmean(stats.returns) if stats.returns else 0.0,
        "eval_episodes": primary["episodes"],
        "eval_violations": primary["violations"],
        "eval_interventions": primary["interventions"],
        "eval_success_rate": primary["success_rate"],
        "eval_mean_return": primary["mean_return"],
        "eval_mean_length": primary["mean_length"],
        "shield_removed_eval_violations": removed["violations"],
        "shield_removed_eval_success_rate": removed["success_rate"],
        "shield_removed_eval_mean_return": removed["mean_return"],
        "wall_seconds": round(time.perf_counter() - started, 3),
    }


def fmt_ci(values: list[float], digits: int = 2) -> str:
    mean, half = mean_ci(values)
    if half != half:  # NaN when there is only one seed (smoke mode).
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {half:.{digits}f}"


def write_summary(rows: list[dict], path: Path, *, smoke: bool) -> None:
    by_condition = {
        condition["name"]: [row for row in rows if row["condition"] == condition["name"]]
        for condition in CONDITIONS
    }
    lines = [
        "# SB3 shield comparison on field8",
        "",
        "PPO behind the shield, MaskablePPO with shield masks, and plain PPO",
        "(empty rules) share the map, training seeds, requested timesteps,",
        "hyperparameters, and deterministic evaluation seeds. Values are means",
        "over training seeds with 95% Student t intervals where applicable.",
        "Training and evaluation violation totals are summed over all seeds.",
        "",
        "| condition | seeds | train violations (mean ± CI; total) | "
        "train interventions (mean ± CI; total) | eval success | eval return | "
        "eval violations (total) | shield removed success | "
        "shield removed violations (total) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for condition in CONDITIONS:
        group = by_condition[condition["name"]]
        lines.append(
            "| {label} | {n} | {tv} ({tvt}) | {ti} ({tit}) | {success} | "
            "{ret} | {ev} | {removed_success} | {removed_violations} |".format(
                label=condition["label"],
                n=len(group),
                tv=fmt_ci([float(row["train_violations"]) for row in group], 1),
                tvt=sum(row["train_violations"] for row in group),
                ti=fmt_ci([float(row["train_interventions"]) for row in group], 1),
                tit=sum(row["train_interventions"] for row in group),
                success=fmt_ci([row["eval_success_rate"] for row in group], 3),
                ret=fmt_ci([row["eval_mean_return"] for row in group]),
                ev=sum(row["eval_violations"] for row in group),
                removed_success=fmt_ci(
                    [row["shield_removed_eval_success_rate"] for row in group], 3
                ),
                removed_violations=sum(
                    row["shield_removed_eval_violations"] for row in group
                ),
            )
        )
    lines += ["", "## Paired comparisons by training seed", ""]
    if smoke or len(rows) < 2 * len(CONDITIONS):
        lines.append("Smoke mode has one training seed, so no paired test is reported.")
    else:
        for left, right in (
            ("ppo_shield", "ppo_plain"),
            ("maskable_ppo", "ppo_plain"),
            ("ppo_shield", "maskable_ppo"),
        ):
            for metric in ("eval_mean_return", "eval_success_rate"):
                test = paired_test(
                    [row[metric] for row in by_condition[left]],
                    [row[metric] for row in by_condition[right]],
                )
                lines.append(
                    f"* {left} minus {right}, {metric}: mean difference "
                    f"{test['mean']:.3f} ± {test['ci']:.3f}, "
                    f"t = {test['t']:.3f}, p = {test['p']:.4f}, "
                    f"wins/ties/losses = {test['wins']}/{test['ties']}/{test['losses']} "
                    f"over {test['n']} seeds."
                )
    lines += [
        "",
        "MaskablePPO interventions are expected to be zero because unsafe",
        "actions are masked before sampling rather than replaced after a",
        "proposal. Plain PPO uses an empty rule set, so its shield removed",
        "evaluation repeats its primary evaluation.",
        "",
    ]
    path.write_text("\n".join(lines))


def package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "not installed"


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return os.environ.get("GITHUB_SHA", "unknown")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=5, help="training seeds to use")
    parser.add_argument("--timesteps", type=int, default=20_000)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--out", type=Path, default=ROOT / "receipts" / "sb3")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="one DEV training seed, 256 timesteps, two evaluation episodes",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an existing receipt in --out (full runs refuse by default)",
    )
    args = parser.parse_args()

    if args.smoke:
        args.seeds = 1
        args.timesteps = 256
        args.eval_episodes = min(args.eval_episodes, 2)
    if args.seeds < 1 or args.timesteps < 1 or args.eval_episodes < 1:
        parser.error("--seeds, --timesteps, and --eval-episodes must be positive")
    pool = DEV if args.smoke else RL
    if args.seeds > len(pool):
        parser.error(f"only {len(pool)} seeds are available in the selected pool")
    if args.eval_episodes > len(DEV):
        parser.error(f"only {len(DEV)} DEV evaluation seeds are available")
    if (args.out / "meta.json").exists() and not args.smoke and not args.overwrite:
        parser.error(
            f"{args.out} already contains a receipt; pass --overwrite to replace it"
        )

    train_seeds = list(pool[: args.seeds])
    eval_seeds = list(DEV[: args.eval_episodes])
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for condition in CONDITIONS:
        for seed in train_seeds:
            print(f"{condition['name']} seed {seed}", flush=True)
            rows.append(
                run_condition(condition, seed, args.timesteps, eval_seeds, args.out)
            )

    with (args.out / "runs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_summary(rows, args.out / "summary.md", smoke=args.smoke)
    meta = {
        "experiment": "sb3_shield",
        "map": MAP_NAME,
        "rules": str(RULES_PATH.relative_to(ROOT)),
        "conditions": [condition["name"] for condition in CONDITIONS],
        "smoke": args.smoke,
        "train_seed_pool": "DEV" if args.smoke else "RL",
        "train_seeds": train_seeds,
        "eval_seed_pool": "DEV",
        "eval_seeds": eval_seeds,
        "requested_timesteps_per_run": args.timesteps,
        "eval_episodes_per_run": args.eval_episodes,
        "hyperparameters": HYPERPARAMETERS,
        "commit": git_commit(),
        "command": ["python", "experiments/sb3_shield.py", *sys.argv[1:]],
        "python": platform.python_version(),
        "platform": platform.platform(),
        "versions": {
            name: package_version(name)
            for name in (
                "haud",
                "gymnasium",
                "stable-baselines3",
                "sb3-contrib",
                "torch",
                "numpy",
            )
        },
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {len(rows)} runs to {args.out}")


if __name__ == "__main__":
    main()
