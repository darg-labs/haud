"""Versioned run reports (``haud/report-0.1``): what the shield did over a run.

A run report is one JSON file per run: the rules the shield checked (with the
text each came from), the seeds, per-episode counts and totals of
interventions, blocked actions, traps and violations, and per-rule counts. It
is what a safety case cites as evidence that a hazard's mitigation held in a
test, and what other tools read (ettle records it as ``shield_report``
evidence). The format is specified in ``docs/evidence.md``.

    env = haud.ShieldWrapper(gym.make("haud/WarehouseSafe-v0"), rules)
    rec = haud.RunRecorder(env, run="warehouse-random", env_id="haud/WarehouseSafe-v0",
                           policy="masked random")
    for seed in range(10):
        obs, info = rec.reset(seed=seed)
        ...  # rec.step(action) until the episode ends
    rec.write("haud-report.json")

Two kinds of violation are counted and kept apart, as everywhere in haud:
``violations`` are steps after which the shield's own rules are broken in the
adapter's facts; ``env_violations`` are steps the environment itself flags
(``info["violation"]`` or ``info["cost"] > 0``), which also catches rules the
shield was not given. The environment's count is the one to trust.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import gymnasium as gym

from haud.wrapper import ShieldWrapper

FORMAT = "0.1"

_EPISODE_COUNTS = ("steps", "interventions", "blocked", "traps", "violations", "env_violations", "unknown_states")
_TOTALS = ("episodes",) + _EPISODE_COUNTS


def _find_shield(env: gym.Env) -> ShieldWrapper:
    e = env
    while True:
        if isinstance(e, ShieldWrapper):
            return e
        if not hasattr(e, "env"):
            raise TypeError("RunRecorder needs a ShieldWrapper inside the environment it wraps")
        e = e.env


def _fallback_name(fb: Any) -> str:
    if isinstance(fb, str):
        return fb
    if callable(fb):
        return getattr(fb, "__name__", "callable")
    return json.dumps(fb if not hasattr(fb, "tolist") else fb.tolist())


class RunRecorder(gym.Wrapper):
    """Record a ``haud/report-0.1`` run report from a shielded environment.

    Wrap the :class:`~haud.ShieldWrapper` (or any wrapper around it) and use the
    recorder as the environment. Each ``reset`` starts an episode; ``report()``
    returns the report so far and ``write(path)`` saves it. The recorder only
    reads ``info["haud"]``: it changes no observation, reward or action.
    """

    def __init__(self, env: gym.Env, run: str, *, env_id: str | None = None, policy: str | None = None,
                 command: str | None = None, rule_sources: dict[str, str] | None = None):
        super().__init__(env)
        self.shield = _find_shield(env)
        self.run = str(run)
        self.env_id = env_id if env_id is not None else getattr(getattr(env, "spec", None), "id", None)
        self.policy = policy
        self.command = command
        self._rule_sources = dict(rule_sources or {})
        self.episodes: list[dict[str, Any]] = []
        self._current: dict[str, Any] | None = None
        self._per_rule: dict[str, dict[str, int]] = {}

    # -- rules -----------------------------------------------------------
    def _rules(self) -> list[dict[str, str]]:
        provenance = dict((asp, src) for src, asp in self.shield.rules.provenance)
        out = []
        for i, asp in enumerate(self.shield.rules.asp, 1):
            src = self._rule_sources.get(asp) or provenance.get(asp) or asp
            out.append({"id": f"R{i}", "asp": asp, "source": src})
        return out

    def _rule_id(self, asp: str) -> str:
        for r in self._rules():
            if r["asp"] == asp:
                return r["id"]
        return asp  # "table": a precompiled table's verdict, not one rule

    # -- Gymnasium API -----------------------------------------------------
    def _close_episode(self) -> None:
        if self._current is not None and self._current["steps"] > 0:
            self.episodes.append(self._current)
        self._current = None

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        self._close_episode()
        obs, info = self.env.reset(seed=seed, options=options)
        self._current = {"seed": seed, **{k: 0 for k in _EPISODE_COUNTS}, "return": 0.0,
                         "terminated": False, "truncated": False}
        return obs, info

    def step(self, action):
        ep = self._current
        if ep is None:
            raise RuntimeError("call reset() before step()")
        obs, reward, terminated, truncated, info = self.env.step(action)
        h = info.get("haud") or {}
        ep["steps"] += 1
        ep["return"] += float(reward)
        ep["interventions"] += bool(h.get("intervened"))
        ep["blocked"] += bool(h.get("blocked"))
        ep["traps"] += bool(h.get("trap"))
        ep["violations"] += bool(h.get("violation"))
        ep["env_violations"] += bool(h.get("env_violation"))
        ep["unknown_states"] += bool(h.get("unknown_state"))
        ep["terminated"], ep["truncated"] = bool(terminated), bool(truncated)
        for asp in h.get("blocked_rules") or []:
            self._per_rule.setdefault(self._rule_id(asp), {"blocked": 0, "violated": 0})["blocked"] += 1
        for asp in h.get("violated_rules") or []:
            self._per_rule.setdefault(self._rule_id(asp), {"blocked": 0, "violated": 0})["violated"] += 1
        return obs, reward, terminated, truncated, info

    # -- the report ----------------------------------------------------------
    def report(self) -> dict[str, Any]:
        """The ``haud/report-0.1`` report of every episode so far (an unfinished one included)."""
        from haud import __version__

        episodes = list(self.episodes)
        if self._current is not None and self._current["steps"] > 0:
            episodes.append(dict(self._current))
        totals = {k: sum(int(e[k]) for e in episodes) for k in _EPISODE_COUNTS}
        totals["episodes"] = len(episodes)
        rules = self._rules()
        per_rule = {r["id"]: dict(self._per_rule.get(r["id"], {"blocked": 0, "violated": 0})) for r in rules}
        for k, v in self._per_rule.items():  # "table" verdicts
            per_rule.setdefault(k, dict(v))
        out: dict[str, Any] = {
            "haud_report": FORMAT,
            "run": self.run,
            "env_id": self.env_id,
            "policy": self.policy,
            "created": date.today().isoformat(),
            "haud_version": __version__,
            "shield": {
                "on_unsafe": self.shield.on_unsafe,
                "fallback": _fallback_name(self.shield.fallback),
                "adapter": type(self.shield.adapter).__name__,
            },
            "rules": rules,
            "seeds": [e["seed"] for e in episodes],
            "totals": {k: totals[k] for k in _TOTALS},
            "per_rule": per_rule,
            "episodes": [{**e, "return": round(float(e["return"]), 6)} for e in episodes],
        }
        if self.command:
            out["command"] = self.command
        return out

    def write(self, path: str | Path) -> dict[str, Any]:
        """Write :meth:`report` as JSON to ``path`` and return it."""
        rep = self.report()
        validate(rep)
        Path(path).write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        return rep


def validate(report: Any) -> None:
    """Raise ``ValueError`` listing every way ``report`` departs from ``haud/report-0.1``."""
    problems: list[str] = []
    if not isinstance(report, dict):
        raise ValueError("a haud report is a JSON object")
    if report.get("haud_report") != FORMAT:
        problems.append(f'haud_report must be "{FORMAT}"')
    for key in ("run", "rules", "seeds", "totals", "per_rule", "episodes", "shield"):
        if key not in report:
            problems.append(f"missing {key}")
    rules = report.get("rules") or []
    ids = [r.get("id") for r in rules if isinstance(r, dict)]
    if len(ids) != len(rules) or len(set(ids)) != len(ids):
        problems.append("rules must be objects with unique ids")
    for r in rules:
        if isinstance(r, dict) and not (r.get("asp") and r.get("source")):
            problems.append(f"rule {r.get('id')} needs asp and source")
    totals = report.get("totals") or {}
    episodes = report.get("episodes") or []
    for k in _TOTALS:
        if not isinstance(totals.get(k), int) or totals.get(k, -1) < 0:
            problems.append(f"totals.{k} must be a non-negative integer")
    if isinstance(totals.get("episodes"), int) and totals["episodes"] != len(episodes):
        problems.append("totals.episodes must equal the number of episodes")
    for k in _EPISODE_COUNTS:
        if isinstance(totals.get(k), int) and totals[k] != sum(int(e.get(k, 0)) for e in episodes):
            problems.append(f"totals.{k} must equal the sum over episodes")
    if len(report.get("seeds") or []) != len(episodes):
        problems.append("seeds must list one seed per episode")
    unknown = set(report.get("per_rule") or {}) - set(ids) - {"table"}
    if unknown:
        problems.append(f"per_rule names unknown rules: {sorted(unknown)}")
    if problems:
        raise ValueError("not a valid haud/report-0.1 report: " + "; ".join(problems))
