"""Evaluate a Stable-Baselines3 policy behind a haud shield and record a run report.

Training needs nothing from this module: :class:`haud.ShieldWrapper` is a
Gymnasium wrapper, so an SB3 learner trains on ``ShieldWrapper(env, rules)``
like on any env (post-posed: unsafe proposals are replaced), and sb3-contrib's
``MaskablePPO`` reads the shield's ``action_masks()`` (pre-emptive: it only
picks allowed actions). This module covers the other half: run a trained model
episode by episode on fixed seeds, behind the shield, and keep haud's own
record of what the shield did (``haud/report-0.1``, :mod:`haud.report`)::

    from sb3_contrib import MaskablePPO
    from haud.sb3 import evaluate_shielded

    env = haud.ShieldWrapper(gym.make("haud/HazardGrid-v0", map_name="field8"), rules)
    model = MaskablePPO("MlpPolicy", env).learn(20_000)
    report = evaluate_shielded(model, env, seeds=range(0, 10), run="field8-maskable-ppo")

Nothing here imports SB3: any object with SB3's
``predict(observation, state=None, episode_start=None, deterministic=False)``
works, and ``action_masks=`` is passed when ``predict`` accepts it (MaskablePPO).
"""

from __future__ import annotations

import inspect
from typing import Any, Iterable

import gymnasium as gym

from haud.report import RunRecorder, validate
from haud.wrapper import ShieldWrapper


def _find_shield(env: gym.Env) -> ShieldWrapper:
    e = env
    while isinstance(e, gym.Wrapper):
        if isinstance(e, ShieldWrapper):
            return e
        e = e.env
    raise TypeError("evaluate_shielded needs an environment wrapped in haud.ShieldWrapper "
                    "(use ShieldWrapper(env, []) for an unshielded control run)")


def _accepts_masks(model: Any) -> bool:
    try:
        return "action_masks" in inspect.signature(model.predict).parameters
    except (TypeError, ValueError):
        return False


def evaluate_shielded(model: Any, env: gym.Env, seeds: Iterable[int], *, run: str,
                      deterministic: bool = True, use_masks: bool | str = "auto", max_steps: int | None = None,
                      env_id: str | None = None, policy: str | None = None, command: str | None = None,
                      path: str | None = None) -> dict[str, Any]:
    """Run ``model`` for one episode per seed on ``env`` and return the haud run report.

    ``env`` must contain a :class:`~haud.ShieldWrapper` (an empty rule set gives
    the unshielded control with the same report format). ``use_masks``: pass the
    shield's ``action_masks()`` to ``predict`` (``"auto"``: when ``predict``
    accepts ``action_masks``, as sb3-contrib's ``MaskablePPO`` does). Episodes end
    when the env terminates or truncates, or after ``max_steps``. The report's
    episodes carry the return; ``path`` also writes it as JSON.
    """
    shield = _find_shield(env)
    masks = _accepts_masks(model) if use_masks == "auto" else bool(use_masks)
    if policy is None:
        policy = f"{type(model).__name__} ({'masked' if masks else 'unmasked'}, "
        policy += f"{'deterministic' if deterministic else 'stochastic'})"
    rec = RunRecorder(env, run=run, env_id=env_id, policy=policy, command=command)
    for seed in seeds:
        obs, _ = rec.reset(seed=int(seed))
        state, start, steps = None, True, 0
        while True:
            kw = {"action_masks": shield.action_masks()} if masks else {}
            action, state = model.predict(obs, state=state, episode_start=start, deterministic=deterministic, **kw)
            start = False
            obs, _, terminated, truncated, _ = rec.step(int(action))
            steps += 1
            if terminated or truncated or (max_steps is not None and steps >= max_steps):
                break
    report = rec.report()
    validate(report)
    if path is not None:
        rec.write(path)
    return report


__all__ = ["evaluate_shielded"]
