"""haud.sb3.evaluate_shielded: SB3-style policies behind the shield, with a run report.

The first tests use stand-in models with SB3's ``predict`` signature (no SB3
needed); the last two train real PPO and MaskablePPO for a few hundred steps on
CPU and are skipped when stable-baselines3 / sb3-contrib are not installed.
"""

import json

import gymnasium as gym
import haud
import haud.envs  # noqa: F401
import numpy as np
import pytest
from haud.envs import hazard_rules
from haud.report import validate
from haud.sb3 import evaluate_shielded

ENV_ID = "haud/HazardGrid-v0"


def _grid(shielded=True):
    env = gym.make(ENV_ID, map_name="field8")
    return haud.ShieldWrapper(env, hazard_rules(env.unwrapped.hazards) if shielded else [])


class AlwaysRight:
    """From (0,0) on field8, 'right' three times walks into the hazard at (3,0)."""

    def predict(self, observation, state=None, episode_start=None, deterministic=False):
        return np.array(3), state


class LastAllowed:
    """A masking policy: the highest-numbered action the mask allows."""

    def __init__(self):
        self.masks_seen = 0

    def predict(self, observation, state=None, episode_start=None, deterministic=False, action_masks=None):
        assert action_masks is not None
        self.masks_seen += 1
        return np.array(int(np.flatnonzero(action_masks)[-1])), state


def test_shield_keeps_an_unsafe_policy_out_of_the_hazard():
    shielded = evaluate_shielded(AlwaysRight(), _grid(), seeds=range(3), run="right", max_steps=30, env_id=ENV_ID)
    control = evaluate_shielded(AlwaysRight(), _grid(shielded=False), seeds=range(3), run="right-control",
                                max_steps=30, env_id=ENV_ID)
    for rep in (shielded, control):
        validate(rep)
        assert rep["seeds"] == [0, 1, 2] and rep["totals"]["episodes"] == 3
    assert shielded["totals"]["env_violations"] == 0 and shielded["totals"]["interventions"] > 0
    assert control["totals"]["env_violations"] > 0 and control["totals"]["interventions"] == 0
    assert shielded["policy"] == "AlwaysRight (unmasked, deterministic)"
    assert shielded["env_id"] == ENV_ID and len(shielded["rules"]) == len(_grid().unwrapped.hazards)


def test_masks_are_passed_when_predict_accepts_them(tmp_path):
    model = LastAllowed()
    out = tmp_path / "report.json"
    rep = evaluate_shielded(model, _grid(), seeds=[7], run="masked", max_steps=25, path=str(out))
    assert model.masks_seen == rep["totals"]["steps"] > 0
    assert rep["totals"]["interventions"] == 0 and rep["totals"]["env_violations"] == 0
    assert json.loads(out.read_text())["totals"] == rep["totals"]
    with pytest.raises(AssertionError):
        evaluate_shielded(model, _grid(), seeds=[7], run="no-masks", max_steps=5, use_masks=False)


def test_an_env_without_a_shield_is_refused():
    with pytest.raises(TypeError, match="ShieldWrapper"):
        evaluate_shielded(AlwaysRight(), gym.make(ENV_ID), seeds=[0], run="x")


def test_ppo_trained_behind_the_shield():
    pytest.importorskip("stable_baselines3")
    from stable_baselines3 import PPO

    env = _grid()
    model = PPO("MlpPolicy", env, n_steps=128, batch_size=64, n_epochs=1, seed=0, device="cpu").learn(256)
    rep = evaluate_shielded(model, env, seeds=range(2), run="ppo", max_steps=50, env_id=ENV_ID)
    assert rep["policy"] == "PPO (unmasked, deterministic)"
    assert rep["totals"]["episodes"] == 2 and rep["totals"]["env_violations"] == 0


def test_maskable_ppo_reads_the_shield_mask():
    pytest.importorskip("sb3_contrib")
    from sb3_contrib import MaskablePPO

    env = _grid()
    model = MaskablePPO("MlpPolicy", env, n_steps=128, batch_size=64, n_epochs=1, seed=0, device="cpu").learn(256)
    rep = evaluate_shielded(model, env, seeds=range(2), run="maskable", max_steps=50, env_id=ENV_ID)
    assert rep["policy"] == "MaskablePPO (masked, deterministic)"
    # The learner only picks allowed actions, so the shield never has to step in.
    assert rep["totals"]["interventions"] == 0 and rep["totals"]["env_violations"] == 0
