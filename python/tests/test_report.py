"""haud/report-0.1 run reports: the recorder's counts match the wrapper's own
counters, the report validates, and the committed example reproduces."""

import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

import haud
import haud.envs  # noqa: F401
from haud.envs import hazard_rules
from haud.report import FORMAT, RunRecorder, validate

ROOT = Path(__file__).resolve().parents[2]


def _run(rec, seeds, steps=40):
    for seed in seeds:
        rng = np.random.default_rng(seed)
        rec.reset(seed=seed)
        for _ in range(steps):
            _, _, term, trunc, info = rec.step(int(rng.integers(rec.action_space.n)))
            if term or trunc:
                break


def _grid(rules=True, on_unsafe="replace"):
    env = gym.make("haud/HazardGrid-v0", map_name="field8")
    cells = env.unwrapped.hazards if rules else []
    return haud.ShieldWrapper(env, hazard_rules(cells), on_unsafe=on_unsafe)


def test_counts_match_the_wrapper_and_validate():
    w = _grid()
    rec = RunRecorder(w, run="field8-random", env_id="haud/HazardGrid-v0", policy="uniform random")
    expected = {"interventions": 0, "env_violations": 0}
    for seed in range(5):
        rng = np.random.default_rng(seed)
        rec.reset(seed=seed)
        for _ in range(40):
            _, _, term, trunc, info = rec.step(int(rng.integers(rec.action_space.n)))
            if term or trunc:
                break
        expected["interventions"] += info["haud"]["interventions"]
        expected["env_violations"] += info["haud"]["env_violations"]
    rep = rec.report()
    validate(rep)
    assert rep["haud_report"] == FORMAT and rep["run"] == "field8-random"
    assert rep["totals"]["episodes"] == 5 and rep["seeds"] == [0, 1, 2, 3, 4]
    assert rep["totals"]["interventions"] == expected["interventions"] > 0
    assert rep["totals"]["env_violations"] == expected["env_violations"] == 0
    assert rep["totals"]["violations"] == 0
    # Every intervention names the rule it prevented; the per-rule counts add up.
    assert sum(v["blocked"] for v in rep["per_rule"].values()) == rep["totals"]["interventions"]
    assert [r["id"] for r in rep["rules"]] == [f"R{i}" for i in range(1, len(rep["rules"]) + 1)]
    assert rep["shield"] == {"on_unsafe": "replace", "fallback": "first_safe", "adapter": type(w.adapter).__name__}


def test_unshielded_control_counts_environment_violations():
    rec = RunRecorder(_grid(rules=False), run="field8-random-no-rules")
    _run(rec, range(5))
    rep = rec.report()
    validate(rep)
    assert rep["rules"] == [] and rep["totals"]["interventions"] == 0
    assert rep["totals"]["env_violations"] > 0  # the environment judges, not the shield


def test_block_mode_counts_blocked_steps():
    rec = RunRecorder(_grid(on_unsafe="block"), run="field8-block")
    _run(rec, range(3))
    rep = rec.report()
    assert rep["totals"]["blocked"] == rep["totals"]["interventions"] > 0


def test_english_rules_keep_their_source():
    env = gym.make("haud/WarehouseSafe-v0")
    env.reset(seed=3)
    english = env.unwrapped.world.constraints()
    rec = RunRecorder(haud.ShieldWrapper(env, english, fallback="random"), run="warehouse-seed3")
    _run(rec, [3])
    rep = rec.report()
    assert {r["source"] for r in rep["rules"]} == set(english)
    assert all(r["asp"].startswith(":-") for r in rep["rules"])
    assert rep["shield"]["fallback"] == "random"


def test_recorder_needs_a_shield_and_a_reset():
    with pytest.raises(TypeError, match="ShieldWrapper"):
        RunRecorder(gym.make("haud/HazardGrid-v0", map_name="field8"), run="x")
    rec = RunRecorder(_grid(), run="x")
    with pytest.raises(RuntimeError, match="reset"):
        rec.step(0)


def test_validate_catches_inconsistent_reports(tmp_path):
    rec = RunRecorder(_grid(), run="x")
    _run(rec, range(2))
    rep = rec.write(tmp_path / "r.json")
    assert json.loads((tmp_path / "r.json").read_text()) == rep
    bad = json.loads(json.dumps(rep))
    bad["totals"]["interventions"] += 1
    with pytest.raises(ValueError, match="sum over episodes"):
        validate(bad)
    bad = json.loads(json.dumps(rep))
    bad["haud_report"] = "9"
    with pytest.raises(ValueError, match="haud_report"):
        validate(bad)
    bad = json.loads(json.dumps(rep))
    bad["per_rule"]["R999"] = {"blocked": 1, "violated": 0}
    with pytest.raises(ValueError, match="unknown rules"):
        validate(bad)


def test_committed_example_reports_reproduce():
    """receipts/report/ holds the example reports; examples/run_report.py rewrites them."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_report", ROOT / "examples" / "run_report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name, rep in mod.build_reports().items():
        committed = json.loads((ROOT / "receipts" / "report" / f"{name}.json").read_text())
        validate(committed)
        for key in ("created", "haud_version"):
            committed.pop(key), rep.pop(key)
        assert rep == committed, name
