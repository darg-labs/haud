# Stable-Baselines3: train behind the shield, evaluate with a run report

haud's shield is a Gymnasium wrapper, so [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3)
and [sb3-contrib](https://github.com/Stable-Baselines-Team/stable-baselines3-contrib)
learners train on it with no glue code, and `haud.sb3.evaluate_shielded` runs a
trained model on fixed seeds behind the shield and returns haud's run report
(`haud/report-0.1`, see [evidence.md](evidence.md)).

```bash
pip install ./python stable-baselines3 sb3-contrib   # or: pip install "./python[sb3]"; CPU torch is enough
```

## Training

```python
import gymnasium as gym
import haud, haud.envs
from haud.envs import hazard_rules
from sb3_contrib import MaskablePPO
from stable_baselines3 import PPO

def shielded():
    env = gym.make("haud/HazardGrid-v0", map_name="field8")
    return haud.ShieldWrapper(env, hazard_rules(env.unwrapped.hazards))

ppo = PPO("MlpPolicy", shielded()).learn(20_000)              # post-posed: unsafe proposals replaced
maskable = MaskablePPO("MlpPolicy", shielded()).learn(20_000)  # pre-emptive: picks only allowed actions
```

- **PPO (or any SB3 algorithm) on `ShieldWrapper(env, rules)`**: the shield
  replaces an unsafe proposal with a safe action (`on_unsafe="replace"`) and the
  learner trains on the transition that ran. It is not told; see
  [adapters.md](adapters.md) for why value-based learners can stall this way
  and the two fixes.
- **MaskablePPO on the same wrapper**: sb3-contrib reads the wrapper's
  `action_masks()` (the shield mask, and the environment's own mask if it has
  one) during rollouts, so the learner only ever picks allowed actions.

## Evaluation

```python
from haud.sb3 import evaluate_shielded

report = evaluate_shielded(maskable, shielded(), seeds=range(10), run="field8-maskable-ppo",
                           path="field8-maskable-ppo.json")
report["totals"]  # episodes, steps, interventions, blocked, traps, violations, env_violations, ...
```

`evaluate_shielded(model, env, seeds, *, run, deterministic=True, use_masks="auto", max_steps=None, ...)`:

- runs one episode per seed with `model.predict(obs, state, episode_start, deterministic)`;
- passes `action_masks=` the shield's `action_masks()` when `predict` accepts
  it (MaskablePPO) or when `use_masks=True`;
- needs a `ShieldWrapper` somewhere in `env`; give `ShieldWrapper(env, [])`
  (no rules) for the unshielded control, which records the same report format;
- returns the validated `haud/report-0.1` report (per-episode returns,
  interventions, hazard entries counted from the environment's own signal as
  `env_violations`), and writes it when `path` is given. ettle imports it as
  `shield_report` evidence; graith bundles can carry it.

It does not import SB3: any object with SB3's `predict` signature works, which
is how the tests check it without SB3 installed.

## Example

[`examples/sb3_shielded.py`](../examples/sb3_shielded.py) trains PPO behind the
shield, MaskablePPO on the shield mask and plain PPO (the control) on the
field8 grid, evaluates each with and without the shield on development seeds,
prints returns, hazard entries, interventions and successes, and writes the
six run reports:

```bash
python examples/sb3_shielded.py --timesteps 20000 --out /tmp/haud-sb3
```

It is a usage example: one training seed and a short CPU run, so its numbers
are plumbing, not a result. CI runs it with `--timesteps 256 --seeds 2`.

## Tests

`python/tests/test_sb3.py`: stand-in models with SB3's `predict` signature
check that the shield keeps an always-unsafe policy out of the hazard (and the
control does not), that masks reach a masking `predict`, and that an env
without a shield is refused; then real `PPO` and `MaskablePPO` train for 256
steps on CPU, and the masked learner is checked to need no interventions. The
`Python + Stable-Baselines3 (CPU)` CI job installs CPU torch and runs them.
