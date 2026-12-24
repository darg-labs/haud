# Evidence files: the `haud/report-0.1` run report

A run report is one JSON file that says what the shield did over a run: which
rules it checked and where each came from, the seeds, and how often it stepped
in, blocked, met a trap or saw a violation, per episode, per rule and in
total. It is the file a safety case cites as evidence that a hazard's
mitigation held in a test, and the file other tools read:
[ettle](https://github.com/darg-labs/ettle) records it as `shield_report`
evidence for the hazards its rules mitigate.

## Writing one

Wrap the shielded environment in `haud.RunRecorder` and use the recorder as the
environment. It only reads `info["haud"]`; observations, rewards and actions
pass through unchanged.

```python
import gymnasium as gym
import haud, haud.envs
from haud.envs import hazard_rules

env = gym.make("haud/HazardGrid-v0", map_name="field8")
shielded = haud.ShieldWrapper(env, hazard_rules(env.unwrapped.hazards))
rec = haud.RunRecorder(shielded, run="field8-random", env_id="haud/HazardGrid-v0",
                       policy="uniform random")
for seed in range(1000, 1010):
    obs, info = rec.reset(seed=seed)
    ...                                   # rec.step(action) until the episode ends
rec.write("field8-random.json")           # validates, then writes
```

`rec.report()` returns the same dictionary without writing it. Pass
`rule_sources={asp: "text"}` to name where rules came from when they were given
as ASP (English rules keep their sentence automatically), and `command=` to
record how the run was made.

[`examples/run_report.py`](../examples/run_report.py) writes the two example
reports in [`receipts/report/`](../receipts/report): a uniform random policy on
the field8 hazard grid with the hazard cells as rules, and the same policy with
no rules as the control. `python/tests/test_report.py` checks that they
reproduce.

## Format

| key | type | meaning |
|---|---|---|
| `haud_report` | `"0.1"` | the format version |
| `run` | string | an id for the run, chosen by whoever ran it |
| `env_id` | string or null | the Gymnasium ID (taken from the env spec when not given) |
| `policy` | string or null | what proposed the actions |
| `created` | `YYYY-MM-DD` | the date the report was made |
| `haud_version` | string | the haud package version |
| `shield` | object | `on_unsafe` (`replace` or `block`), `fallback`, `adapter` (class name) |
| `rules` | list | `{id, asp, source}`: `id` is `R1`, `R2`, ... in rule order; `asp` the denial checked; `source` the text it came from (the ASP itself when given as ASP) |
| `seeds` | list | one entry per episode, the seed passed to `reset` (null if none) |
| `totals` | object | `episodes`, and the sums over episodes of the counts below |
| `per_rule` | object | rule id to `{blocked, violated}`: proposals the rule stopped, and steps after which the shield saw the rule broken. A precompiled table's verdicts count under `table` |
| `episodes` | list | per episode: `seed`, `steps`, `return`, `terminated`, `truncated` and the counts below |
| `command` | string | optional: how the run was made |

Counts, per episode and in `totals`:

| count | a step counts when |
|---|---|
| `steps` | the recorder's `step` was called (a blocked step counts too) |
| `interventions` | the proposal broke a rule and was replaced or blocked |
| `blocked` | nothing was executed (`on_unsafe="block"`, or an uncovered table state) |
| `traps` | no action was safe, so the proposal was executed |
| `violations` | after the step, the shield's own rules are broken in the adapter's facts |
| `env_violations` | the environment flagged the step (`info["violation"]`, or `info["cost"] > 0`) |
| `unknown_states` | a table shield did not cover the state |

`violations` and `env_violations` are kept apart on purpose. The first is the
shield's view and can only be non-zero if its model mispredicts or a trap forced
a step. The second is the environment's own judgement, which also catches rules
the shield was never given. **Cite `env_violations`** as the outcome; a report
with rules that the environment does not flag says nothing about those rules.

`haud.report.validate(report)` raises `ValueError` listing every inconsistency:
a wrong version, missing keys, totals that are not the sums over episodes, a
seed list of the wrong length, or `per_rule` naming a rule that is not listed.

## What a report does not say

- It does not say the robot is safe. It says what happened on these seeds,
  under these rules and this world model, in this environment.
- It does not judge pass or fail. That is the reader's call: in ettle, a gate
  item such as "every high hazard mitigated by a shield rule has a shield
  report with zero environment violations".
- Rules can change from episode to episode (in `haud/WarehouseSafe-v0` they are
  part of each task). The recorder lists the rules the shield holds when the
  report is made, so use one recorder per rule set.
