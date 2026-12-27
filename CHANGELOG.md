# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Every number below has a row in [CLAIMS.md](CLAIMS.md).

## [Unreleased]
### Added

- SB3 shield comparison on field8 with receipt and claim R15;
  CI smoke runs it on one DEV seed at 256 steps.
  
## [0.3.0] - 2026-12-24

### Added

- A documentation site at <https://darg-labs.github.io/haud/> (MkDocs, built
  with `--strict` and deployed by `.github/workflows/docs.yml`): the README,
  docs/, claims, roadmap, changelog and contributing guide, a quickstart page
  and a Python API reference generated from the package's docstrings.
- A Colab quickstart notebook, `examples/notebooks/quickstart.ipynb`: a random
  policy on `haud/WarehouseSafe-v0` for five seeded episodes with and without
  the shield, printing returns, violations and interventions; CI executes it
  (`.github/workflows/notebook.yml`) on changes and weekly.
- `CITATION.cff` gives the documentation site as `url`; the README links the
  docs, the notebook, the integrations and the contributor track, and lists
  related Darg Labs projects.
- Stable-Baselines3 integration: `haud.sb3.evaluate_shielded(model, env, seeds, run=...)`
  runs any model with SB3's `predict` behind a `ShieldWrapper` on fixed seeds,
  passes the shield's `action_masks()` to sb3-contrib's `MaskablePPO`, and
  returns a validated `haud/report-0.1` run report (it imports no SB3).
  Optional extra `sb3`; guide `docs/sb3.md`; example
  `examples/sb3_shielded.py` (PPO behind the shield, MaskablePPO on the
  shield mask, plain PPO as control, each evaluated with and without the
  shield; a short CPU run is plumbing only). New CI job trains PPO and
  MaskablePPO for 256 steps on CPU.

## [0.2.0] - 2026-12-24

### Added

- Versioned run reports: `haud.RunRecorder` wraps a shielded env and writes a
  `haud/report-0.1` JSON file (rules with their source text, seeds, and
  interventions, blocks, traps and violations per episode, per rule and in
  total), with `haud.report.validate`, a format page (`docs/evidence.md`) and
  example reports in `receipts/report/`, so safety cases and ettle can cite a
  run as evidence.

### Changed

- The Python package's sdist and wheel now carry both licence texts
  (`LICENSE-MIT`, `LICENSE-APACHE`); they carried neither. The README and
  CONTRIBUTING use the standard dual-licence wording, and CI checks dependency
  licences with `cargo deny`.
- `haud-py` builds against PyO3 0.30 ([#18](https://github.com/darg-labs/haud/pull/18));
  the optional `llm` feature uses `ureq` 3.6 ([#20](https://github.com/darg-labs/haud/pull/20)).
- CI also tests Python 3.13 (#11; [#17](https://github.com/darg-labs/haud/pull/17),
  thanks @dantebo3010), and uses newer `actions/checkout` and `actions/setup-python`
  (#19, #21).

### Fixed

- `maturin sdist` for the Python package no longer fails with a duplicate-file
  error (the README was listed twice).

## [0.1.0] - 2026-12-22

The first release: a safety shield that checks every action of a robot
policy (RL learner, LLM planner or VLA) against hard rules before it runs.
Install from source; nothing is published to PyPI or crates.io
([#16](https://github.com/darg-labs/haud/issues/16)).

### Added

- **Rust crate `haud`**: the `Shield` trait with a fallback, `TableShield`
  (precompiled lookup table), `RuleShield` (rules checked on the predicted
  next state), native k-step synthesis with trap analysis (`kstep`), and
  table synthesis by Clingo called as a command (`asp::Clingo`, not linked).
  Depends only on `regex`, plus `ureq` and `serde_json` with
  `--features llm`. MSRV 1.88.
- **Rules as ASP denials** (`:- at(r2,depot).`) with variables, `_`, `not`
  and comparisons, evaluated exactly on the predicted facts.
- **English rules**: deterministic templates that translate or report a
  rule, never guess, and an optional LLM translator whose output is checked
  against the domain vocabulary and repaired from the rejection reasons.
  `Rules.provenance` records where each rule came from.
- **Python package `haud`** (PyO3, abi3, Python 3.10+, built by maturin):
  `haud.ShieldWrapper` for any Gymnasium env (replace or block unsafe
  actions, `action_masks()` for masking learners, `info["haud"]` reports
  every intervention), `haud.synthesize_table`, `haud.planner.PlanShield`
  and `run_plan` (block and replan with feedback), `haud.llm.LLMPlanner`
  (prompts `v1` and `v2`), and `haud.adapters.lerobot.ShieldedPolicy` for
  `select_action(batch)` policies.
- **Environments**: `haud/WarehouseSafe-v0`, ported from rus's
  `rus-skillworld` and checked to match it step for step on 500 seeds of
  each task family ([`receipts/port/`](receipts/port)), and Safety-Gymnasium
  style hazard grids. `haud.envs.warehouse.shortest_plan` is an optimal A*
  planner on the WarehouseSafe model, optionally avoiding a rule set.
- **LLM planner experiment** (`experiments/llm_planner.py`) on 100 sealed
  WarehouseSafe tasks, with no-rules and wrong-rules controls: a 3B planner
  broke a hard rule on 56/100 tasks unshielded and 0/100 with haud
  ([`receipts/llm/summary.md`](receipts/llm/summary.md)).
- **Success cost of shielding** with planners that can succeed
  ([#6](https://github.com/darg-labs/haud/issues/6)): an A* planner not told
  the rules completes 23/100 unshielded and 100/100 with haud and replanning;
  Qwen3-4B with prompt `v2` completes 12/100 and 20/100. No task was lost to
  the shield ([`receipts/llm/oracle/summary.md`](receipts/llm/oracle/summary.md),
  [`receipts/llm/qwen3-4b-v2/summary.md`](receipts/llm/qwen3-4b-v2/summary.md)).
  `llm_planner.py --shard k/n` spreads a run over several server slots.
- **English-to-ASP translation on 100 sealed paraphrases**
  ([#7](https://github.com/darg-labs/haud/issues/7)), committed before any
  translator saw them (`benchmarks/nl_rules`, scored by model equivalence
  with Clingo in `experiments/nl_paraphrase.py`): templates 21/100 correct
  and none silently wrong; templates then an LLM 73/100 correct and 14
  silently wrong ([`receipts/nl/README.md`](receipts/nl/README.md)).
- **RL experiment** (`experiments/rl_shield.py`): tabular Q-learning on two
  hazard grids, 10 sealed seeds, with no-rules and wrong-rules controls. On
  field8, 407.5 ± 26.5 hazard entries in training without the shield and
  none with it ([`receipts/rl/README.md`](receipts/rl/README.md)).
- Timing receipts for table lookups, native and Clingo synthesis and the
  Python wrapper overhead ([`receipts/timings/`](receipts/timings)); the demo
  animation rendered from a recorded episode (`experiments/make_demo.py`).
- Docs: [API](docs/api.md), [adapters](docs/adapters.md),
  [experiments](docs/experiments.md); a ROS 2 action-server sketch
  (`examples/ros2_shield_action_server.py`, not yet run:
  [#3](https://github.com/darg-labs/haud/issues/3)).
- `CLAIMS.md`, `ROADMAP.md`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`,
  `CITATION.cff` and a README section on what does not work yet.
- CI: rustfmt, clippy, tests with Clingo required, the MSRV build, the
  Python package on 3.10 and 3.12 in a fresh venv, and smoke runs of the
  quickstart and every experiment script.
- `kstep::synthesize_checked`, `TableShield::check_rules_with`,
  `is_known`, `mark_known`, `extend_known`, `unknown_lookups`; in Python
  `TableShield.unknown_state`, `is_known`, `add_known`, `unknown_lookups`,
  and `TableAdapter(..., predict_fn)`.

### Changed

- **`TableShield` no longer fails open in states it never enumerated**
  ([#40](https://github.com/darg-labs/haud/issues/40)). A table now records
  its known states. Elsewhere the `UnknownState` policy decides: `CheckRules`
  (the rules on a one-step prediction; the default when the rules are at
  hand), `Deny` (the default otherwise: nothing allowed but a fixed
  fallback) or `Allow` (the old behaviour, opt-in). Unknown-state lookups are
  counted in `Diagnostics` and in the Python wrapper's `info["haud"]`.
  **Behaviour change for manual tables:** a table built by hand
  (`TableShield::new` and `insert`; `TableShield(n)` in Python) knows only
  the states you insert pairs for or mark known (`mark_known`,
  `extend_known`; `add_known` in Python), and with the default `Deny` it
  allows nothing in every other state. Mark every reachable state known, or
  opt back in with `UnknownState::Allow` (`table.unknown_state = "allow"` in
  Python).
- `rust-version` set to 1.88, the oldest Rust the locked dependency tree
  builds with (the `llm` feature pulls in crates that need it).

### Fixed

- Naive action replacement stalled Q-learning on field8: proposals the
  shield replaced were never updated, stayed greedy and looped
  ([#12](https://github.com/darg-labs/haud/issues/12)). The new
  `shield_credit` condition also credits the transition that ran to the
  proposed action; on the sealed seeds it reaches a final return of
  −6.05 ± 0.27 with no hazard entries, without telling the learner about the
  shield ([`receipts/rl/stall.md`](receipts/rl/stall.md),
  probe: `experiments/rl_stall_probe.py`). Earlier rows reproduce exactly.

### Security

- `SECURITY.md`: report vulnerabilities privately through GitHub's private
  vulnerability reporting.
- OpenSSF Scorecard workflow (results published to scorecard.dev and code
  scanning) and CodeQL analysis.
- Every workflow has read-only top-level permissions, and every third-party
  action is pinned to a full commit SHA.
- Dependabot keeps Cargo, pip and GitHub Actions dependencies up to date.

[Unreleased]: https://github.com/darg-labs/haud/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/darg-labs/haud/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/darg-labs/haud/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/darg-labs/haud/releases/tag/v0.1.0
