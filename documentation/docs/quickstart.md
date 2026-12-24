# Quickstart

## In the browser

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/darg-labs/haud/blob/main/examples/notebooks/quickstart.ipynb)

The [quickstart notebook](https://github.com/darg-labs/haud/blob/main/examples/notebooks/quickstart.ipynb)
runs on a free Colab CPU runtime: it installs a minimal Rust toolchain, builds
haud from GitHub (the first build takes a few minutes), then runs a random
policy on `haud/WarehouseSafe-v0` for five seeded episodes without and with the
shield, and prints each episode's return, rule violations (judged by the
environment) and shield interventions.

## Install

haud is installed from source; nothing is on PyPI or crates.io yet. The Python
package is a PyO3 extension, so building it needs a Rust toolchain (1.88 or
newer) and Python 3.10 or newer.

```bash
git clone https://github.com/darg-labs/haud && cd haud
pip install ./python            # builds the Rust core (needs a Rust toolchain)
python examples/quickstart.py   # a random warehouse policy, with and without the shield
```

or, without a clone:

```bash
pip install "git+https://github.com/darg-labs/haud#subdirectory=python"
```

Table synthesis by Clingo is optional: `pip install "./python[asp]"` (or
`pip install clingo`) and `export CLINGO_PATH=$PWD/tools/clingo`.

## Shield a Gymnasium environment

```python
import gymnasium as gym
import haud, haud.envs

env = gym.make("haud/WarehouseSafe-v0")
env = haud.ShieldWrapper(env, ["robot r2 must never enter location depot",   # English
                               ":- carrying(r3,_)."])                       # or ASP
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(action)
info["haud"]   # proposed, executed, intervened, blocked_rules, violation, counters
```

Next: the [API guide](../../docs/api.md) (rules, tables, planners), the
[adapters](../../docs/adapters.md) for LLM planners, LeRobot policies and ROS 2, and the
[Python API reference](reference/python.md).

## Rust

```bash
cargo run --example grid_shield
```

See [Rust crate](reference/rust.md) for building the crate's reference docs.
