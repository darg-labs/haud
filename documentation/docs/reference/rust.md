# Rust crate

The `haud` crate is the engine: rules (ASP denials), the `Shield` trait,
`TableShield`, `RuleShield`, k-step synthesis (`kstep::synthesize`), the Clingo
bridge (`asp::Clingo`) and the English and LLM rule translators (`nl::*`). It
depends only on `regex` (plus `ureq` and `serde_json` with `--features llm`).
The [API guide](../../../docs/api.md) walks through it alongside the Python package.

The crate is not published on crates.io, so there is no docs.rs page. Build the
reference locally from a clone:

```bash
git clone https://github.com/darg-labs/haud && cd haud
cargo doc --open                    # the haud crate
cargo doc --all-features --open     # including the LLM client (feature "llm")
```

Examples: `cargo run --example grid_shield`; table synthesis by Clingo needs
`pip install clingo` and `CLINGO_PATH=$PWD/tools/clingo`.
