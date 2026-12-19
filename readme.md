# About
Koala solves Fully Observable Non Deterministic (FOND) Hierarchical Task Network (HTN) planning problems, expressed in the formalism presented by Chen and Bercher[^1]. Syntactically, the inputs are written down in an extended version of Hierarchical Domain Description Language (HDDL)[^4], where ```oneof``` keyword is used to denote non-deterministic effects. Grounding is done using an unchanged version of PANDA's grounder[^3]. The underlying algorithm is AO* with support for various heuristics[^2].

# Installation

Install [Rust](https://rustup.rs/) and run the following from the repository root.

```sh
cargo build --locked --release --manifest-path planner/Cargo.toml
```

To run `solve.py` on HDDL files, build the parser and the pinned PANDA
grounder from a Git checkout. On Ubuntu 24.04, the commands are

```sh
sudo apt-get update
sudo apt-get install -y bison build-essential flex gengetopt python3-pytest unzip
scripts/build-hddl.sh
```

## Running the checks

The Rust tests and Clippy can run without the parser or grounder.

```sh
rustup component add clippy rustfmt
cargo test --locked --all-targets --manifest-path planner/Cargo.toml
cargo clippy --locked --all-targets --manifest-path planner/Cargo.toml
cargo fmt --manifest-path planner/Cargo.toml --all --check
```

After building the HDDL tools, run `/usr/bin/python3 -m pytest -q tests`
on Ubuntu. The tests exercise the parser, grounder, serialiser and planner
together.

[GitHub Actions](.github/workflows/ci.yml) runs these checks on pull
requests, pushes to `main` and pushes to `ci/**` branches. Test failures
and Clippy errors fail the workflow. Clippy warnings and formatting
differences are advisory while the existing code is cleaned up.

# Usage
To solve a planning problem ```/path/to/file/problem.hddl``` in domain ```/path/to/file/doamin.hddl```, on a machine where ```python``` is defined to be an instance of Python 3 interpreter, run the following command.

```python solve.py /path/to/file/doamin.hddl /path/to/file/problem.hddl```

# References
[^1]: [Flexible FOND HTN Planning: A Complexity Analysis](https://bercher.net/publications/2022/Chen2022FlexibleFONDHTNs.pdf)

[^2]: [Laying the Foundations for Solving FOND HTN problems: Grounding, Search, Heuristics (and Benchmark Problems)](#)

[^3]: [On Succinct Groundings of HTN Planning Problems](https://ojs.aaai.org/index.php/AAAI/article/view/6529)

[^4]: [HDDL: An Extension to PDDL for Expressing Hierarchical Planning Problems](https://staff.fnwi.uva.nl/g.behnke/papers/Hoeller2020HDDL.pdf)