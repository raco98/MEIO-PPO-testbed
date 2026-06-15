# MEIO_RL

A research testbed for **Multi-Echelon Inventory Optimization (MEIO)** that compares
**Reinforcement Learning** (PPO, via Stable-Baselines3) against classical inventory-control
heuristics (Newsvendor base-stock, Dynamic Allocation).

Networks (serial, divergent, general) are described in YAML, composed with
[Hydra](https://hydra.cc/), and simulated in a [Gymnasium](https://gymnasium.farama.org/)-compatible
environment. The environment supports both **continuous** (`Box`) and **discrete**
(`MultiDiscrete`) action spaces.

## Requirements

- Python 3.12
- [uv](https://docs.astral.sh/uv/) for dependency management

```bash
uv sync
```

## Quickstart

The default run (defined in [configs/config.yaml](configs/config.yaml)) trains PPO and
benchmarks it against the configured heuristic:

```bash
uv run python main.py
```

To run a self-contained literature benchmark instead (no external data), point it at one of
the synthetic networks, e.g. the divergent network from Geevers' thesis:

```bash
uv run python main.py networks=divergent_geevers PPO_parameters=geevers benchmark=da
```

Outputs are written to `runs/<experiment_name>_<timestamp>/`:

```
best_model/            best PPO checkpoint + matching VecNormalize stats
final_model/           final PPO checkpoint
logs/                  CSV + TensorBoard training logs
visualizations/        training curve, inventory plots, action heatmap
config_resolved.yaml   the fully-resolved Hydra config for this run
benchmark_results.json heuristic vs PPO comparison
```

## Configuring runs

Everything is overridable on the command line via Hydra:

```bash
# Switch the network (any file under configs/networks/, without the .yaml)
uv run python main.py networks=serial_single_echelon

# Discrete action space, longer training
uv run python main.py env.action_type=discrete training.total_timesteps=500000

# Choose the baseline heuristic: none | newsvendor | da
uv run python main.py benchmark=newsvendor

# Name the run (controls the runs/<name>_<timestamp>/ output dir)
uv run python main.py experiment_name=my_experiment
```

## Heuristic baselines

The baselines are integrated into the environment and selected via `benchmark=`:

- `newsvendor` — base-stock policy for serial networks
- `da` — Dynamic Allocation for divergent networks
- `none` — train PPO only

## Project layout

```
main.py                training/evaluation entry point (Hydra)
configs/               network, PPO, and run configs
  networks/            stock-point topologies (YAML)
  PPO_parameters/      PPO hyperparameter presets
src/
  network/             YAML -> BuiltNetwork topology builder
  envs/MEIO/           the multi-echelon inventory environment
scripts/               plotting / analysis helpers used by main.py
tests/                 standalone evaluation scripts (not pytest)
```

See [AGENTS.md](AGENTS.md) for a detailed architecture overview and conventions, and
[MLFLOW.md](MLFLOW.md) for experiment tracking.

## Networks

Add a new network by dropping a YAML file in [configs/networks/](configs/networks/) and
selecting it with `networks=<filename>`. Every network must include **node 0 as a virtual
external supplier**, and stock-point IDs must be consecutive integers starting at 0 — these
invariants are validated by the topology builder and relied on throughout the environment.
