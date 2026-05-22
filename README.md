# Off-Road AGV Path Planning Reproducibility Code

This repository provides a runnable evaluation artifact for an off-road AGV
path-planning study. It includes pretrained model weights, example scenarios,
and scripts for reproducing benchmark-style runs or generating new test
scenarios from JSON configuration files.

The repository is intended to make verification straightforward: install the
dependencies, choose a configuration, run the benchmark script, and inspect the
generated metrics and plots.

---

## Repository contents

```
agv-uncertainty-rl/
  Environment/        environment and scenario utilities
  AGV_dynamic/        AGV dynamics and sensor utilities
  RL_agent/SAC/       SAC model definitions
  models/proposed/    pretrained model weights
  scenarios/          provided evaluation scenarios
  config/             example run configurations
  scripts/            evaluation entry scripts
  results/            generated at runtime
```

---

## Setup

Python >= 3.11 is recommended. Install the dependencies:

```bash
pip install -r requirements.txt
```

The default config requests CUDA and falls back to CPU if CUDA is unavailable.

---

## Quick start

Run the default evaluation configuration:

```bash
python scripts/benchmark_performance_test.py --config config/benchmark_config.json
```

Outputs are written under `results/`:

- `<timestamp>_benchmark_results.csv`        one row per run / P_set
- `<timestamp>_trajectories.csv`             one row per trajectory step, across all runs
- `<timestamp>_pset_comparison.png/.pdf`     trajectory and metric comparison plot
- `<timestamp>_benchmark_summary.json`       aggregate metrics and run configuration

`benchmark_results.csv` and `trajectories.csv` both include `run_id`,
`run_index`, `scenario_label`, and `p_set`, so each trajectory row can be traced
back to the corresponding evaluation run.

---

## Change the evaluation scenario

Edit `config/benchmark_config.json` and change:

```json
"scenario_file": "scenarios/benchmark_scenario2.json"
```

The provided scenario files are located in `scenarios/`.

---

## Change the evaluation settings

Edit the `pset` section of `config/benchmark_config.json`.

Single value:

```json
"pset": { "values": [0.6] }
```

Multiple values:

```json
"pset": { "values": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0] }
```

Use the value stored in the scenario JSON:

```json
"pset": { "values": "scenario" }
```

---

## Live visualization

To watch the agent step through a scenario in real time, edit the
`visualization` section of the config:

```json
"show_live_plot": true,
"live_update_interval": 5
```

The live view shows the current trajectory, vehicle heading, and LiDAR beams.
LiDAR line color indicates the beam hit probability under the sampled scenario
maps. Live plotting is useful for quick visual checks, but it slows down
evaluation.

LiDAR beams are shown only in the live view. Saved comparison plots remain
trajectory/metric summaries without LiDAR overlays.

---

## Generate a new scenario

Run:

```bash
python scripts/benchmark_performance_test.py --config config/random_scenario_config.json
```

Edit `config/random_scenario_config.json` to control the scenario generation
settings, start and target positions, random seed, and evaluation values. The
generated scenario JSON is saved alongside the result files for reuse.

---

## Notes

- Provided scenario files are deterministic so evaluation runs can be compared
  across machines.
- Small numerical differences can occur across hardware, especially between CPU
  and CUDA execution.
- This README intentionally focuses on execution and configuration rather than
  algorithmic details.

---

## License

MIT. See `LICENSE`.
