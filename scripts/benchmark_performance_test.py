"""
Simple benchmark runner for the provided off-road AGV path-planning model.

Typical usage:
    1. Edit config/benchmark_config.json.
    2. Run:
           python scripts/benchmark_performance_test.py

Alternative usage:
           python scripts/benchmark_performance_test.py --config config/your_config.json

Most runs only require changing the JSON config to switch between provided
scenarios, generated scenarios, or custom evaluation values.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from stable_baselines3 import SAC


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "benchmark_config.json"
PSET_SWEEP_VALUES: Tuple[float, ...] = tuple(round(0.1 * i, 1) for i in range(1, 11))

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Environment.environment import AGVEnvironment  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run AGV reproducibility benchmarks using a JSON config file."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to benchmark config JSON. Default: config/benchmark_config.json",
    )
    return parser.parse_args()


def _resolve_path(path_text: str) -> Path:
    path = Path(path_text)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def _load_config(config_path: str) -> Dict[str, Any]:
    path = _resolve_path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        config = json.load(f)
    if not isinstance(config, dict):
        raise ValueError("Config file must contain a JSON object.")
    return config


def _resolve_device(requested_device: str) -> str:
    device = requested_device.lower().strip()
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA was requested but is not available. Falling back to CPU.")
        return "cpu"
    return requested_device


def _get_section(config: Dict[str, Any], name: str) -> Dict[str, Any]:
    section = config.get(name, {})
    if section is None:
        section = {}
    if not isinstance(section, dict):
        raise ValueError(f"Config section '{name}' must be a JSON object.")
    return section


def load_scenarios(path_text: str) -> List[Dict[str, Any]]:
    """Load one scenario JSON file and normalize dict/list input to a list."""
    path = _resolve_path(path_text)
    if not path.exists():
        raise FileNotFoundError(f"Scenario file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list) or len(data) == 0:
        raise ValueError(f"Scenario file must contain a non-empty JSON object or list: {path}")
    return data


def generate_scenario(env: AGVEnvironment,
                      num_obstacles: int,
                      obstacle_prob_range: Tuple[float, float],
                      start: Optional[Tuple[float, float]] = None,
                      target: Optional[Tuple[float, float]] = None,
                      p_success: float = 0.6,
                      n_maps: int = 200,
                      seed: Optional[int] = None) -> Dict[str, Any]:
    """Generate one scenario dict using the environment's scenario hooks."""
    if seed is not None:
        env.seed(seed)

    env.obstacle_nums = int(num_obstacles)
    lo, hi = float(obstacle_prob_range[0]), float(obstacle_prob_range[1])
    env.current_obstacle_prob_range = (max(0.0, min(1.0, lo)), max(lo, min(1.0, hi)))
    env.p_success_range = (float(p_success), float(p_success))
    env.N_maps = int(n_maps)
    env.obstacle_maps = [[] for _ in range(env.N_maps)]
    env.map_states = ["in progress" for _ in range(env.N_maps)]
    env.multi_map_lidar_cache = [None for _ in range(env.N_maps)]

    env.reset()

    if start is not None or target is not None:
        if start is not None:
            env.start_position = (float(start[0]), float(start[1]))
        if target is not None:
            env.target_position = (float(target[0]), float(target[1]))
        env._generate_obstacles(
            env.obstacle_nums,
            random_seed=(seed if seed is not None else 0) + 100,
        )
        env._sample_obstacle_maps(n_maps=env.N_maps)

    initial_state = env.AGV_number1.get_AGV_state()
    obstacles = [
        {
            "x": float(obstacle.x),
            "y": float(obstacle.y),
            "r": float(obstacle.r),
            "p": float(getattr(obstacle, "p", 1.0)),
        }
        for obstacle in env.obstacles
    ]

    scenario: Dict[str, Any] = {
        "scenario_id": 0,
        "difficulty": "generated",
        "start_position": list(env.start_position),
        "target_position": list(env.target_position),
        "initial_heading": float(initial_state[2]),
        "p_success": float(p_success),
        "n_maps": int(env.N_maps),
        "obstacle_probability_range": list(env.current_obstacle_prob_range),
        "obstacles": obstacles,
    }

    spawn_mask = getattr(env, "obstacle_spawn_mask", None)
    if spawn_mask is not None:
        scenario["obstacle_spawn_mask"] = np.asarray(spawn_mask, dtype=int).tolist()

    return scenario


def save_trajectories_csv(results: List[Dict[str, Any]], path_text: str) -> None:
    trajectory_keys: List[str] = []
    for result in results:
        trajectory = result.get("trajectory", [])
        if trajectory:
            trajectory_keys = list(trajectory[0].keys())
            break
    if not trajectory_keys:
        return

    run_keys = [
        "run_id",
        "run_index",
        "scenario_label",
        "scenario_file",
        "scenario_id",
        "p_set",
        "success",
        "termination",
    ]
    fieldnames = run_keys + trajectory_keys
    with Path(path_text).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for run_index, result in enumerate(results, start=1):
            run_info = {
                "run_id": result.get("run_id", ""),
                "run_index": result.get("run_index", run_index),
                "scenario_label": result.get("scenario_label", ""),
                "scenario_file": result.get("scenario_file", ""),
                "scenario_id": result.get("scenario_id", ""),
                "p_set": result.get("p_set", ""),
                "success": result.get("success", ""),
                "termination": result.get("termination", ""),
            }
            for point in result.get("trajectory", []):
                writer.writerow({**run_info, **point})


def save_results_csv(results: List[Dict[str, Any]], path_text: str) -> None:
    fieldnames = [
        "run_id",
        "run_index",
        "scenario_label",
        "scenario_file",
        "scenario_id",
        "p_set",
        "success",
        "termination",
        "steps",
        "p_s_estimated",
        "path_length",
    ]
    with Path(path_text).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for result in results:
            writer.writerow(result)


def _pset_values(config: Dict[str, Any]) -> List[Optional[float]]:
    pset_cfg = _get_section(config, "pset")

    if "values" in pset_cfg:
        raw_values = pset_cfg["values"]
        if isinstance(raw_values, str):
            if raw_values.lower().strip() == "scenario":
                return [None]
            raise ValueError("config.pset.values string must be 'scenario'.")
        if isinstance(raw_values, (int, float)):
            raw_values = [raw_values]
        if not isinstance(raw_values, list) or len(raw_values) == 0:
            raise ValueError("config.pset.values must be a non-empty list, number, or 'scenario'.")

        values = [float(v) for v in raw_values]
        for value in values:
            if value < 0.0 or value > 1.0:
                raise ValueError("All config.pset.values entries must be in [0, 1].")
        return values

    # Backward compatibility for older configs.
    mode = str(pset_cfg.get("mode", "sweep")).lower().strip()
    value = float(pset_cfg.get("value", 0.6))
    if mode == "single":
        return [value]
    if mode == "sweep":
        return list(PSET_SWEEP_VALUES)
    if mode == "scenario":
        return [None]
    raise ValueError("config.pset must define either 'values' or a valid legacy mode.")


def _generation_p_success(config: Dict[str, Any]) -> float:
    """Choose the p_success stored in a newly generated scenario."""
    pset_values = _pset_values(config)
    for value in pset_values:
        if value is not None:
            return float(value)
    return 0.6


def _tag_scenario(scenario: Dict[str, Any], source_path: Path, index: int) -> Dict[str, Any]:
    tagged = dict(scenario)
    tagged["_scenario_file"] = str(source_path)
    tagged["_scenario_name"] = source_path.stem
    tagged["_scenario_index"] = int(index)
    tagged["_scenario_label"] = f"{source_path.stem}[{index}]"
    return tagged


def _make_run_id(run_index: int, result: Dict[str, Any]) -> str:
    scenario_name = str(result.get("scenario_label", result.get("scenario_id", "scenario")))
    safe_name = "".join(ch if ch.isalnum() else "_" for ch in scenario_name).strip("_")
    return f"run{run_index:03d}_{safe_name}_pset{result['p_set']:.2f}"


def _load_or_generate_scenarios(env: AGVEnvironment,
                                config: Dict[str, Any]) -> List[Dict[str, Any]]:
    scenario_cfg = _get_section(config, "scenario")
    random_cfg = _get_section(config, "random_scenario")

    use_random = bool(scenario_cfg.get("use_random_scenario", False))

    if use_random:
        print("Generating a random scenario from config.random_scenario.")
        scenario = generate_scenario(
            env,
            num_obstacles=int(random_cfg.get("num_obstacles", 8)),
            obstacle_prob_range=tuple(random_cfg.get("obstacle_prob_range", [0.3, 0.7])),
            start=random_cfg.get("start_position"),
            target=random_cfg.get("target_position"),
            p_success=_generation_p_success(config),
            n_maps=int(random_cfg.get("n_maps", 200)),
            seed=random_cfg.get("seed", 12),
        )
        scenario["_scenario_file"] = "generated"
        scenario["_scenario_name"] = "random_scenario"
        scenario["_scenario_index"] = 0
        scenario["_scenario_label"] = "random_scenario[0]"
        return [scenario]

    scenario_file = str(scenario_cfg.get("scenario_file", "scenarios/benchmark_scenario1.json"))
    scenario_path = _resolve_path(scenario_file)
    scenarios = load_scenarios(str(scenario_path))

    if bool(scenario_cfg.get("run_all_scenarios_in_file", False)):
        return [_tag_scenario(scenario, scenario_path, idx) for idx, scenario in enumerate(scenarios)]

    scenario_id = int(scenario_cfg.get("scenario_id", 0))
    if scenario_id < 0 or scenario_id >= len(scenarios):
        raise IndexError(
            f"scenario.scenario_id={scenario_id} is out of range; "
            f"file has {len(scenarios)} scenario(s)."
        )
    return [_tag_scenario(scenarios[scenario_id], scenario_path, scenario_id)]


def _save_generated_scenario_if_needed(out_dir: Path,
                                       timestamp: str,
                                       scenarios: List[Dict[str, Any]],
                                       config: Dict[str, Any]) -> None:
    scenario_cfg = _get_section(config, "scenario")
    if not bool(scenario_cfg.get("use_random_scenario", False)):
        return

    scenario_path = out_dir / f"{timestamp}_generated_scenario.json"
    with scenario_path.open("w", encoding="utf-8") as f:
        json.dump(scenarios, f, indent=2)
    print(f"Generated scenario saved to: {scenario_path}")


def _print_config_summary(config_path: str, config: Dict[str, Any]) -> None:
    scenario_cfg = _get_section(config, "scenario")
    pset_cfg = _get_section(config, "pset")
    random_cfg = _get_section(config, "random_scenario")
    execution_cfg = _get_section(config, "execution")
    vis_cfg = _get_section(config, "visualization")

    use_random = bool(scenario_cfg.get("use_random_scenario", False))

    print("Benchmark config")
    print("----------------")
    print(f"config_file               = {_resolve_path(config_path)}")
    print(f"use_random_scenario       = {use_random}")
    if use_random:
        print(f"num_obstacles             = {random_cfg.get('num_obstacles', 8)}")
        print(f"start_position            = {random_cfg.get('start_position')}")
        print(f"target_position           = {random_cfg.get('target_position')}")
        print(f"obstacle_prob_range       = {random_cfg.get('obstacle_prob_range', [0.3, 0.7])}")
        print(f"n_maps                    = {random_cfg.get('n_maps', 200)}")
        print(f"seed                      = {random_cfg.get('seed', 12)}")
    else:
        print(f"scenario_file             = {scenario_cfg.get('scenario_file')}")
        print(f"scenario_id               = {scenario_cfg.get('scenario_id', 0)}")
        print(f"run_all_scenarios_in_file = {scenario_cfg.get('run_all_scenarios_in_file', False)}")
    print(f"pset_values               = {pset_cfg.get('values', pset_cfg)}")
    print(f"max_steps                 = {execution_cfg.get('max_steps', 3600)}")
    print(f"save_comparison_plot      = {vis_cfg.get('save_comparison_plot', execution_cfg.get('save_plot', True))}")
    print(f"show_final_plot           = {vis_cfg.get('show_final_plot', False)}")
    print(f"show_live_plot            = {vis_cfg.get('show_live_plot', False)}")
    print(f"obstacle_prob_display     = {vis_cfg.get('obstacle_probability_display', 'nominal')}")
    print()


def _set_plot_style() -> None:
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = [
        "Arial",
        "DejaVu Sans",
        "Liberation Sans",
        "sans-serif",
    ]
    plt.rcParams["mathtext.fontset"] = "stixsans"
    plt.rcParams["axes.unicode_minus"] = False


def _scenario_obstacle_probability(scenario: Dict[str, Any],
                                   obs_index: int,
                                   display_mode: str = "nominal") -> float:
    obstacles = scenario.get("obstacles", [])
    nominal = 1.0
    if obs_index < len(obstacles):
        nominal = float(obstacles[obs_index].get("p", 1.0))

    if display_mode.lower().strip() != "empirical":
        return nominal

    mask = scenario.get("obstacle_spawn_mask")
    if isinstance(mask, list) and len(mask) > 0:
        active = 0
        total = 0
        for row in mask:
            if isinstance(row, list) and obs_index < len(row):
                active += int(bool(row[obs_index]))
                total += 1
        if total > 0:
            return active / total

    return nominal


def _draw_scenario_map(ax,
                       scenario: Dict[str, Any],
                       annotate_obstacles: bool = True,
                       obstacle_probability_display: str = "nominal") -> None:
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    map_size = scenario.get("map_size", [300, 300])
    ax.set_xlim(0, float(map_size[0]))
    ax.set_ylim(0, float(map_size[1]))
    ax.set_aspect("equal")
    ax.set_xlabel("X (m)", fontsize=8)
    ax.set_ylabel("Y (m)", fontsize=8)
    ax.tick_params(axis="both", which="major", labelsize=7)
    ax.grid(True, alpha=0.3)

    cmap = plt.cm.Reds
    norm = plt.Normalize(vmin=0, vmax=1.0)

    for idx, obs in enumerate(scenario.get("obstacles", [])):
        x = float(obs["x"])
        y = float(obs["y"])
        r = float(obs["r"])
        p = _scenario_obstacle_probability(scenario, idx, obstacle_probability_display)
        circle = patches.Circle(
            (x, y),
            r,
            facecolor=cmap(norm(p)),
            edgecolor="darkred",
            linewidth=0.5,
            alpha=0.6,
        )
        ax.add_patch(circle)

        if annotate_obstacles:
            ax.text(
                x,
                y,
                f"{p:.2f}",
                ha="center",
                va="center",
                fontsize=6,
                color="black",
                weight="bold",
                bbox=dict(
                    boxstyle="round,pad=0.2",
                    facecolor="white",
                    alpha=0.8,
                    edgecolor="black",
                    linewidth=0.5,
                ),
            )

    start = scenario["start_position"]
    target = scenario["target_position"]
    target_radius = float(scenario.get("target_radius", 5.0))
    goal_area = patches.Circle(
        (target[0], target[1]),
        target_radius,
        fill=False,
        linestyle="--",
        color="green",
        linewidth=1.0,
        zorder=20,
    )
    ax.add_patch(goal_area)
    ax.plot(start[0], start[1], "o", color="orange", markersize=6, zorder=30)
    ax.plot(target[0], target[1], "*", color="red", markersize=9, zorder=30)


def _draw_live_lidar(ax, env: AGVEnvironment, agv_state: np.ndarray) -> None:
    import matplotlib.pyplot as plt

    lidar = np.asarray(getattr(env, "lidar_avg", []), dtype=float)
    if lidar.ndim != 2 or lidar.shape[1] < 3 or len(lidar) == 0:
        return

    agv_x, agv_y, heading = float(agv_state[0]), float(agv_state[1]), float(agv_state[2])
    cmap = plt.cm.Blues

    arrow_len = 8.0
    ax.arrow(
        agv_x,
        agv_y,
        arrow_len * np.cos(heading),
        arrow_len * np.sin(heading),
        width=0.55,
        head_width=2.8,
        head_length=3.2,
        color="black",
        alpha=0.72,
        length_includes_head=True,
        zorder=45,
    )

    for end_x, end_y, hit_prob in lidar[:, :3]:
        p = float(np.clip(hit_prob, 0.0, 1.0))
        color = cmap(0.28 + 0.72 * p)
        alpha = 0.30 + 0.55 * p
        linewidth = 0.7 + 1.4 * p
        linestyle = "-" if p >= 0.05 else ":"
        ax.plot(
            [agv_x, float(end_x)],
            [agv_y, float(end_y)],
            color=color,
            alpha=alpha,
            linewidth=linewidth,
            linestyle=linestyle,
            zorder=40,
        )
        ax.plot(
            float(end_x),
            float(end_y),
            "o",
            color=color,
            alpha=min(1.0, alpha + 0.15),
            markersize=2.2 + 2.6 * p,
            markeredgecolor="white",
            markeredgewidth=0.25,
            zorder=41,
        )


def _run_episode_with_trace(env: AGVEnvironment,
                            model: SAC,
                            scenario: Dict[str, Any],
                            p_set: Optional[float],
                            max_steps: int,
                            live_plot: bool = False,
                            live_update_interval: int = 5,
                            obstacle_probability_display: str = "nominal") -> Dict[str, Any]:
    scenario_run = dict(scenario)
    if p_set is not None:
        scenario_run["p_success"] = float(p_set)

    obs, info = env.reset(options={"scenario": scenario_run, "eval_mode": True})
    initial_state = env.AGV_number1.get_AGV_state()
    prev_xy: Tuple[float, float] = (float(initial_state[0]), float(initial_state[1]))

    trajectory: List[Dict[str, Any]] = []
    path_length = 0.0
    steps = 0
    last_state = "in progress"
    done = False

    live_fig = None
    live_ax = None
    if live_plot:
        import matplotlib.pyplot as plt

        _set_plot_style()
        plt.ion()
        live_fig, live_ax = plt.subplots(figsize=(5.5, 5.0))

    while not done and steps < max_steps:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        steps += 1
        last_state = info.get("state", last_state)

        agv_state = env.AGV_number1.get_AGV_state()
        x, y = float(agv_state[0]), float(agv_state[1])
        path_length += float(np.hypot(x - prev_xy[0], y - prev_xy[1]))
        prev_xy = (x, y)

        max_success = float(info.get("actual_success_rate", info.get("expected_success_rate", env._cal_max_expected_success_rate())))
        trajectory.append({
            "step": steps,
            "x": x,
            "y": y,
            "psi": float(agv_state[2]),
            "u": float(agv_state[3]),
            "v": float(agv_state[4]),
            "max_success_rate": max_success,
            "action_accel": float(np.atleast_1d(action)[0]),
            "action_yaw_rate": float(np.atleast_1d(action)[1]),
        })

        if live_plot and live_ax is not None and live_fig is not None:
            if steps == 1 or steps % max(1, live_update_interval) == 0 or terminated or truncated:
                live_ax.clear()
                _draw_scenario_map(
                    live_ax,
                    scenario_run,
                    annotate_obstacles=True,
                    obstacle_probability_display=obstacle_probability_display,
                )
                xs = [pt["x"] for pt in trajectory]
                ys = [pt["y"] for pt in trajectory]
                live_ax.plot(xs, ys, color="blue", linewidth=1.2, label=f"P_set={scenario_run['p_success']:.2f}")
                _draw_live_lidar(live_ax, env, agv_state)
                live_ax.plot(xs[-1], ys[-1], "o", color="blue", markersize=4)
                live_ax.set_title(f"P_set={scenario_run['p_success']:.2f}, step={steps}, {last_state}", fontsize=9)
                live_ax.legend(fontsize=7, loc="upper right")
                live_fig.canvas.draw_idle()
                live_fig.canvas.flush_events()

        done = bool(terminated) or bool(truncated)

    if live_plot and live_fig is not None:
        import matplotlib.pyplot as plt

        plt.ioff()
        plt.pause(0.5)

    success = last_state == "goal reached"
    p_s_estimated = float(info.get("actual_success_rate", info.get("expected_success_rate", 0.0)))
    return {
        "scenario_id": int(scenario_run.get("scenario_id", 0)),
        "scenario_label": str(scenario_run.get("_scenario_label", scenario_run.get("scenario_id", 0))),
        "scenario_file": str(scenario_run.get("_scenario_file", "")),
        "p_set": float(scenario_run.get("p_success", 0.0)),
        "success": bool(success),
        "termination": str(last_state),
        "steps": int(steps),
        "p_s_estimated": p_s_estimated,
        "path_length": float(getattr(env, "cumulative_path_distance", path_length)),
        "trajectory": trajectory,
    }


def _plot_pset_comparison(scenario: Dict[str, Any],
                          results: List[Dict[str, Any]],
                          output_path: Path,
                          show_final_plot: bool = False,
                          obstacle_probability_display: str = "nominal") -> None:
    import matplotlib.pyplot as plt
    from matplotlib import gridspec

    _set_plot_style()
    fig = plt.figure(figsize=(16, 8.5))
    gs = gridspec.GridSpec(
        3,
        3,
        width_ratios=[1.45, 1.0, 1.0],
        height_ratios=[1.0, 1.0, 0.72],
        wspace=0.28,
        hspace=0.35,
    )

    colors = ["blue", "green", "orange", "purple", "cyan", "magenta", "brown", "pink", "olive", "navy"]
    scenario_label = str(scenario.get("_scenario_label", f"scenario {scenario.get('scenario_id', 0)}"))

    ax_map = fig.add_subplot(gs[:2, 0])
    _draw_scenario_map(
        ax_map,
        scenario,
        annotate_obstacles=True,
        obstacle_probability_display=obstacle_probability_display,
    )
    ax_map.set_title(f"Trajectory Comparison: {scenario_label}", fontsize=11, fontweight="bold")

    for idx, result in enumerate(results):
        traj = result.get("trajectory", [])
        if not traj:
            continue
        color = colors[idx % len(colors)]
        xs = [pt["x"] for pt in traj]
        ys = [pt["y"] for pt in traj]
        label_state = "goal reached" if result["success"] else result["termination"]
        ax_map.plot(xs, ys, color=color, linewidth=1.4, alpha=0.9,
                    label=f"P={result['p_set']:.2f} ({label_state})", zorder=10)
        ax_map.plot(xs[-1], ys[-1], "o", color=color, markersize=4, zorder=11)

    ax_map.legend(fontsize=7, loc="upper right", frameon=True, edgecolor="gray", ncol=1)
    sm = plt.cm.ScalarMappable(cmap=plt.cm.Reds, norm=plt.Normalize(vmin=0, vmax=1.0))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax_map, fraction=0.046, pad=0.035)
    cbar.ax.tick_params(labelsize=7)
    cbar.set_label("Obstacle Probability", rotation=270, labelpad=12, fontsize=8)

    ax_speed = fig.add_subplot(gs[0, 1])
    ax_heading = fig.add_subplot(gs[0, 2])
    ax_path = fig.add_subplot(gs[1, 1])
    ax_success = fig.add_subplot(gs[1, 2])
    ax_summary = fig.add_subplot(gs[2, :])

    for axis, title, ylabel in [
        (ax_speed, "Speed Comparison", "Speed (m/s)"),
        (ax_heading, "Heading Comparison", "Heading (deg)"),
        (ax_path, "Completed Path Length / Failure", "Distance (m)"),
        (ax_success, "Estimated Success Rate", "Success Rate"),
    ]:
        axis.set_title(title, fontsize=10)
        axis.set_ylabel(ylabel, fontsize=8)
        axis.tick_params(axis="both", which="major", labelsize=7)
        axis.grid(True, alpha=0.3)

    ax_speed.set_xlabel("Step", fontsize=8)
    ax_heading.set_xlabel("Step", fontsize=8)
    ax_path.set_xlabel("P_set", fontsize=8)
    ax_success.set_xlabel("Step", fontsize=8)
    ax_success.set_ylim(0, 1.05)

    successful_points = [
        (result["p_set"], result["path_length"], colors[idx % len(colors)])
        for idx, result in enumerate(results)
        if result["success"]
    ]
    failed_points = [
        (result["p_set"], result["path_length"], result["termination"])
        for result in results
        if not result["success"]
    ]
    if successful_points:
        pset_values = [point[0] for point in successful_points]
        path_lengths = [point[1] for point in successful_points]
        marker_colors = [point[2] for point in successful_points]
        ax_path.plot(pset_values, path_lengths, color="black", linewidth=1.0, alpha=0.45)
        ax_path.scatter(
            pset_values,
            path_lengths,
            c=marker_colors,
            s=34,
            edgecolors="black",
            linewidths=0.4,
            label="goal reached",
        )
    if failed_points:
        ax_path.scatter(
            [point[0] for point in failed_points],
            [point[1] for point in failed_points],
            marker="x",
            color="crimson",
            s=58,
            linewidths=1.6,
            label="failed before goal",
        )
    if successful_points or failed_points:
        ax_path.legend(fontsize=7, loc="best", frameon=True)

    for idx, result in enumerate(results):
        traj = result.get("trajectory", [])
        if not traj:
            continue
        color = colors[idx % len(colors)]
        label = f"P={result['p_set']:.1f}"
        steps = [pt["step"] for pt in traj]
        speeds = [pt["u"] for pt in traj]
        headings = [np.degrees(pt["psi"]) for pt in traj]
        success_rate = [pt["max_success_rate"] for pt in traj]
        ax_speed.plot(steps, speeds, color=color, linewidth=1.1, alpha=0.85, label=label)
        ax_heading.plot(steps, headings, color=color, linewidth=1.1, alpha=0.85, label=label)
        ax_success.plot(steps, success_rate, color=color, linewidth=1.2, alpha=0.9, label=label)
        ax_success.axhline(y=result["p_set"], color=color, linestyle="--", linewidth=0.7, alpha=0.35)

    for axis in [ax_speed, ax_heading, ax_success]:
        axis.legend(fontsize=6, ncol=2 if len(results) > 5 else 1, loc="best", frameon=True)

    ax_summary.axis("off")
    header = f"{'P_set':<7} {'State':<16} {'Steps':<7} {'Path Len':<10} {'P_s':<7}"
    rows = [header, "-" * len(header)]
    for result in results:
        rows.append(
            f"{result['p_set']:<7.2f} {result['termination']:<16.16} "
            f"{result['steps']:<7d} {result['path_length']:<10.2f} "
            f"{result['p_s_estimated']:<7.2f}"
        )
    ax_summary.text(
        0.01,
        0.5,
        "Evaluation Summary\n\n" + "\n".join(rows),
        fontsize=8,
        family="monospace",
        va="center",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.28, edgecolor="gray", linewidth=0.8),
    )

    fig.suptitle(f"Multi-Success-Rate Evaluation on {scenario_label}", fontsize=13, fontweight="bold")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    pdf_path = output_path.with_suffix(".pdf")
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    print(f"Comparison plot saved to: {output_path}")
    print(f"Comparison PDF saved to: {pdf_path}")

    if show_final_plot:
        plt.show()
    else:
        plt.close(fig)


def main() -> None:
    args = parse_args()
    config = _load_config(args.config)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    execution_cfg = _get_section(config, "execution")
    out_dir = _resolve_path(str(execution_cfg.get("out_dir", "results")))
    out_dir.mkdir(parents=True, exist_ok=True)

    _print_config_summary(args.config, config)

    model_path = _resolve_path(str(execution_cfg.get("model_path", "models/proposed/sac_model.zip")))
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    device = _resolve_device(str(execution_cfg.get("device", "cuda")))
    print(f"Loading model: {model_path}")
    model = SAC.load(str(model_path), device=device)
    env = AGVEnvironment(continuous_action=True, config_dict=None)

    scenarios = _load_or_generate_scenarios(env, config)
    _save_generated_scenario_if_needed(out_dir, timestamp, scenarios, config)

    psets = _pset_values(config)
    max_steps = int(execution_cfg.get("max_steps", 3600))
    vis_cfg = _get_section(config, "visualization")
    save_plot = bool(execution_cfg.get("save_plot", vis_cfg.get("save_comparison_plot", True)))
    show_live_plot = bool(vis_cfg.get("show_live_plot", False))
    live_update_interval = int(vis_cfg.get("live_update_interval", 5))
    show_final_plot = bool(vis_cfg.get("show_final_plot", False))
    obstacle_probability_display = str(vis_cfg.get("obstacle_probability_display", "nominal"))

    print(f"Number of scenarios: {len(scenarios)}")
    for scenario in scenarios:
        print(
            "Scenario loaded: "
            f"{scenario.get('_scenario_label', scenario.get('scenario_id', 0))} | "
            f"file={scenario.get('_scenario_file', '')} | "
            f"start={scenario.get('start_position')} | "
            f"target={scenario.get('target_position')} | "
            f"obstacles={len(scenario.get('obstacles', []))}"
        )
    print(f"P_set values: {[p if p is not None else 'scenario' for p in psets]}")
    print()

    all_results: List[Dict[str, Any]] = []

    total_runs = len(scenarios) * len(psets)
    run_idx = 0
    for scenario in scenarios:
        for pset in psets:
            run_idx += 1
            result = _run_episode_with_trace(
                env,
                model,
                scenario,
                p_set=pset,
                max_steps=max_steps,
                live_plot=show_live_plot,
                live_update_interval=live_update_interval,
                obstacle_probability_display=obstacle_probability_display,
            )
            result["run_index"] = run_idx
            result["run_id"] = _make_run_id(run_idx, result)

            all_results.append(result)
            status = "SUCCESS" if result["success"] else "FAIL"
            print(
                f"[{run_idx}/{total_runs}] "
                f"scenario={result['scenario_label']} "
                f"P_set={result['p_set']:.2f} "
                f"{status} "
                f"steps={result['steps']} "
                f"path_length={result['path_length']:.2f} "
                f"termination={result['termination']}"
            )

    results_path = out_dir / f"{timestamp}_benchmark_results.csv"
    save_results_csv(all_results, str(results_path))
    print(f"\nResults CSV saved to: {results_path}")

    trajectories_path: Optional[Path] = None
    if all_results:
        trajectories_path = out_dir / f"{timestamp}_trajectories.csv"
        save_trajectories_csv(all_results, str(trajectories_path))
        print(f"Trajectories CSV saved to: {trajectories_path}")

    plot_path: Optional[Path] = None
    if len(scenarios) == 1 and all_results:
        if save_plot:
            plot_path = out_dir / f"{timestamp}_pset_comparison.png"
            _plot_pset_comparison(
                scenarios[0],
                all_results,
                plot_path,
                show_final_plot=show_final_plot,
                obstacle_probability_display=obstacle_probability_display,
            )
    elif save_plot:
        print("Skipping comparison plot because more than one scenario was evaluated.")

    success_count = sum(1 for r in all_results if r["success"])
    success_rate = success_count / max(1, len(all_results))
    mean_steps = float(np.mean([r["steps"] for r in all_results]))
    successful_lengths = [r["path_length"] for r in all_results if r["success"]]
    mean_success_length = float(np.mean(successful_lengths)) if successful_lengths else 0.0

    summary = {
        "total_runs": len(all_results),
        "success_count": success_count,
        "success_rate": success_rate,
        "mean_steps": mean_steps,
        "mean_path_length_successful": mean_success_length,
        "config_file": str(_resolve_path(args.config)),
        "config": config,
        "outputs": {
            "benchmark_results_csv": {
                "path": str(results_path),
                "rows": "one row per scenario/P_set evaluation run",
            },
            "trajectories_csv": {
                "path": str(trajectories_path) if trajectories_path else None,
                "rows": "one row per trajectory step across all evaluation runs",
                "join_keys": ["run_id", "run_index", "scenario_label", "p_set"],
            },
            "comparison_plot_png": {
                "path": str(plot_path) if plot_path else None,
            },
        },
    }

    summary_path = out_dir / f"{timestamp}_benchmark_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary JSON saved to: {summary_path}")
    print(f"\nOverall success rate: {success_rate:.1%} ({success_count}/{len(all_results)})")


if __name__ == "__main__":
    main()
