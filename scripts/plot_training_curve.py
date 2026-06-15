import os
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt

_BENCHMARK_COLORS = ["#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]


def plot_training_curve(
    evaluations_path: str,
    save_path: str,
    benchmarks: Optional[list] = None,
    benchmark_cost: Optional[float] = None,
    benchmark_name: Optional[str] = None,
) -> None:
    """Plot mean episode cost vs training steps with 95% CI shade."""
    data = np.load(evaluations_path)
    timesteps = data["timesteps"]
    costs = -data["results"]

    mean = costs.mean(axis=1)
    n = costs.shape[1]
    sem = costs.std(axis=1, ddof=1) / np.sqrt(n) if n > 1 else np.zeros_like(mean)
    ci = 1.96 * sem

    if benchmarks is None:
        if benchmark_cost is not None:
            label = "DA" if (benchmark_name or "").lower() == "da" else (benchmark_name or "Benchmark").capitalize()
            benchmarks = [(label, benchmark_cost)]
        else:
            benchmarks = []

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(timesteps, mean, color="#0072B2", label="PPO")
    ax.fill_between(timesteps, mean - ci, mean + ci, color="#0072B2", alpha=0.25)

    for idx, entry in enumerate(benchmarks):
        name, cost = entry[0], entry[1]
        color = _BENCHMARK_COLORS[idx % len(_BENCHMARK_COLORS)]
        if len(entry) >= 3 and entry[2]:
            label = entry[2]
        else:
            label = "DA" if name.lower() == "da" else name.capitalize()
        ax.axhline(cost, color=color, linestyle="--", label=label)

    if benchmarks:
        ax.set_ylim(0, 4 * max(e[1] for e in benchmarks))
    ax.set_xlabel("Steps")
    ax.set_ylabel("Episode cost")
    ax.legend(loc="upper right", frameon=True)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)
