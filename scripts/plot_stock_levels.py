import matplotlib.pyplot as plt
import numpy as np
import os
from typing import Union, Optional

def plot_stock_levels(
    agents_history: Union[list, np.ndarray],
    benchmark_history: Optional[Union[list, np.ndarray]] = None,
    benchmark_name: Optional[str] = None,
    save_path: Optional[str] = None
) -> None:
    """Plots the inventory level over an episode for multiple order histories."""
    agents_history = np.array(agents_history)
    time_steps = agents_history.shape[0]
    num_stock_points = agents_history.shape[1]

    if benchmark_history is not None:
        benchmark_history = np.array(benchmark_history)

    time_axis = np.arange(time_steps)

    cols = int(np.ceil(np.sqrt(num_stock_points)))
    rows = int(np.ceil(num_stock_points / cols))

    fig1, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows))
    if isinstance(axes, np.ndarray):
        axes = axes.flatten()
    else:
        axes = [axes]

    for idx in range(num_stock_points):
        ax = axes[idx]
        ax.plot(time_axis, agents_history[:, idx], label="RL Agent", color='#0072B2', linewidth=1.5)

        if benchmark_history is not None:
            bench_time_axis = np.arange(benchmark_history.shape[0])
            ax.plot(bench_time_axis, benchmark_history[:, idx], label=benchmark_name,
                   color='#D55E00', linewidth=1.5, linestyle='--')

        ax.set_xlabel('Time Step')
        ax.set_ylabel('Inventory Level')
        ax.set_title(f'Stock Point {idx + 1}')
        ax.grid(True, alpha=0.3)
        ax.legend()

    for k in range(num_stock_points, len(axes)):
        axes[k].set_visible(False)

    fig1.suptitle('Inventory Level per Stock Point', fontsize=16, y=0.995)
    fig1.tight_layout()

    fig2, ax = plt.subplots(figsize=(12, 6))

    total_agents = np.sum(agents_history, axis=1)
    ax.plot(time_axis, total_agents, label="RL Agent", color='#0072B2', linewidth=1.5)

    if benchmark_history is not None:
        total_benchmark = np.sum(benchmark_history, axis=1)
        bench_time_axis = np.arange(benchmark_history.shape[0])
        ax.plot(bench_time_axis, total_benchmark, label=benchmark_name,
               color='#D55E00', linewidth=1.5, linestyle='--')

    ax.set_xlabel('Time Step')
    ax.set_ylabel('Total Inventory Level')
    ax.set_title('Total Inventory Level over an Episode')
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig2.tight_layout()

    if save_path:
        save_dir = os.path.dirname(save_path)
        os.makedirs(save_dir, exist_ok=True)

        base_path = os.path.splitext(save_path)[0]
        individual_path = f"{base_path}_by_stockpoint.pdf"
        fig1.savefig(individual_path)
        print(f"Individual stock point plot saved to {individual_path}")

        total_path = f"{base_path}_total.pdf"
        fig2.savefig(total_path)
        print(f"Total inventory plot saved to {total_path}")

    plt.close(fig1)
    plt.close(fig2)