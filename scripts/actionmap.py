import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, BoundaryNorm
import os


def generate_action_heatmap(agent, env, num_episodes=5, save_path=None, vec_normalize=None):
    """Runs the agent for `num_episodes` to compute the mean observation across"""
    def _predict(raw_obs):
        obs_for_policy = vec_normalize.normalize_obs(raw_obs) if vec_normalize is not None else raw_obs
        return agent.predict(obs_for_policy, deterministic=True)

    obs_list = []

    print(f"Running {num_episodes} evaluation episodes to compute mean state...")
    for _ in range(num_episodes):
        obs, _ = env.reset()
        done = False
        while not done:
            obs_list.append(obs)
            action, _ = _predict(obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

    if not obs_list:
        print("No observations collected.")
        return

    mean_obs = {key: np.mean([o[key] for o in obs_list], axis=0)
                for key in obs_list[0].keys()}

    valid_edges = getattr(env.unwrapped, "valid_action_edges", [])
    if not valid_edges:
        print("No valid action edges found in the environment.")
        return

    num_edges = len(valid_edges)
    cols = int(np.ceil(np.sqrt(num_edges)))
    rows = int(np.ceil(num_edges / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows))
    if isinstance(axes, np.ndarray):
        axes = axes.flatten()
    else:
        axes = [axes]

    for idx, (p, u) in enumerate(valid_edges):
        print(f"Generating heatmap for Edge (Stockpoint {p} -> Upstream {u})...")

        p_obs = p - 1

        coverage = 3
        demand_p = float(env.unwrapped._total_downstream_demand_mean(p))
        lt = int(env.unwrapped.lambda_u_p[p, u])

        max_inv = max(int(np.ceil(demand_p * (lt + 2) * coverage / 10) * 10), 10)
        max_transit = max(int(np.ceil(demand_p * (lt + 1) * coverage / 10) * 10), 10)

        grid_size = int(max(max_inv, max_transit))
        inv_values = np.linspace(0, max_inv, grid_size)
        transit_values = np.linspace(0, max_transit, grid_size)

        heatmap = np.zeros((grid_size, grid_size))

        i_idx = np.repeat(np.arange(grid_size), grid_size)
        j_idx = np.tile(np.arange(grid_size), grid_size)
        n_cells = grid_size * grid_size

        batch_obs = {k: np.repeat(v[None, ...], n_cells, axis=0)
                     for k, v in mean_obs.items()}
        batch_obs['inventory_end'][:, p_obs] = inv_values[i_idx]
        batch_obs['inventory_begin'][:, p_obs] = inv_values[i_idx]
        batch_obs['in_transit'][:, p_obs, u, :] = 0
        batch_obs['in_transit'][:, p_obs, u, 0] = transit_values[j_idx]

        if 'inventory_position' in batch_obs:
            inbound = batch_obs['in_transit'][:, p_obs, :, :].sum(axis=(1, 2))
            external_bo = batch_obs['backorders_external'][:, p_obs]
            internal_bo = batch_obs['backorders_internal'][:, p_obs, :].sum(axis=1)
            batch_obs['inventory_position'][:, p_obs] = (
                batch_obs['inventory_end'][:, p_obs] + inbound - external_bo - internal_bo
            )

        chunk = 8192
        for start in range(0, n_cells, chunk):
            sl = slice(start, start + chunk)
            chunk_obs = {k: v[sl] for k, v in batch_obs.items()}
            actions, _ = _predict(chunk_obs)
            for offset, action in enumerate(actions):
                cell = start + offset
                order_matrix = env.unwrapped._decode_action(action)
                heatmap[j_idx[cell], i_idx[cell]] = order_matrix[p, u]

        ax = axes[idx]
        data_max = float(heatmap.max())
        target_max_bins = 20
        nice_widths = [1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000]
        bin_width = next((w for w in nice_widths if data_max / w <= target_max_bins),
                         nice_widths[-1])
        vmax = max(int(np.ceil(heatmap.max() / bin_width) * bin_width), bin_width)
        boundaries = np.arange(0, vmax + bin_width, bin_width)
        cmap = plt.get_cmap("Grays", len(boundaries) - 1)
        norm = BoundaryNorm(boundaries, cmap.N)
        im = ax.imshow(heatmap, origin='lower', aspect='auto',
                       extent=[0, max_inv, 0, max_transit], cmap=cmap, norm=norm)
        ax.set_title(f'Order Qty: SP {p} -> {u}')
        ax.set_xlabel(f'Inventory at SP {p}')
        ax.set_ylabel(f'In-Transit (SP {p} from {u})')
        ax.set_xticks(np.linspace(0, max_inv, 6))
        ax.set_yticks(np.linspace(0, max_transit, 6))
        fig.colorbar(im, ax=ax, label='Action Magnitude (Units)',
                     ticks=boundaries, spacing='proportional')

    for k in range(num_edges, len(axes)):
        axes[k].set_visible(False)

    plt.tight_layout()
    if save_path is None:
        os.makedirs("reports/figures", exist_ok=True)
        save_path = "reports/figures/action_heatmap.png"
    else:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

    plt.savefig(save_path)
    plt.close()
    print(f"Plot saved to {save_path}")


if __name__ == '__main__':
    print("Action map module loaded. Call generate_action_heatmap(agent, env) from your notebook or run script.")
