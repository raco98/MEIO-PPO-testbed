"""Behaviour-clone the PPO policy against an env heuristic before PPO training."""
import numpy as np
import torch
from gymnasium import spaces


HEURISTIC_METHODS = {
    "base_forecast": "get_base_forecast_action",
    "newsvendor": "get_newsvendor_action",
    "da": "get_DA_action",
}


def warm_start_with_heuristic(
    model,
    vec_env,
    heuristic: str = "base_forecast",
    num_steps: int = 20_000,
    batch_size: int = 64,
    n_epochs: int = 10,
    lr: float = 3e-4,
):
    """Pretrain `model.policy` to imitate one of the env's built-in heuristics."""
    if heuristic not in HEURISTIC_METHODS:
        raise ValueError(
            f"Unknown heuristic '{heuristic}'. Choose from {list(HEURISTIC_METHODS)}."
        )

    raw_env = vec_env.venv.envs[0].unwrapped
    get_action = getattr(raw_env, HEURISTIC_METHODS[heuristic])
    is_continuous = isinstance(vec_env.action_space, spaces.Box)

    obs_buffer = {k: [] for k in vec_env.observation_space.spaces.keys()}
    action_buffer = []

    obs = vec_env.reset()
    for _ in range(num_steps):
        action = get_action()
        for k in obs_buffer:
            obs_buffer[k].append(obs[k][0].copy())
        action_buffer.append(np.asarray(action).copy())
        obs, _, _, _ = vec_env.step(np.asarray(action)[None, :])

    device = model.device
    obs_tensors = {
        k: torch.as_tensor(np.stack(v), device=device) for k, v in obs_buffer.items()
    }
    action_dtype = torch.float32 if is_continuous else torch.long
    actions_tensor = torch.as_tensor(np.stack(action_buffer), device=device, dtype=action_dtype)

    optimizer = torch.optim.Adam(model.policy.parameters(), lr=lr)
    n = actions_tensor.shape[0]

    print(f"[warm_start] heuristic={heuristic} pairs={n} epochs={n_epochs} batch={batch_size}")

    for epoch in range(n_epochs):
        perm = torch.randperm(n, device=device)
        epoch_loss = 0.0
        n_batches = 0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            batch_obs = {k: v[idx] for k, v in obs_tensors.items()}
            batch_act = actions_tensor[idx]

            _, log_prob, _ = model.policy.evaluate_actions(batch_obs, batch_act)
            loss = -log_prob.mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        print(f"[warm_start] epoch {epoch + 1}/{n_epochs} mean_loss={epoch_loss / max(1, n_batches):.4f}")
