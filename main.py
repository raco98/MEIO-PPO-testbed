import os
import sys
import math
import yaml
import csv
import json
import shutil
from datetime import datetime
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

import hydra
import hydra.utils
from omegaconf import DictConfig, OmegaConf

import mlflow

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback, BaseCallback, CallbackList
from stable_baselines3.common.logger import (
    Logger, KVWriter, HumanOutputFormat, CSVOutputFormat, TensorBoardOutputFormat,
)

from src.envs.MEIO.multi_echelon_inventory import MultiEchelonInventoryEnv
from scripts.actionmap import generate_action_heatmap
from scripts.plot_stock_levels import plot_stock_levels
from scripts.plot_training_curve import plot_training_curve
from scripts.warm_start import warm_start_with_heuristic

def make_env(config_path_or_dict, action_type, episode_length=None,
             demand_scale_min=1.0, demand_scale_max=1.0,
             demand_noise_dispersion=0.0, warmstart_pipeline=False,
             warmup_steps=0):
    def _init():
        env = MultiEchelonInventoryEnv(
            config_path=config_path_or_dict,
            episode_length=episode_length if episode_length else 100,
            action_type=action_type,
            demand_scale_min=demand_scale_min,
            demand_scale_max=demand_scale_max,
            demand_noise_dispersion=demand_noise_dispersion,
            warmstart_pipeline=warmstart_pipeline,
            warmup_steps=warmup_steps,
        )
        if episode_length is not None and episode_length > 0:
            env = gym.wrappers.TimeLimit(env, max_episode_steps=episode_length)
        return Monitor(env)
    return _init


class MLflowOutputFormat(KVWriter):
    """Routes SB3 logger scalars to MLflow as time-series metrics."""

    def write(self, key_values, key_excluded, step=0):
        for (key, value), (_, excluded) in zip(
            sorted(key_values.items()), sorted(key_excluded.items())
        ):
            if excluded is not None and "mlflow" in excluded:
                continue
            if isinstance(value, (int, float, np.integer, np.floating)):
                v = float(value)
                if not math.isfinite(v):
                    continue
                mlflow.log_metric(key.replace(" ", "_"), v, step=step)

    def close(self):
        pass


from hydra.core.hydra_config import HydraConfig

@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig):
    network_config = OmegaConf.to_container(cfg.networks, resolve=True)

    original_cwd = hydra.utils.get_original_cwd()
    for sp in network_config.get("stock_points", []):
        path = sp.get("demand_data_path", "")
        if path and not os.path.isabs(path):
            sp["demand_data_path"] = os.path.normpath(os.path.join(original_cwd, path))

    run_dir = HydraConfig.get().runtime.output_dir

    tracking_uri = Path(original_cwd, "mlruns").as_uri()
    mlflow.end_run()
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(cfg.experiment_name)

    with mlflow.start_run(run_name=os.path.basename(run_dir)):
        best_model_dir = os.path.join(run_dir, "best_model")
        logs_dir = os.path.join(run_dir, "logs")
        figures_dir = os.path.join(run_dir, "visualizations")

        os.makedirs(best_model_dir, exist_ok=True)
        os.makedirs(logs_dir, exist_ok=True)
        os.makedirs(figures_dir, exist_ok=True)

        params = {}
        for k, v in OmegaConf.to_container(cfg.PPO_parameters, resolve=True).items():
            params[f"ppo.{k}"] = str(v) if isinstance(v, (list, dict)) else v
        params["training.total_timesteps"] = cfg.training.total_timesteps
        for k, v in OmegaConf.to_container(cfg.env, resolve=True).items():
            params[f"env.{k}"] = v
        params["benchmark"] = cfg.get("benchmark", "none")
        params["network.config_name"] = HydraConfig.get().runtime.choices.get("networks", "unknown")
        params["network.num_stock_points"] = len(network_config.get("stock_points", []))
        params["hydra_run_dir"] = run_dir
        warm_start_cfg_for_log = cfg.get("warm_start", {})
        if warm_start_cfg_for_log and warm_start_cfg_for_log.get("enabled", False):
            for k, v in OmegaConf.to_container(warm_start_cfg_for_log, resolve=True).items():
                params[f"warm_start.{k}"] = v
        mlflow.log_params(params)

        config_resolved_path = os.path.join(run_dir, "config_resolved.yaml")
        with open(config_resolved_path, "w") as f:
            yaml.dump(OmegaConf.to_container(cfg, resolve=True), f)
        mlflow.log_artifact(config_resolved_path)

        warmstart = cfg.env.get("warmstart_pipeline", False)
        vec_env = DummyVecEnv([make_env(network_config, cfg.env.action_type, cfg.env.episode_length,
                                        cfg.env.demand_scale_min, cfg.env.demand_scale_max,
                                        cfg.env.demand_noise_dispersion, warmstart,
                                        cfg.env.warmup_steps)])
        vec_env = VecNormalize(
            vec_env,
            norm_obs=True,
            norm_reward=True,
            clip_obs=10.0,
            clip_reward=10.0,
            gamma=cfg.PPO_parameters.gamma,
            epsilon=1e-8
        )

        eval_env = DummyVecEnv([make_env(network_config, cfg.env.action_type, cfg.eval.episode_length,
                                         cfg.env.demand_scale_min, cfg.env.demand_scale_max,
                                         cfg.env.demand_noise_dispersion, warmstart,
                                         cfg.eval.warmup_steps)])
        eval_env = VecNormalize(
            eval_env,
            norm_obs=True,
            norm_reward=False,
            clip_obs=10.0,
            gamma=cfg.PPO_parameters.gamma,
            epsilon=1e-8
        )
        eval_env.obs_rms = vec_env.obs_rms

        benchmark_type = cfg.get("benchmark", "none").lower()
        HEURISTIC_BENCHMARKS = ("newsvendor", "da", "base_forecast")

        output_formats = [
            HumanOutputFormat(sys.stdout),
            CSVOutputFormat(os.path.join(logs_dir, "progress.csv")),
            TensorBoardOutputFormat(logs_dir),
            MLflowOutputFormat(),
        ]
        logger = Logger(folder=logs_dir, output_formats=output_formats)

        class CustomEvalCallback(EvalCallback):
            def __init__(self, *args, vec_env_to_save=None, **kwargs):
                super().__init__(*args, **kwargs)
                self.vec_env_to_save = vec_env_to_save

            def _on_training_start(self) -> None:
                super()._on_training_start()
                self._on_step()

            def _on_step(self) -> bool:
                old_best = self.best_mean_reward
                result = super()._on_step()

                if self.best_mean_reward > old_best and self.vec_env_to_save is not None:
                    save_path = os.path.join(self.best_model_save_path, "vecnormalize.pkl")
                    self.vec_env_to_save.save(save_path)
                return result

        class EnvMetricLoggerCallback(BaseCallback):
            def __init__(self, verbose=0):
                super().__init__(verbose)
                self.keys_to_track = [
                    "total_cost", "holding_cost", "backorder_cost",
                    "mean_inventory_end", "mean_in_transit",
                    "mean_external_backorders", "mean_internal_backorders",
                    "mean_order_quantity", "fill_rate",
                ]
                self.ep_data = {k: [] for k in self.keys_to_track}

            def _on_step(self) -> bool:
                for info in self.locals["infos"]:
                    for k in self.keys_to_track:
                        if k in info:
                            self.ep_data[k].append(info[k])

                if self.locals["dones"][0]:
                    for k in self.keys_to_track:
                        if self.ep_data[k]:
                            self.logger.record(f"env_metrics/{k}", float(np.mean(self.ep_data[k])))
                    self.ep_data = {k: [] for k in self.keys_to_track}

                return True

        eval_freq = max(1000, cfg.training.total_timesteps // 20)
        eval_callback = CustomEvalCallback(
            eval_env,
            vec_env_to_save=vec_env,
            best_model_save_path=best_model_dir,
            log_path=logs_dir,
            eval_freq=eval_freq,
            n_eval_episodes=cfg.eval.n_eval_episodes,
            deterministic=True,
            render=False
        )

        class HeuristicEvalCallback(BaseCallback):
            def __init__(self, unwrapped_env, btype, freq, n_eps, ep_length, wsteps, lpath, verbose=0):
                super().__init__(verbose)
                self._env = unwrapped_env
                self._btype = btype
                self._freq = freq
                self._n_eps = n_eps
                self._ep_length = ep_length
                self._wsteps = wsteps
                self._log_path = lpath
                self._ts: list = []
                self._res: list = []

            def _get_action(self):
                if self._btype == "newsvendor":
                    return self._env.get_newsvendor_action()
                if self._btype == "da":
                    return self._env.get_DA_action()
                if self._btype == "base_forecast":
                    return self._env.get_base_forecast_action()

            def _on_step(self) -> bool:
                if self.n_calls % self._freq != 0:
                    return True
                ep_rewards = []
                for ep in range(self._n_eps):
                    self._env.reset(seed=ep)
                    ep_r = 0.0
                    for s in range(self._ep_length):
                        _, reward, terminated, _, _ = self._env.step(self._get_action())
                        if s >= self._wsteps:
                            ep_r += reward
                        if terminated:
                            break
                    ep_rewards.append(ep_r)
                mean_r = float(np.mean(ep_rewards))
                self._ts.append(self.num_timesteps)
                self._res.append(ep_rewards)
                self.logger.record(f"heuristic/{self._btype}/mean_reward", mean_r)
                return True

            def _on_training_end(self) -> None:
                if self._res:
                    np.savez(
                        os.path.join(self._log_path, f"heuristic_evaluations_{self._btype}.npz"),
                        timesteps=np.array(self._ts),
                        results=np.array(self._res),
                    )

        heuristic_callbacks = []
        if benchmark_type in HEURISTIC_BENCHMARKS:
            heuristic_callbacks.append(HeuristicEvalCallback(
                unwrapped_env=eval_env.envs[0].unwrapped,
                btype=benchmark_type,
                freq=eval_freq,
                n_eps=min(cfg.eval.n_eval_episodes, 20),
                ep_length=cfg.eval.episode_length,
                wsteps=cfg.eval.warmup_steps,
                lpath=logs_dir,
            ))

        policy_kwargs = dict(net_arch=list(cfg.PPO_parameters.network_size))
        model = PPO(
            policy=cfg.PPO_parameters.policy,
            env=vec_env,
            learning_rate=cfg.PPO_parameters.learning_rate,
            n_steps=cfg.PPO_parameters.n_steps,
            batch_size=cfg.PPO_parameters.batch_size,
            n_epochs=cfg.PPO_parameters.n_epochs,
            gamma=cfg.PPO_parameters.gamma,
            gae_lambda=cfg.PPO_parameters.gae_lambda,
            clip_range=cfg.PPO_parameters.clip_range,
            ent_coef=cfg.PPO_parameters.ent_coef,
            vf_coef=cfg.PPO_parameters.vf_coef,
            policy_kwargs=policy_kwargs,
            verbose=1,
        )
        model.set_logger(logger)

        if cfg.PPO_parameters.get("weight_init", "default") == "glorot_uniform":
            import torch.nn as nn
            def _glorot(m):
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    nn.init.zeros_(m.bias)
            model.policy.apply(_glorot)

        warm_start_cfg = cfg.get("warm_start", {})
        bc_results = None
        if warm_start_cfg and warm_start_cfg.get("enabled", False):
            warm_start_with_heuristic(
                model,
                vec_env,
                heuristic=warm_start_cfg.get("heuristic", "base_forecast"),
                num_steps=warm_start_cfg.get("num_steps", 20_000),
                batch_size=warm_start_cfg.get("batch_size", 64),
                n_epochs=warm_start_cfg.get("n_epochs", 10),
                lr=warm_start_cfg.get("lr", 3e-4),
            )

            bc_env_unwrapped = eval_env.envs[0].unwrapped
            bc_num_real_nodes = bc_env_unwrapped.num_nodes - 1
            prev_training, prev_norm_reward = eval_env.training, eval_env.norm_reward
            eval_env.training = False
            eval_env.norm_reward = False
            bc_rewards, bc_fill_rates = [], []
            bc_inv_sum = np.zeros(bc_num_real_nodes, dtype=np.float64)
            bc_order_sum = np.zeros(bc_num_real_nodes, dtype=np.float64)
            bc_order_count = np.zeros(bc_num_real_nodes, dtype=np.int64)
            bc_demand_sum = np.zeros(bc_num_real_nodes, dtype=np.float64)
            bc_fulfilled_sum = np.zeros(bc_num_real_nodes, dtype=np.float64)
            bc_holding_sum = 0.0
            bc_backorder_sum = 0.0
            bc_step_count = 0
            for ep in range(100):
                eval_env.seed(ep)
                obs = eval_env.reset()
                ep_reward, ep_demand, ep_fulfilled, step, done = 0.0, 0.0, 0.0, 0, False
                while not done:
                    action, _ = model.predict(obs, deterministic=True)
                    obs, rewards, dones, infos = eval_env.step(action)
                    if step >= cfg.eval.warmup_steps:
                        ep_reward += rewards[0]
                        ep_demand += float(bc_env_unwrapped._step_total_demand)
                        ep_fulfilled += float(bc_env_unwrapped._step_fulfilled_demand)
                        orders_pn = np.asarray(infos[0]["order_quantity_per_node"], dtype=np.float64)
                        bc_inv_sum += np.asarray(infos[0]["inventory_end_per_node"], dtype=np.float64)
                        bc_order_sum += orders_pn
                        bc_order_count += (orders_pn > 0).astype(np.int64)
                        bc_demand_sum += np.asarray(infos[0]["demand_per_node"], dtype=np.float64)
                        bc_fulfilled_sum += np.asarray(infos[0]["fulfilled_per_node"], dtype=np.float64)
                        bc_holding_sum += float(infos[0]["holding_cost"])
                        bc_backorder_sum += float(infos[0]["backorder_cost"])
                        bc_step_count += 1
                    done = dones[0]
                    step += 1
                bc_rewards.append(ep_reward)
                bc_fill_rates.append(ep_fulfilled / ep_demand if ep_demand > 0 else 1.0)
            eval_env.training, eval_env.norm_reward = prev_training, prev_norm_reward

            bc_results = {
                "warm_start_heuristic": warm_start_cfg.get("heuristic", "base_forecast"),
                "episodes": 100,
                "mean_reward": float(np.mean(bc_rewards)),
                "std_reward": float(np.std(bc_rewards)),
                "mean_fill_rate": float(np.mean(bc_fill_rates)),
                "std_fill_rate": float(np.std(bc_fill_rates)),
            }
            print(f"[warm_start] BC eval (pre-PPO) mean_reward={bc_results['mean_reward']:.2f} "
                  f"fill_rate={bc_results['mean_fill_rate']:.4f}")
            mlflow.log_metric("warm_start/bc_mean_reward", bc_results["mean_reward"])
            mlflow.log_metric("warm_start/bc_mean_fill_rate", bc_results["mean_fill_rate"])

        print(f"Starting training run in: {run_dir}")
        model.learn(
            total_timesteps=cfg.training.total_timesteps,
            callback=CallbackList([eval_callback, EnvMetricLoggerCallback()] + heuristic_callbacks),
        )

        final_model_dir = os.path.join(run_dir, "final_model")
        os.makedirs(final_model_dir, exist_ok=True)
        final_model_path = os.path.join(final_model_dir, "final_model")
        final_vec_path = os.path.join(final_model_dir, "vecnormalize.pkl")
        model.save(final_model_path)
        vec_env.save(final_vec_path)
        mlflow.log_artifact(final_model_path + ".zip", artifact_path="final_model")
        mlflow.log_artifact(final_vec_path, artifact_path="final_model")

        best_model_path = os.path.join(best_model_dir, "best_model.zip")
        if os.path.exists(best_model_path):
            print("Loading best model for heatmap generation...")
            best_model = PPO.load(best_model_path)
            mlflow.log_artifact(best_model_path, artifact_path="best_model")

            best_vec_path = os.path.join(best_model_dir, "vecnormalize.pkl")
            if os.path.exists(best_vec_path):
                mlflow.log_artifact(best_vec_path, artifact_path="best_model")
                eval_env = VecNormalize.load(best_vec_path, eval_env.venv)
                eval_env.training = False
                eval_env.norm_reward = False
        else:
            best_model = model

        unwrapped_eval_env = eval_env.envs[0].unwrapped
        if cfg.get("save_heatmap", True):
            heatmap_save_path = os.path.join(figures_dir, "action_heatmap.pdf")
            generate_action_heatmap(
                best_model,
                unwrapped_eval_env,
                num_episodes=5,
                save_path=heatmap_save_path,
                vec_normalize=eval_env,
            )
            mlflow.log_artifact(heatmap_save_path, artifact_path="figures")

        ppo_rewards = []
        ppo_fill_rates = []
        heuristic_rewards = []
        heuristic_fill_rates = []

        ppo_first_episode_history = []
        heuristic_first_episode_history = []

        print(f"Running evaluation episodes...")
        num_eval_episodes = 100
        warmup_steps = cfg.eval.warmup_steps

        ppo_trajectory = []
        heuristic_trajectory = []

        num_real_nodes = unwrapped_eval_env.num_nodes - 1
        ppo_inv_sum = np.zeros(num_real_nodes, dtype=np.float64)
        ppo_order_sum = np.zeros(num_real_nodes, dtype=np.float64)
        ppo_order_count = np.zeros(num_real_nodes, dtype=np.int64)
        ppo_demand_sum = np.zeros(num_real_nodes, dtype=np.float64)
        ppo_fulfilled_sum = np.zeros(num_real_nodes, dtype=np.float64)
        ppo_holding_sum = 0.0
        ppo_backorder_sum = 0.0
        ppo_step_count = 0
        heur_inv_sum = np.zeros(num_real_nodes, dtype=np.float64)
        heur_order_sum = np.zeros(num_real_nodes, dtype=np.float64)
        heur_order_count = np.zeros(num_real_nodes, dtype=np.int64)
        heur_demand_sum = np.zeros(num_real_nodes, dtype=np.float64)
        heur_fulfilled_sum = np.zeros(num_real_nodes, dtype=np.float64)
        heur_holding_sum = 0.0
        heur_backorder_sum = 0.0
        heur_step_count = 0

        for ep in range(num_eval_episodes):
            eval_env.seed(ep)
            obs = eval_env.reset()

            ppo_ep_reward = 0
            ppo_ep_demand = 0.0
            ppo_ep_fulfilled = 0.0
            done = False
            ppo_ep_history = []
            ppo_step = 0

            while not done:
                inv_before = unwrapped_eval_env.I_p_end[1:].copy()
                boe_before = unwrapped_eval_env.BOE_p[1:].copy()
                it_before = np.sum(unwrapped_eval_env.IT_p_u_t, axis=(1, 2))[1:].copy()
                ppo_ep_history.append(inv_before)
                action, _ = best_model.predict(obs, deterministic=True)
                obs, rewards, dones, infos = eval_env.step(action)
                if ppo_step >= warmup_steps:
                    ppo_ep_reward += rewards[0]
                    ppo_ep_demand += float(unwrapped_eval_env._step_total_demand)
                    ppo_ep_fulfilled += float(unwrapped_eval_env._step_fulfilled_demand)
                    inv_end_pn = np.asarray(infos[0]["inventory_end_per_node"], dtype=np.float64)
                    orders_pn = np.asarray(infos[0]["order_quantity_per_node"], dtype=np.float64)
                    ppo_inv_sum += inv_end_pn
                    ppo_order_sum += orders_pn
                    ppo_order_count += (orders_pn > 0).astype(np.int64)
                    ppo_demand_sum += np.asarray(infos[0]["demand_per_node"], dtype=np.float64)
                    ppo_fulfilled_sum += np.asarray(infos[0]["fulfilled_per_node"], dtype=np.float64)
                    ppo_holding_sum += float(infos[0]["holding_cost"])
                    ppo_backorder_sum += float(infos[0]["backorder_cost"])
                    ppo_step_count += 1
                done = dones[0]
                decoded = np.array(
                    [unwrapped_eval_env.O_p_u[p, u] for (p, u) in unwrapped_eval_env.valid_action_edges],
                    dtype=np.float32,
                )
                ppo_trajectory.append({
                    'agent': 'ppo', 'episode': ep, 'step': ppo_step,
                    'inventory': inv_before, 'backorders': boe_before, 'in_transit': it_before,
                    'action': np.array(action).flatten(),
                    'decoded_action': decoded,
                    'reward': float(rewards[0]),
                    'step_demand': float(unwrapped_eval_env._step_total_demand),
                    'step_fulfilled': float(unwrapped_eval_env._step_fulfilled_demand),
                })
                ppo_step += 1

            ppo_rewards.append(ppo_ep_reward)
            ppo_fill_rates.append(ppo_ep_fulfilled / ppo_ep_demand if ppo_ep_demand > 0 else 1.0)
            if ep == 0:
                ppo_first_episode_history = ppo_ep_history

            if benchmark_type in HEURISTIC_BENCHMARKS:
                unwrapped_eval_env.reset(seed=ep)
                heuristic_ep_reward = 0
                heuristic_ep_demand = 0.0
                heuristic_ep_fulfilled = 0.0
                heuristic_ep_history = []

                for h_step in range(cfg.eval.episode_length):
                    inv_before = unwrapped_eval_env.I_p_end[1:].copy()
                    boe_before = unwrapped_eval_env.BOE_p[1:].copy()
                    it_before = np.sum(unwrapped_eval_env.IT_p_u_t, axis=(1, 2))[1:].copy()
                    heuristic_ep_history.append(inv_before)
                    if benchmark_type == "newsvendor":
                        action = unwrapped_eval_env.get_newsvendor_action()
                    elif benchmark_type == "da":
                        action = unwrapped_eval_env.get_DA_action()
                    elif benchmark_type == "base_forecast":
                        action = unwrapped_eval_env.get_base_forecast_action()

                    obs, reward, terminated, truncated, h_info = unwrapped_eval_env.step(action)
                    if h_step >= warmup_steps:
                        heuristic_ep_reward += reward
                        heuristic_ep_demand += float(unwrapped_eval_env._step_total_demand)
                        heuristic_ep_fulfilled += float(unwrapped_eval_env._step_fulfilled_demand)
                        inv_end_pn = np.asarray(h_info["inventory_end_per_node"], dtype=np.float64)
                        orders_pn = np.asarray(h_info["order_quantity_per_node"], dtype=np.float64)
                        heur_inv_sum += inv_end_pn
                        heur_order_sum += orders_pn
                        heur_order_count += (orders_pn > 0).astype(np.int64)
                        heur_demand_sum += np.asarray(h_info["demand_per_node"], dtype=np.float64)
                        heur_fulfilled_sum += np.asarray(h_info["fulfilled_per_node"], dtype=np.float64)
                        heur_holding_sum += float(h_info["holding_cost"])
                        heur_backorder_sum += float(h_info["backorder_cost"])
                        heur_step_count += 1
                    decoded = np.array(
                        [unwrapped_eval_env.O_p_u[p, u] for (p, u) in unwrapped_eval_env.valid_action_edges],
                        dtype=np.float32,
                    )
                    heuristic_trajectory.append({
                        'agent': benchmark_type, 'episode': ep, 'step': h_step,
                        'inventory': inv_before, 'backorders': boe_before, 'in_transit': it_before,
                        'action': np.array(action).flatten(),
                        'decoded_action': decoded,
                        'reward': float(reward),
                        'step_demand': float(unwrapped_eval_env._step_total_demand),
                        'step_fulfilled': float(unwrapped_eval_env._step_fulfilled_demand),
                    })
                    if terminated:
                        break

                heuristic_rewards.append(heuristic_ep_reward)
                heuristic_fill_rates.append(
                    heuristic_ep_fulfilled / heuristic_ep_demand if heuristic_ep_demand > 0 else 1.0
                )
                if ep == 0:
                    heuristic_first_episode_history = heuristic_ep_history

        benchmark_results = {
            "benchmark_type": benchmark_type,
            "episodes": num_eval_episodes,
            "ppo_mean_reward": float(np.mean(ppo_rewards)),
            "ppo_std_reward": float(np.std(ppo_rewards)),
            "ppo_mean_fill_rate": float(np.mean(ppo_fill_rates)),
            "ppo_std_fill_rate": float(np.std(ppo_fill_rates)),
        }
        if bc_results is not None:
            benchmark_results["warm_start_bc"] = bc_results
        if benchmark_type in HEURISTIC_BENCHMARKS:
            benchmark_results["heuristic_mean_reward"] = float(np.mean(heuristic_rewards))
            benchmark_results["heuristic_std_reward"] = float(np.std(heuristic_rewards))
            benchmark_results["heuristic_mean_fill_rate"] = float(np.mean(heuristic_fill_rates))
            benchmark_results["heuristic_std_fill_rate"] = float(np.std(heuristic_fill_rates))

        def _per_node_stats(inv_sum, order_sum, order_count, demand_sum, fulfilled_sum, step_count):
            stats = {}
            for p in range(num_real_nodes):
                if demand_sum[p] > 0:
                    fill_rate = float(fulfilled_sum[p] / demand_sum[p])
                else:
                    fill_rate = None
                stats[str(p + 1)] = {
                    "avg_inventory": float(inv_sum[p] / step_count) if step_count > 0 else 0.0,
                    "avg_order_size": float(order_sum[p] / order_count[p]) if order_count[p] > 0 else 0.0,
                    "order_frequency": float(order_count[p] / step_count) if step_count > 0 else 0.0,
                    "fill_rate": fill_rate,
                }
            return stats

        benchmark_results["ppo_per_stockpoint"] = _per_node_stats(
            ppo_inv_sum, ppo_order_sum, ppo_order_count,
            ppo_demand_sum, ppo_fulfilled_sum, ppo_step_count,
        )
        benchmark_results["ppo_total_avg_stock"] = (
            float(ppo_inv_sum.sum() / ppo_step_count) if ppo_step_count > 0 else 0.0
        )

        def _cost_stats(holding_sum, backorder_sum, step_count, num_episodes):
            total = holding_sum + backorder_sum
            return {
                "total_avg_cost": float(total / num_episodes) if num_episodes > 0 else 0.0,
                "avg_cost_per_step": float(total / step_count) if step_count > 0 else 0.0,
                "avg_holding_cost_per_step": float(holding_sum / step_count) if step_count > 0 else 0.0,
                "avg_backorder_cost_per_step": float(backorder_sum / step_count) if step_count > 0 else 0.0,
                "holding_cost_share": float(holding_sum / total) if total > 0 else 0.0,
                "backorder_cost_share": float(backorder_sum / total) if total > 0 else 0.0,
            }

        benchmark_results["ppo_cost"] = _cost_stats(
            ppo_holding_sum, ppo_backorder_sum, ppo_step_count, num_eval_episodes
        )
        if bc_results is not None:
            bc_results["per_stockpoint"] = _per_node_stats(
                bc_inv_sum, bc_order_sum, bc_order_count,
                bc_demand_sum, bc_fulfilled_sum, bc_step_count,
            )
            bc_results["total_avg_stock"] = (
                float(bc_inv_sum.sum() / bc_step_count) if bc_step_count > 0 else 0.0
            )
            bc_results["cost"] = _cost_stats(
                bc_holding_sum, bc_backorder_sum, bc_step_count, 100
            )
        if benchmark_type in HEURISTIC_BENCHMARKS:
            benchmark_results["heuristic_per_stockpoint"] = _per_node_stats(
                heur_inv_sum, heur_order_sum, heur_order_count,
                heur_demand_sum, heur_fulfilled_sum, heur_step_count,
            )
            benchmark_results["heuristic_total_avg_stock"] = (
                float(heur_inv_sum.sum() / heur_step_count) if heur_step_count > 0 else 0.0
            )
            benchmark_results["heuristic_cost"] = _cost_stats(
                heur_holding_sum, heur_backorder_sum, heur_step_count, num_eval_episodes
            )

        if benchmark_type == "da":
            bsl = unwrapped_eval_env.BSL_p
            benchmark_results["da_base_stock_levels"] = {
                str(p): float(bsl[p]) for p in range(1, len(bsl))
            }

        results_path = os.path.join(run_dir, "benchmark_results.json")
        with open(results_path, "w") as f:
            json.dump(benchmark_results, f, indent=4)
        mlflow.log_artifact(results_path)
        for k, v in benchmark_results.items():
            if isinstance(v, (int, float)) and k != "episodes":
                mlflow.log_metric(f"final/{k}", float(v))

        all_trajectory = ppo_trajectory + heuristic_trajectory
        if all_trajectory:
            action_dim = len(all_trajectory[0]['action'])
            valid_edges = unwrapped_eval_env.valid_action_edges
            inv_cols       = [f"I_{p+1}"   for p in range(num_real_nodes)]
            boe_cols       = [f"BOE_{p+1}" for p in range(num_real_nodes)]
            it_cols        = [f"IT_{p+1}"  for p in range(num_real_nodes)]
            action_cols    = [f"action_{k}" for k in range(action_dim)]
            decoded_cols   = [f"q_{p}_from_{u}" for (p, u) in valid_edges]
            traj_header    = ['agent', 'episode', 'step'] + inv_cols + boe_cols + it_cols + action_cols + decoded_cols + ['reward', 'step_demand', 'step_fulfilled']

            trajectory_path = os.path.join(run_dir, "trajectory_log.csv")
            with open(trajectory_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(traj_header)
                for r in all_trajectory:
                    row = [r['agent'], r['episode'], r['step']]
                    row.extend(r['inventory'].tolist())
                    row.extend(r['backorders'].tolist())
                    row.extend(r['in_transit'].tolist())
                    row.extend(r['action'].tolist())
                    row.extend(r['decoded_action'].tolist())
                    row.extend([r['reward'], r['step_demand'], r['step_fulfilled']])
                    writer.writerow(row)
            mlflow.log_artifact(trajectory_path)
            print(f"Trajectory log written to {trajectory_path}")

        print(f"Benchmark written to {results_path}")
        print(f"  PPO Reward: {benchmark_results['ppo_mean_reward']:.2f}")
        print(f"  PPO Fill Rate: {benchmark_results['ppo_mean_fill_rate']:.4f}")
        if benchmark_type in HEURISTIC_BENCHMARKS:
            print(f"  {benchmark_type.capitalize()} Reward: {benchmark_results['heuristic_mean_reward']:.2f}")
            print(f"  {benchmark_type.capitalize()} Fill Rate: {benchmark_results['heuristic_mean_fill_rate']:.4f}")

        stock_levels_save_path = os.path.join(figures_dir, "inventory_level_episode.pdf")
        if benchmark_type in HEURISTIC_BENCHMARKS:
            plot_stock_levels(agents_history=ppo_first_episode_history,
                              benchmark_history=heuristic_first_episode_history,
                              benchmark_name=benchmark_type.capitalize(),
                              save_path=stock_levels_save_path)
        else:
            plot_stock_levels(agents_history=ppo_first_episode_history,
                              save_path=stock_levels_save_path)
        stock_base = os.path.splitext(stock_levels_save_path)[0]
        for suffix in ("_by_stockpoint.pdf", "_total.pdf"):
            candidate = f"{stock_base}{suffix}"
            if os.path.exists(candidate):
                mlflow.log_artifact(candidate, artifact_path="figures")

        evaluations_path = os.path.join(logs_dir, "evaluations.npz")
        if os.path.exists(evaluations_path):
            training_curve_path = os.path.join(figures_dir, "training_curve.pdf")
            curve_benchmarks = []
            if benchmark_type in HEURISTIC_BENCHMARKS and heuristic_rewards:
                curve_benchmarks.append((benchmark_type, -float(np.mean(heuristic_rewards))))
            plot_training_curve(
                evaluations_path=evaluations_path,
                save_path=training_curve_path,
                benchmarks=curve_benchmarks if curve_benchmarks else None,
            )
            mlflow.log_artifact(training_curve_path, artifact_path="figures")

        print(f"Run completed successfully. View artifacts in {run_dir}")

if __name__ == "__main__":
    main()
