import gymnasium as gym
from gymnasium import spaces
import numpy as np
import networkx as nx
import math
import json
from pathlib import Path
from scipy.stats import poisson
from scipy.special import expit
from stockpyl.ssm_serial import newsvendor_heuristic
from src.network.network import build_network_from_yaml, build_network_from_dict, plot_network_graph
import pandas as pd


class MultiEchelonInventoryEnv(gym.Env):

    def __init__(self, config_path, episode_length=30, action_type="continuous",
                 demand_scale_min=1.0, demand_scale_max=1.0,
                 demand_noise_dispersion=0.0, warmstart_pipeline=False,
                 warmup_steps=0, deterministic_demand=False):

        if action_type not in ("continuous", "discrete"):
            raise ValueError(f"action_type must be 'continuous' or 'discrete', got {action_type}")

        self.action_type = action_type
        self.episode_length = episode_length
        self.deterministic_demand = bool(deterministic_demand)
        self.warmup_steps = int(warmup_steps)
        self.demand_scale_min = demand_scale_min
        self.demand_scale_max = demand_scale_max
        self.warmstart_pipeline = warmstart_pipeline
        self.demand_noise_dispersion = float(demand_noise_dispersion)

        if isinstance(config_path, dict):
            self.network = build_network_from_dict(config_path)
        else:
            self.network = build_network_from_yaml(config_path)
        self.graph = self.network.graph

        self.stockpoints = [self.network.stock_points[k] for k in sorted(self.network.stock_points.keys())]

        self.num_nodes = len(self.stockpoints)
        self.p = sorted(self.network.stock_points.keys())

        max_preds = max(len(sp.upstream_lead_times) for sp in self.stockpoints)
        max_sucs = max(len(sp.downstream_lead_times) for sp in self.stockpoints)

        self.u = np.full((self.num_nodes, max_preds), -1, dtype=np.int32)
        self.d = np.full((self.num_nodes, max_sucs), -1, dtype=np.int32)

        self.t = np.int32(0)

        self.h_p = np.zeros(self.num_nodes, dtype=np.float32)
        self.b_ext_p = np.zeros(self.num_nodes, dtype=np.float32)
        self.b_int_p = np.zeros(self.num_nodes, dtype=np.float32)

        self.lambda_u_p = np.zeros((self.num_nodes, self.num_nodes), dtype=np.int32)

        self.q_p = np.zeros(self.num_nodes, dtype=np.int32)

        self.df_q: dict[str, pd.DataFrame] = {}

        self.I_p_begin = np.zeros(self.num_nodes, dtype=np.float32)
        self.cap_p = np.full(self.num_nodes, np.inf, dtype=np.float64)

        self.inventory_cap_p = np.zeros(self.num_nodes, dtype=np.float32)
        self.in_transit_cap_p = np.zeros(self.num_nodes, dtype=np.float32)
        self.demand_cap_p = np.zeros(self.num_nodes, dtype=np.float32)

        self.zinb_enabled_p = np.zeros(self.num_nodes, dtype=bool)
        self.zinb_r_p = np.zeros(self.num_nodes, dtype=np.float64)
        self.zinb_beta_p: list[np.ndarray] = [np.zeros(1) for _ in range(self.num_nodes)]
        self.zinb_gamma_p: list[np.ndarray] = [np.zeros(1) for _ in range(self.num_nodes)]
        self.zinb_mean_p = np.zeros(self.num_nodes, dtype=np.float64)
        self.zinb_var_p = np.zeros(self.num_nodes, dtype=np.float64)

        self._initialize_from_network()
        self.initial_inventory = self.I_p_begin.copy()

        self.I_p_end = np.zeros(self.num_nodes, dtype=np.float32)

        max_lead_time = int(np.max(self.lambda_u_p))

        self.BOI_p_d = np.zeros((self.num_nodes, self.num_nodes), dtype=np.float32)

        self.BOE_p = np.zeros(self.num_nodes, dtype=np.float32)

        self.IT_p_u_t = np.zeros((self.num_nodes, self.num_nodes, max_lead_time + 1), dtype=np.float32)

        self.O_p_u = np.zeros((self.num_nodes, self.num_nodes), dtype=np.float32)

        self.IP_p = np.zeros(self.num_nodes, dtype=np.float32)

        self.BSL_p = np.zeros(self.num_nodes, dtype=np.float32)

        self.I_p = np.zeros(self.num_nodes, dtype=np.float32)

        self.valid_action_edges = []
        for p in range(1, self.num_nodes):
            upstream_nodes = [u for u in self.u[p, :] if u != -1]
            for u in upstream_nodes:
                self.valid_action_edges.append((p, int(u)))

        num_edges = len(self.valid_action_edges)

        self.max_order_quantity_edge = np.zeros(num_edges, dtype=np.float32)
        for idx, (p, u) in enumerate(self.valid_action_edges):
            override = float(self.stockpoints[p].max_order_quantity)
            if override > 0:
                self.max_order_quantity_edge[idx] = override
                continue
            if self._has_demand_data_descendant(p):
                raise ValueError(
                    f"Node {p} has a demand_data descendant; set "
                    f"max_order_quantity > 0 on node {p} (the default cap "
                    f"cannot be derived from observed data at construction time)."
                )
            lt = int(self.lambda_u_p[p, int(u)])
            flow = self._total_downstream_demand_mean(p)
            self.max_order_quantity_edge[idx] = max(
                1.0, float(np.ceil(3.0 * float(lt) * flow))
            )

        self.moq_edge = np.zeros(num_edges, dtype=np.float32)
        self.rounding_edge = np.ones(num_edges, dtype=np.float32)
        self.start_q_edge = np.zeros(num_edges, dtype=np.float32)
        for idx, (p, _u) in enumerate(self.valid_action_edges):
            sp = self.stockpoints[p]
            r = float(sp.rounding_value) if sp.rounding_value > 0 else 1.0
            moq = float(sp.MOQ)
            start_q = max(moq, r)
            start_q = math.ceil(start_q / r) * r
            self.moq_edge[idx] = moq
            self.rounding_edge[idx] = r
            self.start_q_edge[idx] = float(start_q)

        if self.action_type == "continuous":
            self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(num_edges,), dtype=np.float32)
        else:
            self.action_bins = []
            num_bins_list = []

            for idx, (p, u) in enumerate(self.valid_action_edges):
                r = float(self.rounding_edge[idx])
                start_q = float(self.start_q_edge[idx])
                cap = float(self.max_order_quantity_edge[idx])

                bins = [0.0]
                q = start_q
                while q <= cap:
                    bins.append(float(q))
                    q += r

                self.action_bins.append(bins)
                num_bins_list.append(len(bins))

            self.action_space = spaces.MultiDiscrete(num_bins_list)

        max_int32 = np.iinfo(np.int32).max
        n_real = self.num_nodes - 1
        in_transit_shape = (n_real, self.num_nodes, self.IT_p_u_t.shape[2])
        self.observation_space = spaces.Dict(
            {
                "inventory_begin": spaces.Box(
                    low=0.0, high=1_000_000_000.0, shape=(n_real,), dtype=np.float32,
                ),
                "inventory_end": spaces.Box(
                    low=0.0, high=1_000_000_000.0, shape=(n_real,), dtype=np.float32,
                ),
                "inventory_position": spaces.Box(
                    low=-1_000_000_000.0, high=1_000_000_000.0, shape=(n_real,), dtype=np.float32,
                ),
                "backorders_internal": spaces.Box(
                    low=0.0, high=1_000_000_000.0, shape=(n_real, n_real), dtype=np.float32,
                ),
                "backorders_external": spaces.Box(
                    low=0.0, high=1_000_000_000.0, shape=(n_real,), dtype=np.float32,
                ),
                "in_transit": spaces.Box(
                    low=0.0, high=1_000_000_000.0, shape=in_transit_shape, dtype=np.float32,
                ),
                "external_demand": spaces.Box(
                    low=0.0, high=float(max_int32), shape=(n_real,), dtype=np.float32,
                ),
                "time_cos": spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32),
                "time_sin": spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32),
            }
        )

    def _get_obs(self):
        cos_val, sin_val = 0.0, 0.0
        if getattr(self, "current_episode_data", None):
            first = next(iter(self.current_episode_data.values()))
            safe_t = min(self.t, self.episode_length - 1)
            cos_val = first['CosDay'][safe_t]
            sin_val = first['SinDay'][safe_t]
        elif getattr(self, "current_doy_start", None) is not None:
            doy = self._current_doy()
            cos_val = float(np.cos(2 * np.pi * (doy - 1) / 365.25))
            sin_val = float(np.sin(2 * np.pi * (doy - 1) / 365.25))

        inbound_pipeline = np.sum(self.IT_p_u_t, axis=(1, 2))
        internal_backorders = np.sum(self.BOI_p_d, axis=1)
        inventory_position = (
            self.I_p_end + inbound_pipeline - self.BOE_p - internal_backorders
        ).astype(np.float32)

        return {
            "inventory_begin": self.I_p_begin[1:].copy(),
            "inventory_end": self.I_p_end[1:].copy(),
            "inventory_position": inventory_position[1:].copy(),
            "backorders_internal": self.BOI_p_d[1:, 1:].copy(),
            "backorders_external": self.BOE_p[1:].copy(),
            "in_transit": self.IT_p_u_t[1:, :, :].copy(),
            "external_demand": self.q_p[1:].astype(np.float32).copy(),
            "time_cos": np.array([cos_val], dtype=np.float32),
            "time_sin": np.array([sin_val], dtype=np.float32),
        }

    def _get_info(self):
        return {
            "time_step": int(self.t),
            "num_valid_actions": len(self.valid_action_edges),
            "max_order_quantity": self.max_order_quantity_edge,
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        options = options or {}
        initial_inventory = options.get("initial_inventory", self.initial_inventory)
        initial_inventory = np.asarray(initial_inventory, dtype=np.float32)

        if initial_inventory.shape != (self.num_nodes,):
            raise ValueError(
                f"Expected initial_inventory shape {(self.num_nodes,)}, got {initial_inventory.shape}."
            )

        self.t = np.int32(0)
        self.I_p_begin = initial_inventory.copy()
        self.I_p_end = self.I_p_begin.copy()
        self.BOI_p_d.fill(0.0)
        self.BOE_p.fill(0.0)
        self.IT_p_u_t.fill(0.0)
        self.O_p_u.fill(0.0)
        self.IP_p.fill(0.0)
        self.BSL_p.fill(0.0)
        self.I_p = self.I_p_begin.copy()
        self.q_p.fill(0)
        self.current_episode_data = None

        rng = getattr(self, "np_random", np.random.default_rng())
        if "start_doy" in options:
            self.current_doy_start = int(options["start_doy"])
        else:
            self.current_doy_start = int(rng.integers(1, 367))
        self.episode_lambda = np.zeros(self.num_nodes, dtype=np.float32)
        for sp in self.stockpoints:
            if not sp.external_demand:
                continue
            if sp.external_high > sp.external_low:
                self.episode_lambda[sp.node_id] = float(rng.integers(
                    sp.external_low, sp.external_high + 1
                ))
            elif sp.external_high == sp.external_low and sp.external_high > 0:
                self.episode_lambda[sp.node_id] = float(sp.external_high)
            else:
                self.episode_lambda[sp.node_id] = float(sp.external_value)

        if self.df_q:
            first_df = next(iter(self.df_q.values()))
            max_idx = len(first_df) - self.episode_length

            if max_idx < 0:
                raise ValueError("Dataset is shorter than episode_length.")

            rng = getattr(self, "np_random", np.random.default_rng())
            start_idx = rng.integers(0, max_idx + 1)
            scale_factor = rng.uniform(self.demand_scale_min, self.demand_scale_max)

            self.current_episode_data = {}
            for sp_id, df in self.df_q.items():
                episode_slice = df.iloc[start_idx: start_idx + self.episode_length]
                self.current_episode_data[sp_id] = {
                    'lambda': episode_slice['DeliveryQuantity'].values * scale_factor,
                    'CosDay': episode_slice['CosDay'].values,
                    'SinDay': episode_slice['SinDay'].values,
                }

        if self.warmstart_pipeline:
            self._warmstart_pipeline()

        observation = self._get_obs()
        info = self._get_info()
        return observation, info

    def _initialize_from_network(self):
        """Populate vector arrays from StockPoint objects."""
        for p, sp in enumerate(self.stockpoints):
            upstream_lead_times = sp.upstream_lead_times
            preds = list(sp.upstream_lead_times.keys())
            sucs = list(sp.downstream_lead_times.keys())

            self.u[p, :len(preds)] = preds
            self.d[p, :len(sucs)] = sucs

            for u in preds:
                self.lambda_u_p[p, u] = upstream_lead_times[u]

            self.h_p[p] = sp.holding_cost
            self.b_ext_p[p] = sp.backorder_cost_external
            self.b_int_p[p] = sp.backorder_cost_internal
            self.I_p_begin[p] = sp.initial_inventory
            self.cap_p[p] = sp.capacity
            self.inventory_cap_p[p] = float(sp.inventory_cap)
            self.in_transit_cap_p[p] = float(sp.in_transit_cap)
            self.demand_cap_p[p] = float(sp.demand_cap)

            if sp.demand_data:
                try:
                    df = pd.read_csv(sp.demand_data_path, parse_dates=['CreatedDate'])
                except Exception:
                    df = pd.read_csv(sp.demand_data_path, parse_dates=['ConfirmedDate'])

                if 'CreatedDate' in df.columns:
                    df['DayOfYear'] = df['CreatedDate'].dt.dayofyear - 1
                else:
                    df['DayOfYear'] = df['ConfirmedDate'].dt.dayofyear - 1

                df['CosDay'] = np.cos(2 * np.pi * df['DayOfYear'] / 365.25)
                df['SinDay'] = np.sin(2 * np.pi * df['DayOfYear'] / 365.25)

                date_cols = [col for col in ['CreatedDate', 'ConfirmedDate'] if col in df.columns]
                self.df_q[str(sp.node_id)] = df[date_cols + ['DeliveryQuantity', 'CosDay', 'SinDay']]

            zinb_cfg = self._resolve_zinb_config(sp)
            if zinb_cfg is not None:
                r, beta, gamma = zinb_cfg
                self.zinb_enabled_p[p] = True
                self.zinb_r_p[p] = r
                self.zinb_beta_p[p] = beta
                self.zinb_gamma_p[p] = gamma
                mean, var = self._zinb_unconditional_moments(r, beta, gamma)
                self.zinb_mean_p[p] = mean
                self.zinb_var_p[p] = var

    def _resolve_zinb_config(self, sp):
        """Return (r, beta, gamma) for a stockpoint, or None if ZINB isn't configured."""
        cfg = dict(sp.zinb) if sp.zinb else {}
        if not cfg and sp.zinb_path:
            data = json.loads(Path(sp.zinb_path).read_text())
            key = sp.zinb_key or sp.name or str(sp.node_id)
            if key not in data:
                raise ValueError(
                    f"zinb_path={sp.zinb_path} has no entry for key '{key}'. "
                    f"Available: {list(data.keys())}"
                )
            cfg = data[key]
        if not cfg:
            return None
        if not sp.external_demand:
            raise ValueError(
                f"Node {sp.node_id} has zinb config but external_demand=false. "
                "Set external_demand=true so the env routes demand to it."
            )
        r = float(cfg["r"])
        beta = np.asarray(cfg["beta"], dtype=np.float64)
        gamma = np.asarray(cfg.get("gamma", [0.0]), dtype=np.float64)
        if (len(beta) - 1) % 2 != 0 or (len(gamma) - 1) % 2 != 0:
            raise ValueError(
                f"Node {sp.node_id} ZINB beta/gamma length must be 1 + 2K (got "
                f"len(beta)={len(beta)}, len(gamma)={len(gamma)})."
            )
        return r, beta, gamma

    @staticmethod
    def _zinb_design(doy, n_harmonics):
        """Annual Fourier design matrix matching scripts/fit_demand.py."""
        doy = np.atleast_1d(np.asarray(doy, dtype=np.float64))
        cols = [np.ones_like(doy)]
        for k in range(1, n_harmonics + 1):
            cols.append(np.sin(2 * np.pi * k * doy / 365.25))
            cols.append(np.cos(2 * np.pi * k * doy / 365.25))
        return np.column_stack(cols)

    @classmethod
    def _zinb_mu_pi(cls, doy, beta, gamma):
        K_mu = (len(beta) - 1) // 2
        K_pi = (len(gamma) - 1) // 2
        mu = np.exp(cls._zinb_design(doy, K_mu) @ beta)
        pi = expit(cls._zinb_design(doy, K_pi) @ gamma)
        return mu, pi

    @classmethod
    def _zinb_unconditional_moments(cls, r, beta, gamma):
        year = np.arange(1, 367)
        mu, pi = cls._zinb_mu_pi(year, beta, gamma)
        m1 = float(np.mean((1.0 - pi) * mu))
        m2 = float(np.mean((1.0 - pi) * (mu + mu ** 2 + mu ** 2 / r)))
        return m1, max(m2 - m1 ** 2, 0.0)

    def _current_doy(self):
        """Day-of-year for the current step. Uses the per-episode start + step counter."""
        start = int(getattr(self, "current_doy_start", 1))
        return ((start - 1 + int(self.t)) % 366) + 1

    def _cap_to_capacity(self, matrix):
        """Clip each node's total order so inventory position stays within cap_p."""
        inbound = np.sum(self.IT_p_u_t, axis=(1, 2))
        ip = self.I_p + inbound + np.sum(self.BOI_p_d, axis=0) - self.BOE_p - np.sum(self.BOI_p_d, axis=1)
        for p in range(1, self.num_nodes):
            total_order = float(np.sum(matrix[p, :]))
            if total_order <= 0:
                continue
            headroom = max(0.0, float(self.cap_p[p]) - float(ip[p]))
            if total_order > headroom:
                scale = headroom / total_order
                matrix[p, :] = np.floor(matrix[p, :] * scale)
        for idx, (p, u) in enumerate(self.valid_action_edges):
            qty = matrix[p, u]
            if qty <= 0:
                continue
            r = self.rounding_edge[idx]
            moq = self.moq_edge[idx]
            snapped = math.floor(qty / r) * r
            matrix[p, u] = float(snapped) if snapped >= moq else 0.0
        return matrix

    def _total_downstream_demand_mean(self, p) -> float:
        """Mean per-step demand flowing through node p to all downstream demand nodes."""
        ced = getattr(self, "current_episode_data", None)
        total = 0.0
        visited: set = set()
        queue = [p]
        while queue:
            curr = queue.pop(0)
            if curr in visited:
                continue
            visited.add(curr)
            sp = self.stockpoints[curr]
            if sp.demand_data:
                if ced and str(sp.node_id) in ced:
                    total += float(np.mean(ced[str(sp.node_id)]['lambda']))
                else:
                    total += float(sp.base_forecast)
            elif self.zinb_enabled_p[curr]:
                total += float(self.zinb_mean_p[curr])
            elif sp.external_demand:
                if sp.external_high > sp.external_low:
                    total += 0.5 * (float(sp.external_low) + float(sp.external_high))
                else:
                    total += float(sp.external_value)
            for d in self.d[curr, :]:
                if d != -1:
                    queue.append(int(d))
        return total

    def _has_demand_data_descendant(self, p) -> bool:
        """True if p or any descendant uses CSV-driven (observed) demand."""
        visited: set = set()
        queue = [p]
        while queue:
            curr = queue.pop(0)
            if curr in visited:
                continue
            visited.add(curr)
            if self.stockpoints[curr].demand_data:
                return True
            for d in self.d[curr, :]:
                if d != -1:
                    queue.append(int(d))
        return False

    def _warmstart_pipeline(self):
        """Pre-fill IT_p_u_t with steady-state demand flow to eliminate the cold-start hoarding signal."""
        for p in range(1, self.num_nodes):
            flow = round(self._total_downstream_demand_mean(p))
            if flow <= 0:
                continue
            for u in self.u[p, :]:
                if u == -1:
                    continue
                lt = int(self.lambda_u_p[p, int(u)])
                self.IT_p_u_t[p, int(u), :lt] = flow
                self.O_p_u[p, int(u)] = flow

    def _generate_demand(self):
        """Generate external demand from the configured count distribution."""
        q = np.zeros(self.num_nodes, dtype=np.int32)
        rng = getattr(self, "np_random", np.random.default_rng())

        doy = self._current_doy()
        for p, st in enumerate(self.stockpoints):
            if st.demand_data and str(st.node_id) in (self.current_episode_data or {}):
                lam = max(0.0, float(self.current_episode_data[str(st.node_id)]['lambda'][self.t]))
                if self.deterministic_demand:
                    q[p] = np.int32(round(lam))
                else:
                    q[p] = self._sample_demand(rng, lam)
            elif self.zinb_enabled_p[p]:
                mu, pi = self._zinb_mu_pi(doy, self.zinb_beta_p[p], self.zinb_gamma_p[p])
                mu_t = float(mu[0])
                pi_t = float(pi[0])
                if rng.random() < pi_t or mu_t <= 0.0:
                    q[p] = np.int32(0)
                else:
                    r = float(self.zinb_r_p[p])
                    q[p] = np.int32(rng.negative_binomial(n=r, p=r / (r + mu_t)))
            elif st.external_demand:
                if st.external_high > st.external_low:
                    lam = float(rng.integers(st.external_low, st.external_high + 1))
                elif st.external_high == st.external_low and st.external_high > 0:
                    lam = float(st.external_high)
                else:
                    lam = max(0.0, float(st.external_value))
                if st.poisson_demand:
                    q[p] = self._sample_demand(rng, lam)
                else:
                    q[p] = np.int32(round(lam))

        for p in range(self.num_nodes):
            if self.demand_cap_p[p] > 0 and q[p] > self.demand_cap_p[p]:
                q[p] = np.int32(self.demand_cap_p[p])

        return q

    def _sample_demand(self, rng, lam):
        """Sample a count from Poisson(lam) or NegBin(r, r/(r+lam)) depending on dispersion."""
        if lam <= 0.0:
            return np.int32(0)
        r = self.demand_noise_dispersion
        if r <= 0.0:
            return np.int32(rng.poisson(lam=lam))
        return np.int32(rng.negative_binomial(n=r, p=r / (r + lam)))

    def sample_random_action(self):
        """Sample a random action from the action space."""
        return self.action_space.sample()

    def _get_serial_node_order(self):
        """Return node ids in serial order (upstream -> downstream)."""
        graph = self.graph

        if self.num_nodes == 0:
            raise ValueError("The network is empty.")
        if not nx.is_weakly_connected(graph):
            raise ValueError(
                "The network has to be serial to use basestock_newsvendor()."
            )

        roots = [n for n in graph.nodes if graph.in_degree(n) == 0]
        sinks = [n for n in graph.nodes if graph.out_degree(n) == 0]
        if len(roots) != 1 or len(sinks) != 1:
            raise ValueError(
                "The network has to be serial to use basestock_newsvendor()."
            )

        root = roots[0]
        sink = sinks[0]
        for node in graph.nodes:
            in_deg = graph.in_degree(node)
            out_deg = graph.out_degree(node)
            if node == root:
                if in_deg != 0 or out_deg > 1:
                    raise ValueError(
                        "The network has to be serial to use basestock_newsvendor()."
                    )
            elif node == sink:
                if out_deg != 0 or in_deg > 1:
                    raise ValueError(
                        "The network has to be serial to use basestock_newsvendor()."
                    )
            elif in_deg != 1 or out_deg != 1:
                raise ValueError(
                    "The network has to be serial to use basestock_newsvendor()."
                )

        serial_order = [root]
        current = root
        while current != sink:
            successors = list(graph.successors(current))
            if len(successors) != 1:
                raise ValueError(
                    "The network has to be serial to use basestock_newsvendor()."
                )
            current = successors[0]
            serial_order.append(current)

        if len(serial_order) != self.num_nodes:
            raise ValueError(
                "The network has to be serial to use basestock_newsvendor()."
            )

        return serial_order

    def basestock_newsvendor(self):
        """Compute base-stock levels with Stockpyl's serial-system newsvendor heuristic."""
        serial_order = self._get_serial_node_order()

        root = serial_order[0]
        if (
            float(self.stockpoints[root].holding_cost) == 0.0
            and float(self.stockpoints[root].backorder_cost_external) == 0.0
            and float(self.stockpoints[root].backorder_cost_internal) == 0.0
        ):
            serial_order = serial_order[1:]
            if not serial_order:
                raise ValueError(
                    "basestock_newsvendor() requires at least one real "
                    "stockpoint downstream of the supplier."
                )

        end_node = serial_order[-1]

        demand_nodes = [
            int(sp.node_id) for sp in self.stockpoints
            if bool(sp.external_demand) or bool(sp.demand_data)
        ]
        if demand_nodes != [int(end_node)]:
            raise ValueError(
                "Only the end node may be subject to external demand for basestock_newsvendor()."
            )

        demand_mean, demand_sd = self._demand_moments(self.stockpoints[end_node])

        if demand_mean < 0:
            raise ValueError("external_value or base_forecast must be >= 0 for the end node.")

        echelon_holding_cost = {}
        for i, node in enumerate(serial_order):
            if i == 0:
                echelon_holding_cost[node] = max(1e-5, float(self.stockpoints[node].holding_cost))
            else:
                upstream_node = serial_order[i - 1]
                echelon_cost = float(self.stockpoints[node].holding_cost) - float(self.stockpoints[upstream_node].holding_cost)
                echelon_holding_cost[node] = max(1e-5, echelon_cost)

        lead_time = {}
        for node in serial_order:
            upstream_nodes = list(self.stockpoints[node].upstream_lead_times.keys())
            if len(upstream_nodes) == 0:
                lead_time[node] = 0
            elif len(upstream_nodes) == 1:
                upstream = upstream_nodes[0]
                lead_time[node] = int(self.stockpoints[node].upstream_lead_times[upstream]) + 1
            else:
                raise ValueError(
                    "The network has to be serial to use basestock_newsvendor()."
                )

        stockout_cost = float(self.stockpoints[end_node].backorder_cost_external)

        heuristic_levels = newsvendor_heuristic(
            num_nodes=len(serial_order),
            node_order_in_system=serial_order,
            echelon_holding_cost=echelon_holding_cost,
            lead_time=lead_time,
            stockout_cost=stockout_cost,
            demand_mean=demand_mean,
            demand_standard_deviation=demand_sd,
        )

        self.BSL_p.fill(0.0)
        for node, level in heuristic_levels.items():
            self.BSL_p[int(node)] = float(level)

        return self.BSL_p.copy()

    def _demand_moments(self, sp):
        """Return (mean, sd) of per-step demand for a stockpoint."""
        if sp.demand_data:
            mean = float(sp.base_forecast)
            return mean, mean ** 0.5

        if self.zinb_enabled_p[int(sp.node_id)]:
            mean = float(self.zinb_mean_p[int(sp.node_id)])
            var = float(self.zinb_var_p[int(sp.node_id)])
            return mean, var ** 0.5

        lo = int(sp.external_low)
        hi = int(sp.external_high)
        if hi > lo:
            mean = 0.5 * (lo + hi)
            rate_var = ((hi - lo + 1) ** 2 - 1) / 12.0
        else:
            mean = float(sp.external_value)
            rate_var = 0.0

        var = (mean + rate_var) if sp.poisson_demand else rate_var
        return mean, var ** 0.5

    def get_expected_backorders(self, s, lambda_rate):
        """Calculate expected backorders E[(D-s)^+] for Poisson demand D ~ Poisson(lambda_rate)."""
        if lambda_rate == 0:
            return 0.0
        return lambda_rate * (1 - poisson.cdf(s - 1, lambda_rate)) - s * (1 - poisson.cdf(s, lambda_rate))

    def DA_heuristic(self):
        """DA (Decomposition-Aggregation) base-stock levels for divergent networks,"""
        N = self.num_nodes
        pred_sum = sum(len(self.stockpoints[i].upstream_lead_times) for i in range(N))

        if pred_sum != N - 1:
            raise ValueError("The network sum of predecessors must be N - 1 for divergent networks. The DA-heuristic is only available for divergent networks.")

        for i in range(N):
            if len(self.stockpoints[i].upstream_lead_times) > 1:
                raise ValueError("No stockpoint can have more than one predecessor in a divergent network. The DA-heuristic is only available for divergent networks.")

        demand_nodes = [i for i in range(N) if self.stockpoints[i].external_demand or self.stockpoints[i].demand_data]

        total_expected_backorders = {i: 0.0 for i in range(N)}

        for d_node in demand_nodes:
            nodes_in_series = [d_node]
            node = d_node
            while True:
                ups = list(self.stockpoints[node].upstream_lead_times.keys())
                if not ups:
                    break
                parent = ups[0]
                nodes_in_series.append(parent)
                node = parent
            nodes_in_series = list(reversed(nodes_in_series))

            while (
                len(nodes_in_series) >= 2
                and float(self.stockpoints[nodes_in_series[0]].holding_cost) == 0.0
                and float(self.stockpoints[nodes_in_series[0]].backorder_cost_external) == 0.0
                and float(self.stockpoints[nodes_in_series[0]].backorder_cost_internal) == 0.0
            ):
                nodes_in_series = nodes_in_series[1:]

            if len(nodes_in_series) < 2:
                if len(nodes_in_series) == 1:
                    single = nodes_in_series[0]
                    sup_lts = list(self.stockpoints[single].upstream_lead_times.values())
                    lt_single = (int(sup_lts[0]) + 1) if sup_lts else 0
                    demand_mean_s, _ = self._demand_moments(self.stockpoints[d_node])
                    if lt_single > 0 and demand_mean_s > 0:
                        rate = demand_mean_s * lt_single
                        h_s = max(1e-5, float(self.stockpoints[single].holding_cost))
                        b_s = float(self.stockpoints[single].backorder_cost_external)
                        cr = b_s / (b_s + h_s)
                        bs_single = float(poisson.ppf(cr, rate))
                        total_expected_backorders[single] += self.get_expected_backorders(bs_single, rate)
                continue

            echelon_holding_cost = {}
            lead_time = {}
            for i, n in enumerate(nodes_in_series):
                if i == 0:
                    echelon_holding_cost[n] = max(1e-5, float(self.stockpoints[n].holding_cost))
                    sup_lts = list(self.stockpoints[n].upstream_lead_times.values())
                    lead_time[n] = (int(sup_lts[0]) + 1) if sup_lts else 0
                else:
                    upstream = nodes_in_series[i - 1]
                    echelon_holding_cost[n] = max(
                        1e-5,
                        float(self.stockpoints[n].holding_cost) - float(self.stockpoints[upstream].holding_cost),
                    )
                    lead_time[n] = int(self.stockpoints[n].upstream_lead_times[upstream]) + 1

            demand_mean, demand_sd = self._demand_moments(self.stockpoints[d_node])
            stockout_cost = self.stockpoints[d_node].backorder_cost_external

            base_stock_level = newsvendor_heuristic(
                num_nodes=len(nodes_in_series),
                node_order_in_system=nodes_in_series,
                echelon_holding_cost=echelon_holding_cost,
                lead_time=lead_time,
                stockout_cost=stockout_cost,
                demand_mean=demand_mean,
                demand_standard_deviation=demand_sd,
            )

            for idx, node in enumerate(nodes_in_series):
                l_rate = demand_mean * lead_time[node]
                if idx < len(nodes_in_series) - 1:
                    successor = nodes_in_series[idx + 1]
                    s_diw = max(0.0, float(base_stock_level[node]) - float(base_stock_level[successor]))
                else:
                    s_diw = float(base_stock_level[node])
                total_expected_backorders[node] += self.get_expected_backorders(s_diw, l_rate)

        aggregated_base_stock_levels = {}

        def get_downstream_lambda(node_id):
            total_lambda = 0.0
            visited = set()
            queue = [node_id]
            while queue:
                curr = queue.pop(0)
                visited.add(curr)
                sp_curr = self.stockpoints[curr]
                if sp_curr.external_demand or sp_curr.demand_data:
                    mean, _ = self._demand_moments(sp_curr)
                    total_lambda += mean
                for child in sp_curr.downstream_lead_times.keys():
                    if child not in visited:
                        queue.append(child)
            return total_lambda

        for i in range(N):
            target_eb = total_expected_backorders[i]
            total_downstream_lambda = get_downstream_lambda(i)

            if len(self.stockpoints[i].upstream_lead_times) > 0:
                parent = list(self.stockpoints[i].upstream_lead_times.keys())[0]
                L_i = int(self.stockpoints[i].upstream_lead_times[parent]) + 1
            else:
                L_i = 0

            D_i_rate = total_downstream_lambda * L_i

            s_i = 0
            if D_i_rate > 0:
                while self.get_expected_backorders(s_i, D_i_rate) > target_eb:
                    s_i += 1
            else:
                s_i = 0

            aggregated_base_stock_levels[i] = s_i

        for i in range(N):
            sp = self.stockpoints[i]
            has_own_demand = bool(sp.external_demand) or bool(sp.demand_data)
            is_intermediate = len(sp.downstream_lead_times) > 0
            if has_own_demand and is_intermediate:
                own_mean, _ = self._demand_moments(sp)
                if len(sp.upstream_lead_times) > 0:
                    par = list(sp.upstream_lead_times.keys())[0]
                    L_i = int(sp.upstream_lead_times[par]) + 1
                else:
                    L_i = 0
                aggregated_base_stock_levels[i] += own_mean * L_i

        return aggregated_base_stock_levels

    def get_newsvendor_action(self, normalize=True):
        """Build an action vector from the newsvendor base-stock policy (serial networks only)."""
        if np.all(self.BSL_p == 0.0):
            self.basestock_newsvendor()

        inbound_pipeline = np.sum(self.IT_p_u_t, axis=(1, 2))
        pending_orders = np.sum(self.O_p_u, axis=1)
        internal_backorders_owed_TO_others = np.sum(self.BOI_p_d, axis=1)
        internal_backorders_owed_BY_others = np.sum(self.BOI_p_d, axis=0)

        self.IP_p = (self.I_p_end
                     + inbound_pipeline
                     + pending_orders
                     + internal_backorders_owed_BY_others
                     - self.BOE_p
                     - internal_backorders_owed_TO_others)

        serial_order = self._get_serial_node_order()
        echelon_IP_p = np.zeros_like(self.IP_p)
        cumulative_ip = 0.0
        for node in reversed(serial_order):
            cumulative_ip += self.IP_p[node]
            echelon_IP_p[node] = cumulative_ip

        if self.action_type == "continuous":
            action = np.zeros(len(self.valid_action_edges), dtype=np.float32)
            for idx, (p, _u) in enumerate(self.valid_action_edges):
                gap = float(self.BSL_p[p] - echelon_IP_p[p])
                cap = float(self.max_order_quantity_edge[idx])
                qty = min(max(0.0, gap), cap)
                if normalize:
                    action[idx] = (2.0 * (qty / cap)) - 1.0
                else:
                    action[idx] = qty
        else:
            action = np.zeros(len(self.valid_action_edges), dtype=np.int32)
            for idx, (p, _u) in enumerate(self.valid_action_edges):
                gap = float(self.BSL_p[p] - echelon_IP_p[p])
                qty = max(0.0, gap)
                bins = self.action_bins[idx]
                best_idx = min(range(len(bins)), key=lambda i: abs(bins[i] - qty))
                action[idx] = int(best_idx)

        return action

    def get_DA_action(self):
        """Build an action vector from the DA base-stock policy (divergent networks)."""
        if np.all(self.BSL_p == 0.0):
            da_levels = self.DA_heuristic()
            for node, level in da_levels.items():
                self.BSL_p[int(node)] = float(level)

        inbound_pipeline = np.sum(self.IT_p_u_t, axis=(1, 2))
        pending_orders = np.sum(self.O_p_u, axis=1)
        internal_backorders_owed_TO_others = np.sum(self.BOI_p_d, axis=1)
        internal_backorders_owed_BY_others = np.sum(self.BOI_p_d, axis=0)

        self.IP_p = (self.I_p_end
                     + inbound_pipeline
                     + pending_orders
                     + internal_backorders_owed_BY_others
                     - self.BOE_p
                     - internal_backorders_owed_TO_others)

        def _ceil_to_moq_grid(gap: float, moq: float, r: float) -> float:
            if gap <= 0.0:
                return 0.0
            if gap <= moq:
                return moq
            return moq + math.ceil((gap - moq) / r) * r

        if self.action_type == "continuous":
            action = np.zeros(len(self.valid_action_edges), dtype=np.float32)
            for idx, (p, _u) in enumerate(self.valid_action_edges):
                gap = float(self.BSL_p[p] - self.IP_p[p])
                cap = float(self.max_order_quantity_edge[idx])
                moq = float(self.moq_edge[idx])
                r = float(self.rounding_edge[idx])
                qty = min(_ceil_to_moq_grid(gap, moq, r), cap)
                action[idx] = (2.0 * (qty / cap)) - 1.0
        else:
            action = np.zeros(len(self.valid_action_edges), dtype=np.int32)
            for idx, (p, _u) in enumerate(self.valid_action_edges):
                gap = float(self.BSL_p[p] - self.IP_p[p])
                sp = self.stockpoints[p]
                moq = float(sp.MOQ)
                r = float(sp.rounding_value) if sp.rounding_value > 0 else 1.0
                qty = _ceil_to_moq_grid(gap, moq, r)
                bins = self.action_bins[idx]
                best_idx = next((i for i, b in enumerate(bins) if b >= qty), len(bins) - 1)
                action[idx] = int(best_idx)

        return action

    def get_base_forecast_action(self):
        """Order-up-to base_forecast per node (raw gap = base_forecast - IP)."""
        for sp in self.stockpoints:
            if not (sp.external_demand or sp.demand_data):
                continue
            if sp.base_forecast <= 0:
                raise ValueError(
                    f"get_base_forecast_action() requires base_forecast>0 on every "
                    f"external-demand node; node {sp.node_id} has "
                    f"base_forecast={sp.base_forecast}."
                )

        inbound_pipeline = np.sum(self.IT_p_u_t, axis=(1, 2))
        pending_orders = np.sum(self.O_p_u, axis=1)
        internal_backorders_owed_TO_others = np.sum(self.BOI_p_d, axis=1)
        internal_backorders_owed_BY_others = np.sum(self.BOI_p_d, axis=0)

        self.IP_p = (self.I_p_end
                     + inbound_pipeline
                     + pending_orders
                     + internal_backorders_owed_BY_others
                     - self.BOE_p
                     - internal_backorders_owed_TO_others)

        if self.action_type == "continuous":
            action = np.zeros(len(self.valid_action_edges), dtype=np.float32)
            for idx, (p, _u) in enumerate(self.valid_action_edges):
                gap = float(self.stockpoints[p].base_forecast - self.IP_p[p])
                cap = float(self.max_order_quantity_edge[idx])
                qty = min(max(0.0, gap), cap)
                action[idx] = (2.0 * (qty / cap)) - 1.0
        else:
            action = np.zeros(len(self.valid_action_edges), dtype=np.int32)
            for idx, (p, _u) in enumerate(self.valid_action_edges):
                gap = float(self.stockpoints[p].base_forecast - self.IP_p[p])
                qty = max(0.0, gap)
                bins = self.action_bins[idx]
                best_idx = min(range(len(bins)), key=lambda i: abs(bins[i] - qty))
                action[idx] = int(best_idx)

        return action

    def _decode_action(self, action):
        """Dispatch to continuous or discrete decoder."""
        if self.action_type == "continuous":
            return self._decode_action_continuous(action)
        return self._decode_action_discrete(action)

    def _decode_action_continuous(self, action):
        """Map continuous actions in [-1, 1] to an order matrix with integer quantities."""
        action_arr = np.asarray(action, dtype=np.float32)
        num_edges = len(self.valid_action_edges)

        if action_arr.shape == (self.num_nodes, self.num_nodes):
            flat = np.zeros(num_edges, dtype=np.float32)
            for idx, (p, u) in enumerate(self.valid_action_edges):
                flat[idx] = float(action_arr[p, u])
            quantities = self._snap_to_moq(np.clip(np.rint(flat), 0.0, self.max_order_quantity_edge))
            masked = np.zeros((self.num_nodes, self.num_nodes), dtype=np.float32)
            for idx, (p, u) in enumerate(self.valid_action_edges):
                masked[p, u] = float(quantities[idx])
            return masked

        if action_arr.shape != (num_edges,):
            raise ValueError(
                f"Expected action shape {(num_edges,)} (or legacy {(self.num_nodes, self.num_nodes)}), got {action_arr.shape}."
            )

        clipped = np.clip(action_arr, -1.0, 1.0)
        scaled = 0.5 * (clipped + 1.0) * self.max_order_quantity_edge
        quantities = self._snap_to_moq(scaled)

        matrix = np.zeros((self.num_nodes, self.num_nodes), dtype=np.float32)
        for idx, (p, u) in enumerate(self.valid_action_edges):
            matrix[p, u] = float(quantities[idx])
        return self._cap_to_capacity(matrix)

    def _snap_to_moq(self, scaled):
        snapped = np.ceil(scaled / self.rounding_edge) * self.rounding_edge
        below_moq = scaled < self.moq_edge
        bump = (~below_moq) & (self.moq_edge > 0)
        snapped = np.where(below_moq, 0.0, snapped)
        snapped = np.where(bump, np.maximum(snapped, self.start_q_edge), snapped)
        snapped = np.minimum(snapped, self.max_order_quantity_edge)
        return snapped

    def _decode_action_discrete(self, action):
        """Map MultiDiscrete bin indices to an order matrix with valid integer quantities."""
        action_arr = np.asarray(action, dtype=np.int32)
        num_edges = len(self.valid_action_edges)

        if action_arr.shape != (num_edges,):
            raise ValueError(
                f"Expected discrete action shape {(num_edges,)}, got {action_arr.shape}."
            )

        matrix = np.zeros((self.num_nodes, self.num_nodes), dtype=np.float32)
        for idx, (p, u) in enumerate(self.valid_action_edges):
            bin_idx = max(0, min(int(action_arr[idx]), len(self.action_bins[idx]) - 1))
            matrix[p, u] = float(self.action_bins[idx][bin_idx])
        return self._cap_to_capacity(matrix)

    def _apply_action(self, action):
        self.O_p_u = self._decode_action(action)

    def _receive_shipments(self):
        self.I_p += np.sum(self.IT_p_u_t[:, :, 0], axis=1)

        capped = self.inventory_cap_p > 0
        if np.any(capped):
            self.I_p = np.where(capped, np.minimum(self.I_p, self.inventory_cap_p), self.I_p)

        self.IT_p_u_t = np.roll(self.IT_p_u_t, -1, axis=2)
        self.IT_p_u_t[:, :, -1] = 0

    def _get_reward(self):
        holding_cost = sum(self.h_p[p] * self.I_p[p] for p in range(1, self.num_nodes))
        back_order_cost = sum(
            self.b_ext_p[p] * self.BOE_p[p]
            + self.b_int_p[p] * sum(self.BOI_p_d[p, d] for d in self.d[p, :] if d != -1)
            for p in range(1, self.num_nodes)
        )
        total_cost = holding_cost + back_order_cost
        return -total_cost, total_cost, holding_cost, back_order_cost

    def _handle_external_demand(self):
        self._step_total_demand = 0.0
        self._step_fulfilled_demand = 0.0
        self._step_demand_per_node = np.zeros(self.num_nodes, dtype=np.float32)
        self._step_fulfilled_per_node = np.zeros(self.num_nodes, dtype=np.float32)

        for p in range(self.num_nodes):
            if not (self.stockpoints[p].external_demand or self.stockpoints[p].demand_data):
                self.I_p_end[p] = self.I_p[p].copy()
                continue

            amount = self.q_p[p]
            self._step_total_demand += amount
            self._step_demand_per_node[p] = float(amount)

            if amount <= self.I_p[p]:
                self._step_fulfilled_demand += amount
                self._step_fulfilled_per_node[p] = float(amount)
                self.I_p[p] -= amount
            else:
                available = self.I_p[p]
                self._step_fulfilled_demand += available
                self._step_fulfilled_per_node[p] = float(available)
                self.BOE_p[p] += (amount - available)
                self.I_p[p] = 0

            self.I_p_end[p] = self.I_p[p].copy()

    def _backorders_and_internal(self):

        for p in range(self.num_nodes):
            successors = [d for d in self.d[p, :] if d != -1]

            inv_map = {
                i: float(self.I_p[i] - self.BOI_p_d[p, i])
                for i in successors
            }
            successors.sort(key=lambda i: inv_map[i])

            demands_external = [(True, self.BOE_p[p])]
            for is_backorder, amount in demands_external:
                if amount <= self.I_p[p]:
                    self.I_p[p] -= amount
                    if is_backorder:
                        self.BOE_p[p] = 0
                else:
                    available = self.I_p[p]
                    if is_backorder:
                        self.BOE_p[p] -= available
                    self.I_p[p] = 0

            for d in successors:
                if d == -1:
                    continue

                demands = [(True, self.BOI_p_d[p, d]), (False, self.O_p_u[d, p])]

                for is_backorder, amount in demands:
                    if amount <= 0:
                        continue

                    lead_time = int(self.lambda_u_p[d, p])
                    if lead_time < 1:
                        raise ValueError(
                            f"Lead time from {p} to {d} must be >= 1 (got {lead_time})."
                        )
                    transit_idx = lead_time - 1

                    cap_limit = amount
                    it_cap = float(self.in_transit_cap_p[d])
                    if it_cap > 0:
                        current_pipeline = float(np.sum(self.IT_p_u_t[d, :, :]))
                        headroom = max(0.0, it_cap - current_pipeline)
                        cap_limit = min(amount, headroom)

                    ship = min(cap_limit, self.I_p[p])
                    self.IT_p_u_t[d, p, transit_idx] += ship
                    self.I_p[p] -= ship
                    unfulfilled = amount - ship
                    if is_backorder:
                        self.BOI_p_d[p, d] = unfulfilled
                    else:
                        self.BOI_p_d[p, d] += unfulfilled

    def step(self, action):
        self.I_p = self.I_p_end.copy()
        self._receive_shipments()
        self.I_p_begin = self.I_p.copy()

        self._backorders_and_internal()

        self._apply_action(action)

        self.q_p = self._generate_demand()
        self._handle_external_demand()

        self.t += 1

        observation = self._get_obs()
        reward, total_cost, holding_cost, backorder_cost = self._get_reward()
        if self.t <= self.warmup_steps:
            reward = 0.0
        terminated = False
        truncated = self.t == self.episode_length
        info = self._get_info()

        info["total_cost"] = float(total_cost)
        info["holding_cost"] = float(holding_cost)
        info["backorder_cost"] = float(backorder_cost)
        info["mean_inventory_end"] = float(np.mean(self.I_p_end[1:]))
        info["mean_in_transit"] = float(np.mean(self.IT_p_u_t[1:]))
        info["mean_external_backorders"] = float(np.mean(self.BOE_p[1:]))
        info["mean_internal_backorders"] = float(np.mean(self.BOI_p_d[1:, 1:]))
        info["mean_order_quantity"] = float(np.mean(self.O_p_u[1:]))
        info["inventory_end_per_node"] = self.I_p_end[1:].copy()
        info["order_quantity_per_node"] = self.O_p_u[1:, :].sum(axis=1).astype(np.float32)
        info["demand_per_node"] = self._step_demand_per_node[1:].copy()
        info["fulfilled_per_node"] = self._step_fulfilled_per_node[1:].copy()

        if getattr(self, "_step_total_demand", 0.0) > 0:
            info["fill_rate"] = float(self._step_fulfilled_demand / self._step_total_demand)
        else:
            info["fill_rate"] = 1.0

        return observation, float(reward), terminated, truncated, info

    def render(self):
        self.print_attributes()

    def visualize_inventory_network(self, *, figsize=(11, 7), save_path=None, show=True):
        """Visualize the configured inventory network graph."""
        plot_network_graph(self.network, figsize=figsize, save_path=save_path, show=show)

    def print_attributes(self):
        """Print a structured environment snapshot for debugging and sanity checks."""

        def _section(title):
            print("\n" + "=" * 90)
            print(f"{title:^90}")
            print("=" * 90)

        def _print_array(name, arr):
            print(f"\n{name} | shape={arr.shape} | dtype={arr.dtype}")
            print(arr)

        _section("MULTI-ECHELON INVENTORY ENVIRONMENT")
        print(f"Time step                 : {int(self.t)}")
        print(f"Number of stock points    : {self.num_nodes}")
        print(f"Stock point IDs           : {self.p}")
        print(f"Valid action edges        : {len(self.valid_action_edges)}")
        print(f"Action type               : {self.action_type}")
        print(f"Action space              : {self.action_space}")
        print(f"Observation space         : {self.observation_space}")

        _section("NODE-LEVEL SUMMARY")
        header = (
            f"{'Idx':>3}  {'NodeID':>6}  {'h':>8}  {'b_ext':>8}  {'b_int':>8}  {'I_begin':>10}  "
            f"{'I_end':>10}  {'IP':>10}  {'BSL':>10}  {'BOE':>10}"
        )
        print(header)
        print("-" * len(header))
        for i, node_id in enumerate(self.p):
            print(
                f"{i:>3}  {node_id:>6}  {self.h_p[i]:>8.2f}  {self.b_ext_p[i]:>8.2f}  {self.b_int_p[i]:>8.2f}  "
                f"{self.I_p_begin[i]:>10.2f}  {self.I_p_end[i]:>10.2f}  {self.IP_p[i]:>10.2f}  "
                f"{self.BSL_p[i]:>10.2f}  {self.BOE_p[i]:>10.2f}"
            )

        _section("NETWORK STRUCTURE")
        for p_idx, node_id in enumerate(self.p):
            upstream = [int(u) for u in self.u[p_idx, :] if u != -1]
            downstream = [int(d) for d in self.d[p_idx, :] if d != -1]
            print(f"Node {node_id:>3} | upstream={upstream} | downstream={downstream}")

        with np.printoptions(precision=3, suppress=True):
            _section("CORE MATRICES")
            _print_array("u (upstream index matrix)", self.u)
            _print_array("d (downstream index matrix)", self.d)
            _print_array("lambda_u_p (lead times)", self.lambda_u_p)
            _print_array("O_p_u (orders)", self.O_p_u)

            _section("STATE TENSORS")
            _print_array("BOI_p_d (internal backorders)", self.BOI_p_d)
            _print_array("IT_p_u_t (in-transit pipeline)", self.IT_p_u_t)

            _section("STATE VECTORS")
            _print_array("I_p_begin", self.I_p_begin)
            _print_array("I_p_end", self.I_p_end)
            _print_array("I_p (working inventory)", self.I_p)
            _print_array("q_p (external demand)", self.q_p)
            _print_array("BOE_p (external backorders)", self.BOE_p)
            _print_array("h_p (holding costs)", self.h_p)
            _print_array("b_ext_p (external backorder costs)", self.b_ext_p)
            _print_array("b_int_p (internal backorder costs)", self.b_int_p)

        _section("END SNAPSHOT")
