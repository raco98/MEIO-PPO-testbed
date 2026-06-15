from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass
class StockPoint:
    """Generic inventory node for any stock point in the network."""

    node_id: int
    name: str
    holding_cost: float
    backorder_cost_external: float
    backorder_cost_internal: float
    upstream_lead_times: dict[Any, int] = field(default_factory=dict)
    downstream_lead_times: dict[Any, int] = field(default_factory=dict)
    capacity: float = 1_000_000_000
    initial_inventory: float = 0.0
    external_demand: bool = False
    external_value: int = 0
    external_low: int = 0
    external_high: int = 0
    poisson_demand: bool = False
    demand_data: bool = False
    demand_data_path: str = ""
    MOQ: int = 0
    rounding_value: int = 1
    base_forecast: int = 0
    max_order_quantity: float = 0.0
    inventory_cap: float = 0.0
    in_transit_cap: float = 0.0
    demand_cap: float = 0.0
    zinb: Dict[str, Any] = field(default_factory=dict)
    zinb_path: str = ""
    zinb_key: str = ""
