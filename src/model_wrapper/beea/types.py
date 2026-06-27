from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

VIEW_ORDER = ("front", "left", "right", "down")
ACTION_SPACE = ("stop", "forward", "left", "right", "ascend", "descend", "rotl", "rotr")
ACTION_TO_VIEW = {
    "forward": "front",
    "left": "left",
    "right": "right",
    "descend": "down",
}

@dataclass
class UAVONState:
    """
    defines all the states needed for uavon environments
    """
    episode_index: int
    episode_id: str
    step: int
    target_name: str
    target_size: str
    target_description: str
    rgb_views: Dict[str, Any]
    depth_views: Dict[str, Any]
    current_position: np.ndarray
    current_yaw: float
    start_position: np.ndarray
    start_yaw: float
    previous_positions: List[np.ndarray]
    previous_yaws: List[float]
    previous_actions: List[str]
    move_distance: float
    avg_heading_change: float # 

    @property
    def target_text(self) -> str:
        """
        combine target name, size and description to a whole text
        """
        return "{} {} {}".format(
            self.target_name or "",
            self.target_size or "",
            self.target_description or "",
        ).strip()
    
@dataclass
class ViewFeature:
    """
    """
    view_name: str
    embedding: Optional[np.ndarray] = None
    caption: Optional[str] = None
    target_similarity: float = 0.0
    brightness: float = 0.0
    contrast: float = 0.0
    depth_min: Optional[float] = None
    depth_mean: Optional[float] = None
    depth_max: Optional[float] = None
    obstacle_ratio: float = 0.0

@dataclass
class UAVCandidate:
    """
    """
    candidate_id: str
    action: str
    value: float
    predicted_position: Optional[np.ndarray]
    predicted_yaw: Optional[float]
    source_view: Optional[str]
    is_stop: bool = False
    safety_allowed: bool = True
    safety_reasons: List[str] = field(default_factory=list)

@dataclass
class GraphNode:
    node_id: str
    position: np.ndarray
    yaw: float
    step_first_seen: int
    step_last_seen: int
    visit_count: int = 0
    best_visual_score: float = 0.0
    last_action: Optional[str] = None
    status: str = "frontier" # visited, frontier, blocked
    semantic_messages: List[np.ndarray] = field(default_factory=list)
    world_messages: List[np.ndarray] = field(default_factory=list)

@dataclass
class GraphSummary:
    current_node_id: str
    num_nodes: int
    num_frontiers: int
    num_blocked: int
    visit_count: int
    frontier_bonus: float
    revisit_penalty: float
    nearby_best_visual_score: float

@dataclass
class FutureEstimate:
    candidate_id: str
    converage_bonus: float = 0.0
    revisit_risk: float = 0.0
    safety_risk: float = 0.0
    uncertainty: float = 0.0
    notes: str = "heuristic_v1"

@dataclass
class CandidateScore:
    candidate: UAVCandidate
    total: float
    visual_score: float = 0.0
    graph_score: float = 0.0
    future_score: float = 0.0
    safety_score: float = 0.0
    stop_score: float = 0.0
    reasons: List[str] = field(default_factory=list)

@dataclass
class BEEADebugRecord:
    episode_id: str
    step: int
    target: Dict[str, str]
    selected_action: str
    selected_value: float
    feature_mode: str
    graph: Dict[str, Any]
    candidates: List[Dict[str, Any]]
    communication_slots: Dict[str, Any]