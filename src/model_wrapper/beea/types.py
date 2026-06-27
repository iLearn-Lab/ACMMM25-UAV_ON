from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


VIEW_ORDER = ("front", "left", "right", "down")

ACTION_SPACE = ("stop", "forward", "left", "right", "ascend", "descend", "rotl", "rotr")

# Movement actions that directly correspond to one visual observation direction.
ACTION_TO_VIEW = {
    "forward": "front",
    "left": "left",
    "right": "right",
    "descend": "down",
}


@dataclass
class UAVONState:
    """
    Snapshot of one UAV-ON episode at one decision step.

    This class gathers target language, four-view RGB-D observations, 
    current/start pose, trajectory history, and movement statistics into a single object 
    """

    episode_index: int  # Index of this episode inside the current evaluation batch.
    episode_id: str  # Dataset-provided episode identifier used for logging/debugging.
    step: int  # Current navigation step count for this episode.
    target_name: str  # Target object/category name from the dataset.
    target_size: str  # Target size label such as small/mid/big.
    target_description: str  # Natural-language target description used for semantic grounding.
    rgb_views: Dict[str, Any]  # RGB observations keyed by view name: front/left/right/down.
    depth_views: Dict[str, Any]  # Depth observations keyed by view name: front/left/right/down.
    current_position: np.ndarray  # Current UAV xyz position in AirSim/world coordinates.
    current_yaw: float  # Current UAV yaw angle **in degrees**
    start_position: np.ndarray  # Episode start xyz position used for bounds and distance checks.
    start_yaw: float  # Episode start yaw angle in degrees.
    previous_positions: List[np.ndarray]  # Historical UAV positions before/current step.
    previous_yaws: List[float]  # Historical yaw angles before/current step.
    previous_actions: List[str]  # Previously executed primitive actions.
    move_distance: float  # Total path distance traveled so far.
    avg_heading_change: float  # Average heading/yaw change accumulated so far.

    @property
    def target_text(self) -> str:
        """Return one compact text query combining target name, size, and description."""
        return "{} {} {}".format(
            self.target_name or "",
            self.target_size or "",
            self.target_description or "",
        ).strip()


@dataclass
class ViewFeature:
    """
    Per-view visual summary extracted from one RGB-D camera.

    BEEA uses visual tokens from panoramic/object features. In UAV-ON, each of
    the four UAV cameras is summarized as a `ViewFeature`. The fields support both
    lightweight heuristic features and optional learned/CLIP embeddings without
    forcing the rest of the policy to know which feature mode produced them.
    """

    view_name: str  # Camera/view name, normally one of VIEW_ORDER.
    embedding: Optional[np.ndarray] = None  # Optional learned/CLIP feature vector for this view.
    caption: Optional[str] = None  # Optional caption or semantic summary for this view.
    target_similarity: float = 0.0  # Similarity/confidence that this view contains the target.
    brightness: float = 0.0  # Mean image brightness used by simple visual heuristics.
    contrast: float = 0.0  # Image contrast/standard deviation used by simple visual heuristics.
    depth_min: Optional[float] = None  # Minimum valid depth value observed in this view.
    depth_mean: Optional[float] = None  # Mean valid depth value observed in this view.
    depth_max: Optional[float] = None  # Maximum valid depth value observed in this view.
    obstacle_ratio: float = 0.0  # Fraction of pixels considered too close/blocked.


@dataclass
class UAVCandidate:
    """
    One candidate primitive action considered by the UAV policy.

    This class represents synthetic candidates built from the
    primitive UAV action space. It carries the action value, predicted next pose,
    source view, and safety-mask metadata needed before final action selection.
    """

    candidate_id: str  # Stable id for joining scores, futures, and debug records.
    action: str  # Primitive action name from ACTION_SPACE.
    value: float  # Step distance or rotation magnitude associated with the action.
    predicted_position: Optional[np.ndarray]  # Estimated next xyz position after this action.
    predicted_yaw: Optional[float]  # Estimated next yaw after this action.
    source_view: Optional[str]  # View most relevant to this action, if any.
    is_stop: bool = False  # True when this candidate represents stopping.
    safety_allowed: bool = True  # False when safety checks mask this candidate out.
    safety_reasons: List[str] = field(default_factory=list)  # Human-readable safety/debug reasons.


@dataclass
class GraphNode:
    """
    Quantized topological memory node for continuous UAV navigation.

    The original BEEA graph memory stores visited and frontier viewpoints in an
    MP3D graph. This UAV-ON version quantizes continuous AirSim positions/yaws
    into nodes so the agent can detect revisits, remember promising areas, keep
    frontier candidates, and attach semantic/world-model messages over time.
    """

    node_id: str  # Quantized id derived from position/yaw bins.
    position: np.ndarray  # Representative xyz position for this node.
    yaw: float  # Representative yaw angle for this node.
    step_first_seen: int  # First step at which this node was created/observed.
    step_last_seen: int  # Most recent step at which this node was observed/updated.
    visit_count: int = 0  # Number of times the UAV has visited this node.
    best_visual_score: float = 0.0  # Best target-related visual score observed near this node.
    last_action: Optional[str] = None  # Last action associated with entering/updating this node.
    status: str = "frontier"  # Node state: visited, frontier, or blocked.
    # a "field" in python creates a new member instance for each object
    semantic_messages: List[np.ndarray] = field(default_factory=list)  # semantic messages.
    world_messages: List[np.ndarray] = field(default_factory=list)  # world-state messages.


@dataclass
class GraphSummary:
    """
    Compact graph-memory features used by scoring and debugging.

    Instead of exposing the full graph to every policy component, this summary
    provides the current node identity, graph size, frontier/blocked counts, and
    local exploration scores. 
    """

    current_node_id: str  # Node id corresponding to the current UAV pose.
    num_nodes: int  # Total number of nodes stored in memory.
    num_frontiers: int  # Number of remembered frontier nodes.
    num_blocked: int  # Number of nodes/actions marked blocked or unsafe.
    visit_count: int  # Visit count for the current node.
    frontier_bonus: float  # Exploration bonus for moving toward less-visited/frontier areas.
    revisit_penalty: float  # Penalty for loops or repeated visits.
    nearby_best_visual_score: float  # Best target evidence observed in nearby graph memory.


@dataclass
class FutureEstimate:
    """
    Heuristic estimate of a candidate's short-horizon future outcome.

    BEEA's PC-WM predicts latent future dynamics. This first UAV-ON version keeps
    the same role but uses explicit heuristic quantities: expected coverage gain,
    revisit risk, safety risk, and uncertainty. A future learned world model can
    replace these fields without changing the scorer interface.
    """

    candidate_id: str  # Candidate id this estimate belongs to.
    coverage_bonus: float = 0.0  # Predicted benefit for exploring new/open space.
    revisit_risk: float = 0.0  # Predicted chance this action causes a loop/revisit.
    safety_risk: float = 0.0  # Predicted chance this action is unsafe or collision-prone.
    uncertainty: float = 0.0  # Confidence gap/uncertainty in this heuristic prediction.
    notes: str = "heuristic_v1"  # Short description of how the estimate was produced.


@dataclass
class CandidateScore:
    """
    Score breakdown for one candidate action.

    The scorer combines visual grounding, graph exploration, future prediction,
    safety, and stop confidence into a total score.
    """

    candidate: UAVCandidate  # Candidate action being scored.
    total: float  # Final scalar score used for action ranking.
    visual_score: float = 0.0  # Contribution from target/view similarity.
    graph_score: float = 0.0  # Contribution from graph frontier/revisit features.
    future_score: float = 0.0  # Contribution from future coverage/risk estimates.
    safety_score: float = 0.0  # Contribution or penalty from safety checks.
    stop_score: float = 0.0  # Extra contribution for stopping near a confident target.
    reasons: List[str] = field(default_factory=list)  # Human-readable explanation of score components.


@dataclass
class BEEADebugRecord:
    """
    Existing UAV-ON evaluation saves `prompt_info.txt` per episode. This record is
    designed to be converted into compact JSON/text for that pathway, so users can
    inspect selected actions, feature mode, graph memory, candidate scores, safety
    masks, and communication slots without changing the evaluator output format.
    """

    episode_id: str  # Dataset episode id for this decision step.
    step: int  # Navigation step number for this debug record.
    target: Dict[str, str]  # Target metadata such as name, size, and description.
    selected_action: str  # Action chosen by the policy.
    selected_value: float  # Step distance or rotation value chosen with the action.
    feature_mode: str  # Visual feature mode used, e.g. simple/clip/caption.
    graph: Dict[str, Any]  # Compact graph summary and memory statistics.
    candidates: List[Dict[str, Any]]  # Per-candidate score/safety/debug summaries.
    communication_slots: Dict[str, Any]  # DCS-like semantic/world message summaries.
