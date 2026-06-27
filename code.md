# BEEA-to-UAV-ON v1 code draft

This file is a **reviewable code draft**, not active runtime code. The first BEEA-to-UAV-ON implementation should be reviewed here before being split into real Python files.

## 1. Scope and non-goals

### Goal

Create a first-version UAV-ON wrapper that is faithful to the BEEA/EvoAgent architecture while respecting UAV-ON's existing AirSim evaluation loop.

The v1 design maps BEEA concepts as follows:

```text
BEEA EC-MLLM visual/language context  -> UAV four-view RGB-D feature records + target text
BEEA candidate tokens                 -> UAV primitive-action candidates
BEEA history tokens                   -> UAV pose/action/history memory
BEEA GraphMap                         -> quantized continuous UAV topological graph
BEEA PC-WM                            -> heuristic future predictor placeholder
BEEA DCS                              -> semantic/world communication slots
BEEA stop candidate                   -> explicit `stop` candidate in UAV action ranking
```

### Non-goals for v1

- Do **not** directly run `BEEA/tasks/agents/mp3d_agent.py` inside UAV-ON.
- Do **not** modify files under `BEEA/`; that tree is reference-only.
- Do **not** require Matterport3D, MP3D connectivity graphs, 36-view panoramas, EVA HDF5 features, object LMDBs, or Vicuna/NaviLLM checkpoints for the first structural version.
- Do **not** claim learned BEEA performance. The v1 policy is intentionally interpretable and heuristic so the UAV-ON wiring can be validated first.

### Notes from reading BEEA materials

- `WORKFLOW.md` was requested, but I found `WORKLOG.md` in this repository and used it as the UAV-ON workflow/runtime reference.
- `BEEA.pdf` could not be rendered through the normal PDF tool because `pdftoppm` is unavailable. I extracted readable PDF text streams with Python standard-library tooling. The thesis-level architecture is **Building Embodied EvoAgent**, consisting of:
  - **EC-MLLM**: embodied context-enhanced MLLM,
  - **PC-WM**: perceptual context-guided world model,
  - **DCS**: dynamic communication slots for bidirectional MLLM ↔ world-model communication.
- The checked-in BEEA code is closer to NaviLLM/MP3D VLN than UAV-ON runtime, so v1 adapts its roles rather than importing it directly.

## 2. Files to create later

When this draft is approved, split it into:

```text
src/model_wrapper/beea_uavon/
├── __init__.py
├── types.py
├── observation_adapter.py
├── candidates.py
├── graph_memory.py
├── visual_features.py
├── safety.py
├── world_model.py
├── scorer.py
├── debug.py
└── wrapper.py

src/eval_beea_uavon.py
src/model_wrapper/beea_uavon/train_dataset.py
src/model_wrapper/beea_uavon/train_policy.py
src/model_wrapper/beea_uavon/train_world_model.py
scripts/eval_beea_uavon.sh
scripts/train_beea_uavon_policy.sh
scripts/train_beea_uavon_world_model.sh
```

## 3. Files to modify later

- `src/common/param.py`: add optional BEEA-UAVON flags only when the package is implemented.
- `src/closeloop_util.py`: avoid changing in v1; route debug summaries through existing `prompt_info.txt`.
- Do not modify active AOA/CLIP-H wrappers for this v1 draft.

## 4. Proposed package tree

```text
beea_uavon/types.py               shared dataclasses
beea_uavon/observation_adapter.py UAV-ON episode history -> state
beea_uavon/candidates.py          primitive action candidates
beea_uavon/graph_memory.py        continuous topological graph memory
beea_uavon/visual_features.py     simple/clip/caption view features
beea_uavon/safety.py              depth/bounds/loop safety masking
beea_uavon/world_model.py         DCS + future predictor placeholder
beea_uavon/train_dataset.py       UAV-ON trajectory/demonstration dataset builders
beea_uavon/train_policy.py        supervised/DAgger-style policy finetuning entrypoint
beea_uavon/train_world_model.py   optional lightweight PC-WM/future module training
beea_uavon/scorer.py              interpretable candidate scorer
beea_uavon/debug.py               debug serialization
beea_uavon/wrapper.py             BaseModelWrapper-compatible entrypoint
```

## 5. Shared datatypes

Target file: `src/model_wrapper/beea_uavon/types.py`

```python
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
    avg_heading_change: float

    @property
    def target_text(self) -> str:
        return "{} {} {}".format(
            self.target_name or "",
            self.target_size or "",
            self.target_description or "",
        ).strip()


@dataclass
class ViewFeature:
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
    status: str = "frontier"  # visited/frontier/blocked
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
    coverage_bonus: float = 0.0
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
```

## 6. Observation adapter

Target file: `src/model_wrapper/beea_uavon/observation_adapter.py`

```python
import math
from typing import Any, Dict, List, Tuple

import airsim
import numpy as np

from .types import UAVONState, VIEW_ORDER


class ObservationAdapter:
    """Convert UAV-ON episode history into a BEEA-style state object."""

    def to_state(self, episode_index: int, episode_history: List[Dict[str, Any]]) -> UAVONState:
        latest = episode_history[-1]
        visual_src = self._latest_visual_source(episode_history)

        rgb_views = self._views_to_dict(visual_src.get("rgb", []))
        depth_views = self._views_to_dict(visual_src.get("depth", []))

        current_position, current_yaw = self._current_pose(latest)
        start_position = np.asarray(latest.get("start_position", current_position), dtype=np.float32)
        start_yaw = self._yaw_from_quaternion(latest.get("start_quaternionr"))
        previous_positions, previous_yaws = self._previous_poses(latest.get("pre_poses", []))

        return UAVONState(
            episode_index=episode_index,
            episode_id=str(latest.get("episode_id", episode_index)),
            step=int(latest.get("step", len(episode_history) - 1)),
            target_name=str(latest.get("object_name", "")),
            target_size=str(latest.get("object_size", "")),
            target_description=str(latest.get("description", "")),
            rgb_views=rgb_views,
            depth_views=depth_views,
            current_position=current_position,
            current_yaw=current_yaw,
            start_position=start_position,
            start_yaw=start_yaw,
            previous_positions=previous_positions,
            previous_yaws=previous_yaws,
            previous_actions=self._previous_actions(episode_history),
            move_distance=float(latest.get("move_distance", 0.0)),
            avg_heading_change=float(latest.get("avg_heading_changes", 0.0)),
        )

    def _latest_visual_source(self, episode_history: List[Dict[str, Any]]) -> Dict[str, Any]:
        for src in reversed(episode_history):
            if "rgb" in src and "depth" in src:
                return src
        return episode_history[-1]

    def _views_to_dict(self, values: List[Any]) -> Dict[str, Any]:
        output = {}
        for idx, name in enumerate(VIEW_ORDER):
            output[name] = values[idx] if idx < len(values) else None
        return output

    def _current_pose(self, observation: Dict[str, Any]) -> Tuple[np.ndarray, float]:
        state = observation.get("sensors", {}).get("state", {})
        position = np.asarray(state.get("position", observation.get("start_position", [0.0, 0.0, 0.0])), dtype=np.float32)
        yaw = self._yaw_from_quaternion(state.get("quaternionr", observation.get("start_quaternionr")))
        return position, yaw

    def _previous_poses(self, poses: List[Dict[str, Any]]) -> Tuple[List[np.ndarray], List[float]]:
        positions = []
        yaws = []
        for pose in poses:
            positions.append(np.asarray(pose.get("position", [0.0, 0.0, 0.0]), dtype=np.float32))
            yaws.append(self._yaw_from_quaternion(pose.get("quaternionr")))
        return positions, yaws

    def _previous_actions(self, episode_history: List[Dict[str, Any]]) -> List[str]:
        actions = []
        for item in episode_history:
            action = item.get("action")
            if action:
                actions.append(str(action))
        return actions

    def _yaw_from_quaternion(self, raw_quaternion) -> float:
        if raw_quaternion is None:
            return 0.0
        try:
            q = airsim.Quaternionr(
                x_val=raw_quaternion[0],
                y_val=raw_quaternion[1],
                z_val=raw_quaternion[2],
                w_val=raw_quaternion[3],
            )
            _pitch, _roll, yaw = airsim.to_eularian_angles(q)
            return float(math.degrees(yaw))
        except Exception:
            return 0.0
```

## 7. Candidate generator

Target file: `src/model_wrapper/beea_uavon/candidates.py`

```python
import math
from typing import List, Optional

import numpy as np

from .types import ACTION_SPACE, ACTION_TO_VIEW, UAVCandidate, UAVONState


class CandidateGenerator:
    """Generate BEEA-style candidates from UAV-ON primitive actions."""

    def __init__(self, xy_step: float, z_step: float, rotate_angle: float):
        self.xy_step = float(xy_step)
        self.z_step = float(z_step)
        self.rotate_angle = float(rotate_angle)

    def generate(self, state: UAVONState, fixed: bool) -> List[UAVCandidate]:
        candidates = []
        for action in ACTION_SPACE:
            value = self._value_for_action(action)
            position, yaw = self._predict_pose(state.current_position, state.current_yaw, action, value)
            candidates.append(
                UAVCandidate(
                    candidate_id="{}:{}:{:.2f}".format(state.step, action, value),
                    action=action,
                    value=value,
                    predicted_position=position,
                    predicted_yaw=yaw,
                    source_view=ACTION_TO_VIEW.get(action),
                    is_stop=(action == "stop"),
                )
            )
        return candidates

    def _value_for_action(self, action: str) -> float:
        if action in ("forward", "left", "right"):
            return self.xy_step
        if action in ("ascend", "descend"):
            return self.z_step
        if action in ("rotl", "rotr"):
            return self.rotate_angle
        return 0.0

    def _predict_pose(
        self,
        position: np.ndarray,
        yaw_deg: float,
        action: str,
        value: float,
    ) -> (Optional[np.ndarray], Optional[float]):
        pos = np.asarray(position, dtype=np.float32).copy()
        yaw = float(yaw_deg)
        yaw_rad = math.radians(yaw)

        if action == "forward":
            pos += np.asarray([math.cos(yaw_rad), math.sin(yaw_rad), 0.0], dtype=np.float32) * value
        elif action == "left":
            # Mirrors utils/env_utils_uav.py: left subtracts the yaw+90 unit vector.
            side = np.asarray([math.cos(math.radians(yaw + 90.0)), math.sin(math.radians(yaw + 90.0)), 0.0], dtype=np.float32)
            pos -= side * value
        elif action == "right":
            side = np.asarray([math.cos(math.radians(yaw + 90.0)), math.sin(math.radians(yaw + 90.0)), 0.0], dtype=np.float32)
            pos += side * value
        elif action == "ascend":
            pos += np.asarray([0.0, 0.0, -1.0], dtype=np.float32) * value
        elif action == "descend":
            pos += np.asarray([0.0, 0.0, 1.0], dtype=np.float32) * value
        elif action == "rotl":
            yaw = self._normalize_yaw(yaw - value)
        elif action == "rotr":
            yaw = self._normalize_yaw(yaw + value)
        elif action == "stop":
            pass
        return pos, yaw

    def _normalize_yaw(self, yaw: float) -> float:
        while yaw < -180.0:
            yaw += 360.0
        while yaw > 180.0:
            yaw -= 360.0
        return yaw
```

## 8. Graph and memory

Target file: `src/model_wrapper/beea_uavon/graph_memory.py`

```python
from typing import Dict, Iterable, List, Optional

import numpy as np

from .types import CandidateScore, GraphNode, GraphSummary, UAVCandidate, UAVONState, ViewFeature


class UAVGraphMemory:
    """Continuous-UAV analogue of BEEA GraphMap.

    BEEA stores MP3D viewpoints, shortest paths, and node embeddings. UAV-ON v1
    stores quantized continuous positions, visit/frontier status, and lightweight
    semantic/world messages.
    """

    def __init__(self, xy_radius: float = 5.0, z_radius: float = 2.0, yaw_bin: float = 15.0):
        self.xy_radius = float(xy_radius)
        self.z_radius = float(z_radius)
        self.yaw_bin = float(yaw_bin)
        self.nodes: Dict[str, GraphNode] = {}
        self.current_node_id: Optional[str] = None

    def node_id(self, position: np.ndarray, yaw: float) -> str:
        x, y, z = np.asarray(position, dtype=np.float32).tolist()
        return "x{}:y{}:z{}:yaw{}".format(
            int(round(x / self.xy_radius)),
            int(round(y / self.xy_radius)),
            int(round(z / self.z_radius)),
            int(round(float(yaw) / self.yaw_bin)),
        )

    def update_current(self, state: UAVONState, view_features: Dict[str, ViewFeature]) -> str:
        node_id = self.node_id(state.current_position, state.current_yaw)
        best_visual = max([vf.target_similarity for vf in view_features.values()] or [0.0])
        node = self.nodes.get(node_id)
        if node is None:
            node = GraphNode(
                node_id=node_id,
                position=state.current_position.copy(),
                yaw=state.current_yaw,
                step_first_seen=state.step,
                step_last_seen=state.step,
                visit_count=0,
                best_visual_score=best_visual,
                status="visited",
            )
            self.nodes[node_id] = node
        node.status = "visited"
        node.visit_count += 1
        node.step_last_seen = state.step
        node.best_visual_score = max(node.best_visual_score, best_visual)
        self.current_node_id = node_id
        return node_id

    def update_candidates(self, state: UAVONState, candidates: Iterable[UAVCandidate], view_features: Dict[str, ViewFeature]) -> None:
        for candidate in candidates:
            if candidate.predicted_position is None or candidate.predicted_yaw is None:
                continue
            node_id = self.node_id(candidate.predicted_position, candidate.predicted_yaw)
            node = self.nodes.get(node_id)
            view_score = 0.0
            if candidate.source_view and candidate.source_view in view_features:
                view_score = view_features[candidate.source_view].target_similarity
            if node is None:
                node = GraphNode(
                    node_id=node_id,
                    position=candidate.predicted_position.copy(),
                    yaw=candidate.predicted_yaw,
                    step_first_seen=state.step,
                    step_last_seen=state.step,
                    visit_count=0,
                    best_visual_score=view_score,
                    last_action=candidate.action,
                    status="frontier" if candidate.safety_allowed else "blocked",
                )
                self.nodes[node_id] = node
            else:
                node.step_last_seen = state.step
                node.best_visual_score = max(node.best_visual_score, view_score)
                node.last_action = candidate.action
                if node.status != "visited":
                    node.status = "frontier" if candidate.safety_allowed else "blocked"

    def features_for(self, candidate: UAVCandidate, state: UAVONState) -> GraphSummary:
        if candidate.predicted_position is not None and candidate.predicted_yaw is not None:
            node_id = self.node_id(candidate.predicted_position, candidate.predicted_yaw)
        else:
            node_id = self.current_node_id or "none"
        node = self.nodes.get(node_id)
        visit_count = node.visit_count if node else 0
        recently_seen = bool(node and state.step - node.step_last_seen <= 3)
        status = node.status if node else "frontier"

        frontier_bonus = 1.0 if status == "frontier" and visit_count == 0 else 0.0
        revisit_penalty = min(float(visit_count) * 0.5, 2.0)
        if recently_seen and not candidate.is_stop:
            revisit_penalty += 0.5

        num_frontiers = sum(1 for item in self.nodes.values() if item.status == "frontier")
        num_blocked = sum(1 for item in self.nodes.values() if item.status == "blocked")
        nearby_best = node.best_visual_score if node else 0.0
        return GraphSummary(
            current_node_id=self.current_node_id or "none",
            num_nodes=len(self.nodes),
            num_frontiers=num_frontiers,
            num_blocked=num_blocked,
            visit_count=visit_count,
            frontier_bonus=frontier_bonus,
            revisit_penalty=revisit_penalty,
            nearby_best_visual_score=nearby_best,
        )

    def apply_scores(self, scores: List[CandidateScore]) -> None:
        for score in scores:
            candidate = score.candidate
            if candidate.predicted_position is None or candidate.predicted_yaw is None:
                continue
            node_id = self.node_id(candidate.predicted_position, candidate.predicted_yaw)
            node = self.nodes.get(node_id)
            if node is not None:
                node.best_visual_score = max(node.best_visual_score, score.visual_score)
                if not candidate.safety_allowed and node.status != "visited":
                    node.status = "blocked"
```

## 9. Visual feature path

Target file: `src/model_wrapper/beea_uavon/visual_features.py`

```python
import io
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
from PIL import Image

from .types import UAVONState, VIEW_ORDER, ViewFeature


class VisualFeatureExtractor:
    """Extract four-view features for BEEA-UAVON.

    `simple` is the safe default. `clip` and `caption` are optional modes for later
    validation and should not be required for basic wiring tests.
    """

    def __init__(self, mode: str = "simple", device: Optional[str] = None):
        self.mode = mode
        self.device = device
        self._clip_model = None
        self._clip_processor = None

    def extract(self, state: UAVONState) -> Dict[str, ViewFeature]:
        features = {name: self._simple_view_feature(name, state.rgb_views.get(name), state.depth_views.get(name)) for name in VIEW_ORDER}
        if self.mode == "clip":
            self._attach_clip_scores(state, features)
        elif self.mode == "caption":
            self._attach_caption_scores(state, features)
        return features

    def _simple_view_feature(self, view_name: str, rgb: Any, depth: Any) -> ViewFeature:
        arr = self._rgb_array(rgb)
        brightness = float(arr.mean() / 255.0) if arr is not None else 0.0
        contrast = float(arr.std() / 255.0) if arr is not None else 0.0

        depth_arr = self._depth_meters(depth)
        if depth_arr is None:
            return ViewFeature(view_name=view_name, brightness=brightness, contrast=contrast)

        return ViewFeature(
            view_name=view_name,
            brightness=brightness,
            contrast=contrast,
            depth_min=float(np.min(depth_arr)),
            depth_mean=float(np.mean(depth_arr)),
            depth_max=float(np.max(depth_arr)),
            obstacle_ratio=float(np.mean(depth_arr <= 5.0)),
        )

    def _attach_clip_scores(self, state: UAVONState, features: Dict[str, ViewFeature]) -> None:
        # Optional path intentionally mirrors CLIP_H but avoids hardcoding cuda:0.
        import torch
        from transformers import CLIPModel, CLIPProcessor

        if self._clip_model is None:
            device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            self._clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch16").to(device)
            self._clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch16")
            self.device = device

        pil_images = []
        names = []
        for name in VIEW_ORDER:
            img = self._pil_image(state.rgb_views.get(name))
            if img is not None:
                pil_images.append(img)
                names.append(name)
        if not pil_images:
            return

        proc = self._clip_processor(text=[state.target_text], images=pil_images, return_tensors="pt", padding=True)
        proc = {key: value.to(self.device) for key, value in proc.items()}
        with torch.no_grad():
            outputs = self._clip_model(**proc)
            image = outputs.image_embeds / outputs.image_embeds.norm(dim=1, keepdim=True)
            text = outputs.text_embeds / outputs.text_embeds.norm(dim=1, keepdim=True)
            sims = (image @ text.T).squeeze(-1).detach().cpu().numpy()
        for name, score in zip(names, sims):
            features[name].target_similarity = float(score)
            features[name].embedding = np.asarray([float(score), features[name].brightness, features[name].contrast], dtype=np.float32)

    def _attach_caption_scores(self, state: UAVONState, features: Dict[str, ViewFeature]) -> None:
        # Optional future path. In real implementation, call Qwen_api_captions only
        # when explicitly enabled and credentials are present.
        for name in VIEW_ORDER:
            features[name].caption = "caption mode placeholder for {}".format(name)
            features[name].target_similarity = 0.0

    def _pil_image(self, value: Any) -> Optional[Image.Image]:
        if value is None:
            return None
        if isinstance(value, Image.Image):
            return value.convert("RGB")
        if isinstance(value, bytes):
            return Image.open(io.BytesIO(value)).convert("RGB")
        arr = np.asarray(value)
        if arr.ndim >= 2:
            return Image.fromarray(arr.astype(np.uint8)).convert("RGB")
        return None

    def _rgb_array(self, value: Any) -> Optional[np.ndarray]:
        image = self._pil_image(value)
        if image is None:
            return None
        return np.asarray(image.convert("RGB"), dtype=np.float32)

    def _depth_meters(self, value: Any) -> Optional[np.ndarray]:
        if value is None:
            return None
        arr = np.asarray(value, dtype=np.float32)
        if arr.size == 0:
            return None
        # Existing wrappers interpret uint8 depth as 0..100m.
        if arr.max() > 100.0:
            arr = arr / 255.0 * 100.0
        return arr
```

## 10. Safety masking

Target file: `src/model_wrapper/beea_uavon/safety.py`

```python
from typing import Dict, Iterable, List

import numpy as np

from .types import UAVCandidate, UAVONState, ViewFeature


class SafetyMasker:
    def __init__(self, search_radius: float = 50.0, near_depth: float = 5.0):
        self.search_radius = float(search_radius)
        self.near_depth = float(near_depth)

    def apply(self, state: UAVONState, candidates: Iterable[UAVCandidate], features: Dict[str, ViewFeature]) -> List[UAVCandidate]:
        output = []
        for candidate in candidates:
            candidate.safety_allowed = True
            candidate.safety_reasons = []

            if candidate.predicted_position is not None and candidate.action in ("forward", "left", "right"):
                if self._out_of_bounds(state, candidate.predicted_position):
                    candidate.safety_allowed = False
                    candidate.safety_reasons.append("outside_start_centered_search_box")

            if candidate.action in ("forward", "left", "right", "descend"):
                view_name = candidate.source_view
                vf = features.get(view_name) if view_name else None
                if vf is not None and vf.depth_min is not None and vf.depth_min <= self.near_depth:
                    candidate.safety_allowed = False
                    candidate.safety_reasons.append("near_depth_hazard:{}".format(view_name))

            if candidate.action == "descend":
                down = features.get("down")
                if down is not None and down.depth_min is not None and down.depth_min <= self.near_depth:
                    candidate.safety_allowed = False
                    candidate.safety_reasons.append("downward_clearance_low")

            # Rotation and stop remain available as recovery/termination candidates.
            if candidate.action in ("rotl", "rotr", "stop"):
                candidate.safety_allowed = True
            output.append(candidate)
        return output

    def _out_of_bounds(self, state: UAVONState, position: np.ndarray) -> bool:
        dx = abs(float(position[0]) - float(state.start_position[0]))
        dy = abs(float(position[1]) - float(state.start_position[1]))
        return dx > self.search_radius or dy > self.search_radius
```

## 11. Future/world-model placeholder

Target file: `src/model_wrapper/beea_uavon/world_model.py`

```python
from typing import Dict, Iterable, List, Optional

import numpy as np

from .types import FutureEstimate, UAVCandidate, UAVONState, ViewFeature


class CommunicationSlots:
    """V1 analogue of BEEA Dynamic Communication Slots.

    semantic_to_world corresponds to C_L2W.
    world_to_semantic corresponds to C_W2L.
    """

    def __init__(self, max_messages: int = 64):
        self.max_messages = int(max_messages)
        self.semantic_to_world: List[np.ndarray] = []
        self.world_to_semantic: List[np.ndarray] = []

    def push_semantic(self, vector: np.ndarray) -> None:
        self.semantic_to_world.append(np.asarray(vector, dtype=np.float32))
        self.semantic_to_world = self.semantic_to_world[-self.max_messages:]

    def push_world(self, vector: np.ndarray) -> None:
        self.world_to_semantic.append(np.asarray(vector, dtype=np.float32))
        self.world_to_semantic = self.world_to_semantic[-self.max_messages:]

    def summary(self) -> Dict[str, int]:
        return {
            "semantic_to_world": len(self.semantic_to_world),
            "world_to_semantic": len(self.world_to_semantic),
        }


class FuturePredictor:
    """Heuristic placeholder for BEEA PC-WM.

    Future v2 can replace this with RSSM-style latent dynamics or BEEA's learned
    future embedding prediction. V1 exposes the same architectural role.
    """

    def predict(self, state: UAVONState, candidates: Iterable[UAVCandidate], features: Dict[str, ViewFeature]) -> Dict[str, FutureEstimate]:
        estimates = {}
        for candidate in candidates:
            coverage = 0.0
            if candidate.action in ("rotl", "rotr"):
                coverage = 0.2
            elif candidate.action in ("forward", "left", "right", "ascend", "descend"):
                coverage = 0.1

            safety_risk = 0.0 if candidate.safety_allowed else 1.0
            uncertainty = 0.5 if candidate.source_view is None else 0.25
            estimates[candidate.candidate_id] = FutureEstimate(
                candidate_id=candidate.candidate_id,
                coverage_bonus=coverage,
                safety_risk=safety_risk,
                uncertainty=uncertainty,
            )
        return estimates
```

## 12. Candidate scorer

Target file: `src/model_wrapper/beea_uavon/scorer.py`

```python
from typing import Dict, Iterable, List, Tuple

from .graph_memory import UAVGraphMemory
from .types import CandidateScore, FutureEstimate, UAVCandidate, UAVONState, ViewFeature


class CandidateScorer:
    def __init__(
        self,
        stop_threshold: float = 0.24,
        visual_weight: float = 2.0,
        frontier_weight: float = 0.8,
        future_weight: float = 0.5,
        revisit_weight: float = 0.8,
        unsafe_penalty: float = 100.0,
        stop_bias: float = -0.5,
    ):
        self.stop_threshold = float(stop_threshold)
        self.visual_weight = float(visual_weight)
        self.frontier_weight = float(frontier_weight)
        self.future_weight = float(future_weight)
        self.revisit_weight = float(revisit_weight)
        self.unsafe_penalty = float(unsafe_penalty)
        self.stop_bias = float(stop_bias)

    def score(
        self,
        state: UAVONState,
        candidates: Iterable[UAVCandidate],
        features: Dict[str, ViewFeature],
        graph: UAVGraphMemory,
        futures: Dict[str, FutureEstimate],
    ) -> List[CandidateScore]:
        max_visual = max([vf.target_similarity for vf in features.values()] or [0.0])
        scores = []
        for candidate in candidates:
            graph_summary = graph.features_for(candidate, state)
            future = futures.get(candidate.candidate_id)

            visual = self._visual_score(candidate, features)
            graph_score = self.frontier_weight * graph_summary.frontier_bonus - self.revisit_weight * graph_summary.revisit_penalty
            future_score = 0.0
            if future is not None:
                future_score = self.future_weight * future.coverage_bonus - future.safety_risk
            safety_score = 0.0 if candidate.safety_allowed else -self.unsafe_penalty
            stop_score = self._stop_score(candidate, max_visual)

            total = self.visual_weight * visual + graph_score + future_score + safety_score + stop_score
            reasons = []
            if not candidate.safety_allowed:
                reasons.extend(candidate.safety_reasons)
            if graph_summary.frontier_bonus > 0:
                reasons.append("frontier")
            if graph_summary.revisit_penalty > 0:
                reasons.append("revisit_penalty")
            scores.append(
                CandidateScore(
                    candidate=candidate,
                    total=total,
                    visual_score=visual,
                    graph_score=graph_score,
                    future_score=future_score,
                    safety_score=safety_score,
                    stop_score=stop_score,
                    reasons=reasons,
                )
            )
        return sorted(scores, key=lambda item: item.total, reverse=True)

    def select(self, scores: List[CandidateScore]) -> CandidateScore:
        # If all movement candidates are unsafe, a rotation should naturally survive
        # because rotations are kept safe and movement candidates receive a large penalty.
        return scores[0]

    def _visual_score(self, candidate: UAVCandidate, features: Dict[str, ViewFeature]) -> float:
        if candidate.source_view is None:
            return 0.0
        return float(features.get(candidate.source_view, ViewFeature(candidate.source_view)).target_similarity)

    def _stop_score(self, candidate: UAVCandidate, max_visual: float) -> float:
        if not candidate.is_stop:
            return 0.0
        if max_visual >= self.stop_threshold:
            return 2.0 + max_visual
        return self.stop_bias
```

## 13. Debug/log output schema

Target file: `src/model_wrapper/beea_uavon/debug.py`

```python
import json
from typing import Dict, List

from .types import BEEADebugRecord, CandidateScore, UAVONState


def make_debug_record(state, selected, scores, graph, feature_mode, slots):
    return BEEADebugRecord(
        episode_id=state.episode_id,
        step=state.step,
        target={
            "name": state.target_name,
            "size": state.target_size,
            "description": state.target_description,
        },
        selected_action=selected.candidate.action,
        selected_value=selected.candidate.value,
        feature_mode=feature_mode,
        graph={
            "current_node_id": graph.current_node_id,
            "num_nodes": len(graph.nodes),
            "num_frontiers": sum(1 for node in graph.nodes.values() if node.status == "frontier"),
            "num_blocked": sum(1 for node in graph.nodes.values() if node.status == "blocked"),
        },
        communication_slots=slots.summary(),
        candidates=[score_to_dict(score) for score in scores],
    )


def score_to_dict(score: CandidateScore) -> Dict:
    c = score.candidate
    return {
        "action": c.action,
        "value": c.value,
        "score": round(score.total, 4),
        "visual_score": round(score.visual_score, 4),
        "graph_score": round(score.graph_score, 4),
        "future_score": round(score.future_score, 4),
        "safety_score": round(score.safety_score, 4),
        "stop_score": round(score.stop_score, 4),
        "safety_allowed": c.safety_allowed,
        "safety_reasons": list(c.safety_reasons),
        "reasons": list(score.reasons),
    }


def debug_record_to_prompt(record: BEEADebugRecord) -> str:
    return "[BEEA_UAVON_DEBUG]\n" + json.dumps(record.__dict__, ensure_ascii=False, default=str, indent=2)
```

## 14. Main wrapper

Target file: `src/model_wrapper/beea_uavon/wrapper.py`

```python
import numpy as np

from src.common.param import args
from model_wrapper.base_model import BaseModelWrapper

from .candidates import CandidateGenerator
from .debug import debug_record_to_prompt, make_debug_record
from .graph_memory import UAVGraphMemory
from .observation_adapter import ObservationAdapter
from .safety import SafetyMasker
from .scorer import CandidateScorer
from .visual_features import VisualFeatureExtractor
from .world_model import CommunicationSlots, FuturePredictor


class BEEAUAVON(BaseModelWrapper):
    """BEEA/EvoAgent-inspired UAV-ON wrapper.

    This class follows the existing ONAir wrapper contract:
      prepare_inputs(episodes, fixed) -> inputs, user_prompts
      run(inputs, fixed) -> actions, steps_size, dones
    """

    def __init__(self, fixed, batch_size):
        super().__init__()
        self.fixed = fixed
        self.batch_size = batch_size
        self.feature_mode = getattr(args, "beea_feature_mode", "simple")
        self.debug_enabled = bool(getattr(args, "beea_debug", True))
        self.adapter = ObservationAdapter()
        self.candidates = CandidateGenerator(args.xOy_step_size, args.z_step_size, args.rotateAngle)
        self.features = VisualFeatureExtractor(mode=self.feature_mode, device=self._device())
        self.safety = SafetyMasker(search_radius=float(getattr(args, "beea_search_radius", 50.0)))
        self.future = FuturePredictor()
        self.scorer = CandidateScorer(stop_threshold=float(getattr(args, "beea_stop_threshold", 0.24)))
        self.graphs = [UAVGraphMemory() for _ in range(batch_size)]
        self.slots = [CommunicationSlots() for _ in range(batch_size)]
        self.latest_debug_prompts = ["" for _ in range(batch_size)]

    def prepare_inputs(self, episodes, fixed=True):
        inputs = []
        user_prompts = []
        for i, episode_history in enumerate(episodes):
            state = self.adapter.to_state(i, episode_history)
            view_features = self.features.extract(state)
            candidates = self.candidates.generate(state, fixed)
            candidates = self.safety.apply(state, candidates, view_features)

            graph = self.graphs[i]
            graph.update_current(state, view_features)
            graph.update_candidates(state, candidates, view_features)

            futures = self.future.predict(state, candidates, view_features)
            inputs.append({
                "state": state,
                "view_features": view_features,
                "candidates": candidates,
                "graph": graph,
                "futures": futures,
                "slots": self.slots[i],
                "batch_index": i,
                "fixed": fixed,
            })
            user_prompts.append(self.latest_debug_prompts[i])
        return inputs, user_prompts

    def run(self, inputs, fixed=True):
        actions = []
        step_sizes = []
        dones = []
        for item in inputs:
            i = item["batch_index"]
            graph = item["graph"]
            slots = item["slots"]
            state = item["state"]
            scores = self.scorer.score(
                state=state,
                candidates=item["candidates"],
                features=item["view_features"],
                graph=graph,
                futures=item["futures"],
            )
            selected = self.scorer.select(scores)
            graph.apply_scores(scores)
            self._update_slots(slots, selected)

            action = selected.candidate.action
            value = selected.candidate.value
            done = action == "stop"
            actions.append(action)
            step_sizes.append(value if not fixed else 0)
            dones.append(done)

            record = make_debug_record(
                state=state,
                selected=selected,
                scores=scores,
                graph=graph,
                feature_mode=self.feature_mode,
                slots=slots,
            )
            self.latest_debug_prompts[i] = debug_record_to_prompt(record)
        return actions, step_sizes, dones

    def run_fixed(self, inputs):
        return self.run(inputs, fixed=True)

    def run_unfixed(self, inputs):
        return self.run(inputs, fixed=False)

    def _device(self):
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda:{}".format(args.gpu_id)
        except Exception:
            pass
        return "cpu"

    def _update_slots(self, slots, selected):
        # Small numeric message preserving the DCS role without learned RSSM.
        message = np.asarray([
            selected.total,
            selected.visual_score,
            selected.graph_score,
            selected.future_score,
            selected.safety_score,
        ], dtype=np.float32)
        slots.push_semantic(message)
        slots.push_world(message)
```

## 15. Eval wiring

Target file: `src/eval_beea_uavon.py`

```python
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import tqdm

sys.path.append(str(Path(str(os.getcwd())).resolve()))

from common.param import args
from env_uav import AirVLNENV
from model_wrapper.base_model import BaseModelWrapper
from model_wrapper.beea_uavon.wrapper import BEEAUAVON
from src.closeloop_util import BatchIterator, EvalBatchState, initialize_env_eval
from utils.logger import logger


def eval(modelWrapper: BaseModelWrapper, env: AirVLNENV, is_fixed, save_eval_path):
    with torch.no_grad():
        data = BatchIterator(env)
        data_len = len(data)
        pbar = tqdm.tqdm(total=data_len, desc="batch")
        cnt = 0
        while True:
            env_batch = env.next_minibatch(skip_scenes=[])
            if env_batch is None:
                break

            batch_state = EvalBatchState(batch_size=env.batch_size, env_batchs=env_batch, env=env, save_eval_path=save_eval_path)
            pbar.update(n=env.batch_size)

            inputs, user_prompts = modelWrapper.prepare_inputs(batch_state.episodes, is_fixed)
            cnt += env.batch_size
            for t in range(args.maxActions):
                logger.info("Step: {} \t Completed: {} / {}".format(t, cnt - batch_state.skips.count(False), data_len))
                start = time.time()
                actions, steps_size, dones = modelWrapper.run(inputs, is_fixed)
                print("get actions time:", time.time() - start)

                for i in range(env.batch_size):
                    if dones[i]:
                        batch_state.dones[i] = True
                for i, action in enumerate(actions):
                    print(action, ":", steps_size[i])

                env.makeActions(actions, steps_size, is_fixed)
                obs = env.get_obs()
                batch_state.update_from_env_output(obs, user_prompts, actions, steps_size, is_fixed)
                batch_state.update_metric()
                if batch_state.check_batch_termination(t):
                    break
                inputs, user_prompts = modelWrapper.prepare_inputs(batch_state.episodes, is_fixed)
        try:
            pbar.close()
        except Exception:
            pass


if __name__ == "__main__":
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    env = initialize_env_eval(dataset_path=args.dataset_path, save_path=args.eval_save_path)
    fixed = args.is_fixed
    save_eval_path = os.path.join(args.eval_save_path, args.name)
    if not os.path.exists(args.eval_save_path):
        os.makedirs(args.eval_save_path)

    modelWrapper = BEEAUAVON(fixed=fixed, batch_size=args.batchSize)
    eval(modelWrapper=modelWrapper, env=env, is_fixed=fixed, save_eval_path=save_eval_path)
    env.delete_VectorEnvUtil()
```

## 16. Shell wrapper draft

Target file: `scripts/eval_beea_uavon.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
source scripts/uavon_env.sh
root_dir=.

echo "$PWD"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$UAVON_PYTHON" -u "$root_dir/src/eval_beea_uavon.py" \
    --maxActions "${UAVON_MAX_ACTIONS:-150}" \
    --eval_save_path "$root_dir/beea_uavon_logs/scene" \
    --dataset_path "${UAVON_DATASET_PATH:-your/dataset/path}" \
    --is_fixed true \
    --gpu_id 0 \
    --batchSize "${UAVON_BATCH_SIZE:-1}" \
    --simulator_tool_port "${UAVON_SERVER_PORT_START:-30000}" \
    --beea_feature_mode simple \
    --beea_debug true
```

## 17. `src/common/param.py` additions for later

Add only when converting this draft to real modules:

```python
self.parser.add_argument("--beea_feature_mode", type=str, default="simple", choices=["simple", "clip", "caption"])
self.parser.add_argument("--beea_debug", type=str2bool, default=True)
self.parser.add_argument("--beea_stop_threshold", type=float, default=0.24)
self.parser.add_argument("--beea_search_radius", type=float, default=50.0)
```

## 18. Training strategy and scripts

### Do we need BEEA-style pretraining?

For this UAV-ON v1: **do not pretrain from scratch first**.

Use the BEEA repo only as a reference. The first practical path is:

1. Implement the BEEA-UAVON adapter and heuristic policy.
2. Collect or reuse UAV-ON trajectories/logs.
3. Finetune/train only the new UAV-ON modules on UAV-ON-formatted data:
   - candidate scorer/policy head,
   - optional visual feature projector,
   - optional lightweight future/world-model head.
4. Only consider large-scale pretraining later if there is enough UAV-specific trajectory data and the v1 adapter is already validated.

Reasoning:

- BEEA pretraining is built around MP3D/R2R/REVERIE/SOON/ScanQA/LLaVA data and discrete viewpoint graphs.
- UAV-ON uses AirSim, continuous poses, four RGB-D cameras, and primitive action candidates.
- Pretraining on BEEA directly would teach the wrong action/state abstraction unless we first build a UAV-ON-compatible dataset and adapter.
- Finetuning the new UAV-specific modules after v1 implementation is much cheaper and tests the right interface.

### Training data assumptions

Do not depend on files under `BEEA/`. Build UAV-ON training data from one or more of:

- completed UAV-ON evaluation logs under `logs/`, `unfixed_logs/`, `CLIP_logs/`, or future `beea_uavon_logs/`,
- oracle/pseudo-labels derived from dataset target positions and `getNextPosition()` candidate rollouts,
- human/demo trajectories if available later.

### Target file: `src/model_wrapper/beea_uavon/train_dataset.py`

```python
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional

import numpy as np


@dataclass
class TrainingExample:
    state_json: Dict
    candidate_json: List[Dict]
    target_action: str
    target_value: float
    target_stop: bool
    weight: float = 1.0


class UAVONTrajectoryDataset:
    """Build supervised examples from UAV-ON saved trajectory folders.

    This is intentionally independent of BEEA/ datasets. It consumes UAV-ON's
    own `log/trajectory.jsonl`, `prompt_info.txt`, and `object_description.json`
    folders produced by EvalBatchState.
    """

    def __init__(self, roots: List[str]):
        self.roots = [Path(root) for root in roots]
        self.examples = list(self._load_examples())

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]

    def _load_examples(self) -> Iterator[TrainingExample]:
        for root in self.roots:
            for traj_path in root.rglob("log/trajectory.jsonl"):
                yield from self._load_trajectory(traj_path)

    def _load_trajectory(self, traj_path: Path) -> Iterator[TrainingExample]:
        rows = []
        with traj_path.open("r") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
        for row in rows:
            action = row.get("action")
            if not action:
                continue
            yield TrainingExample(
                state_json=row,
                candidate_json=[],
                target_action=str(action),
                target_value=float(row.get("steps_size", 0.0) or 0.0),
                target_stop=(action == "stop"),
                weight=1.0,
            )
```

### Target file: `src/model_wrapper/beea_uavon/train_policy.py`

```python
import argparse


def main():
    parser = argparse.ArgumentParser(description="Finetune BEEA-UAVON policy/scorer on UAV-ON trajectories.")
    parser.add_argument("--train_roots", nargs="+", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--feature_mode", default="simple", choices=["simple", "clip", "caption"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()

    # V1 training target:
    # - load UAVONTrajectoryDataset,
    # - reconstruct adapter/candidate/graph features,
    # - train a small scorer/head to predict logged or oracle action,
    # - save only BEEA-UAVON weights/config under output_dir.
    # No BEEA/ code or checkpoints are modified.
    raise NotImplementedError("Draft only: implement after adapter files are materialized.")


if __name__ == "__main__":
    main()
```

### Target file: `src/model_wrapper/beea_uavon/train_world_model.py`

```python
import argparse


def main():
    parser = argparse.ArgumentParser(description="Train optional BEEA-UAVON future/world-model head.")
    parser.add_argument("--train_roots", nargs="+", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()

    # Optional v1.5 target:
    # - predict next-step view/semantic feature from current state + action,
    # - optimize L2/cosine loss over UAV-ON trajectory feature sequences,
    # - use uncertainty/rollout value in FuturePredictor.
    # This is not needed before v1 evaluation works.
    raise NotImplementedError("Draft only: implement after v1 policy path is stable.")


if __name__ == "__main__":
    main()
```

### Target shell drafts

```bash
# scripts/train_beea_uavon_policy.sh
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/uavon_env.sh
"$UAVON_PYTHON" -u src/model_wrapper/beea_uavon/train_policy.py \
  --train_roots "${UAVON_TRAIN_LOG_ROOT:-./logs}" \
  --output_dir "${UAVON_BEEA_POLICY_OUT:-./checkpoints/beea_uavon_policy}"
```

```bash
# scripts/train_beea_uavon_world_model.sh
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/uavon_env.sh
"$UAVON_PYTHON" -u src/model_wrapper/beea_uavon/train_world_model.py \
  --train_roots "${UAVON_TRAIN_LOG_ROOT:-./logs}" \
  --output_dir "${UAVON_BEEA_WM_OUT:-./checkpoints/beea_uavon_world_model}"
```

## 19. Verification commands

After this draft is implemented into real files later:

```bash
uv run python -m compileall src/model_wrapper/beea_uavon
uv run python - <<'PY'
from src.model_wrapper.beea_uavon.wrapper import BEEAUAVON
print(BEEAUAVON)
PY
```

For uv setup migration now:

```bash
uv sync
uv run python --version
uv run python -c "import airsim, torch, transformers, openai; print('ok')"
# Search active files for old environment-manager commands, removed dependency manifests,
# hardcoded old interpreter paths, and stale metric flags. This should return no matches.
# Keep the literal patterns outside this markdown file when running the check to avoid self-matches.
```

Optional future simulator run:

```bash
uv run python airsim_plugin/AirVLNSimulatorServerTool.py --port=30000 --root_path="/path/to/workspace"
CUDA_VISIBLE_DEVICES=0 uv run python -u ./src/eval_beea_uavon.py \
  --maxActions 150 \
  --eval_save_path ./beea_uavon_logs/scene \
  --dataset_path /path/to/dataset.json \
  --is_fixed true \
  --gpu_id 0 \
  --batchSize 1 \
  --simulator_tool_port 30000 \
  --beea_feature_mode simple \
  --beea_debug true
```

## 20. Deferred BEEA concepts

These should be implemented only after the adapter is real and smoke-tested:

- Direct `ModifiedLM` visual-token injection.
- Vicuna/NaviLLM checkpoint loading.
- EVA-CLIP online or cached feature extraction compatible with `image_feat_size=1024`.
- BEEA-style `Memory_vft` top-k tensor memory with cleaned CPU/GPU semantics.
- Learned PC-WM/RSSM and action-conditioned imagination.
- SoftDTW/future embedding loss on UAV-ON logged trajectories.
- Teacher policy from UAV-ON oracle distance or generated demonstrations.
