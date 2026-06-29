"""
Heuristic world-model utilities for the BEEA-inspired UAV-ON wrapper.

The BEEA thesis separates language/semantic reasoning from world-model reasoning
and lets them communicate through Dynamic Communication Slots (DCS). BEEA's
world model is intended to predict future latent states. For the first runnable
UAV-ON v1, we keep the same *interface role* but use lightweight, deterministic
heuristics instead of a trained RSSM/world model.

This file therefore provides two pieces:

1. `CommunicationSlots`: small bounded buffers that represent semantic-to-world
   and world-to-semantic messages.
2. `FuturePredictor`: a heuristic future estimator that assigns each candidate a
   coverage bonus, revisit risk placeholder, safety risk, and uncertainty.

The purpose is not to claim learned world-model performance. The purpose is to
make the BEEA-style data flow explicit now, so a trained UAV-ON world model can
replace these heuristics later without changing the wrapper/scorer interface.
"""

from typing import Dict, Iterable, List, Optional

import numpy as np

from .types import FutureEstimate, UAVCandidate, UAVONState, ViewFeature


class CommunicationSlots:
    """
    Bounded message buffers for BEEA-style dynamic communication slots.

    Args:
        max_messages: Maximum number of recent messages to keep in each direction.
            Older messages are dropped when the limit is exceeded.

    Attributes:
        semantic_to_world: Messages from semantic/language grounding to the world
            model side. This corresponds to BEEA's language-to-world slot idea
            (`C_L2W`).
        world_to_semantic: Messages from world/spatial prediction back to semantic
            reasoning. This corresponds to BEEA's world-to-language slot idea
            (`C_W2L`).

    In v1 the messages are plain numpy vectors. Later, these can become learned
    embeddings produced by the MLLM/visual encoder and the trained world model.
    """

    def __init__(self, max_messages: int = 64):
        if max_messages <= 0:
            raise ValueError("max_messages must be positive")

        self.max_messages = int(max_messages)
        self.semantic_to_world: List[np.ndarray] = []
        self.world_to_semantic: List[np.ndarray] = []

    def push_semantic(self, vector: np.ndarray) -> None:
        """
        Store one semantic-to-world message.

        Args:
            vector: Numeric message vector produced by semantic/visual grounding.
                It is converted to float32 before storage.

        Returns:
            None. The internal `semantic_to_world` buffer is updated in place.
        """
        self.semantic_to_world.append(np.asarray(vector, dtype=np.float32))

        # Keep only the newest messages so long runs do not grow memory forever.
        self.semantic_to_world = self.semantic_to_world[-self.max_messages :]

    def push_world(self, vector: np.ndarray) -> None:
        """
        Store one world-to-semantic message.

        Args:
            vector: Numeric message vector produced by world/future reasoning. It
                is converted to float32 before storage.

        Returns:
            None. The internal `world_to_semantic` buffer is updated in place.
        """
        self.world_to_semantic.append(np.asarray(vector, dtype=np.float32))

        # Keep only the newest messages so the slot behaves like a bounded memory.
        self.world_to_semantic = self.world_to_semantic[-self.max_messages :]

    def latest_semantic(self) -> Optional[np.ndarray]:
        """
        Return the newest semantic-to-world message.

        Returns:
            The latest semantic message, or None if no semantic messages exist.
        """
        if not self.semantic_to_world:
            return None
        return self.semantic_to_world[-1]

    def latest_world(self) -> Optional[np.ndarray]:
        """
        Return the newest world-to-semantic message.

        Returns:
            The latest world message, or None if no world messages exist.
        """
        if not self.world_to_semantic:
            return None
        return self.world_to_semantic[-1]

    def summary(self) -> Dict[str, int]:
        """
        Summarize how many messages are stored in each communication direction.

        Returns:
            Dictionary with counts for `semantic_to_world` and
            `world_to_semantic`. This is intended for compact debug logging.
        """
        return {
            "semantic_to_world": len(self.semantic_to_world),
            "world_to_semantic": len(self.world_to_semantic),
        }


class FuturePredictor:
    """
    Heuristic placeholder for BEEA's perceptual-context world model (PC-WM).

    Args:
        rotation_coverage_bonus: Coverage bonus assigned to rotation actions.
            Rotations reveal new camera views without translating the UAV.
        movement_coverage_bonus: Base coverage bonus assigned to movement actions.
        high_obstacle_uncertainty: Additional uncertainty when the candidate's
            source view has a large obstacle ratio.

    The output is a dictionary of `FutureEstimate` objects keyed by candidate id.
    A later trained world model can keep this same `predict(...)` signature and
    replace the heuristic internals with learned rollouts.
    """

    def __init__(
        self,
        rotation_coverage_bonus: float = 0.2,
        movement_coverage_bonus: float = 0.1,
        high_obstacle_uncertainty: float = 0.25,
    ):
        self.rotation_coverage_bonus = float(rotation_coverage_bonus)
        self.movement_coverage_bonus = float(movement_coverage_bonus)
        self.high_obstacle_uncertainty = float(high_obstacle_uncertainty)

    def predict(
        self,
        state: UAVONState,
        candidates: Iterable[UAVCandidate],
        features: Dict[str, ViewFeature],
    ) -> Dict[str, FutureEstimate]:
        """
        Estimate short-horizon future quantities for each candidate action.

        Args:
            state: Current UAV state. In v1 this is mainly used to access recent
                actions for a simple revisit/oscillation risk estimate.
            candidates: Candidate actions after safety masking. Each candidate's
                `safety_allowed`, `source_view`, and `action` affect the estimate.
            features: Per-view visual/depth features. Source-view obstacle ratios
                and depth statistics are used as uncertainty hints.

        Returns:
            Dictionary mapping `candidate.candidate_id` to `FutureEstimate`.
            Each estimate contains:
            - `coverage_bonus`: heuristic value for discovering useful new views,
            - `revisit_risk`: simple penalty for repeating recent motion patterns,
            - `safety_risk`: 1.0 for masked candidates, otherwise depth-based risk,
            - `uncertainty`: heuristic confidence gap for this prediction.
        """
        estimates: Dict[str, FutureEstimate] = {}

        for candidate in candidates:
            coverage = self._coverage_bonus(candidate)
            safety_risk = self._safety_risk(candidate, features)
            revisit_risk = self._revisit_risk(state, candidate)
            uncertainty = self._uncertainty(candidate, features)

            estimates[candidate.candidate_id] = FutureEstimate(
                candidate_id=candidate.candidate_id,
                coverage_bonus=coverage,
                revisit_risk=revisit_risk,
                safety_risk=safety_risk,
                uncertainty=uncertainty,
                notes="heuristic_v1",
            )

        return estimates

    def _coverage_bonus(self, candidate: UAVCandidate) -> float:
        """
        Estimate how much new information a candidate may reveal.

        Args:
            candidate: Candidate action to evaluate.

        Returns:
            A non-negative scalar coverage bonus. Rotations receive a slightly
            higher default bonus because they expose new visual directions while
            staying spatially safe. Stop receives zero coverage bonus.
        """
        if candidate.action in ("rotl", "rotr"):
            return self.rotation_coverage_bonus
        if candidate.action in ("forward", "left", "right", "ascend", "descend"):
            return self.movement_coverage_bonus
        return 0.0

    def _safety_risk(self, candidate: UAVCandidate, features: Dict[str, ViewFeature]) -> float:
        """
        Estimate future safety risk for a candidate.

        Args:
            candidate: Candidate action, including safety-mask result.
            features: Per-view feature dictionary used for source-view obstacle
                hints.

        Returns:
            Risk in `[0, 1]`. Masked candidates receive 1.0. Otherwise the risk is
            a depth/obstacle heuristic from the candidate's source view.
        """
        if not candidate.safety_allowed:
            return 1.0

        view_feature = features.get(candidate.source_view) if candidate.source_view else None
        if view_feature is None:
            return 0.0

        # Obstacle ratio is already normalized to [0, 1] by VisualFeatureExtractor.
        # Use it directly as a soft future safety risk for movement candidates.
        return float(np.clip(view_feature.obstacle_ratio, 0.0, 1.0))

    def _revisit_risk(self, state: UAVONState, candidate: UAVCandidate) -> float:
        """
        Estimate whether a candidate repeats a recent motion pattern.

        Args:
            state: Current UAV state containing `previous_actions`.
            candidate: Candidate action to evaluate.

        Returns:
            A small risk scalar. v1 uses only recent action repetition; graph-based
            revisit penalties are handled separately in `graph_memory.py`.
        """
        if candidate.is_stop or not state.previous_actions:
            return 0.0

        recent_actions = state.previous_actions[-3:]
        if recent_actions and all(action == candidate.action for action in recent_actions):
            return 0.5
        if len(recent_actions) >= 2 and recent_actions[-1] == candidate.action:
            return 0.2
        return 0.0

    def _uncertainty(self, candidate: UAVCandidate, features: Dict[str, ViewFeature]) -> float:
        """
        Estimate prediction uncertainty for a candidate.

        Args:
            candidate: Candidate action to evaluate.
            features: Per-view feature dictionary.

        Returns:
            A heuristic uncertainty scalar. Actions without a source view are more
            uncertain because they lack direct visual evidence. Views with many
            close obstacles also increase uncertainty.
        """
        if candidate.source_view is None:
            return 0.5

        view_feature = features.get(candidate.source_view)
        if view_feature is None:
            return 0.5

        uncertainty = 0.25
        if view_feature.obstacle_ratio > 0.35:
            uncertainty += self.high_obstacle_uncertainty
        if view_feature.depth_mean is None:
            uncertainty += 0.1
        return float(uncertainty)
