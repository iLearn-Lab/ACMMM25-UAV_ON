"""
Online graph memory for the BEEA-inspired UAV-ON wrapper.

Original BEEA runs in Matterport3D-style environments where navigable viewpoints
and graph edges are available from the simulator. UAV-ON is different: the UAV
moves through continuous AirSim coordinates with primitive actions such as
`forward`, `left`, `ascend`, and `rotl`. There is no prebuilt graph to load.

This module constructs a lightweight topological memory online during each
episode. It quantizes continuous UAV poses into discrete node ids, marks the
current node as visited, stores predicted candidate destinations as frontier or
blocked nodes, and exposes compact graph features to the candidate scorer.

The graph is not a full SLAM/occupancy map. It is a policy memory that helps the
agent answer questions such as:

- Have I visited this area before?
- Which candidate moves toward unexplored frontier?
- Which candidate returns to a recent loop?
- Where did I last see strong target-like visual evidence?
- Which candidate was marked unsafe by safety masking?
"""

from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from .types import CandidateScore, GraphNode, GraphSummary, UAVCandidate, UAVONState, ViewFeature


class UAVGraphMemory:
    """
    Continuous-UAV analogue of BEEA's GraphMap.

    Args:
        xy_radius: Quantization size for x/y coordinates. Positions whose x/y
            values fall into the same `xy_radius` bin share the same graph node.
        z_radius: Quantization size for altitude/z coordinates. AirSim uses
            negative z for higher altitude, but quantization works the same way.
        yaw_bin: Quantization size for yaw in degrees. Similar positions facing
            very different directions can become different graph nodes.

    Attributes:
        nodes: Mapping from quantized node id to `GraphNode` memory record.
        current_node_id: Node id corresponding to the latest visited UAV pose.

    The memory lifecycle at each step should be:

    1. call `update_current(...)` for the actual current UAV pose,
    2. call `update_candidates(...)` for predicted candidate poses,
    3. call `features_for(...)` for each candidate before scoring,
    4. optionally call `apply_scores(...)` after scoring to preserve score hints.
    """

    def __init__(self, xy_radius: float = 5.0, z_radius: float = 2.0, yaw_bin: float = 15.0):
        if xy_radius <= 0.0:
            raise ValueError("xy_radius must be positive")
        if z_radius <= 0.0:
            raise ValueError("z_radius must be positive")
        if yaw_bin <= 0.0:
            raise ValueError("yaw_bin must be positive")

        self.xy_radius = float(xy_radius)
        self.z_radius = float(z_radius)
        self.yaw_bin = float(yaw_bin)
        self.nodes: Dict[str, GraphNode] = {}
        self.current_node_id: Optional[str] = None

    def node_id(self, position: np.ndarray, yaw: float) -> str:
        """
        Convert a continuous UAV pose into a discrete graph node id.

        Args:
            position: UAV xyz position in AirSim/world coordinates.
            yaw: UAV yaw angle in degrees.

        Returns:
            A stable string id such as `x2:y-1:z-3:yaw4`. The id represents a
            quantized pose cell, not an exact floating-point pose.
        """
        x, y, z = np.asarray(position, dtype=np.float32).tolist()

        # Quantization is what turns continuous AirSim motion into graph memory.
        # Nearby positions share a node, which prevents tiny pose noise from
        # creating a new memory entry at every step.
        return "x{}:y{}:z{}:yaw{}".format(
            int(round(x / self.xy_radius)),
            int(round(y / self.xy_radius)),
            int(round(z / self.z_radius)),
            int(round(float(yaw) / self.yaw_bin)),
        )

    def update_current(self, state: UAVONState, view_features: Dict[str, ViewFeature]) -> str:
        """
        Mark the current UAV pose as visited in graph memory.

        Args:
            state: Current UAV state produced by the observation adapter.
            view_features: Per-view visual features for the current RGB-D
                observation. The best target similarity is stored as visual memory
                on the current node.

        Returns:
            The node id corresponding to the current UAV pose.
        """
        node_id = self.node_id(state.current_position, state.current_yaw)
        best_visual = self._best_visual_score(view_features)
        node = self.nodes.get(node_id)

        # Create a node the first time the UAV enters this quantized pose cell.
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

        # A real current pose always overrides frontier/blocked state: the UAV is
        # physically here now, so this node is known to be visited.
        node.status = "visited"
        node.visit_count += 1
        node.step_last_seen = state.step
        node.best_visual_score = max(node.best_visual_score, best_visual)
        node.position = state.current_position.copy()
        node.yaw = state.current_yaw
        self.current_node_id = node_id
        return node_id

    def update_candidates(
        self,
        state: UAVONState,
        candidates: Iterable[UAVCandidate],
        view_features: Dict[str, ViewFeature],
    ) -> None:
        """
        Add predicted candidate destinations as frontier or blocked nodes.

        Args:
            state: Current UAV state. Used for step timestamps.
            candidates: Candidate actions with predicted next poses from
                `CandidateGenerator` and safety flags from the safety module.
            view_features: Per-view visual features. If a candidate corresponds to
                a camera direction, that view's target score is saved on the node.

        Returns:
            None. The internal `nodes` dictionary is updated in place.
        """
        for candidate in candidates:
            if candidate.predicted_position is None or candidate.predicted_yaw is None:
                continue

            node_id = self.node_id(candidate.predicted_position, candidate.predicted_yaw)
            node = self.nodes.get(node_id)
            view_score = self._candidate_view_score(candidate, view_features)
            candidate_status = "frontier" if candidate.safety_allowed else "blocked"

            # Candidate nodes are possible next states. If they are not the current
            # visited node, they represent unexplored frontier or unsafe/blocked
            # areas for future scoring.
            if node is None:
                node = GraphNode(
                    node_id=node_id,
                    position=candidate.predicted_position.copy(),
                    yaw=float(candidate.predicted_yaw),
                    step_first_seen=state.step,
                    step_last_seen=state.step,
                    visit_count=0,
                    best_visual_score=view_score,
                    last_action=candidate.action,
                    status=candidate_status,
                )
                self.nodes[node_id] = node
                continue

            # Existing nodes keep their first-seen step and accumulated visit count,
            # but their last-seen time and visual/action hints are refreshed.
            node.step_last_seen = state.step
            node.best_visual_score = max(node.best_visual_score, view_score)
            node.last_action = candidate.action

            # Never downgrade an actually visited node back to frontier/blocked.
            # For unvisited nodes, the latest safety result determines whether the
            # candidate destination is considered reachable frontier or blocked.
            if node.status != "visited":
                node.status = candidate_status

    def features_for(self, candidate: UAVCandidate, state: UAVONState) -> GraphSummary:
        """
        Build graph-memory features for one candidate action.

        Args:
            candidate: Candidate action whose predicted destination should be
                scored.
            state: Current UAV state, used to detect recently seen nodes.

        Returns:
            A `GraphSummary` containing compact counts and scalar features used by
            the candidate scorer: frontier bonus, revisit penalty, visit count,
            blocked/frontier totals, and best remembered visual evidence.
        """
        node_id = self._candidate_node_id(candidate)
        node = self.nodes.get(node_id) if node_id else None

        if candidate.is_stop:
            # Stop should be decided by target confidence, not punished as a revisit
            # just because it stays in the current node.
            visit_count = node.visit_count if node else 0
            frontier_bonus = 0.0
            revisit_penalty = 0.0
        else:
            visit_count = node.visit_count if node else 0
            status = node.status if node else "frontier"
            recently_seen = bool(node and state.step - int(node.step_last_seen) <= 3)

            # Prefer genuinely new frontier nodes, and penalize repeated visits.
            frontier_bonus = 1.0 if (status == "frontier" and visit_count == 0) else 0.0
            revisit_penalty = min(float(visit_count) * 0.5, 2.0)
            if recently_seen:
                revisit_penalty += 0.5

        num_frontiers, num_blocked = self._status_counts()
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
        """
        Preserve scorer feedback on the graph nodes touched by candidates.

        Args:
            scores: Candidate score records produced by the scorer. Each score
                contains the original candidate plus its visual score and safety
                status.

        Returns:
            None. Matching graph nodes are updated in place.

        This method is optional for v1 but useful: if a scorer later computes a
        stronger target evidence value than the raw view feature, graph memory can
        remember that evidence for future decisions.
        """
        for score in scores:
            candidate = score.candidate
            if candidate.predicted_position is None or candidate.predicted_yaw is None:
                continue

            node_id = self.node_id(candidate.predicted_position, candidate.predicted_yaw)
            node = self.nodes.get(node_id)
            if node is None:
                continue

            # Keep the best semantic/visual evidence ever associated with this node.
            node.best_visual_score = max(node.best_visual_score, score.visual_score)

            # Unsafe candidates mark unvisited destinations as blocked, but a node
            # that has actually been visited should remain visited.
            if not candidate.safety_allowed and node.status != "visited":
                node.status = "blocked"

    def _candidate_node_id(self, candidate: UAVCandidate) -> Optional[str]:
        """
        Return the predicted graph node id for a candidate.

        Args:
            candidate: Candidate action with optional predicted pose.

        Returns:
            The quantized node id for the candidate's predicted pose, the current
            node id for `stop`, or None if no pose information is available.
        """
        if candidate.predicted_position is not None and candidate.predicted_yaw is not None:
            return self.node_id(candidate.predicted_position, candidate.predicted_yaw)
        if candidate.is_stop:
            return self.current_node_id
        return None

    def _status_counts(self) -> Tuple[int, int]:
        """
        Count frontier and blocked nodes in memory.

        Returns:
            A tuple `(num_frontiers, num_blocked)`.
        """
        num_frontiers = sum(1 for item in self.nodes.values() if item.status == "frontier")
        num_blocked = sum(1 for item in self.nodes.values() if item.status == "blocked")
        return num_frontiers, num_blocked

    def _best_visual_score(self, view_features: Dict[str, ViewFeature]) -> float:
        """
        Return the best target-similarity score among current view features.

        Args:
            view_features: Mapping from view name to `ViewFeature`.

        Returns:
            Maximum `target_similarity`, or 0.0 when no view features are present.
        """
        return max([vf.target_similarity for vf in view_features.values()] or [0.0])

    def _candidate_view_score(self, candidate: UAVCandidate, view_features: Dict[str, ViewFeature]) -> float:
        """
        Return the visual score associated with a candidate's source view.

        Args:
            candidate: Candidate action, optionally linked to a source view such as
                front/left/right/down.
            view_features: Mapping from view name to `ViewFeature`.

        Returns:
            The source view's `target_similarity`, or 0.0 when the candidate has no
            source view or the view is missing.
        """
        if candidate.source_view and candidate.source_view in view_features:
            return view_features[candidate.source_view].target_similarity
        return 0.0
