"""
Candidate scoring for the BEEA-inspired UAV-ON wrapper.

BEEA scores navigation candidates by combining visual-language context, graph
state, and future/world-model information. In UAV-ON v1, the candidate set comes
from primitive UAV actions and the model is intentionally heuristic so the whole
AirSim evaluation path can run before training.

`CandidateScorer` combines the available v1 signals into one ranked list:

- target/view visual score from `ViewFeature`,
- frontier and revisit information from `UAVGraphMemory`,
- short-horizon heuristic estimates from `FuturePredictor`,
- safety-mask penalties from `SafetyMasker`,
- stop confidence from the best target-view score.

This module is the main place where the v1 policy preference is encoded. Later,
a trained policy head can replace this scorer while keeping the same input/output
shape.
"""

from typing import Dict, Iterable, List

from .graph_memory import UAVGraphMemory
from .types import CandidateScore, FutureEstimate, UAVCandidate, UAVONState, ViewFeature


class CandidateScorer:
    """
    Rank primitive UAV action candidates with interpretable score components.

    Args:
        stop_threshold: Minimum target-view confidence needed before `stop`
            receives a positive stop bonus. The default mirrors the CLIP-H baseline
            threshold used elsewhere in UAV-ON.
        visual_weight: Weight for target similarity in the candidate's source view.
        frontier_weight: Weight for graph frontier bonus.
        future_weight: Weight for heuristic future coverage bonus.
        revisit_weight: Weight for graph revisit penalty.
        unsafe_penalty: Large penalty applied to candidates masked unsafe.
        stop_bias: Default score contribution for `stop` before target confidence
            exceeds `stop_threshold`.

    Outputs:
        `score(...)` returns a descending list of `CandidateScore` objects.
        `select(...)` returns the first/best score from that list.
    """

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
        """
        Score and rank all candidate actions for the current decision step.

        Args:
            state: Current UAV state. Passed to graph memory so revisit/recentness
                features can be computed relative to the current step.
            candidates: Candidate actions after safety masking.
            features: Per-view visual features keyed by view name.
            graph: Online topological graph memory for this episode.
            futures: Future estimates keyed by candidate id.

        Returns:
            List of `CandidateScore` objects sorted from highest total score to
            lowest total score.
        """
        max_visual = self._max_visual_score(features)
        scores = []

        for candidate in candidates:
            graph_summary = graph.features_for(candidate, state)
            future = futures.get(candidate.candidate_id)

            # Keep each contribution separate so debug logs can explain decisions.
            visual = self._visual_score(candidate, features)
            graph_score = self.frontier_weight * graph_summary.frontier_bonus - self.revisit_weight * graph_summary.revisit_penalty
            future_score = self._future_score(future)
            safety_score = 0.0 if candidate.safety_allowed else -self.unsafe_penalty
            stop_score = self._stop_score(candidate, max_visual)

            total = self.visual_weight * visual + graph_score + future_score + safety_score + stop_score
            reasons = self._reasons(candidate, graph_summary.frontier_bonus, graph_summary.revisit_penalty, future)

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
        """
        Select the best-scoring candidate.

        Args:
            scores: Descending list returned by `score(...)`.

        Returns:
            The first/highest-scoring `CandidateScore`.

        Raises:
            ValueError: If `scores` is empty.
        """
        if not scores:
            raise ValueError("cannot select from an empty candidate score list")
        return scores[0]

    def _visual_score(self, candidate: UAVCandidate, features: Dict[str, ViewFeature]) -> float:
        """
        Return the target similarity associated with a candidate's source view.

        Args:
            candidate: Candidate action. Movement actions may point to front/left/
                right/down views; rotations and stop usually have no source view.
            features: Per-view feature dictionary.

        Returns:
            Source-view `target_similarity`, or 0.0 if no source view exists.
        """
        if candidate.source_view is None:
            return 0.0
        feature = features.get(candidate.source_view)
        if feature is None:
            return 0.0
        return float(feature.target_similarity)

    def _future_score(self, future: FutureEstimate) -> float:
        """
        Convert a future estimate into a scalar contribution.

        Args:
            future: Future estimate for a candidate, or None if unavailable.

        Returns:
            Weighted coverage minus safety/revisit/uncertainty penalties.
        """
        if future is None:
            return 0.0
        return self.future_weight * future.coverage_bonus - future.safety_risk - 0.5 * future.revisit_risk - 0.1 * future.uncertainty

    def _stop_score(self, candidate: UAVCandidate, max_visual: float) -> float:
        """
        Compute the stop-specific score contribution.

        Args:
            candidate: Candidate action being scored.
            max_visual: Best target similarity among all current camera views.

        Returns:
            0.0 for non-stop candidates. For stop, returns a positive bonus if the
            target confidence is high enough, otherwise `stop_bias`.
        """
        if not candidate.is_stop:
            return 0.0
        if max_visual >= self.stop_threshold:
            return 2.0 + max_visual
        return self.stop_bias

    def _max_visual_score(self, features: Dict[str, ViewFeature]) -> float:
        """
        Return the best target similarity among all views.

        Args:
            features: Per-view feature dictionary.

        Returns:
            Maximum `target_similarity`, or 0.0 when no features are present.
        """
        return max([vf.target_similarity for vf in features.values()] or [0.0])

    def _reasons(
        self,
        candidate: UAVCandidate,
        frontier_bonus: float,
        revisit_penalty: float,
        future: FutureEstimate,
    ) -> List[str]:
        """
        Build human-readable reason tags for debug logs.

        Args:
            candidate: Candidate action being scored.
            frontier_bonus: Graph frontier bonus used for this candidate.
            revisit_penalty: Graph revisit penalty used for this candidate.
            future: Optional future estimate used for this candidate.

        Returns:
            List of compact reason strings.
        """
        reasons = []
        if not candidate.safety_allowed:
            reasons.extend(candidate.safety_reasons)
        if frontier_bonus > 0.0:
            reasons.append("frontier")
        if revisit_penalty > 0.0:
            reasons.append("revisit_penalty")
        if future is not None and future.safety_risk > 0.0:
            reasons.append("future_safety_risk")
        if future is not None and future.revisit_risk > 0.0:
            reasons.append("future_revisit_risk")
        return reasons
