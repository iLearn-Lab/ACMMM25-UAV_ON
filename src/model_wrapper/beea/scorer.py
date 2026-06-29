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
            if not candidate.safety_allowed: reasons.extend(candidate.safety_reasons)
            if graph_summary.frontier_bonus > 0: reasons.append("frontier")
            if graph_summary.revisit_penalty > 0: reasons.append("revisit_penalty")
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
        # return the largest score.
        # If all movement candidates are unsafe, a rotation should naturally survive
        return scores[0]
    
    def _visual_score(self, candidate: UAVCandidate, features: Dict[str, ViewFeature]) -> float:
        if candidate.source_view is None: return 0.0
        return float(features.get(candidate.source_view, ViewFeature(candidate.source_view)).target_similarity)
    
    def _stop_score(self, candidate: UAVCandidate, max_visual: float) -> float:
        if not candidate.is_stop: return 0.0
        if max_visual >= self.stop_threshold: return 2,0 + max_visual
        return self.stop_bias
    