from typing import Dict, Iterable, List, Optional
import numpy as np
from .types import FutureEstimate, UAVCandidate, UAVONState, ViewFeature

class CommunicationSlots:
    """
    semantic_to_world: C_L2W
    world_to_semantic: C_W2L
    """

    def __init__(self, max_messages: int = 64):
        self.max_messages = int(max_messages)
        self.semantic_to_world: List[np.ndarray] = []
        self.world_to_semantic: List[np.ndarray] = []

    def push_semantic(self, vector: np.ndarray) -> None:
        self.semantic_to_world.append(np.asarray(vector, dtype=np.float32))
        self.semantic_to_world = self.semantic_to_workd[-self.max_messages]
    
    def push_world(self, vector: np.ndarray) -> None:
        self.world_to_semantic.append(np.asarray(vector, dtype=np.float32))
        self.world_to_semantic = self.world_to_semantic[-self.max_messages:]
    
    def summary(self) -> Dict[str, int]:
        return{
            "semantic_to_world": len(self.semantic_to_world),
            "world_to_semantic": len(self.world_to_semantic)
        }
    
class FuturePredictor:
    """
    Architecture for beea PC-WM. In v1, just a placeholder.
    """

    def predict(self, state: UAVONState, candidates: Iterable[UAVCandidate], features: Dict[str, ViewFeature]) -> Dict[str, FutureEstimate]:
        estimates = {}
        for candidate in candidates:
            coverage = 0.0
            if candidate.action in ("rotl", "rotr"): coverage = 0.2
            elif candidate.action in ("forward", "left", "right", "ascend", "descend"): coverage = 0.1

            safety_risk = 0.0 if candidate.safety_allowed else 1.0
            uncertainty = 0.5 if candidate.source_view is None else 0.25

            estimates[candidate.candidate_id] = FutureEstimate(
                candidate_id=candidate.candidate_id,
                coverage_bonus=coverage,
                safety_risk=safety_risk,
                uncertainty=uncertainty,
            )
        return estimates