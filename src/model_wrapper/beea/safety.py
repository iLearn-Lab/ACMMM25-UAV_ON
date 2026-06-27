from typing import Dict, Iterable, List
import numpy as np
from .types import UAVCandidate, UAVONState, ViewFeature


class SafetyMasker:
    def __init_(self, search_radius: float = 50.0, near_depth: float = 5.0):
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
                    candidate.safety_reasons.append("near_depth_hasard:{}".format(view_name))

            if candidate.action == "descend":
                down = features.get("down")
                if down is not None and down.depth_min is not None and down.depth_min <= self.near_depth:
                    candidate.safety_allowed = False
                    candidate.safety_reasons.append("downward_clearance_low")

            if candidate.action in ("rotl", "rotr", "stop"): candidate.safety_allowed = True
            output.append(candidate)
        return output
    
    def _out_of_bounds(self, state: UAVONState, position: np.ndarray) -> bool:
        dx = abs(float(position[0]) - float(state.start_position[0]))
        dy = abs(float(position[1]) - float(state.start_position[1]))
        return dx > self.search_radius or dy > self.search_radius 
            
