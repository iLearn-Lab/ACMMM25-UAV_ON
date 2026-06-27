import math
from typing import List, Optional

import numpy as np
from .types import ACTION_SPACE, ACTION_TO_VIEW, UAVCandidate, UAVONState

class CandidateGenerator:
    """
    Generate beea candidates from uavon primitive actions.
    """

    def __init__(self, xy_step: float, z_step: float, rotate_angle: float):
        self.xy_step = float(xy_step)
        self.z_step = float(z_step)
        self.rotate_angle = float(rotate_angle)

    def generate(self, state: UAVONState, fixed: bool) -> List[UAVCandidate]:
        candidates = []
        for action in ACTION_SPACE:
            value = self._value_for_action(action)
            position,yaw = self._predict_pose(state.current_position, state.current_yaw, action, value)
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
        if action in ("forward", "left", "right"): return self.xy_step
        if action in ("ascend", "descend"): return self.z_step
        if action in ("rotl", "rotr"): return self.rotate_angle
        return 0.0
    
    def _predict_pose(self, position: np.ndarray, yaw_deg: float, action: str, value: float) -> (Optional[np.ndarray], Optional[float]):
        pos = np.asarray(position, dtype=np.float32).copy()
        yaw = float(yaw_deg)
        yaw_rad = math.radians(yaw)

        # every time we move the length of one unit
        if action == "forward": pos += np.asarray([math.cos(yaw_rad), math.sin(yaw_rad), 0.0], dtype=np.float32) * value
        elif action == "left": pos -= np.asarray([math.cos(math.radians(yaw + 90.0)), math.sin(math.radians(yaw + 90.0)), 0.0], dtype=np.float32) * value
        elif action == "right": pos += np.asarray([math.cos(math.radians(yaw + 90.0)), math.sin(math.radians(yaw + 90.0)), 0.0], dtype=np.float32) * value 
        elif action == "ascend": pos += np.asarray([0.0, 0.0, -1.0], dtype=np.float32) * value
        elif action == "descend": pos += np.asarray([0.0, 0.0, 1.0], dtype=np.float32) * value
        elif action == "rotl": yaw = self._normalize_yaw(yaw - value)
        elif action == "rotr": yaw = self._normalize_yaw(yaw + value)
        elif action == "stop": pass
        return pos, yaw

    def _normalize_yaw(self, yaw: float) -> float:
        while yaw < -180.0: yaw += 360.0
        while yaw > 180.0: yaw -= 360.0
        return yaw