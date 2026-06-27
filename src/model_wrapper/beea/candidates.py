"""
Candidate generation for the BEEA-inspired UAV-ON wrapper.

BEEA's original MP3D/NaviLLM-style agent scores a set of navigable viewpoint
candidates from a discrete simulator graph. UAV-ON does not expose that kind of
precomputed graph: the UAV is controlled by primitive AirSim actions in a
continuous coordinate system.

`CandidateGenerator` fills that gap. At every decision step it creates one
`UAVCandidate` for each supported UAV-ON primitive action, predicts the short-term
pose effect of that action, and attaches the camera view most relevant to the
action. Later modules can then score candidates in a BEEA-like way while still
using UAV-ON's native action interface.
"""

import math
from typing import List, Optional, Tuple

import numpy as np

from .types import ACTION_SPACE, ACTION_TO_VIEW, UAVCandidate, UAVONState


class CandidateGenerator:
    """
    Generate synthetic navigation candidates from UAV-ON primitive actions.

    Args:
        xy_step: Default horizontal movement step in AirSim/world units. Used for
            `forward`, `left`, and `right` candidate prediction.
        z_step: Default vertical movement step in AirSim/world units. Used for
            `ascend` and `descend` candidate prediction. In AirSim, smaller z
            means higher altitude, so ascend subtracts from z.
        rotate_angle: Default yaw rotation angle in degrees. Used for `rotl` and
            `rotr` candidate prediction.

    The generated candidates are not executed here. They are only short-horizon
    predictions used by graph memory, safety masking, future estimation, and
    candidate scoring. The evaluator still executes the final selected action via
    UAV-ON's existing environment code.
    """

    def __init__(self, xy_step: float, z_step: float, rotate_angle: float):
        self.xy_step = float(xy_step)
        self.z_step = float(z_step)
        self.rotate_angle = float(rotate_angle)

    def generate(self, state: UAVONState, fixed: bool = True) -> List[UAVCandidate]:
        """
        Create candidate actions for one UAV state.

        Args:
            state: Current structured UAV-ON state produced by `ObservationAdapter`.
                The generator uses `state.current_position`, `state.current_yaw`,
                and `state.step`.
            fixed: Whether the evaluator is in fixed-step mode. The current v1
                generator uses the configured default values for both fixed and
                variable modes so candidates stay comparable before a learned
                variable-step policy is added. The selected value is still passed
                through the wrapper for variable-mode compatibility.

        Returns:
            A list of `UAVCandidate` objects, one for every action in
            `ACTION_SPACE`. Each candidate contains the primitive action, value,
            predicted next position/yaw, related source view, and stop flag.
        """
        candidates = []

        # In BEEA, candidates come from navigable viewpoints. In UAV-ON v1, the
        # equivalent candidate set is the fixed primitive action vocabulary.
        for action in ACTION_SPACE:
            value = self._value_for_action(action, fixed=fixed)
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

    def _value_for_action(self, action: str, fixed: bool = True) -> float:
        """
        Return the default movement/rotation value for a primitive action.

        Args:
            action: Primitive action name, expected to be one of `ACTION_SPACE`.
            fixed: Whether the evaluator is in fixed-step mode. The v1 generator
                intentionally uses the same default magnitudes in both modes, but
                keeping this parameter documents the caller's mode and reserves the
                interface for later learned variable-step values.

        Returns:
            Horizontal distance for x/y movement, vertical distance for z movement,
            rotation angle for yaw actions, or 0.0 for `stop`/unknown actions.
        """
        _ = fixed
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
    ) -> Tuple[Optional[np.ndarray], Optional[float]]:
        """
        Predict the immediate pose after applying one primitive action.

        Args:
            position: Current xyz position in AirSim/world coordinates.
            yaw_deg: Current yaw angle in degrees.
            action: Primitive action to simulate.
            value: Step distance or rotation angle associated with `action`.

        Returns:
            `(predicted_position, predicted_yaw)` where position is an xyz numpy
            array and yaw is in degrees. `stop` returns the unchanged pose.

        Notes:
            This method mirrors `utils/env_utils_uav.getNextPosition()` at a
            lightweight numpy level so candidate scoring can reason about next
            poses without constructing AirSim `Pose` objects.
        """
        pos = np.asarray(position, dtype=np.float32).copy()
        yaw = float(yaw_deg)
        yaw_rad = math.radians(yaw)

        # Forward follows the UAV's current heading in the horizontal xy plane.
        if action == "forward":
            forward_vector = self._unit_xy(math.cos(yaw_rad), math.sin(yaw_rad))
            pos += forward_vector * value

        # Left/right use the same convention as UAV-ON's environment helper:
        # build the yaw+90 side vector, subtract it for left, add it for right.
        elif action == "left":
            side_rad = math.radians(yaw + 90.0)
            side_vector = self._unit_xy(math.cos(side_rad), math.sin(side_rad))
            pos -= side_vector * value
        elif action == "right":
            side_rad = math.radians(yaw + 90.0)
            side_vector = self._unit_xy(math.cos(side_rad), math.sin(side_rad))
            pos += side_vector * value

        # AirSim uses negative z as upward altitude, so ascend decreases z and
        # descend increases z.
        elif action == "ascend":
            pos += np.asarray([0.0, 0.0, -1.0], dtype=np.float32) * value
        elif action == "descend":
            pos += np.asarray([0.0, 0.0, 1.0], dtype=np.float32) * value

        # Rotations change yaw only. Left rotation subtracts degrees, matching
        # UAV-ON's `rotl` behavior in `getNextPosition()`.
        elif action == "rotl":
            yaw = self._normalize_yaw(yaw - value)
        elif action == "rotr":
            yaw = self._normalize_yaw(yaw + value)

        # Stop and unknown actions keep the current pose unchanged. Unknown actions
        # should not normally appear because `generate()` iterates over ACTION_SPACE.
        elif action == "stop":
            pass

        return pos, yaw

    def _unit_xy(self, x: float, y: float) -> np.ndarray:
        """
        Build a normalized xy-plane vector with zero z component.

        Args:
            x: Raw x component.
            y: Raw y component.

        Returns:
            A float32 vector `[x, y, 0]` normalized to unit length. If the vector
            is numerically zero, returns `[0, 0, 0]` to avoid division by zero.
        """
        vector = np.asarray([x, y, 0.0], dtype=np.float32)
        norm = np.linalg.norm(vector)
        if norm > 1e-6:
            return vector / norm
        return np.asarray([0.0, 0.0, 0.0], dtype=np.float32)

    def _normalize_yaw(self, yaw: float) -> float:
        """
        Normalize a yaw angle to the range [-180, 180].

        Args:
            yaw: Raw yaw angle in degrees.

        Returns:
            Equivalent yaw angle in degrees within [-180, 180].
        """
        while yaw < -180.0:
            yaw += 360.0
        while yaw > 180.0:
            yaw -= 360.0
        return yaw
