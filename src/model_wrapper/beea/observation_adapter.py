"""
Observation adapter for the BEEA-inspired UAV-ON wrapper.

The UAV-ON evaluator stores each episode as a list of observation dictionaries.
Those dictionaries are convenient for logging, but they are not a clean model
interface: target text, RGB-D views, current pose, start pose, and trajectory
history are spread across several keys and sometimes across different history
entries.

`ObservationAdapter` converts that raw episode history into one `UAVONState`
dataclass. All later BEEA-style modules should consume `UAVONState` instead of
reading raw evaluator dictionaries directly. This keeps the wrapper easier to
maintain and makes the expected data contract explicit.
"""

import math
from typing import Any, Dict, List, Tuple

import airsim
import numpy as np

from .types import UAVONState, VIEW_ORDER


class ObservationAdapter:
    """
    Convert UAV-ON episode history into a structured BEEA-style state object.

    UAV-ON observations come from AirSim and `EvalBatchState`. A single episode
    history may contain multiple records, and only some records may include RGB-D
    images. This class hides those storage details and exposes a stable state
    representation for candidate generation, graph memory, safety masking, and
    candidate scoring.
    """

    def to_state(self, episode_index: int, episode_history: List[Dict[str, Any]]) -> UAVONState:
        """
        Build a `UAVONState` from one episode's raw history.

        Args:
            episode_index: Index of this episode inside the current batch.
            episode_history: List of observation/history records for one UAV-ON
                episode. The last record is treated as the current state.

        Returns:
            A `UAVONState` containing target information, four-view RGB-D data,
            current/start pose, previous pose history, and movement statistics.

        Raises:
            ValueError: If `episode_history` is empty, because there is no current
                observation to adapt.
        """
        if not episode_history:
            raise ValueError("episode_history must contain at least one observation")

        latest = episode_history[-1]

        # RGB-D images are not guaranteed to appear in every history entry. Use
        # the most recent entry that has both modalities so policy modules always
        # see the freshest available visual observation.
        visual_src = self._latest_visual_source(episode_history)
        rgb_views = self._views_to_dict(visual_src.get("rgb", []))
        depth_views = self._views_to_dict(visual_src.get("depth", []))

        # The latest record defines the current pose and metadata used for this
        # action decision.
        current_position, current_yaw = self._current_pose(latest)
        start_position = self._position_to_array(latest.get("start_position", current_position))
        start_yaw = self._yaw_from_quaternion(latest.get("start_quaternionr"))
        previous_positions, previous_yaws = self._previous_poses(latest.get("pre_poses", []))

        return UAVONState(
            episode_index=episode_index,
            episode_id=str(latest.get("episode_id", episode_index)),
            step=int(latest.get("step", len(episode_history) - 1)),
            target_name=str(latest.get("object_name", latest.get("true_name", ""))),
            target_size=str(latest.get("object_size", latest.get("size", ""))),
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
            avg_heading_change=float(latest.get("avg_heading_changes", latest.get("avg_heading_change", 0.0))),
        )

    def _latest_visual_source(self, episode_history: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Return the newest history record that contains both RGB and depth views.

        Some environment updates may append pose/metric records without images.
        Searching from the end preserves the most recent valid RGB-D observation.
        If no record has both keys, the latest record is returned so callers still
        receive a dictionary and `_views_to_dict` can fill missing views with None.
        """
        for src in reversed(episode_history):
            if "rgb" in src and "depth" in src:
                return src
        return episode_history[-1]

    def _views_to_dict(self, values: Any) -> Dict[str, Any]:
        """
        Normalize raw view data into a dictionary keyed by view name.

        UAV-ON normally stores views as a list ordered like `VIEW_ORDER`:
        front, left, right, down. This method also accepts a dictionary for
        robustness, because later modules should not care about the raw storage
        format.
        """
        if isinstance(values, dict):
            return {name: values.get(name) for name in VIEW_ORDER}

        if values is None:
            values = []

        output = {}
        for idx, name in enumerate(VIEW_ORDER):
            output[name] = values[idx] if idx < len(values) else None
        return output

    def _current_pose(self, observation: Dict[str, Any]) -> Tuple[np.ndarray, float]:
        """
        Extract the current UAV xyz position and yaw angle from one observation.

        The primary source is `observation["sensors"]["state"]`. If that state is
        missing, this falls back to the episode start pose so downstream modules
        can still run in smoke tests or partial logs.
        """
        state = observation.get("sensors", {}).get("state", {})

        # Position is stored as an xyz list in normal UAV-ON observations, but the
        # helper also supports AirSim Vector3r-like objects and dictionaries.
        position = self._position_to_array(state.get("position", observation.get("start_position", [0.0, 0.0, 0.0])))

        # Yaw is the only orientation component needed by the primitive action
        # generator, because forward/left/right are computed in the horizontal plane.
        yaw = self._yaw_from_quaternion(state.get("quaternionr", observation.get("start_quaternionr")))
        return position, yaw

    def _previous_poses(self, poses: List[Dict[str, Any]]) -> Tuple[List[np.ndarray], List[float]]:
        """
        Convert previous raw poses into parallel position and yaw histories.

        Args:
            poses: Raw `pre_poses` records from the latest UAV-ON observation.

        Returns:
            A pair `(positions, yaws)` where positions are numpy xyz arrays and
            yaws are degrees.
        """
        positions = []
        yaws = []

        # Keep pose history parsing conservative: malformed pose rows become a
        # zero pose/yaw instead of crashing the evaluator mid-episode.
        for pose in poses or []:
            positions.append(self._position_to_array(pose.get("position", [0.0, 0.0, 0.0])))
            yaws.append(self._yaw_from_quaternion(pose.get("quaternionr")))
        return positions, yaws

    def _previous_actions(self, episode_history: List[Dict[str, Any]]) -> List[str]:
        """
        Extract previously executed actions if they are present in history records.

        The live evaluator keeps actions in a separate list, so this may return an
        empty list during normal online evaluation. It is still useful for logs,
        replay data, and future training/debug pipelines where action fields may
        be embedded in the saved history rows.
        """
        actions = []
        for item in episode_history:
            action = item.get("action")
            if action:
                actions.append(str(action))
        return actions

    def _yaw_from_quaternion(self, raw_quaternion: Any) -> float:
        """
        Convert an AirSim/list/dict quaternion into yaw degrees.

        UAV-ON and AirSim use quaternions for orientation. The BEEA-UAVON action
        logic only needs yaw, so this helper converts the raw quaternion into an
        AirSim `Quaternionr`, then reads the yaw Euler angle.
        """
        if raw_quaternion is None:
            return 0.0

        try:
            q = self._quaternion_to_airsim(raw_quaternion)
            _, _, yaw = airsim.to_eularian_angles(q)
            return float(math.degrees(yaw))
        except Exception:
            # Missing or malformed quaternions should not make the whole wrapper
            # fail; a neutral yaw is safer for smoke tests and partial logs.
            return 0.0

    def _quaternion_to_airsim(self, raw_quaternion: Any) -> airsim.Quaternionr:
        """
        Normalize different quaternion representations to `airsim.Quaternionr`.

        Supported inputs:
        - an existing AirSim Quaternionr-like object with x_val/y_val/z_val/w_val,
        - a dictionary with x/y/z/w or x_val/y_val/z_val/w_val keys,
        - a four-item list/tuple/array ordered as x, y, z, w.
        """
        if all(hasattr(raw_quaternion, attr) for attr in ("x_val", "y_val", "z_val", "w_val")):
            return airsim.Quaternionr(
                x_val=float(raw_quaternion.x_val),
                y_val=float(raw_quaternion.y_val),
                z_val=float(raw_quaternion.z_val),
                w_val=float(raw_quaternion.w_val),
            )

        if isinstance(raw_quaternion, dict):
            return airsim.Quaternionr(
                x_val=float(raw_quaternion.get("x_val", raw_quaternion.get("x", 0.0))),
                y_val=float(raw_quaternion.get("y_val", raw_quaternion.get("y", 0.0))),
                z_val=float(raw_quaternion.get("z_val", raw_quaternion.get("z", 0.0))),
                w_val=float(raw_quaternion.get("w_val", raw_quaternion.get("w", 1.0))),
            )

        return airsim.Quaternionr(
            x_val=float(raw_quaternion[0]),
            y_val=float(raw_quaternion[1]),
            z_val=float(raw_quaternion[2]),
            w_val=float(raw_quaternion[3]),
        )

    def _position_to_array(self, raw_position: Any) -> np.ndarray:
        """
        Normalize an AirSim/list/dict position into a float32 xyz numpy array.

        This keeps pose handling robust across live AirSim observations, JSON logs,
        and small hand-written smoke-test dictionaries.
        """
        if all(hasattr(raw_position, attr) for attr in ("x_val", "y_val", "z_val")):
            return np.asarray([raw_position.x_val, raw_position.y_val, raw_position.z_val], dtype=np.float32)

        if isinstance(raw_position, dict):
            return np.asarray(
                [
                    raw_position.get("x_val", raw_position.get("x", 0.0)),
                    raw_position.get("y_val", raw_position.get("y", 0.0)),
                    raw_position.get("z_val", raw_position.get("z", 0.0)),
                ],
                dtype=np.float32,
            )

        return np.asarray(raw_position, dtype=np.float32)
