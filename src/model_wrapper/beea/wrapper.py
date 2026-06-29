"""
Main BEEA-inspired UAV-ON model wrapper.

This wrapper connects the modular BEEA-UAVON v1 components to the existing
UAV-ON evaluator contract. It is intentionally training-free: every decision is
made by interpretable modules that adapt BEEA's architectural roles to UAV-ON's
continuous AirSim action space.

The evaluator expects model wrappers to implement this pattern:

1. `prepare_inputs(episodes, fixed)` converts raw episode histories into model
   inputs and prompt/debug strings.
2. `run(inputs, fixed)` returns `(actions, step_sizes, dones)`.

`BEEAUAVON` follows that contract while internally running:

raw episode history -> ObservationAdapter -> VisualFeatureExtractor ->
CandidateGenerator -> SafetyMasker -> UAVGraphMemory -> FuturePredictor ->
CandidateScorer -> selected action
"""

import numpy as np

try:
    from src.common.param import args
except ImportError:
    from common.param import args

from ..base_model import BaseModelWrapper

from .candidates import CandidateGenerator
from .debug import debug_record_to_prompt, make_debug_record
from .graph_memory import UAVGraphMemory
from .observation_adapter import ObservationAdapter
from .safety import SafetyMasker
from .scorer import CandidateScorer
from .visual_features import VisualFeatureExtractor
from .world_model import CommunicationSlots, FuturePredictor


class BEEAUAVON(BaseModelWrapper):
    """
    BaseModelWrapper-compatible BEEA-style UAV-ON policy.

    Args:
        fixed: Whether the evaluator is using fixed action magnitudes. In fixed
            mode the environment ignores returned step sizes and uses AirSim
            settings; in variable mode the returned candidate values are used.
        batch_size: Number of parallel UAV-ON episodes in the evaluator batch.

    Outputs:
        `prepare_inputs(...)` returns `(inputs, user_prompts)`.
        `run(...)` returns `(actions, step_sizes, dones)`.
    """

    def __init__(self, fixed, batch_size):
        super().__init__()
        self.fixed = fixed
        self.batch_size = int(batch_size)
        self.feature_mode = getattr(args, "beea_feature_mode", "simple")
        self.debug_enabled = bool(getattr(args, "beea_debug", True))

        self.adapter = ObservationAdapter()
        self.candidates = CandidateGenerator(args.xOy_step_size, args.z_step_size, args.rotateAngle)
        self.features = VisualFeatureExtractor(mode=self.feature_mode, device=self._device())
        self.safety = SafetyMasker(search_radius=float(getattr(args, "beea_search_radius", 50.0)))
        self.future = FuturePredictor()
        self.scorer = CandidateScorer(stop_threshold=float(getattr(args, "beea_stop_threshold", 0.24)))

        # Graph memory and communication slots are per episode, not shared across
        # the whole batch. This prevents one episode's trajectory memory from
        # influencing another episode.
        self.graphs = [UAVGraphMemory() for _ in range(self.batch_size)]
        self.slots = [CommunicationSlots() for _ in range(self.batch_size)]
        self.latest_debug_prompts = ["" for _ in range(self.batch_size)]
        self._current_user_prompts = None

    def prepare_inputs(self, episodes, fixed=True):
        """
        Convert evaluator episode histories into BEEA-UAVON decision inputs.

        Args:
            episodes: Batch of episode histories from `EvalBatchState`. Each item
                is a list of observation dictionaries for one episode.
            fixed: Whether the current evaluation uses fixed-step actions.

        Returns:
            A pair `(inputs, user_prompts)`:
            - `inputs` is a list of dictionaries consumed by `run(...)`.
            - `user_prompts` is a list of debug strings saved by UAV-ON's existing
              logging path. The list is updated in place by `run(...)` after the
              selected action is known.
        """
        inputs = []
        user_prompts = []

        for i, episode_history in enumerate(episodes):
            self._ensure_episode_storage(i)

            # Convert raw UAV-ON dictionaries into a stable structured state before
            # any policy module runs.
            state = self.adapter.to_state(i, episode_history=episode_history)
            view_features = self.features.extract(state)

            # Generate all primitive action candidates, then mask unsafe movement
            # candidates before graph/future/scoring modules consume them.
            candidates = self.candidates.generate(state, fixed)
            candidates = self.safety.apply(state, candidates, view_features)

            graph = self.graphs[i]
            graph.update_current(state, view_features)
            graph.update_candidates(state, candidates, view_features)

            futures = self.future.predict(state, candidates, view_features)
            inputs.append(
                {
                    "state": state,
                    "view_features": view_features,
                    "candidates": candidates,
                    "graph": graph,
                    "futures": futures,
                    "slots": self.slots[i],
                    "batch_index": i,
                    "fixed": fixed,
                }
            )

            # This placeholder is intentionally a mutable list entry. `run(...)`
            # updates it after selecting the action, so EvalBatchState logs the
            # debug record for the action that was actually executed.
            user_prompts.append(self.latest_debug_prompts[i])

        self._current_user_prompts = user_prompts
        return inputs, user_prompts

    def run(self, inputs, fixed=True):
        """
        Score prepared candidates and return executable UAV-ON actions.

        Args:
            inputs: List produced by `prepare_inputs(...)`.
            fixed: Whether the evaluator is using fixed-step mode.

        Returns:
            Tuple of three lists:
            - `actions`: primitive action names for `env.makeActions(...)`.
            - `step_sizes`: candidate values for variable mode, or 0 in fixed mode.
            - `dones`: True when the selected action is `stop`.
        """
        actions = []
        step_sizes = []
        dones = []

        for item in inputs:
            i = item["batch_index"]
            graph = item["graph"]
            slots = item["slots"]
            state = item["state"]

            # Rank all candidates with visual, graph, future, safety, and stop
            # components. The highest total score becomes the action.
            scores = self.scorer.score(
                state=state,
                candidates=item["candidates"],
                features=item["view_features"],
                graph=graph,
                futures=item["futures"],
            )
            selected = self.scorer.select(scores)

            # Feed score hints back into graph memory and communication slots so
            # later steps can remember semantic/world-model evidence.
            graph.apply_scores(scores)
            self._update_slots(slots, selected)

            action = selected.candidate.action
            value = selected.candidate.value
            done = action == "stop"
            actions.append(action)
            step_sizes.append(0 if fixed else value)
            dones.append(done)

            if self.debug_enabled:
                record = make_debug_record(
                    state=state,
                    selected=selected,
                    scores=scores,
                    graph=graph,
                    feature_mode=self.feature_mode,
                    slots=slots,
                )
                self.latest_debug_prompts[i] = debug_record_to_prompt(record)
            else:
                self.latest_debug_prompts[i] = ""

            if self._current_user_prompts is not None and i < len(self._current_user_prompts):
                self._current_user_prompts[i] = self.latest_debug_prompts[i]

        return actions, step_sizes, dones

    def run_fixed(self, inputs):
        """
        Convenience wrapper for fixed-step evaluation.

        Args:
            inputs: Prepared model inputs from `prepare_inputs(...)`.

        Returns:
            Same output as `run(inputs, fixed=True)`.
        """
        return self.run(inputs, fixed=True)

    def run_unfixed(self, inputs):
        """
        Convenience wrapper for variable-step evaluation.

        Args:
            inputs: Prepared model inputs from `prepare_inputs(...)`.

        Returns:
            Same output as `run(inputs, fixed=False)`.
        """
        return self.run(inputs, fixed=False)

    def _device(self):
        """
        Pick the torch device string used by optional CLIP feature extraction.

        Returns:
            `cuda:<gpu_id>` when CUDA is available, otherwise `cpu`.
        """
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda:{}".format(args.gpu_id)
        except Exception:
            pass
        return "cpu"

    def _ensure_episode_storage(self, index: int) -> None:
        """
        Ensure per-episode graph/slot/debug storage exists for a batch index.

        Args:
            index: Episode index inside the current batch.

        Returns:
            None. Internal lists are extended in place if needed.
        """
        while index >= len(self.graphs):
            self.graphs.append(UAVGraphMemory())
            self.slots.append(CommunicationSlots())
            self.latest_debug_prompts.append("")

    def _update_slots(self, slots: CommunicationSlots, selected) -> None:
        """
        Push selected-action score components into communication slots.

        Args:
            slots: Per-episode communication slot memory.
            selected: Selected `CandidateScore`.

        Returns:
            None. Slot buffers are updated in place.

        Notes:
            This is a v1 placeholder for BEEA's DCS. The vector is intentionally
            simple and interpretable. A trained model can later replace it with
            learned semantic/world embeddings.
        """
        message = np.asarray(
            [
                selected.total,
                selected.visual_score,
                selected.graph_score,
                selected.future_score,
                selected.safety_score,
                selected.stop_score,
            ],
            dtype=np.float32,
        )
        slots.push_semantic(message)
        slots.push_world(message)
