import numpy as np
from src.common.param import args
from model_wrapper.base_model import BaseModelWrapper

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
    Follows the existing ONAir wrapper contract: 
    prepare_inputs(episodes, fixed) -> inputs, userprompts -> run(inputs, fixed) -> actions, steps_size, dones
    """

    def __init__(self, fixed, batch_size):
        super().__init__()
        self.fixed = fixed
        self.batch_size = batch_size
        self.feature_mode = getattr(args, "beea_feature_mode", "simple")
        self.debug_enabled = bool(getattr(args, "beea_debug", True))
        self.adapter = ObservationAdapter
        self.candidates = CandidateGenerator(args.xOy_step_size, args.z_step_size, args.rotateAngle)
        self.features = VisualFeatureExtractor(mode=self.feature_mode, device=self._device())
        self.safety = SafetyMasker(search_radius=float(getattr(args, "beea_search_radius", 50.0)))
        self.future = FuturePredictor()
        self.scorer = CandidateScorer(stop_threshold=float(getattr(args, "beea_stop_threshold", 0.24)))
        self.graphs = [UAVGraphMemory() for _ in range(batch_size)]
        self.slots = [CommunicationSlots() for _ in range(batch_size)]
        self.latest_debug_prompts = ["" for _ in range(batch_size)]

    def prepare_inputs(self, episodes, fixed=True):
        inputs = []
        user_prompts = []
        for i, episode_history in enumerate(episodes):
            state = self.adapter.to_state(i, episode_history=episode_history)
            view_features = self.features.extract(state)
            candidates = self.candidates.generate(state, fixed)
            candidates = self.safety.applyl(state, candidates, view_features)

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
            user_prompts.append(self.latest_debug_prompts[i])
        return inputs, user_prompts
    
    def run(self, inputs, fixed=True):
        actions = []
        step_sizes = []
        dones = []
        for item in inputs:
            i = item["batch_index"]
            graph = item["graph"]
            slots = item["slots"]
            state = item["state"]
            scores = self.scorer.score(
                state=state,
                candidates=item["candidates"],
                features=item["view_features"],
                graph=graph,
                futures=item["futures"],
            )
            selected = self.scorer.select(scores)
            graph.apply_scores(scores)
            self._update_slots(slots, selected)

            action = selected.candidate.action
            value = selected.candidate.value
            done = (action == "stop")
            actions.append(action)
            step_sizes.append(value if not fixed else 0)
            dones.append(done)

            record = make_debug_record(
                state=state,
                selected=selected,
                scores=scores,
                graph=graph,
                feature_mode=self.feature_mode,
                slots=slots,
            )
            self.latest_debug_prompts[i] = debug_record_to_prompt(record)
        return actions, step_sizes, dones
    
    def run_fixed(self, inputs):
        return self.run(inputs, fixed=True)
    
    def run_unfixed(self, inputs):
        return self.run(inputs, fixed=False)
    
    def _device(self):
        try:
            import torch
            if torch.cuda.is_available(): return "cuda:{}".format(args.gpu_id)
        except Exception: pass
        return "cpu"
    
    def _update_slots(self, slots, selected):
        # in v1 it's just a placeholder. Next we need to replace it with a real PC-WM
        message = np.asarray([
            selected.total,
            selected.visual_score,
            selected.graph_score,
            selected.future_score,
            selected.safety_score,
        ], dtype=np.float32)
        slots.push_semantic(message)
        slots.push_world(message)