# BEEA-to-UAV-ON v1 code draft

This file is a **reviewable code draft**, not active runtime code. The first BEEA-to-UAV-ON implementation should be reviewed here before being split into real Python files.

## 1. Scope and non-goals

### Goal

Create a first-version UAV-ON wrapper that is faithful to the BEEA/EvoAgent architecture while respecting UAV-ON's existing AirSim evaluation loop.

The v1 design maps BEEA concepts as follows:

```text
BEEA EC-MLLM visual/language context  -> UAV four-view RGB-D feature records + target text
BEEA candidate tokens                 -> UAV primitive-action candidates
BEEA history tokens                   -> UAV pose/action/history memory
BEEA GraphMap                         -> quantized continuous UAV topological graph
BEEA PC-WM                            -> heuristic future predictor placeholder
BEEA DCS                              -> semantic/world communication slots
BEEA stop candidate                   -> explicit `stop` candidate in UAV action ranking
```

### Non-goals for v1

- Do **not** directly run `BEEA/tasks/agents/mp3d_agent.py` inside UAV-ON.
- Do **not** modify files under `BEEA/`; that tree is reference-only.
- Do **not** require Matterport3D, MP3D connectivity graphs, 36-view panoramas, EVA HDF5 features, object LMDBs, or Vicuna/NaviLLM checkpoints for the first structural version.
- Do **not** claim learned BEEA performance. The v1 policy is intentionally interpretable and heuristic so the UAV-ON wiring can be validated first.

### Notes from reading BEEA materials

- `WORKFLOW.md` was requested, but I found `WORKLOG.md` in this repository and used it as the UAV-ON workflow/runtime reference.
- `BEEA.pdf` could not be rendered through the normal PDF tool because `pdftoppm` is unavailable. I extracted readable PDF text streams with Python standard-library tooling. The thesis-level architecture is **Building Embodied EvoAgent**, consisting of:
  - **EC-MLLM**: embodied context-enhanced MLLM,
  - **PC-WM**: perceptual context-guided world model,
  - **DCS**: dynamic communication slots for bidirectional MLLM ↔ world-model communication.
- The checked-in BEEA code is closer to NaviLLM/MP3D VLN than UAV-ON runtime, so v1 adapts its roles rather than importing it directly.

## 2. Files to create later

When this draft is approved, split it into:

```text
src/model_wrapper/beea_uavon/
├── __init__.py
├── types.py
├── observation_adapter.py
├── candidates.py
├── graph_memory.py
├── visual_features.py
├── safety.py
├── world_model.py
├── scorer.py
├── debug.py
└── wrapper.py

src/eval_beea_uavon.py
scripts/eval_beea_uavon.sh
```

## 3. Files to modify later

- `src/common/param.py`: add optional BEEA-UAVON flags only when the package is implemented.
- `src/closeloop_util.py`: avoid changing in v1; route debug summaries through existing `prompt_info.txt`.
- Do not modify active AOA/CLIP-H wrappers for this v1 draft.

## 4. Proposed package tree

```text
beea_uavon/types.py               shared dataclasses
beea_uavon/observation_adapter.py UAV-ON episode history -> state
beea_uavon/candidates.py          primitive action candidates
beea_uavon/graph_memory.py        continuous topological graph memory
beea_uavon/visual_features.py     simple/clip/caption view features
beea_uavon/safety.py              depth/bounds/loop safety masking
beea_uavon/scorer.py              interpretable candidate scorer
beea_uavon/debug.py               debug serialization
beea_uavon/wrapper.py             BaseModelWrapper-compatible entrypoint
```




## 10. Safety masking

Target file: `src/model_wrapper/beea_uavon/safety.py`

```python
from typing import Dict, Iterable, List

import numpy as np

from .types import UAVCandidate, UAVONState, ViewFeature


class SafetyMasker:
    def __init__(self, search_radius: float = 50.0, near_depth: float = 5.0):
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
                    candidate.safety_reasons.append("near_depth_hazard:{}".format(view_name))

            if candidate.action == "descend":
                down = features.get("down")
                if down is not None and down.depth_min is not None and down.depth_min <= self.near_depth:
                    candidate.safety_allowed = False
                    candidate.safety_reasons.append("downward_clearance_low")

            # Rotation and stop remain available as recovery/termination candidates.
            if candidate.action in ("rotl", "rotr", "stop"):
                candidate.safety_allowed = True
            output.append(candidate)
        return output

    def _out_of_bounds(self, state: UAVONState, position: np.ndarray) -> bool:
        dx = abs(float(position[0]) - float(state.start_position[0]))
        dy = abs(float(position[1]) - float(state.start_position[1]))
        return dx > self.search_radius or dy > self.search_radius
```

## 11. Future/world-model placeholder

Target file: `src/model_wrapper/beea_uavon/world_model.py`

```python
from typing import Dict, Iterable, List, Optional

import numpy as np

from .types import FutureEstimate, UAVCandidate, UAVONState, ViewFeature


class CommunicationSlots:
    """V1 analogue of BEEA Dynamic Communication Slots.

    semantic_to_world corresponds to C_L2W.
    world_to_semantic corresponds to C_W2L.
    """

    def __init__(self, max_messages: int = 64):
        self.max_messages = int(max_messages)
        self.semantic_to_world: List[np.ndarray] = []
        self.world_to_semantic: List[np.ndarray] = []

    def push_semantic(self, vector: np.ndarray) -> None:
        self.semantic_to_world.append(np.asarray(vector, dtype=np.float32))
        self.semantic_to_world = self.semantic_to_world[-self.max_messages:]

    def push_world(self, vector: np.ndarray) -> None:
        self.world_to_semantic.append(np.asarray(vector, dtype=np.float32))
        self.world_to_semantic = self.world_to_semantic[-self.max_messages:]

    def summary(self) -> Dict[str, int]:
        return {
            "semantic_to_world": len(self.semantic_to_world),
            "world_to_semantic": len(self.world_to_semantic),
        }


class FuturePredictor:
    """Heuristic placeholder for BEEA PC-WM.

    Future v2 can replace this with RSSM-style latent dynamics or BEEA's learned
    future embedding prediction. V1 exposes the same architectural role.
    """

    def predict(self, state: UAVONState, candidates: Iterable[UAVCandidate], features: Dict[str, ViewFeature]) -> Dict[str, FutureEstimate]:
        estimates = {}
        for candidate in candidates:
            coverage = 0.0
            if candidate.action in ("rotl", "rotr"):
                coverage = 0.2
            elif candidate.action in ("forward", "left", "right", "ascend", "descend"):
                coverage = 0.1

            safety_risk = 0.0 if candidate.safety_allowed else 1.0
            uncertainty = 0.5 if candidate.source_view is None else 0.25
            estimates[candidate.candidate_id] = FutureEstimate(
                candidate_id=candidate.candidate_id,
                coverage_bonus=coverage,
                safety_risk=safety_risk,
                uncertainty=uncertainty,
            )
        return estimates
```

## 12. Candidate scorer

Target file: `src/model_wrapper/beea_uavon/scorer.py`

```python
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
            if not candidate.safety_allowed:
                reasons.extend(candidate.safety_reasons)
            if graph_summary.frontier_bonus > 0:
                reasons.append("frontier")
            if graph_summary.revisit_penalty > 0:
                reasons.append("revisit_penalty")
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
        # If all movement candidates are unsafe, a rotation should naturally survive
        # because rotations are kept safe and movement candidates receive a large penalty.
        return scores[0]

    def _visual_score(self, candidate: UAVCandidate, features: Dict[str, ViewFeature]) -> float:
        if candidate.source_view is None:
            return 0.0
        return float(features.get(candidate.source_view, ViewFeature(candidate.source_view)).target_similarity)

    def _stop_score(self, candidate: UAVCandidate, max_visual: float) -> float:
        if not candidate.is_stop:
            return 0.0
        if max_visual >= self.stop_threshold:
            return 2.0 + max_visual
        return self.stop_bias
```

## 13. Debug/log output schema

Target file: `src/model_wrapper/beea_uavon/debug.py`

```python
import json
from typing import Dict, List

from .types import BEEADebugRecord, CandidateScore, UAVONState


def make_debug_record(state, selected, scores, graph, feature_mode, slots):
    return BEEADebugRecord(
        episode_id=state.episode_id,
        step=state.step,
        target={
            "name": state.target_name,
            "size": state.target_size,
            "description": state.target_description,
        },
        selected_action=selected.candidate.action,
        selected_value=selected.candidate.value,
        feature_mode=feature_mode,
        graph={
            "current_node_id": graph.current_node_id,
            "num_nodes": len(graph.nodes),
            "num_frontiers": sum(1 for node in graph.nodes.values() if node.status == "frontier"),
            "num_blocked": sum(1 for node in graph.nodes.values() if node.status == "blocked"),
        },
        communication_slots=slots.summary(),
        candidates=[score_to_dict(score) for score in scores],
    )


def score_to_dict(score: CandidateScore) -> Dict:
    c = score.candidate
    return {
        "action": c.action,
        "value": c.value,
        "score": round(score.total, 4),
        "visual_score": round(score.visual_score, 4),
        "graph_score": round(score.graph_score, 4),
        "future_score": round(score.future_score, 4),
        "safety_score": round(score.safety_score, 4),
        "stop_score": round(score.stop_score, 4),
        "safety_allowed": c.safety_allowed,
        "safety_reasons": list(c.safety_reasons),
        "reasons": list(score.reasons),
    }


def debug_record_to_prompt(record: BEEADebugRecord) -> str:
    return "[BEEA_UAVON_DEBUG]\n" + json.dumps(record.__dict__, ensure_ascii=False, default=str, indent=2)
```

## 14. Main wrapper

Target file: `src/model_wrapper/beea_uavon/wrapper.py`

```python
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
    """BEEA/EvoAgent-inspired UAV-ON wrapper.

    This class follows the existing ONAir wrapper contract:
      prepare_inputs(episodes, fixed) -> inputs, user_prompts
      run(inputs, fixed) -> actions, steps_size, dones
    """

    def __init__(self, fixed, batch_size):
        super().__init__()
        self.fixed = fixed
        self.batch_size = batch_size
        self.feature_mode = getattr(args, "beea_feature_mode", "simple")
        self.debug_enabled = bool(getattr(args, "beea_debug", True))
        self.adapter = ObservationAdapter()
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
            state = self.adapter.to_state(i, episode_history)
            view_features = self.features.extract(state)
            candidates = self.candidates.generate(state, fixed)
            candidates = self.safety.apply(state, candidates, view_features)

            graph = self.graphs[i]
            graph.update_current(state, view_features)
            graph.update_candidates(state, candidates, view_features)

            futures = self.future.predict(state, candidates, view_features)
            inputs.append({
                "state": state,
                "view_features": view_features,
                "candidates": candidates,
                "graph": graph,
                "futures": futures,
                "slots": self.slots[i],
                "batch_index": i,
                "fixed": fixed,
            })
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
            done = action == "stop"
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
            if torch.cuda.is_available():
                return "cuda:{}".format(args.gpu_id)
        except Exception:
            pass
        return "cpu"

    def _update_slots(self, slots, selected):
        # Small numeric message preserving the DCS role without learned RSSM.
        message = np.asarray([
            selected.total,
            selected.visual_score,
            selected.graph_score,
            selected.future_score,
            selected.safety_score,
        ], dtype=np.float32)
        slots.push_semantic(message)
        slots.push_world(message)
```

## 15. Eval wiring

Target file: `src/eval_beea_uavon.py`

```python
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import tqdm

sys.path.append(str(Path(str(os.getcwd())).resolve()))

from common.param import args
from env_uav import AirVLNENV
from model_wrapper.base_model import BaseModelWrapper
from model_wrapper.beea_uavon.wrapper import BEEAUAVON
from src.closeloop_util import BatchIterator, EvalBatchState, initialize_env_eval
from utils.logger import logger


def eval(modelWrapper: BaseModelWrapper, env: AirVLNENV, is_fixed, save_eval_path):
    with torch.no_grad():
        data = BatchIterator(env)
        data_len = len(data)
        pbar = tqdm.tqdm(total=data_len, desc="batch")
        cnt = 0
        while True:
            env_batch = env.next_minibatch(skip_scenes=[])
            if env_batch is None:
                break

            batch_state = EvalBatchState(batch_size=env.batch_size, env_batchs=env_batch, env=env, save_eval_path=save_eval_path)
            pbar.update(n=env.batch_size)

            inputs, user_prompts = modelWrapper.prepare_inputs(batch_state.episodes, is_fixed)
            cnt += env.batch_size
            for t in range(args.maxActions):
                logger.info("Step: {} \t Completed: {} / {}".format(t, cnt - batch_state.skips.count(False), data_len))
                start = time.time()
                actions, steps_size, dones = modelWrapper.run(inputs, is_fixed)
                print("get actions time:", time.time() - start)

                for i in range(env.batch_size):
                    if dones[i]:
                        batch_state.dones[i] = True
                for i, action in enumerate(actions):
                    print(action, ":", steps_size[i])

                env.makeActions(actions, steps_size, is_fixed)
                obs = env.get_obs()
                batch_state.update_from_env_output(obs, user_prompts, actions, steps_size, is_fixed)
                batch_state.update_metric()
                if batch_state.check_batch_termination(t):
                    break
                inputs, user_prompts = modelWrapper.prepare_inputs(batch_state.episodes, is_fixed)
        try:
            pbar.close()
        except Exception:
            pass


if __name__ == "__main__":
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    env = initialize_env_eval(dataset_path=args.dataset_path, save_path=args.eval_save_path)
    fixed = args.is_fixed
    save_eval_path = os.path.join(args.eval_save_path, args.name)
    if not os.path.exists(args.eval_save_path):
        os.makedirs(args.eval_save_path)

    modelWrapper = BEEAUAVON(fixed=fixed, batch_size=args.batchSize)
    eval(modelWrapper=modelWrapper, env=env, is_fixed=fixed, save_eval_path=save_eval_path)
    env.delete_VectorEnvUtil()
```

## 16. Shell wrapper draft

Target file: `scripts/eval_beea_uavon.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
source scripts/uavon_env.sh
root_dir=.

echo "$PWD"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$UAVON_PYTHON" -u "$root_dir/src/eval_beea_uavon.py" \
    --maxActions "${UAVON_MAX_ACTIONS:-150}" \
    --eval_save_path "$root_dir/beea_uavon_logs/scene" \
    --dataset_path "${UAVON_DATASET_PATH:-your/dataset/path}" \
    --is_fixed true \
    --gpu_id 0 \
    --batchSize "${UAVON_BATCH_SIZE:-1}" \
    --simulator_tool_port "${UAVON_SERVER_PORT_START:-30000}" \
    --beea_feature_mode simple \
    --beea_debug true
```

## 17. `src/common/param.py` additions for later

Add only when converting this draft to real modules:

```python
self.parser.add_argument("--beea_feature_mode", type=str, default="simple", choices=["simple", "clip", "caption"])
self.parser.add_argument("--beea_debug", type=str2bool, default=True)
self.parser.add_argument("--beea_stop_threshold", type=float, default=0.24)
self.parser.add_argument("--beea_search_radius", type=float, default=50.0)
```

## 18. Training path after runnable v1

Training is **not required to run v1**. The v1 code should stay focused on the runnable AirSim integration:

1. observation adapter,
2. primitive candidate generation,
3. graph memory,
4. visual feature extraction,
5. safety masking,
6. heuristic future estimate,
7. candidate scoring,
8. debug serialization,
9. evaluator and shell wiring.

Do not create training files as part of the first runnable v1 split. The eventual research goal is still a trained UAV-ON-native model that beats AOA-F/AOA-V/CLIP-H, but training code should come **after** the v1 wrapper runs and produces valid logs.

Deferred training files for later work:

```text
src/model_wrapper/beea_uavon/train_dataset.py
src/model_wrapper/beea_uavon/train_policy.py
src/model_wrapper/beea_uavon/train_world_model.py
scripts/train_beea_uavon_policy.sh
scripts/train_beea_uavon_world_model.sh
```

Later training should use UAV-ON-owned data only:

- completed UAV-ON evaluation logs under `logs/`, `unfixed_logs/`, `CLIP_logs/`, or future `beea_uavon_logs/`,
- oracle/pseudo-labels derived from dataset target positions and `getNextPosition()` candidate rollouts,
- human/demo trajectories if available later.

Do not depend on or modify files under `BEEA/`.

## 19. Verification commands

After this draft is implemented into real files later:

```bash
uv run python -m compileall src/model_wrapper/beea_uavon
uv run python - <<'PY'
from src.model_wrapper.beea_uavon.wrapper import BEEAUAVON
print(BEEAUAVON)
PY
```

For uv setup migration now:

```bash
uv sync
uv run python --version
uv run python -c "import airsim, torch, transformers, openai; print('ok')"
# Search active files for old environment-manager commands, removed dependency manifests,
# hardcoded old interpreter paths, and stale metric flags. This should return no matches.
# Keep the literal patterns outside this markdown file when running the check to avoid self-matches.
```

Optional future simulator run:

```bash
uv run python airsim_plugin/AirVLNSimulatorServerTool.py --port=30000 --root_path="/path/to/workspace"
CUDA_VISIBLE_DEVICES=0 uv run python -u ./src/eval_beea_uavon.py \
  --maxActions 150 \
  --eval_save_path ./beea_uavon_logs/scene \
  --dataset_path /path/to/dataset.json \
  --is_fixed true \
  --gpu_id 0 \
  --batchSize 1 \
  --simulator_tool_port 30000 \
  --beea_feature_mode simple \
  --beea_debug true
```

## 20. Deferred BEEA concepts

These should be implemented only after the adapter is real and smoke-tested:

- Direct `ModifiedLM` visual-token injection.
- Vicuna/NaviLLM checkpoint loading.
- EVA-CLIP online or cached feature extraction compatible with `image_feat_size=1024`.
- BEEA-style `Memory_vft` top-k tensor memory with cleaned CPU/GPU semantics.
- Learned PC-WM/RSSM and action-conditioned imagination.
- SoftDTW/future embedding loss on UAV-ON logged trajectories.
- Teacher policy from UAV-ON oracle distance or generated demonstrations.
