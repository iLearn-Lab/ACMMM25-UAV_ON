"""
Debug serialization for the BEEA-inspired UAV-ON wrapper.

UAV-ON already saves per-step prompt/debug text through `EvalBatchState` and
`prompt_info.txt`. The BEEA v1 wrapper is heuristic and interpretable, so it is
important to record why each action was selected: candidate scores, safety masks,
graph-memory counts, and communication-slot summaries.

This module converts internal dataclasses into compact JSON-friendly dictionaries
and text blocks that can be written through the existing UAV-ON logging path
without changing `closeloop_util.py`.
"""

import json
from dataclasses import asdict
from typing import Any, Dict, List

import numpy as np

from .types import BEEADebugRecord, CandidateScore, UAVONState


def score_to_dict(score: CandidateScore) -> Dict[str, Any]:
    """
    Convert one candidate score into a JSON-friendly dictionary.

    Args:
        score: `CandidateScore` containing the candidate, scalar score components,
            safety state, and reason tags.

    Returns:
        Dictionary with action/value, total score, score components, safety fields,
        and human-readable reasons. Floating values are rounded for readable logs.
    """
    candidate = score.candidate
    return {
        "candidate_id": candidate.candidate_id,
        "action": candidate.action,
        "value": candidate.value,
        "score": round(float(score.total), 4),
        "visual_score": round(float(score.visual_score), 4),
        "graph_score": round(float(score.graph_score), 4),
        "future_score": round(float(score.future_score), 4),
        "safety_score": round(float(score.safety_score), 4),
        "stop_score": round(float(score.stop_score), 4),
        "safety_allowed": bool(candidate.safety_allowed),
        "safety_reasons": list(candidate.safety_reasons),
        "reasons": list(score.reasons),
    }


def make_debug_record(state: UAVONState, selected: CandidateScore, scores: List[CandidateScore], graph, feature_mode: str, slots) -> BEEADebugRecord:
    """
    Build a structured debug record for one decision step.

    Args:
        state: Current UAV state.
        selected: The selected/best candidate score.
        scores: All candidate scores in ranked order.
        graph: Episode graph memory object. Only compact counts are serialized.
        feature_mode: Visual feature mode used by the wrapper, e.g. `simple`.
        slots: Communication slot object. Its `summary()` method is serialized.

    Returns:
        `BEEADebugRecord` that can be converted to text by
        `debug_record_to_prompt(...)`.
    """
    # Keep graph logging compact. Full graph dumps can become large over long
    # episodes and are not needed for first-pass debugging.
    graph_summary = {
        "current_node_id": graph.current_node_id,
        "num_nodes": len(graph.nodes),
        "num_frontiers": sum(1 for node in graph.nodes.values() if node.status == "frontier"),
        "num_blocked": sum(1 for node in graph.nodes.values() if node.status == "blocked"),
    }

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
        graph=graph_summary,
        communication_slots=slots.summary(),
        candidates=[score_to_dict(score) for score in scores],
    )


def debug_record_to_prompt(record: BEEADebugRecord) -> str:
    """
    Convert a debug record into the text saved by UAV-ON prompt logging.

    Args:
        record: Structured debug record from `make_debug_record(...)`.

    Returns:
        A string starting with `[BEEA_UAVON_DEBUG]` followed by formatted JSON.
    """
    return "[BEEA_UAVON_DEBUG]\n" + json.dumps(asdict(record), ensure_ascii=False, default=_json_default, indent=2)


def _json_default(value: Any) -> Any:
    """
    JSON fallback for numpy values used in debug records.

    Args:
        value: Object that the default JSON encoder could not serialize.

    Returns:
        A JSON-friendly Python value.
    """
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return str(value)
