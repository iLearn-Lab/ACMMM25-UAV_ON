import json
from typing import Dict, List

from .types import BEEADebugRecord, CandidateScore, UAVONState


def score_to_dict(score: CandidateScore) -> Dict:
    c = score.candidate
    return{
        "action": c.action,
        "value": c.value,
        "score": round(score.total, 4),
        "visual_score": round(score.visual_score, 4),
        "graph_score": round(score.graph_score, 4),
        "future_score": round(score.future_score, 4),
        "safety_score": round(score.safety_score, 4),
        "stop_score": round(score.stop_score, 4),
        "safety_allowed": c.safety_allowed,
        "safefty_reasons": list(c.safety_reasons),
        "reasons": list(score.reasons),
    }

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

def debug_record_to_prompt(record: BEEADebugRecord) -> str:
    return "[BEEA_UAVON_DEBUG]\n" + json.dumps(record.__dict__, ensure_ascii=False, default=str, indent=2)