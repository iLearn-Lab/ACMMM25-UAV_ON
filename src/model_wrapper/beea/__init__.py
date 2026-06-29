"""BEEA-inspired UAV-ON wrapper package.

This package contains the training-free v1 implementation of the BEEA/EvoAgent
adaptation for UAV-ON. The modules are intentionally small and interpretable:
raw UAV-ON episode history is converted into structured state, primitive action
candidates are generated, safety and graph-memory features are applied, and a
heuristic scorer selects the next UAV action.

The public entrypoint is `BEEAUAVON`, which follows the same wrapper contract as
existing UAV-ON baselines.
"""

from .wrapper import BEEAUAVON

__all__ = ["BEEAUAVON"]
