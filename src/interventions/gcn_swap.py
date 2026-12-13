"""gcn_swap: consensus_swap without the LLM condition in the removal rule (collaborative view alone).

Control for the LLM's share in the consensus edit: removes head interactions the teacher ranks in the
lower half of the user's own training items (teacher_pct < 0.5), lowest first, up to the budget, with no
LLaRD tier requirement; then adds teacher-top tail items per user as consensus_swap does, without the LLM veto.

    python src/interventions/gcn_swap.py --data data/ml1m --out runs/test_gcn_swap --budget 30293 --seed 1
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _consensus import run  # noqa: E402

if __name__ == "__main__":
    run("gcn_swap", __doc__)
