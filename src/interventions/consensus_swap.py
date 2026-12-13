"""Consensus swap: remove head interactions that the LLM and a trained LightGCN both doubt,
and give each affected user as many tail items that the LightGCN ranks high and the LLM does not veto.

See _consensus.py for the rule. Needs llard/teacher_scores.py output for the seed.

    python src/interventions/consensus_swap.py --data data/ml1m --out runs/test_consensus_swap --budget_frac 0.05 --seed 1
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _consensus import run  # noqa: E402

if __name__ == "__main__":
    run("consensus_swap", __doc__)
