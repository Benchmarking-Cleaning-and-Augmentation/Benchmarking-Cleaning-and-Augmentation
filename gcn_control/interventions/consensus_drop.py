"""Consensus drop: only the removal half of consensus_swap (control).

See _consensus.py for the rule. Needs llard/teacher_scores.py output for the seed.

    python src/interventions/consensus_drop.py --data data/ml1m --out runs/test_consensus_drop --budget_frac 0.05 --seed 1
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _consensus import run  # noqa: E402

if __name__ == "__main__":
    run("consensus_drop", __doc__)
