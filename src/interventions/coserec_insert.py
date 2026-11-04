"""CoSeRec Insert only (Youngmin Im).

The same augmentation as ``coserec.py`` with ``sub_frac 0``: every edit is an
inserted correlated interaction and nothing is removed, so ``direction`` is
``add`` and the run is directly comparable with the ``random_add`` and
``repeat_add`` controls at the same budget. This is the main CoSeRec condition
of the benchmark; ``coserec`` (Insert + Substitute) is the hybrid variant.

It exists as its own file so ``run_grid.py`` can address it by name and its runs
get their own directory and ``method`` label, without changing the shared grid.

    python src/interventions/coserec_insert.py \
        --data data/ml1m --out runs/t --budget_frac 0.05 --seed 1
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from coserec import main  # noqa: E402

if __name__ == "__main__":
    main(method="coserec_insert", default_sub_frac=0.0)
