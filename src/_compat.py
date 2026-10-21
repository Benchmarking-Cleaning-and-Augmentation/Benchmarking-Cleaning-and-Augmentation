"""Compatibility shims that let RecBole 1.2.1 run on a current scientific stack.

RecBole 1.2.1 was released before NumPy 2 and before SciPy 1.13, and it reaches
for a handful of names that both have since removed. Pinning the libraries down
to the versions it expects is not an option in a modern environment: on Colab,
for instance, torch, scipy and jax are all built against NumPy 2, so pinning
NumPy below 2 breaks those instead. The shims here close the gap from the other
side, restoring only what RecBole actually calls.

Import this module before RecBole. ``run_backbone.py`` does so at the top and
prints ``report()`` so the run log records what had to be patched.

Each patch is applied only when the name is genuinely missing, so this module is
a no-op on older NumPy and SciPy and will quietly stop doing anything once
RecBole is updated.
"""

from __future__ import annotations

import warnings

import numpy as np


# --------------------------------------------------------------------------- #
# NumPy 2 removed these aliases
# --------------------------------------------------------------------------- #

# RecBole's Config.compatibility_settings() assigns np.float = np.float_ and
# similar, so the right hand sides have to exist for it to import at all.
_REMOVED_ALIASES = {
    "NaN": np.nan,
    "Inf": np.inf,
    "Infinity": np.inf,
    "NAN": np.nan,
    "NINF": -np.inf,
    "PINF": np.inf,
    "float_": np.float64,
    "complex_": np.complex128,
    "unicode_": np.str_,
    "string_": np.bytes_,
    "int0": np.intp,
    "uint0": np.uintp,
    "bool8": np.bool_,
    "object0": np.object_,
    "str0": np.str_,
    "void0": np.void,
    "alltrue": np.all,
    "sometrue": np.any,
    "cumproduct": np.cumprod,
    "product": np.prod,
    "round_": np.round,
    "in1d": np.isin,
}

restored_numpy_aliases: list[str] = []

# The probe itself has to be silenced. On NumPy 1.x several of these names still
# exist but are deprecated, so merely asking whether they are there emits a
# DeprecationWarning per name. Nothing is patched in that case; the warnings
# would be pure noise in every test run and every training log.
with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    for _name, _replacement in _REMOVED_ALIASES.items():
        if not hasattr(np, _name):
            setattr(np, _name, _replacement)
            restored_numpy_aliases.append(_name)


# --------------------------------------------------------------------------- #
# SciPy 1.13 removed dok_matrix._update
# --------------------------------------------------------------------------- #

def _dok_update(self, data) -> None:
    """Bulk insert entries into a DOK matrix without per item validation.

    LightGCN builds the symmetric user-item adjacency matrix by assembling a
    plain dict of ``(row, col) -> 1`` and handing it to ``A._update(...)``. That
    private method bypassed the per key checks of ``__setitem__``, which matters
    because the dict holds two entries per interaction.

    Up to SciPy 1.12 a DOK matrix subclassed ``dict`` and ``_update`` was
    ``dict.update``. From 1.13 the mapping lives in ``self._dict`` instead and
    the method is gone. This restores the behaviour against whichever layout is
    present, normalising keys to plain ints and values to the matrix dtype,
    which is what the newer internal storage expects.

    Verified against RecBole's own ``get_norm_adj_mat`` logic: the assembled
    matrix is symmetric with two entries per interaction, and the normalised
    Laplacian matches a direct computation of D^(-1/2) A D^(-1/2).
    """
    target = getattr(self, "_dict", None)
    if target is None:  # SciPy < 1.13, where the matrix is itself a dict
        dict.update(self, data)
        return
    cast = self.dtype.type
    target.update(
        {(int(row), int(col)): cast(value) for (row, col), value in data.items()}
    )


scipy_dok_patched = False
try:
    import scipy.sparse as _sparse
except ImportError:  # pragma: no cover - SciPy is a hard RecBole dependency
    pass
else:
    if not hasattr(_sparse.dok_matrix, "_update"):
        _sparse.dok_matrix._update = _dok_update
        scipy_dok_patched = True


# --------------------------------------------------------------------------- #

def report() -> str:
    """One line describing what had to be patched, for the run log."""
    parts = []
    if restored_numpy_aliases:
        parts.append(
            f"numpy {np.__version__}: restored "
            f"{len(restored_numpy_aliases)} removed alias(es)"
        )
    if scipy_dok_patched:
        import scipy

        parts.append(f"scipy {scipy.__version__}: restored dok_matrix._update")
    if not parts:
        return "no compatibility shims needed"
    return "RecBole 1.2.1 shims applied -> " + " | ".join(parts)
