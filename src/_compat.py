"""Compatibility shims that let RecBole 1.2.1 run on a current scientific stack.

RecBole 1.2.1 was released before NumPy 2 and before SciPy 1.13, and it reaches
for a handful of names that both have since removed. Pinning the libraries down
to the versions it expects is not an option in a modern environment: on a recent stack,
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
# pandas changed what Series.agg(len) means
# --------------------------------------------------------------------------- #
#
# RecBole uses ``series.agg(len)`` in two places to get the length of each item
# in a column of arrays. On a current pandas that expression returns the length
# of the *series* -- one number -- because ``len`` is treated as a reduction.
# It has to be ``series.map(len)``.
#
# Both places are on the sequential benchmark path, which is how SASRec reads
# our fixed splits, and only one of them fails loudly:
#
# * ``Dataset._remap`` raises "Length of values (1) does not match length of
#   index (N)" while remapping the history column.
# * ``SequentialDataset._benchmark_presets`` does not raise. It writes the row
#   count into ``item_length`` for every row, so every user would be recorded as
#   having a history as long as the whole file. SASRec reads the last position
#   of each sequence from that field.
#
# Unlike the shims above, these are patched unconditionally rather than only
# when something is missing. ``map`` is the correct expression on every pandas
# version, so applying it always is both safe and the only way to be sure the
# silent one is not in effect.

def patch_recbole() -> str:
    """Correct RecBole's two ``Series.agg(len)`` calls. Call after importing RecBole.

    Returns a one line description for the run log. Importing RecBole is what
    makes these classes available, so this cannot run at module import time the
    way the NumPy and SciPy shims do.
    """
    from recbole.data.dataset.dataset import Dataset
    from recbole.data.dataset.sequential_dataset import SequentialDataset
    from recbole.utils.enum_type import FeatureSource, FeatureType
    import pandas as pd

    def _concat_remaped_tokens(self, remap_list):
        """RecBole's version with the other ``agg`` call removed.

        The original flattens a sequence column with
        ``feat[field].agg(np.concatenate)``. Whether pandas treats that as a
        reduction over the series or as an elementwise call has changed between
        versions, and this is the only place in the sequential path where the
        answer is not obviously one or the other. An explicit concatenation of
        the column's values does the same thing on every version, so the
        ambiguity is removed rather than tested for.
        """
        tokens = []
        for feat, field, ftype in remap_list:
            if ftype == FeatureType.TOKEN:
                tokens.append(feat[field].values)
            elif ftype == FeatureType.TOKEN_SEQ:
                tokens.append(np.concatenate(list(feat[field].values)))
        split_point = np.cumsum(list(map(len, tokens)))[:-1]
        return np.concatenate(tokens), split_point

    def _remap(self, remap_list):
        """RecBole's Dataset._remap with agg(len) corrected to map(len)."""
        if len(remap_list) == 0:
            return
        tokens, split_point = self._concat_remaped_tokens(remap_list)
        new_ids_list, mp = pd.factorize(tokens)
        new_ids_list = np.split(new_ids_list + 1, split_point)
        mp = np.array(["[PAD]"] + list(mp))
        token_id = {token: index for index, token in enumerate(mp)}

        for (feat, field, ftype), new_ids in zip(remap_list, new_ids_list):
            if field not in self.field2id_token:
                self.field2id_token[field] = mp
                self.field2token_id[field] = token_id
            if ftype == FeatureType.TOKEN:
                feat[field] = new_ids
            elif ftype == FeatureType.TOKEN_SEQ:
                inner_split = np.cumsum(feat[field].map(len))[:-1]
                feat[field] = np.split(new_ids, inner_split)

    def _benchmark_presets(self):
        """RecBole's SequentialDataset._benchmark_presets, same correction."""
        list_suffix = self.config["LIST_SUFFIX"]
        for field in self.inter_feat:
            if field + list_suffix in self.inter_feat:
                setattr(self, f"{field}_list_field", field + list_suffix)
        self.set_field_property(
            self.item_list_length_field, FeatureType.TOKEN, FeatureSource.INTERACTION, 1
        )
        self.inter_feat[self.item_list_length_field] = self.inter_feat[
            self.item_id_list_field
        ].map(len)

    Dataset._concat_remaped_tokens = _concat_remaped_tokens
    Dataset._remap = _remap
    SequentialDataset._benchmark_presets = _benchmark_presets
    return (
        f"pandas {pd.__version__}: replaced Dataset._remap, "
        f"Dataset._concat_remaped_tokens and "
        f"SequentialDataset._benchmark_presets (Series.agg is version dependent)"
    )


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
