"""Tests for the RecBole compatibility shims.

The SciPy test matters most: it reproduces the exact sequence RecBole's LightGCN
runs in ``get_norm_adj_mat`` and checks the result numerically, not just that the
call stopped raising.

Run with:  python -m pytest tests -q      (from the repository root)
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import _compat  # noqa: E402,F401  (importing is what applies the shims)


def test_numpy_aliases_recbole_needs_are_present():
    # Config.compatibility_settings() assigns each of these.
    for name in ("float_", "complex_", "object_", "str_", "bool_", "int_"):
        assert hasattr(np, name), f"np.{name} is missing"
    assert np.float_ is np.float64


def test_dok_update_exists_and_is_callable():
    matrix = sp.dok_matrix((3, 3), dtype=np.float32)
    assert hasattr(matrix, "_update")
    matrix._update({(0, 1): 1, (1, 0): 1})
    assert matrix.nnz == 2
    assert matrix[0, 1] == pytest.approx(1.0)


def test_dok_update_normalises_numpy_integer_keys():
    # RecBole passes keys straight from coo_matrix .row / .col, which are numpy
    # integers rather than Python ints.
    matrix = sp.dok_matrix((4, 4), dtype=np.float32)
    keys = {(np.int32(2), np.int64(3)): 1}
    matrix._update(keys)
    assert matrix.nnz == 1
    assert matrix[2, 3] == pytest.approx(1.0)


def test_lightgcn_normalised_adjacency_is_correct():
    """Reproduce RecBole's get_norm_adj_mat and check it against a direct D^-1/2 A D^-1/2."""
    n_users, n_items = 6, 4
    rng = np.random.default_rng(0)
    dense = (rng.random((n_users, n_items)) > 0.5).astype(np.float32)
    inter_m = sp.coo_matrix(dense)
    inter_m_t = inter_m.transpose()

    size = n_users + n_items
    adjacency = sp.dok_matrix((size, size), dtype=np.float32)
    data_dict = dict(zip(zip(inter_m.row, inter_m.col + n_users), [1] * inter_m.nnz))
    data_dict.update(
        dict(zip(zip(inter_m_t.row + n_users, inter_m_t.col), [1] * inter_m_t.nnz))
    )
    adjacency._update(data_dict)

    # two entries per interaction, and the matrix must be symmetric
    assert adjacency.nnz == 2 * inter_m.nnz
    assert np.allclose(adjacency.toarray(), adjacency.toarray().T)

    degree = np.array((adjacency > 0).sum(axis=1)).flatten() + 1e-7
    scaling = sp.diags(np.power(degree, -0.5))
    laplacian = sp.coo_matrix(scaling @ adjacency @ scaling)

    expected = adjacency.toarray() / np.sqrt(np.outer(degree, degree))
    assert np.allclose(laplacian.toarray(), expected, atol=1e-6)
    assert np.isfinite(laplacian.data).all()


def test_report_mentions_what_was_patched():
    text = _compat.report()
    assert isinstance(text, str) and text


def test_the_shim_does_not_emit_warnings_on_import():
    """On NumPy 1.x, probing the deprecated aliases warns unless it is silenced.

    Several of these names still exist on NumPy 1.x and are merely deprecated,
    so `hasattr` alone emits a DeprecationWarning for each. Nothing is patched
    in that case, which makes the warnings pure noise in every test run and
    every training log.
    """
    import importlib
    import warnings as _warnings

    with _warnings.catch_warnings(record=True) as caught:
        _warnings.simplefilter("always")
        importlib.reload(_compat)

    noisy = [w for w in caught if "deprecated alias" in str(w.message)]
    assert not noisy, f"{len(noisy)} alias deprecation warning(s) leaked: {[str(w.message)[:60] for w in noisy[:3]]}"


def test_aliases_are_still_restored_after_silencing():
    """Silencing the probe must not stop it from patching what is missing."""
    assert hasattr(np, "float_") and np.float_ is np.float64
    assert hasattr(np, "NaN")
    assert hasattr(sp.dok_matrix, "_update")
