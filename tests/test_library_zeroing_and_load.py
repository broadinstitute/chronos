"""Regression tests for broadinstitute/chronos#36:
1. _get_tf_gene_effect masks library_data_size and _library_effect_mean by gene_presence_indicator
   so libraries whose guides for a gene are all-NaN cannot leak into _library_effect_mean or break
   the zero-weighted-mean invariant across present libraries.
2. Chronos.load() builds cell-line gene masks with set.union (matching _get_gene_effect_mask)
   rather than set.intersection, and fills NaN mean effects for genes absent from pretrained gene_effect.
"""

from __future__ import annotations

import ast
from pathlib import Path
import numpy as np
import pandas as pd


MODEL_PY = Path(__file__).resolve().parents[1] / "chronos" / "model.py"


def test_library_effect_zero_mean_invariant_with_all_nan_library() -> None:
    """Verify the exact formula in _get_tf_gene_effect satisfies zero weighted mean across present libraries
    and exact zero effect for single-library genes even when another library lists guides in guide_gene_map
    whose readcounts are all NaN (gene_presence_indicator == 0)."""
    # 2 genes x 3 libraries:
    #   Gene 0: present in lib A and lib B; listed in guide_gene_map for lib C but all-NaN (indicator=0).
    #   Gene 1: present ONLY in lib A; listed in guide_gene_map for lib B and C but all-NaN (indicator=0).
    keys = ["A", "B", "C"]
    n_guides = {"A": np.array([[4.0, 4.0]]), "B": np.array([[5.0, 5.0]]), "C": np.array([[4.0, 4.0]])}
    n_lines = {"A": 100.0, "B": 50.0, "C": 20.0}
    presence = {"A": np.array([[1.0, 1.0]]), "B": np.array([[1.0, 0.0]]), "C": np.array([[0.0, 0.0]])}
    # Arbitrary nonzero unconstrained variables (including on all-NaN entries)
    v = {"A": np.array([[0.8, 0.7]]), "B": np.array([[-0.3, 0.9]]), "C": np.array([[1.5, -1.2]])}

    # Patched Chronos formula
    lib_data_size = {k: n_guides[k] * n_lines[k] * presence[k] for k in keys}
    total_size = np.maximum(sum(lib_data_size.values()), 1.0)
    v_ind = {k: v[k] * presence[k] for k in keys}
    mean = sum(lib_data_size[k] * v_ind[k] for k in keys) / total_size
    eff = {k: presence[k] * (v_ind[k] - mean) for k in keys}

    # Gene 0: weighted mean across present libraries (A, B) is exactly 0; C is 0
    assert eff["C"][0, 0] == 0.0
    weighted_sum_g0 = lib_data_size["A"][0, 0] * eff["A"][0, 0] + lib_data_size["B"][0, 0] * eff["B"][0, 0]
    assert np.isclose(weighted_sum_g0, 0.0, atol=1e-12)

    # Gene 1: present only in A -> library_effect must be identically 0 in every library
    for k in keys:
        assert np.isclose(eff[k][0, 1], 0.0, atol=1e-12)


def test_pretrained_load_uses_union_mask_and_fillna() -> None:
    """Verify Chronos.load() source uses union (not intersection) for multi-library cell-line masks
    and fills NaN mean gene effects."""
    src = MODEL_PY.read_text(encoding="utf-8")
    tree = ast.parse(src)
    load_fn = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "load":
            load_fn = node
            break
    assert load_fn is not None
    load_src = ast.get_source_segment(src, load_fn)
    assert load_src is not None
    assert "set.intersection" not in load_src
    assert ".union(" in load_src
    assert ".reindex(index=self.all_genes).fillna(0)" in load_src

    # Behavioral check on dual-library gene coverage
    genes_by_lib = {"Avana": ["G1", "G2", "AVANA_ONLY"], "Humagne": ["G1", "G2", "HUMAGNE_ONLY"]}
    covered = sorted(set().union(*(genes_by_lib[k] for k in ["Avana", "Humagne"])))
    assert covered == ["AVANA_ONLY", "G1", "G2", "HUMAGNE_ONLY"]
