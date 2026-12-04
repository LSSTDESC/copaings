"""Attach the blending entropy to the rows of lsst-mdet catalogs, one matching per metacal step.

The ensemble response method applies the selection to every metacal step with the step's own measured values. For a selection
on S_b this needs S_b of each step's objects, so each step is matched on its own (a case with ``mdet_step`` set to the step, see
``cases/mdet_steps_example.yaml``), and the sheared steps reuse the magnitude trees of the no-shear step (``tree_from``).

>>> tables = load_sb({'ns': '/path/mdet_baseline_v2', '1p': '/path/mdet_baseline_1p_v2', ...})
>>> sb = attach_sb(cat, tract, patch, tables)        # cat: the 'cat' HDU of one patch file
>>> sb['blending_entropy_Euclid']                   # one value per row of cat; NaN = row not in the matched sample
"""
import numpy as np
import pandas as pd

KEY = ['tract_id', 'patch', 'cell_i', 'cell_j', 'obj_id']
SB_COLUMNS = ('blending_entropy_Euclid', 'blending_entropy_HST', 'purity_Euclid', 'purity_HST')


def load_sb(runs, columns=SB_COLUMNS):
    """Read ``lsst_sb.parquet`` of the matching run of each metacal step.

    Parameters
    ----------
    runs : dict
        ``{step: output directory of the case}``, with steps among ``ns``, ``1p``, ``1m``, ``2p``, ``2m``.
    columns : sequence of str
        Columns to keep.

    Returns
    -------
    dict
        ``{step: DataFrame}`` indexed by (tract_id, patch, cell_i, cell_j, obj_id).

    Raises
    ------
    ValueError
        If an object appears twice in a table (the key must identify an object).
    """
    out = {}
    for step, d in runs.items():
        df = pd.read_parquet(f'{d}/lsst_sb.parquet', columns=KEY + list(columns)).set_index(KEY)
        if df.index.duplicated().any():
            raise ValueError(f'{step}: object key not unique in {d}')
        out[step] = df
    return out


def attach_sb(cat, tract, patch, tables, columns=SB_COLUMNS):
    """Entropy of every row of an mdet patch catalog.

    Parameters
    ----------
    cat : dict-like
        Columns ``mcal_step``, ``cell_i``, ``cell_j`` and ``obj_id`` of the ``cat`` HDU of one patch (object ids are per cell).
    tract, patch : int
        Tract and patch of the file, which the HDU does not contain.
    tables : dict
        Output of `load_sb`. A step that is not in it gives NaN for its rows.
    columns : sequence of str

    Returns
    -------
    dict of numpy.ndarray
        ``{column: float array}``, one value per row. NaN marks a row that was not matched: not in the selected sample of its
        step (not primary, failed fit, ...), whereas -1 is a matched object that overlaps no galaxy of the survey.
    """
    step = np.asarray(cat['mcal_step']).astype(str)
    ci, cj, oid = (np.asarray(cat[k]) for k in ('cell_i', 'cell_j', 'obj_id'))
    out = {c: np.full(len(step), np.nan) for c in columns}
    for s, table in tables.items():
        m = step == s
        if not m.any():
            continue
        idx = pd.MultiIndex.from_arrays([np.full(m.sum(), tract), np.full(m.sum(), patch), ci[m], cj[m], oid[m]], names=KEY)
        sub = table.reindex(idx)
        for c in columns:
            out[c][m] = sub[c].to_numpy(dtype=float)
    return out
