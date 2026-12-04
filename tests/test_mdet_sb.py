import numpy as np
import pandas as pd

from copaings import mdet_sb


def _table(rows):
    df = pd.DataFrame(rows, columns=mdet_sb.KEY + ['blending_entropy_Euclid']).set_index(mdet_sb.KEY)
    for c in ('blending_entropy_HST', 'purity_Euclid', 'purity_HST'):
        df[c] = 0.0
    return df


def test_attach_sb_per_step():
    tables = {'ns': _table([(5063, 10, 1, 2, 0, 0.5), (5063, 10, 1, 2, 1, -1.0), (5063, 11, 1, 2, 0, 9.0)]),
              '1p': _table([(5063, 10, 1, 2, 0, 0.7)])}
    cat = {'mcal_step': np.array(['ns', 'ns', 'ns', '1p', '1p', '1m']), 'cell_i': np.full(6, 1), 'cell_j': np.full(6, 2),
           'obj_id': np.array([0, 1, 7, 0, 1, 0])}
    out = mdet_sb.attach_sb(cat, 5063, 10, tables)['blending_entropy_Euclid']
    assert out[0] == 0.5 and out[1] == -1.0 and out[3] == 0.7   # matched (-1 stays -1)
    assert np.isnan(out[[2, 4, 5]]).all()                       # not in the sample / step without table: NaN, not -1
    assert 9.0 not in out                                        # other patch not picked up


def test_duplicate_key_rejected(tmp_path):
    import pytest
    df = _table([(1, 1, 1, 1, 1, 0.1), (1, 1, 1, 1, 1, 0.2)]).reset_index()
    (tmp_path / 'x').mkdir()
    df.to_parquet(tmp_path / 'x' / 'lsst_sb.parquet')
    with pytest.raises(ValueError):
        mdet_sb.load_sb({'ns': str(tmp_path / 'x')})
