"""build_lsst on a synthetic butler object table: point sources dropped, NaN extendedness kept."""
import numpy as np
import pandas as pd

from copaings import catalogs
from copaings.config import Case


def _raw(ext):
    n = len(ext)
    case = Case(name='t')
    raw = {old: np.ones(n) for old in case.columns.values()}
    raw.update({'coord_ra': 53.0 + 1e-4 * np.arange(n), 'coord_dec': np.full(n, -27.8),
                'i_extendedness': np.asarray(ext, float), 'tract_id': np.full(n, 5063)})
    df = pd.DataFrame(raw)
    df[case.columns['ra']] = df['coord_ra']
    df[case.columns['dec']] = df['coord_dec']
    df[case.columns['i_extendedness']] = df['i_extendedness']
    return case, df


def test_build_lsst_keeps_nan_extendedness():
    case, raw = _raw([1.0, 0.0, np.nan, 1.0])
    df = catalogs.build_lsst(case, raw)
    assert len(df) == 3  # the point source (0) is dropped, NaN is kept
    assert df['i_extendedness'].isna().sum() == 1
    assert (df['i_extendedness'].dropna() == 1).all()


def test_lsst_all_radec_same_selection():
    case, raw = _raw([1.0, 0.0, np.nan, 1.0])
    pos = catalogs.lsst_all_radec(case, raw)
    assert len(pos) == 3  # same rows as build_lsst: only the point source is dropped
