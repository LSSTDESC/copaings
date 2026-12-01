"""build_lsst_mdet on a synthetic lsst-mdet patch file."""
import numpy as np
import pytest

rustfits = pytest.importorskip('rustfits')

from copaings import catalogs
from copaings.config import Case


def _write_patch(path, n=6):
    rng = np.random.default_rng(1)
    rows = {}
    steps = np.repeat(['ns', '1p'], n)
    N = 2 * n
    rows['mcal_step'] = steps
    rows['cell_i'] = np.zeros(N, int); rows['cell_j'] = np.ones(N, int); rows['obj_id'] = np.tile(np.arange(n), 2)
    rows['flags'] = np.zeros(N, int); rows['g_flags'] = np.zeros(N, int)
    rows['is_primary'] = np.ones(N, bool)
    rows['ra'] = 53.0 + 0.001 * np.tile(np.arange(n), 2); rows['dec'] = -27.8 + 0.0 * np.arange(N)
    rows['s2n'] = np.full(N, 50.0); rows['g1'] = np.full(N, 0.3); rows['g2'] = np.zeros(N)
    rows['T'] = np.full(N, 0.5); rows['psf_T'] = np.full(N, 0.4); rows['mfrac'] = np.zeros(N)
    rows['rmi'] = np.zeros(N); rows['imz'] = np.zeros(N)
    for b in 'riz':
        rows[f'flux_{b}'] = np.full(N, 1000.0); rows[f'flux_err_{b}'] = np.full(N, 10.0)
    rows['flags'][3] = 1          # ns object 3 fails
    rows['g_flags'][2] = 1        # ns object 2 has no shape
    rows['is_primary'][4] = False  # ns object 4 is a cell-overlap duplicate
    rows['mcal_step'] = np.array(rows['mcal_step'])
    with rustfits.FITS(str(path), 'w+') as f:
        f.write(rows, extname='cat')


def test_build_lsst_mdet(tmp_path):
    (tmp_path / '05063').mkdir()
    _write_patch(tmp_path / '05063' / '05063-00010-mdet.fits')
    case = Case(name='t', source='mdet', mdet_dir=str(tmp_path), tracts=[5063])
    df = catalogs.build_lsst_mdet(case)
    assert list(df['obj_id']) == [0, 1, 2, 5]  # ns only, no failed / duplicate rows
    sh = catalogs.build_lsst_mdet(Case(name='t', source='mdet', mdet_dir=str(tmp_path), tracts=[5063], mdet_selection='shape'))
    assert list(sh['obj_id']) == [0, 1, 5]
    assert not sh['Ixx_pixel_i'].isna().any() and df['Ixx_pixel_i'].isna().sum() == 1
    assert set(df['tract_id']) == {5063} and set(df['patch']) == {10}
    # round PSF: trace = (T + psf_T) / pixel_scale^2 ; e = 2g/(1+g^2)
    df = sh  # shaped objects only (the one without a shape has NaN moments)
    tr = df['Ixx_pixel_i'] + df['Iyy_pixel_i']
    assert np.allclose(tr, 0.9 / 0.04)
    e1 = (df['Ixx_pixel_i'] - df['Iyy_pixel_i']) * 0.04 / 0.5  # (Ixx-Iyy) = e1 T
    assert np.allclose(e1, 2 * 0.3 / (1 + 0.09))
    assert np.allclose(df['psf_fwhm_i'], 2.3548 * np.sqrt(0.2), rtol=1e-4)
    assert np.allclose(df['i_cModel_mag'], 31.4 - 2.5 * 3)
    assert np.isnan(df['u_cModel_mag']).all() and np.isnan(df['y_cModel_mag']).all()
    assert {'x', 'y', 'ellipticity', 'e1', 'e2'} <= set(df.columns)
    assert len(catalogs.build_lsst_mdet(Case(name='t', source='mdet', mdet_dir=str(tmp_path), tracts=[5063],
                                             mdet_selection='none'))) == 5  # the non-primary row stays out


def test_mdet_case_needs_dir(tmp_path):
    p = tmp_path / 'c.yaml'
    p.write_text('name: x\nsource: mdet\n')
    with pytest.raises(ValueError):
        Case.from_yaml(str(p))
