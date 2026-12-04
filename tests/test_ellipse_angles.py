"""The true ellipses must have the angle of `position_angle_true` in the frame of the LSST x, y, in both places where they
are built: the ellipse overlap test (eot_fast) and the S_b graphs (friendly, through sb_core.friendly_true_cat).

Frame: x towards decreasing RA, y towards +Dec (catalogs._finish_lsst); `position_angle_true` is the angle of the major axis
from +x to +y, like the angle of the LSST second moments (friendly.ellipses.moments2ab). friendly's own deg2pix uses
270 - angle (DC2 truth convention), the mirror image (theta -> 90 - theta) in this frame."""
import numpy as np
import pandas as pd
import pytest

from copaings import deps

deps.add_friendly_to_path()
import friendly.ellipses as ellipses  # noqa: E402
from copaings.eot_fast import EllipseCache, split_group  # noqa: E402
from copaings.sb_core import friendly_true_cat  # noqa: E402

PS = 0.2
RA0, DEC0 = 53.1, -28.0
LN2 = 2 * np.log(2)


def _major_axis_angle(params):
    """Angle [deg, mod 180] of the major axis of conics (A, B, C, ...) from friendly.ellipses.ab2AB (C halved)."""
    out = []
    for A, B, C in np.atleast_2d(params)[:, :3]:
        _, v = np.linalg.eigh(np.array([[A, C], [C, B]]))
        out.append(np.degrees(np.arctan2(v[1, 0], v[0, 0])) % 180)  # smallest eigenvalue: major axis
    return np.array(out)


def _diff(a, b):
    return np.abs((np.asarray(a) - np.asarray(b) + 90) % 180 - 90)


def _lsst(dx_arcsec, dy_arcsec, a_arcsec, b_arcsec, angle):
    """LSST objects at offsets (x, y) [arcsec] in the copaings frame, with moments of an ellipse (a, b, angle)."""
    dx, dy = np.atleast_1d(dx_arcsec), np.atleast_1d(dy_arcsec)
    dec = DEC0 + dy / 3600
    ra = RA0 - dx / 3600 / np.cos(np.radians(dec))  # x grows towards decreasing RA
    la, lb = (a_arcsec / PS) ** 2 / LN2, (b_arcsec / PS) ** 2 / LN2  # friendly: a = sqrt(2 ln2 lambda)
    t = np.radians(angle)
    ixx = la * np.cos(t) ** 2 + lb * np.sin(t) ** 2
    iyy = la * np.sin(t) ** 2 + lb * np.cos(t) ** 2
    ixy = (la - lb) * np.sin(t) * np.cos(t)
    n = len(dx)
    return pd.DataFrame({'ra': ra, 'dec': dec, 'x': (RA0 - ra) * np.cos(np.radians(dec)) * 3600 / PS,
                         'y': (dec - DEC0) * 3600 / PS, 'Ixx_pixel_i': np.full(n, ixx), 'Iyy_pixel_i': np.full(n, iyy),
                         'Ixy_pixel_i': np.full(n, ixy), 'psf_fwhm_i': 0.01})


def _true(dx_arcsec, dy_arcsec, a_arcsec, b_arcsec, angle):
    dx, dy = np.atleast_1d(dx_arcsec), np.atleast_1d(dy_arcsec)
    dec = DEC0 + dy / 3600
    n = len(dx)
    return pd.DataFrame({'ra': RA0 - dx / 3600 / np.cos(np.radians(dec)), 'dec': dec, 'size_true': np.full(n, a_arcsec),
                         'size_minor_true': np.full(n, b_arcsec), 'position_angle_true': np.full(n, float(angle)),
                         'mag_i': 24.0})


@pytest.mark.parametrize('angle', [0., 20., 45., 70., 120., 160.])
def test_lsst_and_true_conics_have_the_catalog_angle(angle):
    lsst = _lsst([0.], [0.], 1.0, 0.3, angle)
    true = _true([0., 0.], [0., 0.], 1.0, 0.3, angle)
    cache = EllipseCache(lsst, true)
    assert _diff(_major_axis_angle(cache.lparam), angle).max() < 1e-6
    params, _, _, _ = cache.true_params([1], [0])
    assert _diff(_major_axis_angle(params), angle).max() < 1e-6


@pytest.mark.parametrize('angle', [0., 20., 45., 70., 120., 160.])
def test_friendly_true_cat_gives_the_catalog_angle(angle):
    lsst = _lsst([0.], [0.], 1.0, 0.3, angle)
    true = _true([0., 0.], [0., 0.], 1.0, 0.3, angle)
    before = true.copy()
    infos = ellipses.ellipse_infos([[1], [0]], friendly_true_cat(true), lsst, dc2_type='galaxy')
    assert _diff(infos['theta'].values, angle).max() < 1e-9
    params = ellipses.ellipse_parameters(infos)
    assert _diff(_major_axis_angle(params[['A', 'B', 'C']].to_numpy()), angle).max() < 1e-6
    pd.testing.assert_frame_equal(true, before)  # the input catalog is not modified


def test_overlap_needs_the_right_angle():
    """Two thin ellipses along x, 2.5" apart along x: they overlap; the mirrored true ellipse (along y) would not."""
    lsst = _lsst([0.], [0.], 1.5, 0.1, 0.)
    true = _true([50., 2.5], [50., 0.], 1.5, 0.1, 0.)  # row 0 far away (a true row equal to an LSST row is dropped)
    comps = split_group(EllipseCache(lsst, true), [[1], [0]])
    assert sorted((tuple(c[0]), tuple(c[1])) for c in comps) == [((1,), (0,))]
    true['position_angle_true'] = 90.  # what 270 - angle drew for angle = 0
    comps = split_group(EllipseCache(lsst, true), [[1], [0]])
    assert sorted((tuple(c[0]), tuple(c[1])) for c in comps) == [((), (0,)), ((1,), ())]
