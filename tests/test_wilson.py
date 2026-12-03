import numpy as np

from copaings import plots


def test_wilson_inside_0_1_and_asymmetric():
    x = np.array([0, 5, 50, 100])
    y = np.array([100, 100, 100, 100])
    err = plots.compute_wilson_error(x, y)
    f = x / y
    assert err.shape == (2, 4)
    # bounds stay in [0, 1]
    assert np.all(f - err[0] >= 0)
    assert np.all(f + err[1] <= 1)
    # zero successes: no error below, a real error above
    assert err[0, 0] == 0 and err[1, 0] > 0
    # f = 0.5: symmetric, close to sqrt(f (1 - f) / n)
    assert np.isclose(err[0, 2], err[1, 2])
    assert np.isclose(err[0, 2], np.sqrt(0.25 / 100), rtol=0.05)


def test_wilson_empty_bin_is_nan():
    err = plots.compute_wilson_error(np.array([0, 3]), np.array([0, 10]))
    assert np.all(np.isnan(err[:, 0]))
    assert np.all(np.isfinite(err[:, 1]))


def test_error_band_both_shapes():
    f = np.array([0.2, 0.4])
    low, high = plots._error_band(f, np.array([0.1, 0.1]))
    assert np.allclose(low, [0.1, 0.3]) and np.allclose(high, [0.3, 0.5])
    low, high = plots._error_band(f, np.array([[0.05, 0.1], [0.1, 0.2]]))
    assert np.allclose(low, [0.15, 0.3]) and np.allclose(high, [0.3, 0.6])
