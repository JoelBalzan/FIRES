import numpy as np

from fires.core.genfns import _draw_amplitudes, _expected_pa_variance


def _comp(N=200, tau=0.0):
    # (N, t0, width, w_lo, w_hi, tau, spec_idx, A_mean, A_sd)
    return [(N, 0.0, 0.5, 0.05, 0.2, tau, 0.0, 1.0, 0.0)]


def test_amplitude_draws_leave_global_rng_alone():
    np.random.seed(7)
    a = np.random.random()
    np.random.seed(7)
    _draw_amplitudes(np.random.default_rng(1), 100, 1.0, 0.0,
                     {"dist": "powerlaw", "powerlaw_alpha": 3.0, "powerlaw_xmin_scale": 0.1,
                      "powerlaw_xmax_scale": 10.0})
    assert np.random.random() == a


def test_expected_variance_scaling():
    t = np.arange(-3.0, 3.0, 0.01)
    freq = np.arange(800.0, 900.0, 10.0)
    v10, G = _expected_pa_variance(10.0, _comp(), t, freq_mhz=freq, n_draws=50)
    v5, G5 = _expected_pa_variance(5.0, _comp(), t, freq_mhz=freq, n_draws=50)
    assert G == G5 and 0 < G < 1
    assert 3.5 < v10 / v5 < 4.5                     # ~sigma^2 at small spread
    v_more, _ = _expected_pa_variance(10.0, _comp(N=800), t, freq_mhz=freq, n_draws=50)
    assert v_more < v10                              # more overlapping shots -> less variance
    v_sc, _ = _expected_pa_variance(10.0, _comp(tau=1.0), t, freq_mhz=freq, n_draws=50)
    assert v_sc < v10                                # scattering flattens psi(t) within a burst
    s = np.deg2rad(10.0)                             # V(psi) = -ln(R)/2 = S^2 = sinh(4 s^2) G / 4
    assert np.isclose(v10, np.rad2deg(np.rad2deg(0.25 * np.sinh(4 * s ** 2) * G)))


def test_central_stat_switch():
    from fires.plotting import plotmodes as pm
    y = {1.0: [1.0, 2.0, 9.0]}
    with pm._pa_var_settings(central="median"):
        assert pm._median_percentiles(y, [1.0])[0][0] == 2.0
    with pm._pa_var_settings(central="mean"):
        assert pm._median_percentiles(y, [1.0])[0][0] == 4.0
    assert pm._PA_VAR.central == "median"
