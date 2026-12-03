import warnings
from pathlib import Path

import numpy as np
import pytest

import fires
from fires.config.schema import parse_fires_config
from fires.core.genfns import _amplitude_bounds, _draw_amplitudes
from fires.utils.config import _read_toml


def _default_raw():
    return _read_toml(Path(fires.__file__).parent / "config" / "fires.toml")


@pytest.mark.parametrize("alpha", [1.0, 2.0, 3.0])
def test_powerlaw_absolute_bounds(alpha):
    cfg = {"dist": "powerlaw", "powerlaw_alpha": alpha, "powerlaw_A_min": 0.1, "powerlaw_A_max": 10.0}
    assert _amplitude_bounds("powerlaw", 123.0, cfg) == (0.1, 10.0)   # amplitude_Jy is ignored
    a = _draw_amplitudes(np.random.default_rng(0), 200_000, 123.0, 0.0, cfg)
    assert a.min() >= 0.1 and a.max() <= 10.0
    # fraction below the geometric midpoint matches the analytic CDF
    x = np.sqrt(0.1 * 10.0)
    if alpha == 1.0:
        cdf = 0.5
    else:
        p = 1 - alpha
        cdf = (x ** p - 0.1 ** p) / (10.0 ** p - 0.1 ** p)
    assert abs(np.mean(a < x) - cdf) < 0.01


def test_uniform_absolute_bounds():
    cfg = {"dist": "uniform", "uniform_A_min": 1.0, "uniform_A_max": 3.0}
    assert _amplitude_bounds("uniform", 0.5, cfg) == (1.0, 3.0)


def test_legacy_scale_keys_keep_old_bounds():
    cfg = {"dist": "powerlaw", "powerlaw_alpha": 3.0, "powerlaw_xmin_scale": 0.1, "powerlaw_xmax_scale": 10.0}
    assert np.allclose(_amplitude_bounds("powerlaw", 1.5, cfg), (0.15, 15.0))
    cfg = {"dist": "uniform", "uniform_low_scale": 0.0, "uniform_high_scale": 2.0}
    assert np.allclose(_amplitude_bounds("uniform", 1.5, cfg), (0.0, 3.0))


def test_schema_rejects_both_forms_and_warns_on_legacy():
    raw = _default_raw()
    pw = raw["emission"]["components"][0]["amplitude_distribution"]["powerlaw"]
    pw.update(xmin_scale=0.1, xmax_scale=10.0)
    with pytest.raises(ValueError):
        parse_fires_config(raw)
    del pw["A_min_Jy"], pw["A_max_Jy"]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        parse_fires_config(raw)
    assert any(issubclass(x.category, DeprecationWarning) for x in w)


def test_schema_rejects_bad_bounds():
    raw = _default_raw()
    raw["emission"]["components"][0]["amplitude_distribution"]["powerlaw"].update(A_min_Jy=2.0, A_max_Jy=1.0)
    with pytest.raises(ValueError):
        parse_fires_config(raw)


def test_external_faraday_dispersion_is_burn_law():
    from fires.core.rm import faraday_dispersion_dspec
    f = np.linspace(800.0, 1000.0, 5)
    d = np.zeros((4, 5, 3)); d[0] = 1.0; d[1] = 0.6; d[2] = 0.8; d[3] = 0.1
    out = faraday_dispersion_dspec(d, f, 10.0)
    lam2 = (299.792458 / f) ** 2
    L = np.hypot(out[1], out[2])[:, 0]
    assert np.allclose(L, np.exp(-2 * 100.0 * lam2 ** 2))
    assert np.allclose(out[0], 1.0) and np.allclose(out[3], 0.1)
    assert np.allclose(np.arctan2(out[2], out[1]), np.arctan2(0.8, 0.6))   # PA unchanged


def test_components_use_their_own_scatter_and_amplitudes():
    from fires.core.genfns import _draw_microshots
    sd = {k: np.array([0.0, 0.0]) for k in ('sd_A', 'sd_spec_idx', 'sd_tau', 'sd_PA', 'sd_DM', 'sd_RM',
                                            'sd_lfrac', 'sd_vfrac', 'sd_dPA', 'sd_band_centre_mhz',
                                            'sd_band_width_mhz')}
    sd['sd_PA'] = np.array([1.0, 30.0])
    amps = [{"dist": "powerlaw", "powerlaw_alpha": 3.0, "powerlaw_A_min": 1.0, "powerlaw_A_max": 2.0},
            {"dist": "uniform", "uniform_A_min": 10.0, "uniform_A_max": 11.0}]
    args = (0.0, 1.0, 1.0, 5.0, 20.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0)
    np.random.seed(0)
    s0 = _draw_microshots(4000, *args, sd, amps, True, g=0)
    s1 = _draw_microshots(4000, *args, sd, amps, True, g=1)
    assert abs(np.std(s0['PA_i']) - 1.0) < 0.1 and abs(np.std(s1['PA_i']) - 30.0) < 2.0
    assert s0['A_i'].min() >= 1.0 and s0['A_i'].max() <= 2.0
    assert s1['A_i'].min() >= 10.0 and s1['A_i'].max() <= 11.0


@pytest.mark.parametrize("screen,mean", [("thick", np.pi ** 2 / 8), ("uniform", np.pi ** 2 / 6)])
def test_williamson_kernels(screen, mean):
    from fires.core.dspec import _williamson_kernel
    t = np.linspace(1e-4, 40.0, 400001)
    h = _williamson_kernel(t, 1.0, screen)
    dt = t[1] - t[0]
    assert abs(h.sum() * dt - 1.0) < 1e-3
    assert abs((t * h).sum() * dt - mean) < 2e-3
    # small-delay asymptotes (Williamson 1972; uniform prefactor sqrt(pi/x^3), see the docstring)
    x = np.array([0.05, 0.1])
    h = _williamson_kernel(x, 1.0, screen)
    if screen == "thick":
        asym = np.sqrt(np.pi / (4 * x ** 3)) * np.exp(-np.pi ** 2 / (16 * x))
    else:
        asym = np.sqrt(np.pi / x ** 3) * (np.pi ** 2 / (2 * x) - 1) * np.exp(-np.pi ** 2 / (4 * x))
    assert np.allclose(h, asym, rtol=1e-6)
