import numpy as np

from fires.plotting.plotmodes import _weight_dict, _yvals_from_measures_dict
from fires.utils.sweep_io import columnar_measures


def _seg(vpsi):
    win = {"Vpsi": vpsi, "Lfrac": 0.5, "Vfrac": 0.0}
    return {"phase": {"first": win, "last": win, "total": win},
            "freq": {k: win for k in ("1q", "2q", "3q", "4q", "all")}}


def test_nan_realisation_keeps_weights_aligned():
    # Realisation 1 has no measurable PA; realisation 2 must still be divided by its own weight.
    measures = {1.0: columnar_measures([_seg(10.0), _seg(np.nan), _seg(30.0)])}
    weights = {1.0: {"meas_var_PA_i": np.array([10.0, 20.0, 30.0])}}
    yvals = _yvals_from_measures_dict([1.0], measures, "pa_var", "total", "all")
    out, applied = _weight_dict([1.0], yvals, weights, weight_by="meas_var_PA_i", return_status=True)
    assert applied
    assert out[1.0] == [1.0, 1.0]


def test_unweighted_drops_nan():
    measures = {1.0: columnar_measures([_seg(10.0), _seg(np.nan)])}
    yvals = _yvals_from_measures_dict([1.0], measures, "pa_var", "total", "all")
    assert _weight_dict([1.0], yvals, {}, weight_by=None) == {1.0: [10.0]}


def _seg_n(vpsi, n_psi):
    seg = _seg(vpsi)
    for group in seg.values():
        for win in group.values():
            win["n_psi"] = n_psi
    return seg


def test_min_n_psi_drops_low_count_realisations_and_keeps_alignment():
    from fires.plotting.plotmodes import _pa_var_settings
    measures = {1.0: columnar_measures([_seg_n(10.0, 50), _seg_n(20.0, 3), _seg_n(30.0, 40)])}
    weights = {1.0: {"meas_var_PA_i": np.array([10.0, 20.0, 30.0])}}
    with _pa_var_settings(min_n_psi=5):
        yvals = _yvals_from_measures_dict([1.0], measures, "pa_var", "total", "all")
    assert np.isnan(yvals[1.0][1])
    out = _weight_dict([1.0], yvals, weights, weight_by="meas_var_PA_i")
    assert out[1.0] == [1.0, 1.0]
    # Off by default, and L/I is never filtered
    assert _yvals_from_measures_dict([1.0], measures, "pa_var", "total", "all")[1.0] == [10.0, 20.0, 30.0]
    with _pa_var_settings(min_n_psi=5):
        assert _yvals_from_measures_dict([1.0], measures, "l_frac", "total", "all")[1.0] == [0.5, 0.5, 0.5]


def test_min_n_psi_passes_files_without_n_psi():
    from fires.plotting.plotmodes import _pa_var_settings
    measures = {1.0: columnar_measures([_seg(10.0), _seg(20.0)])}
    with _pa_var_settings(min_n_psi=5):
        assert _yvals_from_measures_dict([1.0], measures, "pa_var", "total", "all")[1.0] == [10.0, 20.0]
