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
