import numpy as np

from fires.utils.sweep_io import (SWEEP_FORMAT_VERSION, build_sweep_result, columnar_measures,
                                  measure_values, merge_sweep_results, normalise_sweep_result)


def _seg(vpsi, lfrac=0.5, left=10, right=20):
    win = {"Vpsi": vpsi, "Lfrac": lfrac, "Vfrac": 0.0}
    return {"phase": {k: dict(win) for k in ("first", "last", "total")},
            "freq": {k: dict(win) for k in ("1q", "2q", "3q", "4q", "all")},
            "global": {"window": {"left": left, "right": right}}}


def _legacy(xvals, vpsi_by_x):
    return {
        "xname": "PA", "xvals": np.asarray(xvals, dtype=float),
        "measures": {x: [_seg(v) for v in vpsi_by_x[x]] for x in xvals},
        "V_params": {x: {"meas_var_PA_i": [100.0 * (i + 1) for i in range(len(vpsi_by_x[x]))]} for x in xvals},
        "exp_vars": {x: {"exp_var_PA": [[1.0 * x, 2.0 * x]] * len(vpsi_by_x[x]), "exp_var_t0": [None] * len(vpsi_by_x[x])}
                     for x in xvals},
        "snrs": {x: [None] * len(vpsi_by_x[x]) for x in xvals},
        "dspec_params": None, "plot_mode": "pa_var",
    }


def test_columnar_keeps_realisation_order_and_nan():
    cols = columnar_measures([_seg(1.0), _seg(np.nan), _seg(3.0, left=5, right=9)])
    np.testing.assert_array_equal(cols["freq"]["all"]["Vpsi"], [1.0, np.nan, 3.0])
    assert np.all(np.isnan(cols["freq"]["all"]["n_psi"]))  # absent in these segments
    np.testing.assert_array_equal(cols["onpulse_bins"], [[10, 20], [10, 20], [5, 9]])
    np.testing.assert_array_equal(measure_values(cols, "Vpsi", "first", "all"), [1.0, np.nan, 3.0])


def test_normalise_legacy():
    v2 = normalise_sweep_result(_legacy([10.0, 20.0], {10.0: [1.0, 2.0], 20.0: [3.0]}))
    assert v2["format_version"] == SWEEP_FORMAT_VERSION
    np.testing.assert_array_equal(v2["measures"][10.0]["freq"]["all"]["Vpsi"], [1.0, 2.0])
    assert v2["exp_vars"][20.0] == {"exp_var_PA": 20.0, "exp_var_PA_basic": 40.0}  # None placeholders dropped
    assert np.all(np.isnan(v2["snrs"][10.0]))
    np.testing.assert_array_equal(v2["V_params"][10.0]["meas_var_PA_i"], [100.0, 200.0])
    assert normalise_sweep_result(v2) is v2


def test_normalise_multi_run():
    multi = {"N100": _legacy([1.0], {1.0: [1.0]}), "N300": _legacy([1.0], {1.0: [2.0]})}
    out = normalise_sweep_result(multi)
    assert list(out) == ["N100", "N300"]
    assert all(r["format_version"] == SWEEP_FORMAT_VERSION for r in out.values())


def test_merge_concatenates_and_pads_missing_keys():
    a = build_sweep_result("PA", [1.0], "sd", [(1.0, _seg(1.0), {"meas_var_PA_i": 9.0}, 50.0, 3)],
                           {1.0: {"exp_var_PA": None}}, None, "pa_var", {})
    b = build_sweep_result("PA", [1.0, 2.0], "sd",
                           [(1.0, _seg(2.0), {}, None, 4), (2.0, _seg(5.0), {}, 60.0, 3)],
                           {1.0: {"exp_var_PA": 7.0}, 2.0: {"exp_var_PA": 8.0}}, None, "pa_var", {})
    m = merge_sweep_results([a, b])
    assert m["xvals"] == [1.0, 2.0]
    np.testing.assert_array_equal(m["measures"][1.0]["freq"]["all"]["Vpsi"], [1.0, 2.0])
    np.testing.assert_array_equal(m["V_params"][1.0]["meas_var_PA_i"], [9.0, np.nan])
    np.testing.assert_array_equal(m["snrs"][1.0], [50.0, np.nan])
    np.testing.assert_array_equal(m["seeds"][1.0], [3, 4])
    assert m["exp_vars"][1.0]["exp_var_PA"] == 7.0  # first finite value wins
