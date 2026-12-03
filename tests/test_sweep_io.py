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


def _result_with_params():
    from fires.utils.utils import dspecParams
    dsp = dspecParams(gdict={"tau": np.array([0.1]), "N": np.array([100.0]), "amp_sampling": {"dist": "normal"}},
                      sd_dict={"sd_PA": 30.0}, scint_dict=None,
                      prop_dict={"scattering_index": -4.0, "chain": [{"type": "rm", "RM": 5.0}]},
                      freq_mhz=np.arange(3.0), freq_res_mhz=1.0, time_ms=np.arange(5.0), time_res_ms=1.0,
                      seed=3, nseed=2, sefd=0.0, ref_freq_mhz=1000.0, phase_window="total",
                      freq_window="full-band", buffer_frac=0.1, sweep_mode="sd")
    results = [(1.0, _seg(1.0), {"meas_var_PA_i": 9.0}, 50.0, 3), (1.0, _seg(np.nan), {"meas_var_PA_i": 8.0}, None, 4),
               (2.0, _seg(5.0), {"meas_var_PA_i": 7.0}, 60.0, 3)]
    return build_sweep_result("PA", [1.0, 2.0], "sd", results,
                              {1.0: {"exp_var_PA": 1.5, "exp_var_PA_basic": 1.2}, 2.0: {"exp_var_PA": None}},
                              dsp, "pa_var", {"param_overrides": {"N": 100.0}})


def test_npz_round_trip(tmp_path):
    import subprocess
    import sys
    from fires.utils.sweep_io import load_sweep, write_sweep_npz
    r = _result_with_params()
    path = str(tmp_path / "s.npz")
    write_sweep_npz(r, path)
    with np.load(path, allow_pickle=False) as z:
        assert z["measures"].shape == (2, 2, 7, 5)
        assert list(z["n_real"]) == [2, 1]
        assert z["seeds"][1, 1] == -1 and np.isnan(z["snrs"][1, 1])
    # Readable with numpy alone
    code = f"import numpy as np, sys; z = np.load({path!r}, allow_pickle=False); z['measures']; assert 'fires' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)
    back = load_sweep(path)
    for x in (1.0, 2.0):
        for group in ("phase", "freq"):
            for win, cols in r["measures"][x][group].items():
                for q in ("Vpsi", "Lfrac", "Vfrac", "n_psi", "R2"):
                    expect = r["measures"][x]["freq"]["all"][q] if (group, win) == ("phase", "total") else cols[q]
                    np.testing.assert_array_equal(back["measures"][x][group][win][q], expect)
        np.testing.assert_array_equal(back["snrs"][x], r["snrs"][x])
        np.testing.assert_array_equal(back["seeds"][x], r["seeds"][x])
        np.testing.assert_array_equal(back["V_params"][x]["meas_var_PA_i"], r["V_params"][x]["meas_var_PA_i"])
    assert back["exp_vars"][1.0] == {"exp_var_PA": 1.5, "exp_var_PA_basic": 1.2}
    dsp, orig = back["dspec_params"], r["dspec_params"]
    np.testing.assert_array_equal(dsp.gdict["tau"], orig.gdict["tau"])
    assert dsp.gdict["amp_sampling"] == {"dist": "normal"} and dsp.sd_dict == {"sd_PA": 30.0}
    assert dsp.prop_dict == orig.prop_dict and dsp.sweep_mode == "sd" and dsp.seed == 3
    np.testing.assert_array_equal(dsp.time_ms, orig.time_ms)
    assert back["run_info"] == {"param_overrides": {"N": 100.0}}
    assert back["xname"] == "PA" and back["plot_mode"] == "pa_var"


def test_paper_era_pickle(tmp_path):
    import pickle
    from fires.utils.sweep_io import load_sweep
    from fires.utils.utils import dspecParams
    # Paper-era field order (no prop_dict, scattering index after sefd), pickled under the dspecParams name
    paper = dspecParams({"tau_ms": np.array([0.0])}, {"sd_PA": 10.0}, None, np.arange(4.0), 1.0, np.arange(6.0),
                        0.5, 7, 10, 0.0, -4.4, 1000.0, "total", "full-band", 0.1, "sd")
    legacy = _legacy([1.0], {1.0: [1.0, 2.0]})
    legacy["dspec_params"] = paper
    legacy["V_params"][1.0]["meas_var_tau_ms_i"] = [0.1, 0.2]
    legacy["exp_vars"][1.0]["exp_var_width_ms"] = [None, None]
    path = tmp_path / "old.pkl"
    path.write_bytes(pickle.dumps(legacy))
    v2 = load_sweep(str(path))
    dsp = v2["dspec_params"]
    assert dsp.prop_dict["scattering_index"] == -4.4
    np.testing.assert_array_equal(dsp.freq_mhz, np.arange(4.0))
    assert dsp.ref_freq_mhz == 1000.0 and dsp.sweep_mode == "sd" and dsp.time_res_ms == 0.5
    assert "meas_var_tau_i" in v2["V_params"][1.0]
    np.testing.assert_array_equal(v2["measures"][1.0]["freq"]["all"]["Vpsi"], [1.0, 2.0])


def test_r2_matches_vpsi():
    from fires.core.dspec import pa_resultant_length, pa_variance_deg2
    rng = np.random.default_rng(1)
    psi = np.deg2rad(rng.normal(20.0, 25.0, 400))
    psi = (psi + np.pi / 2) % np.pi - np.pi / 2
    psi[::7] = np.nan
    r2 = pa_resultant_length(psi)
    finite = psi[np.isfinite(psi)]
    assert np.isclose(r2, np.abs(np.mean(np.exp(2j * finite))))
    # scipy's circvar is 1 - R, so Vpsi and R2 carry the same information
    assert np.isclose(pa_variance_deg2(psi), np.rad2deg(1.0) ** 2 * (1.0 - r2) / 4.0)
    assert np.isnan(pa_resultant_length(np.full(3, np.nan)))


def test_pa_variance_deg2_definition():
    from scipy.stats import circvar
    from fires.core.dspec import pa_variance_deg2
    rng = np.random.default_rng(7)
    deg2 = (180 / np.pi) ** 2
    for spread in (0.05, 0.4, 1.5, 10.0):
        psi = rng.normal(0.3, spread, 300)
        psi = (psi + np.pi / 2) % np.pi - np.pi / 2
        psi[::11] = np.nan
        finite = psi[np.isfinite(psi)]
        assert pa_variance_deg2(psi) == deg2 * circvar(2 * finite, low=-np.pi, high=np.pi) / 4
    # Small Gaussian spread: about half the linear variance
    sigma = np.deg2rad(5.0)
    psi = rng.normal(0.0, sigma, 200_000)
    assert np.isclose(pa_variance_deg2(psi), np.rad2deg(sigma) ** 2 / 2, rtol=0.02)
    # Uniform PAs reach the cap of (180/pi)^2 / 4 = 821 deg^2
    assert np.isclose(pa_variance_deg2(rng.uniform(-np.pi / 2, np.pi / 2, 200_000)), deg2 / 4, rtol=0.01)
    assert np.isnan(pa_variance_deg2(np.full(4, np.nan)))
