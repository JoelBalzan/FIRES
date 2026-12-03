import numpy as np

import fires.core.genfns as genfns


def test_fold_reports_mean_microshot_variance_over_folds(monkeypatch):
    calls = iter([{"meas_var_PA_i": 800.0, "meas_var_t0_i": 0.1},
                  {"meas_var_PA_i": 900.0, "meas_var_t0_i": 0.3},
                  {"meas_var_PA_i": 1000.0, "meas_var_t0_i": 0.2}])

    def fake_psn(dspec_params, **kw):
        return np.ones((4, 2, 3)), 10.0, next(calls), {}, None

    monkeypatch.setattr(genfns, "psn_dspec", fake_psn)
    monkeypatch.setattr(genfns, "compute_segments", lambda *a, **k: {})

    class P:
        seed = 1
        freq_mhz = time_ms = None
        buffer_frac = 0.1

        def _replace(self, **kw):
            return self

    _, snr, V_params, _, _ = genfns.fold_dspec(P(), fold_params={"nfold": 3})
    assert snr == 10.0
    assert V_params == {"meas_var_PA_i": 900.0, "meas_var_t0_i": np.mean([0.1, 0.3, 0.2])}
