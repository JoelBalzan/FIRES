import functools
import logging
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, is_dataclass
from itertools import product

import numpy as np
from tqdm import tqdm

from fires.config.schema import parse_fires_config
from fires.core.dspec import scatter_loaded_dspec
from fires.core.genfns import efield_dspec, expected_pa_variance_at, fold_dspec, psn_dspec
from fires.core.basicfns import (add_noise, compute_segments,
                                  correct_baseline, process_dspec,
                                  scale_dspec_to_target_snr, snr_onpulse)
from fires.utils.config import load_params
from fires.utils.io import (build_override_parts, build_sweep_output_path,
                             write_frb_dict, write_single_frb, write_stokes_cube)
from fires.utils.loaders import load_data, load_multiple_data_grouped, scrunch_dspec
from fires.utils.params import (COL_MAP, GDICT_KEYS, ComponentParams,
                                 StdDevParams, SweepSpec,
                                 canonical_emission_key)
from fires.utils.slurm import (pool_workers_and_chunksize, slurm_chunk_xvals)
from fires.utils.sweep_io import SWEEP_FILE_SUFFIXES, build_sweep_result, load_sweep, make_run_info
from fires.utils.utils import dspecParams, simulated_frb

logging.basicConfig(level=logging.INFO)


def channel_centres(f_start, f_end, df):
    """
    Centre frequencies of the channels that tile the band from f_start to f_end.

    f_start and f_end are the band edges, so the band holds (f_end - f_start) / df channels,
    centred on f_start + (i + 1/2) df. For example, a CRAFT band of 751.5 to 1087.5 MHz at
    df = 1 MHz gives 336 channels centred on 752, 753, ..., 1087 MHz.

    Parameters
    ----------
    f_start, f_end : float
        Lower and upper edges of the band (MHz).
    df : float
        Channel width (MHz); f_end - f_start must be a whole number of channels.

    Returns
    -------
    np.ndarray
        Channel centre frequencies (MHz), ascending.
    """
    n = (f_end - f_start) / df
    n_chan = int(round(n))
    if n_chan < 1 or abs(n - n_chan) > 1e-6:
        raise ValueError(
            f"simulation.grid: f_end_MHz - f_start_MHz = {f_end - f_start:g} MHz must be a positive whole "
            f"number of channels of df_MHz = {df:g} MHz (f_start_MHz and f_end_MHz are the band edges)."
        )
    return f_start + df * (np.arange(n_chan) + 0.5)


def _simulate(emission_model, dspec_params, plot_multiple_frb, fold_params=None, **kwargs):
    """Run the configured emission model; returns (dspec, snr, V_params, exp_vars, segments)."""
    if emission_model == "fold":
        return fold_dspec(dspec_params=dspec_params, fold_params=fold_params, **kwargs)
    model = efield_dspec if emission_model == "efield" else psn_dspec
    return model(dspec_params=dspec_params, plot_multiple_frb=plot_multiple_frb, **kwargs)


def _load_obs(obs_data, obs_params, gauss_file, sim_file, scint_file, t_scrunch, f_scrunch):
    """Load observed Stokes data and scrunch it; returns (dspec, freq_mhz, time_ms, dspec_params)."""
    dspec, freq_mhz, time_ms, dspec_params = load_data(obs_data, obs_params, gauss_file, sim_file, scint_file)
    return scrunch_dspec(dspec, freq_mhz, time_ms, dspec_params, t_scrunch=t_scrunch, f_scrunch=f_scrunch)


def _normalise_master_amp_sampling(amp_cfg):
    out = {
        "dist": "normal",
        "powerlaw_alpha": 3.0,
        "powerlaw_A_min": None,
        "powerlaw_A_max": None,
        "powerlaw_xmin_scale": 0.1,
        "powerlaw_xmax_scale": 10.0,
        "uniform_A_min": None,
        "uniform_A_max": None,
        "uniform_low_scale": 0.0,
        "uniform_high_scale": 2.0,
        "lognormal_sigma": None,
    }
    if amp_cfg is None:
        return out
    if is_dataclass(amp_cfg):
        amp_cfg = asdict(amp_cfg)
    elif not isinstance(amp_cfg, dict):
        return out
    dist = str(amp_cfg.get("type", "normal")).strip().lower().replace("-", "_")
    out["dist"] = dist
    pw = amp_cfg.get("powerlaw")
    if is_dataclass(pw):
        pw = asdict(pw)
    if isinstance(pw, dict):
        out["powerlaw_alpha"] = float(pw.get("alpha", out["powerlaw_alpha"]))
        if pw.get("A_min_Jy") is not None:
            out["powerlaw_A_min"], out["powerlaw_A_max"] = float(pw["A_min_Jy"]), float(pw["A_max_Jy"])
        elif pw.get("xmin_scale") is not None:   # deprecated: bounds as multiples of amplitude_Jy
            out["powerlaw_xmin_scale"], out["powerlaw_xmax_scale"] = float(pw["xmin_scale"]), float(pw["xmax_scale"])
    uu = amp_cfg.get("uniform")
    if is_dataclass(uu):
        uu = asdict(uu)
    if isinstance(uu, dict):
        if uu.get("A_min_Jy") is not None:
            out["uniform_A_min"], out["uniform_A_max"] = float(uu["A_min_Jy"]), float(uu["A_max_Jy"])
        elif uu.get("low_scale") is not None:    # deprecated: bounds as multiples of amplitude_Jy
            out["uniform_low_scale"], out["uniform_high_scale"] = float(uu["low_scale"]), float(uu["high_scale"])
    ln = amp_cfg.get("lognormal")
    if is_dataclass(ln):
        ln = asdict(ln)
    if isinstance(ln, dict):
        sigma = ln.get("sigma", None)
        out["lognormal_sigma"] = None if sigma is None else float(sigma)
    return out


def _chain_to_internal(chain):
    """Convert an optional Chain dataclass (ordered screen list) to a runtime list of dicts.

    Returns None when no chain is configured, in which case the legacy
    ``scattering`` / ``rm`` sections are used in psn_dspec.
    """
    if chain is None or not getattr(chain, "steps", None):
        return None
    steps = []
    for s in chain.steps:
        stype = str(s.type).strip().lower()
        if stype == "scatter":
            steps.append({
                "type": "scatter",
                "screen": str(s.screen),
                "index": float(s.index),
                "tau_ms": float(s.tau_ms),
                "drm_dt": float(getattr(s, "drm_dt", 0.0) or 0.0),
            })
        elif stype == "rm":
            steps.append({
                "type": "rm",
                "RM": float(s.RM),
                "sigma_RM": float(getattr(s, "sigma_RM", 0.0) or 0.0),
            })
        else:
            raise ValueError(f"Unknown chain step type '{stype}': choose 'scatter' or 'rm'")
    return steps


def _master_to_internal(master_file, master_raw=None):
    raw = master_raw if master_raw is not None else load_params("fires", override_path=master_file)
    master = parse_fires_config(raw)
    grid = master.simulation.grid
    sim_params = {
        "f0": float(grid.f_start_MHz),
        "f1": float(grid.f_end_MHz),
        "f_res": float(grid.df_MHz),
        "t0": float(grid.t_start_ms),
        "t1": float(grid.t_end_ms),
        "t_res": float(grid.dt_ms),
        "reference_freq": float(grid.reference_freq_MHz),
    }
    prop_params = {
        "scattering_index": float(master.propagation.scattering.index),
        "scattering_screen": str(master.propagation.scattering.screen),
        "scattering_drm_dt": float(getattr(master.propagation.scattering, "drm_dt", 0.0) or 0.0),
        "RM": float(master.propagation.RM.RM),
        "order": str(master.propagation.RM.order),
        "RM_sigma": float(getattr(master.propagation.RM, "sigma_RM", 0.0) or 0.0),
        "chain": _chain_to_internal(master.propagation.chain),
        "derotate": bool(master.propagation.derotate.enable),
    }
    components = master.emission.components
    if not isinstance(components, list) or len(components) == 0:
        raise ValueError("Master config must include at least one [[emission.components]] entry")
    rvm_raw = master.emission.rvm_swing
    rvm_swing = {
        "enable": bool(rvm_raw.enable),
        "alpha_deg": float(rvm_raw.alpha_deg),
        "beta_deg": float(rvm_raw.beta_deg),
        "period_ms": float(rvm_raw.period_ms),
        "phase0_ms": float(rvm_raw.phase0_ms),
        "psi0_deg": float(rvm_raw.psi0_deg),
    }
    comp_list = []
    for comp in components:
        cp = ComponentParams(
            t0=float(comp.t0_ms),
            width=float(comp.width_ms),
            A=float(comp.amplitude_Jy),
            spec_idx=float(comp.spectral_index),
            tau=float(comp.tau_ms),
            DM=float(comp.dm),
            RM=float(comp.rm),
            PA=float(comp.pa_deg),
            lfrac=float(comp.lfrac),
            vfrac=float(comp.vfrac),
            dPA=float(comp.dpa_deg_per_ms),
            band_centre_mhz=float(comp.band_centre_MHz),
            band_width_mhz=float(comp.band_width_MHz),
            N=float(comp.microshots.N),
            mg_width_low=100.0 * float(comp.microshots.width_frac_low),
            mg_width_high=100.0 * float(comp.microshots.width_frac_high),
        )
        comp_list.append(cp)
    # Per-component microshot spreads: each StdDevParams field holds one value per component
    def _sd(attr):
        return np.array([float(getattr(c.microshot_scatter, attr)) for c in components], dtype=float)
    sd_params = StdDevParams(
        sd_t0=_sd("t0_sigma_ms"),
        sd_width=_sd("width_sigma_ms"),
        sd_A=_sd("amplitude_sigma"),
        sd_spec_idx=_sd("spectral_index_sigma"),
        sd_tau=_sd("tau_sigma_ms"),
        sd_DM=_sd("dm_sigma"),
        sd_RM=_sd("rm_sigma"),
        sd_PA=_sd("pa_sigma_deg"),
        sd_lfrac=_sd("lfrac_sigma"),
        sd_vfrac=_sd("vfrac_sigma"),
        sd_dPA=_sd("dpa_sigma"),
        sd_band_centre_mhz=_sd("band_centre_sigma"),
        sd_band_width_mhz=_sd("band_width_sigma"),
    )
    amp_sampling = [_normalise_master_amp_sampling(c.amplitude_distribution) for c in components]
    sweep_mode = "none"
    sweep_spec = SweepSpec()
    sweep = master.analysis.sweep
    if bool(sweep.enable):
        mode = str(sweep.mode).strip().lower()
        sweep_mode = mode if mode in ("none", "mean", "sd") else "none"
        param = sweep.parameter
        raw_name = str(param.name).strip().lower()
        canonical = canonical_emission_key(raw_name)
        if canonical.startswith("sd_"):
            canonical = canonical[3:]
        if canonical in GDICT_KEYS or canonical in COL_MAP:
            sweep_spec.param_name = canonical
            sweep_spec.start = float(param.start)
            sweep_spec.stop = float(param.stop)
            sweep_spec.step = float(param.step)
            if param.log_steps is not None:
                sweep_spec.log_steps = int(param.log_steps)
    scint = None
    sc_cfg = master.propagation.scintillation
    if bool(sc_cfg.enable):
        scint = {
            "enable": bool(sc_cfg.enable),
            "t_s": float(sc_cfg.timescale_s),
            "nu_s": float(sc_cfg.bandwidth_Hz),
            "N_im": int(sc_cfg.N_images),
            "th_lim": float(sc_cfg.theta_extent),
            "field": bool(sc_cfg.return_field),
            "derive_from_tau": bool(sc_cfg.derive_from_tau),
        }
    emission_model = str(master.emission.model).strip().lower()
    fold_params = {"nfold": int(master.emission.fold.nfold)} if emission_model == "fold" else None
    return sim_params, prop_params, comp_list, sd_params, amp_sampling, scint, sweep_mode, sweep_spec, rvm_swing, emission_model, fold_params


def _process_task(task, xname, plot_mode, dspec_params, target_snr=None, baseline_correct=None,
                  emission_model="psn", fold_params=None):
    var, realisation = task
    base_seed = dspec_params.seed
    current_seed = (base_seed + realisation) if base_seed is not None else None
    local_params = dspec_params._replace(seed=current_seed)
    _, snr, V_params, _, measures = _simulate(
        emission_model, local_params, plot_mode.requires_multiple_frb, fold_params=fold_params,
        variation_parameter=var, xname=xname, target_snr=target_snr,
        baseline_correct=baseline_correct, diagnostics=True,
    )
    return var, measures, V_params, snr, current_seed


def _process_obs_task(task, plot_mode, target_snr=None, baseline_correct=None,
                      obs_data=None, obs_params=None, gauss_file=None,
                      sim_file=None, scint_file=None, t_scrunch=1, f_scrunch=1):
    var, _ = task
    requires_multiple_frb = plot_mode.requires_multiple_frb
    dspec, freq_mhz, time_ms, dspec_params_local = _load_obs(
        obs_data, obs_params, gauss_file, sim_file, scint_file, t_scrunch, f_scrunch
    )
    scatter_idx = float(dspec_params_local.prop_dict['scattering_index'])
    ref_freq = dspec_params_local.ref_freq_mhz
    sefd = dspec_params_local.sefd
    t_res = dspec_params_local.time_res_ms
    buffer_frac = dspec_params_local.buffer_frac
    dspec = scatter_loaded_dspec(dspec, freq_mhz, time_ms, var, scatter_idx, ref_freq)
    gdict = dspec_params_local.gdict
    intrinsic_width_bins = gdict["width"][0] / t_res
    if var > 0 and baseline_correct is not None:
        dspec = correct_baseline(dspec, intrinsic_width_bins, buffer_frac, baseline_correct,
                                 requires_multiple_frb, dspec_params_local)
    sefd = scale_dspec_to_target_snr("analytic", target_snr, dspec_params_local, dspec,
                                     freq_mhz, t_res, buffer_frac, sefd,
                                     requires_multiple_frb, time_ms)
    dspec, _, snr = add_noise(dspec_params_local, dspec, sefd,
                              (freq_mhz[1] - freq_mhz[0]) * 1e6,
                              t_res / 1000.0,
                              requires_multiple_frb, buffer_frac=buffer_frac, n_pol=2)
    segments = compute_segments(dspec, freq_mhz, time_ms, dspec_params_local,
                                buffer_frac=buffer_frac, skip_rm=True)
    return var, segments, {}, snr, None


def _setup_sweep(sweep_spec, logstep, sweep_mode, plot_mode):
    if sweep_mode == "none":
        raise ValueError(
            f"Plot mode '{plot_mode.name}' requires a parameter sweep. "
            "Use --sweep-mode mean or --sweep-mode sd."
        )
    xname = sweep_spec.param_name
    if not xname:
        logging.error("No sweep parameter defined in config.")
        sys.exit(1)
    start = sweep_spec.start
    stop = sweep_spec.stop
    step = sweep_spec.step
    if step == 0 and start == 0:
        logging.error("Sweep parameter has zero step and zero start; nothing to sweep.")
        sys.exit(1)
    if step == 0:
        xvals = np.array([start], dtype=float)
        logging.info(f"Using single point: {start} for realizations")
    else:
        if logstep is not None:
            if start <= 0 or stop <= 0:
                raise ValueError(
                    f"Logarithmic sweep (--logstep) requires positive start and stop values. "
                    f"Got start={start}, stop={stop}"
                )
            xvals = np.logspace(np.log10(start), np.log10(stop), logstep)
            logging.info(f"Using logarithmic sweep: {logstep} points from {start} to {stop}")
        else:
            if step is None or step == 0:
                raise ValueError("Linear sweep requires a non-zero step. Use --logstep for logarithmic sweeps.")
            direction = 1.0 if stop >= start else -1.0
            step = abs(step) * direction
            dist = abs(stop - start)
            if dist == 0:
                xvals = np.array([start], dtype=float)
            else:
                n_steps = int(np.floor(dist / abs(step)))
                end = start + n_steps * step
                xvals = np.linspace(start, end, n_steps + 1)
            logging.info(f"Using linear sweep: {len(xvals)} points from {xvals[0]} to {xvals[-1]} (step={step})")
    return xvals, xname


def _run_sweep_parallel(xvals, nseed, n_cpus, task_func, desc):
    tasks = list(product(xvals, range(nseed)))
    workers, chunksize = pool_workers_and_chunksize(n_cpus, len(tasks))
    logging.info(f"Process pool settings: workers={workers}, chunksize={chunksize}, tasks={len(tasks)}")
    with ProcessPoolExecutor(max_workers=workers) as executor:
        return list(tqdm(
            executor.map(task_func, tasks, chunksize=chunksize),
            total=len(tasks),
            desc=desc,
        ))


def generate_frb(data, frb_id, out_dir, mode, seed, nseed, write, sim_file, gauss_file, scint_file,
                sefd, n_cpus, plot_mode, phase_window, freq_window, buffer_frac, sweep_mode, obs_data, obs_params,
                logstep=None, target_snr=None, param_overrides=None, baseline_correct=None, master_file=None,
                master_raw_config=None, save_dspec=False, tscrunch=1, fscrunch=1):
    if master_file is None:
        raise ValueError("master_file is required. Legacy split configs are no longer supported.")
    master_scint = None
    sim_params, prop_params, comp_list, sd_params, amp_sampling, master_scint, master_sweep_mode, master_sweep_spec, rvm_swing, emission_model, fold_params = _master_to_internal(
        master_file, master_raw=master_raw_config,
    )
    if (sweep_mode is None or sweep_mode == "none") and master_sweep_mode is not None:
        sweep_mode = master_sweep_mode
    if logstep is None and master_sweep_spec.log_steps is not None:
        logstep = master_sweep_spec.log_steps
    f_start  = float(sim_params['f0'])
    f_end    = float(sim_params['f1'])
    t_start  = float(sim_params['t0'])
    t_end    = float(sim_params['t1'])
    f_res    = float(sim_params['f_res'])
    t_res    = float(sim_params['t_res'])
    ref_freq = float(sim_params['reference_freq'])
    scatter_idx = float(prop_params['scattering_index'])
    freq_mhz = channel_centres(f_start, f_end, f_res)  # f_start, f_end are the band edges
    time_ms  = np.arange(t_start, t_end + t_res, t_res, dtype=float)
    gdict = {}
    for key in GDICT_KEYS:
        gdict[key] = np.array([getattr(c, key) for c in comp_list], dtype=float)
    gdict['amp_sampling'] = amp_sampling
    gdict['pa_swing'] = rvm_swing
    sd_dict = {key: getattr(sd_params, key) for key in sd_params.__dataclass_fields__}
    mean_override_parts, sd_override_parts = build_override_parts(param_overrides, gdict, sd_dict)
    if param_overrides:
        for key, value in param_overrides.items():
            if key in gdict:
                original_shape = gdict[key].shape
                gdict[key] = np.full(original_shape, value, dtype=float)
                logging.info(f"Override applied: {key} = {value} (shape: {original_shape})")
            elif key in sd_dict:
                sd_dict[key] = np.full(np.shape(np.atleast_1d(sd_dict[key])), float(value))
                logging.info(f"Override applied: {key} = {value} (std dev, all components)")
            else:
                raise ValueError(f"Override key '{key}' not found in gdict or sd_dict.")
    sweep_spec = master_sweep_spec
    if plot_mode.requires_multiple_frb and data is None and not sweep_spec.active:
        logging.error("No sweep defined in config but multi-FRB plot requested.")
        sys.exit(1)
    if master_scint is not None:
        scint = dict(master_scint)
        logging.info("Scintillation enabled from master config.")
        if scint.get("derive_from_tau", False):
            tau_ref = float(gdict["tau"][0])
            tau_s_ref  = 1e-3 * tau_ref
            nu_s_hz    = 1.0 / (2.0 * np.pi * tau_s_ref)
            scint["nu_s"] = float(nu_s_hz)
            logging.info(
                f"Derived nu_s at reference {ref_freq:.1f} MHz: "
                f"tau={tau_ref:.3f} ms -> nu_s={nu_s_hz:.2f} Hz"
            )
    else:
        scint = None
        logging.info("Scintillation disabled in master config.")
    dspec_params = dspecParams(
        gdict=gdict, sd_dict=sd_dict, scint_dict=scint, prop_dict=prop_params,
        freq_mhz=freq_mhz, freq_res_mhz=f_res, time_ms=time_ms, time_res_ms=t_res,
        seed=seed, nseed=nseed, sefd=sefd, ref_freq_mhz=ref_freq,
        phase_window=phase_window, freq_window=freq_window,
        buffer_frac=buffer_frac, sweep_mode=sweep_mode,
    )
    tau = gdict['tau']
    if np.any(gdict['lfrac'] + gdict['vfrac']) > 1.0:
        logging.warning("Linear and circular polarisation fractions sum to more than 1.0.")
    plot_multiple_frb = plot_mode.requires_multiple_frb
    if not plot_multiple_frb:
        if obs_data is not None:
            dspec, freq_mhz, time_ms, dspec_params = _load_obs(
                obs_data, obs_params, gauss_file, sim_file, scint_file, tscrunch, fscrunch
            )
            I_time = np.nansum(dspec[0], axis=0)
            snr, (left, right) = snr_onpulse(dspec_params, I_time, frac=0.95, buffer_frac=buffer_frac)
            logging.info(f"Loaded data S/N: {snr:.2f}, on-pulse window: {left}-{right} ({time_ms[left]:.2f}-{time_ms[right]:.2f} ms)")
            if tau[0] > 0:
                dspec = scatter_loaded_dspec(dspec, freq_mhz, time_ms, tau[0], scatter_idx, ref_freq,
                                             screen=prop_params['scattering_screen'])
            if sefd > 0:
                dspec, _, snr = add_noise(
                    dspec_params, dspec=dspec, sefd=sefd, f_res=f_res, t_res=t_res,
                    plot_multiple_frb=plot_multiple_frb, buffer_frac=buffer_frac
                )
            segments = compute_segments(dspec, freq_mhz, time_ms, dspec_params,
                                        buffer_frac=buffer_frac, skip_rm=True)
        else:
            dspec, snr, _, _, segments = _simulate(
                emission_model, dspec_params, False, fold_params=fold_params,
                xname=None, target_snr=target_snr,
                baseline_correct=baseline_correct, diagnostics=True,
            )
        if save_dspec:
            write_stokes_cube(dspec, freq_mhz, time_ms, out_dir, frb_id,
                              params=master_raw_config, source="FIRES",
                              ref_freq_mhz=dspec_params.ref_freq_mhz)
        _, corrdspec, _, noise_spec = process_dspec(dspec, freq_mhz, dspec_params, buffer_frac,
                                                     skip_rm=True)
        frb_data = simulated_frb(frb_id, corrdspec, dspec_params, snr)
        if write:
            write_single_frb(frb_data, out_dir, frb_id, mode, tau[0], seed, nseed, float(gdict['PA'][-1]))
        return frb_data, noise_spec, gdict, segments
    if plot_multiple_frb:
        if save_dspec:
            logging.warning("Stokes dspec saving is only supported for single FRB runs. Ignoring --save-dspec.")
        if data is not None:
            files = [f for f in os.listdir(data) if f.endswith(SWEEP_FILE_SUFFIXES)]
            if len(files) > 1:
                frb_dict = load_multiple_data_grouped(data)
            elif len(files) == 1:
                frb_dict = load_sweep(os.path.join(data, files[0]))
            else:
                logging.error(f"No sweep files (.npz or .pkl) found in {data}.")
                sys.exit(1)
            return frb_dict
        if obs_data is not None:
            if os.path.isfile(obs_data):
                logging.info(f"Loading observed data from {obs_data}")
                return load_sweep(obs_data)
            dspec, freq_mhz, time_ms, dspec_params = _load_obs(
                obs_data, obs_params, gauss_file, sim_file, scint_file, tscrunch, fscrunch
            )
            I_time = np.nansum(dspec[0], axis=0)
            original_snr, (left, right) = snr_onpulse(dspec_params, I_time, frac=0.95, buffer_frac=buffer_frac)
            logging.info(f"Original data S/N: {original_snr:.2f}, on-pulse window: {left}-{right} ({time_ms[left]:.2f}-{time_ms[right]:.2f} ms)")
            if sweep_spec.param_name != 'tau' or not sweep_spec.is_sweep:
                logging.error("For obs_data sweep, exactly one sweep parameter must be 'tau' with non-zero step.")
                sys.exit(1)
            xvals, xname = _setup_sweep(sweep_spec, logstep, sweep_mode, plot_mode)
            xvals, _array_id, _array_count = slurm_chunk_xvals(xvals)
            partial_func = functools.partial(
                _process_obs_task, plot_mode=plot_mode, target_snr=original_snr,
                baseline_correct=baseline_correct, obs_data=obs_data, obs_params=obs_params,
                gauss_file=gauss_file, sim_file=sim_file, scint_file=scint_file,
                t_scrunch=tscrunch, f_scrunch=fscrunch,
            )
            results = _run_sweep_parallel(
                xvals, nseed, n_cpus, partial_func,
                desc="Processing tau sweep on observed data"
            )
            exp_vars = {}
        else:
            xvals, xname = _setup_sweep(sweep_spec, logstep, sweep_mode, plot_mode)
            xvals, _array_id, _array_count = slurm_chunk_xvals(xvals)
            partial_func = functools.partial(
                _process_task, xname=xname, plot_mode=plot_mode,
                target_snr=target_snr, dspec_params=dspec_params,
                baseline_correct=baseline_correct,
                emission_model=emission_model, fold_params=fold_params,
            )
            results = _run_sweep_parallel(
                xvals, nseed, n_cpus, partial_func,
                desc=f"Processing sweep of {xname} ({sweep_mode} mode)"
            )
            # A folded burst averages nfold draws, which the single-burst model does not describe
            exp_vars = {} if emission_model == "fold" else {
                v: expected_pa_variance_at(dspec_params, xname, v) for v in xvals}
        run_info = make_run_info(
            emission_model=emission_model, nfold=(fold_params or {}).get("nfold"),
            target_snr=target_snr, baseline_correct=baseline_correct, sefd=sefd,
            nseed=nseed, seed=seed, logstep=logstep, obs_data=obs_data,
            param_overrides=dict(param_overrides or {}), config=master_raw_config,
        )
        frb_dict = build_sweep_result(xname, xvals, sweep_mode, results, exp_vars, dspec_params,
                                      plot_mode.name, run_info)
        if write:
            sweep_idx = _array_id if _array_count > 1 else 0
            fpath = build_sweep_output_path(
                out_dir, frb_id, mode, xvals, nseed, plot_mode, xname,
                sweep_idx, mean_override_parts, sd_override_parts
            )
            write_frb_dict(frb_dict, fpath)
        return frb_dict
