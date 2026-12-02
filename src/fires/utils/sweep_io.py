"""
Sweep result format (what a parameter sweep records, and how it is read back).

A sweep run returns, and with writing enabled pickles, one dict per run::

    format          "fires-sweep"
    format_version  2
    xname           swept parameter name (e.g. "PA"; "sd" sweeps keep the base name)
    sweep_mode      "mean" | "sd"
    xvals           sweep values, ascending
    measures        {x: {"phase": {"first"|"last"|"total": {q: array}},
                         "freq":  {"1q".."4q"|"all":      {q: array}},
                         "onpulse_bins": int array (n, 2)}}
                    with q in "Vpsi" (PA variance, deg^2), "Lfrac", "Vfrac" and "n_psi"
                    (number of PA samples behind Vpsi). Every array has one entry per
                    realisation, NaN where the quantity is undefined, so entry i of every
                    array (and of V_params, snrs, seeds) is realisation i.
    V_params        {x: {"meas_var_<param>_i": array (n,)}}   sample variance of the drawn
                    microshot parameters, per realisation
    exp_vars        {x: {"exp_var_PA": float, "exp_var_PA_basic": float}}   analytic expected
                    PA variance (detailed and basic models); depends only on x, so stored once
    snrs            {x: array (n,)}        measured S/N (NaN when no noise was added)
    seeds           {x: int array (n,)}    RNG seed of each realisation (-1 when unseeded)
    dspec_params    fires.utils.utils.dspecParams of the run (grid, gdict, sd_dict, ...)
    plot_mode       name of the plot mode the run was made for
    run_info        {"fires_version", "git_commit", "created_utc", "emission_model", "nfold",
                     "target_snr", "baseline_correct", "sefd", "nseed", "seed", "logstep",
                     "param_overrides", "config"}

Version 1 files (lists of compute_segments dicts per x, per-realisation copies of the
expected variance, a pickled PlotMode object) are converted on load by
``normalise_sweep_result``, so plotting code only ever sees version 2.
"""

from __future__ import annotations

import datetime
import os
import subprocess

import numpy as np

SWEEP_FORMAT = "fires-sweep"
SWEEP_FORMAT_VERSION = 2

PHASE_KEYS = ("first", "last", "total")
FREQ_KEYS = ("1q", "2q", "3q", "4q", "all")
QUANTITIES = ("Vpsi", "Lfrac", "Vfrac", "n_psi")


# --------------------------------------------------------------------------- building

def _float_or_nan(v):
	try:
		f = float(v)
	except (TypeError, ValueError):
		return np.nan
	return f


def columnar_measures(seg_list):
	"""
	Turn a list of per-realisation compute_segments dicts into the v2 columnar layout
	(one array per window and quantity). Missing entries become NaN.
	"""
	seg_list = list(seg_list)
	n = len(seg_list)
	out = {}
	for group, keys in (("phase", PHASE_KEYS), ("freq", FREQ_KEYS)):
		out[group] = {}
		for key in keys:
			out[group][key] = {}
			for q in QUANTITIES:
				col = np.full(n, np.nan)
				for i, seg in enumerate(seg_list):
					try:
						col[i] = _float_or_nan(seg[group][key].get(q, np.nan))
					except (KeyError, TypeError, AttributeError):
						pass
				out[group][key][q] = col
	bins = np.full((n, 2), -1, dtype=int)
	for i, seg in enumerate(seg_list):
		try:
			win = seg["global"]["window"]
			bins[i] = (int(win["left"]), int(win["right"]))
		except (KeyError, TypeError, ValueError):
			pass
	out["onpulse_bins"] = bins
	return out


def _git_commit():
	"""Short commit hash of the FIRES source tree (with '+dirty' if modified), or None."""
	here = os.path.dirname(os.path.abspath(__file__))
	try:
		commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=here, capture_output=True,
								text=True, timeout=5).stdout.strip()
		if not commit:
			return None
		dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=here,
							   capture_output=True, text=True, timeout=5).stdout.strip()
		return commit + ("+dirty" if dirty else "")
	except Exception:
		return None


def _fires_version():
	try:
		from importlib.metadata import version
		return version("fires")
	except Exception:
		return None


def make_run_info(**settings):
	"""Provenance block for a sweep: code version, creation time, and the run settings given."""
	info = {
		"fires_version": _fires_version(),
		"git_commit": _git_commit(),
		"created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
	}
	info.update(settings)
	return info


def build_sweep_result(xname, xvals, sweep_mode, results, exp_vars, dspec_params, plot_mode_name, run_info):
	"""
	Assemble the v2 sweep dict from task results.

	results : iterable of (x, segments, V_params, snr, seed) in realisation order per x.
	exp_vars : {x: {"exp_var_PA": float|None, "exp_var_PA_basic": float|None}}.
	"""
	xvals = np.asarray(xvals, dtype=float)
	segs = {v: [] for v in xvals}
	vpar = {v: {} for v in xvals}
	snrs = {v: [] for v in xvals}
	seeds = {v: [] for v in xvals}
	for var, seg, params, snr, seed in results:
		segs[var].append(seg)
		snrs[var].append(_float_or_nan(snr))
		seeds[var].append(-1 if seed is None else int(seed))
		for key, value in params.items():
			vpar[var].setdefault(key, []).append(_float_or_nan(value))
	return {
		"format": SWEEP_FORMAT,
		"format_version": SWEEP_FORMAT_VERSION,
		"xname": xname,
		"sweep_mode": sweep_mode,
		"xvals": xvals,
		"measures": {v: columnar_measures(segs[v]) for v in xvals},
		"V_params": {v: {k: np.asarray(a, dtype=float) for k, a in vpar[v].items()} for v in xvals},
		"exp_vars": {v: _clean_exp(exp_vars.get(v, {})) for v in xvals},
		"snrs": {v: np.asarray(snrs[v], dtype=float) for v in xvals},
		"seeds": {v: np.asarray(seeds[v], dtype=int) for v in xvals},
		"dspec_params": dspec_params,
		"plot_mode": plot_mode_name,
		"run_info": run_info,
	}


def _clean_exp(d):
	return {k: _float_or_nan(v) for k, v in (d or {}).items()}


# --------------------------------------------------------------------------- reading

def is_sweep_result(obj):
	"""True for a single sweep dict (v1 or v2), as opposed to a multi-run dict of them."""
	return isinstance(obj, dict) and "xvals" in obj and "measures" in obj


def _first_non_none(seq):
	if isinstance(seq, (list, tuple, np.ndarray)):
		return next((v for v in seq if v is not None), None)
	return seq


def _legacy_exp_vars(exp_x):
	"""v1 exp_vars[x] ({key: [per-realisation value]}, PA as [detailed, basic]) -> v2 scalars."""
	out = {}
	for key, vals in (exp_x or {}).items():
		v = _first_non_none(vals)
		if v is None or (isinstance(v, (list, tuple)) and all(e is None for e in v)):
			continue
		if isinstance(v, (list, tuple, np.ndarray)) and len(v) >= 2:
			out[key] = _float_or_nan(v[0])
			out[f"{key}_basic"] = _float_or_nan(v[1])
		else:
			out[key] = _float_or_nan(v)
	return out


def normalise_sweep_result(obj):
	"""
	Return ``obj`` in the v2 layout. v2 dicts are returned unchanged; v1 dicts are converted
	(a new dict, the input is not modified). Multi-run dicts are converted run by run.
	"""
	if not isinstance(obj, dict):
		return obj
	if not is_sweep_result(obj):
		if obj and all(is_sweep_result(v) for v in obj.values()):
			return type(obj)((k, normalise_sweep_result(v)) for k, v in obj.items())
		return obj
	if obj.get("format_version", 1) >= SWEEP_FORMAT_VERSION:
		return obj

	xvals = list(obj.get("xvals", []))
	measures = obj.get("measures", {}) or {}
	V_params = obj.get("V_params", {}) or {}
	exp_vars = obj.get("exp_vars", {}) or {}
	snrs = obj.get("snrs", {}) or {}
	dspec_params = obj.get("dspec_params")
	plot_mode = obj.get("plot_mode")
	out = {
		"format": SWEEP_FORMAT,
		"format_version": SWEEP_FORMAT_VERSION,
		"xname": obj.get("xname"),
		"sweep_mode": getattr(dspec_params, "sweep_mode", None),
		"xvals": obj.get("xvals"),
		"measures": {v: columnar_measures(measures.get(v, [])) for v in xvals},
		"V_params": {v: {k: np.array([_float_or_nan(a) for a in arr], dtype=float)
						 for k, arr in (V_params.get(v, {}) or {}).items()} for v in xvals},
		"exp_vars": {v: _legacy_exp_vars(exp_vars.get(v, {})) for v in xvals},
		"snrs": {v: np.array([_float_or_nan(s) for s in snrs.get(v, [])], dtype=float) for v in xvals},
		"seeds": {},
		"dspec_params": dspec_params,
		"plot_mode": getattr(plot_mode, "name", plot_mode),
		"run_info": {"converted_from_format_version": 1},
	}
	return out


def measure_values(measures_x, quantity, phase_key, freq_key):
	"""
	Per-realisation values (NaN where undefined) of one quantity at one sweep value.

	phase_key / freq_key are canonical segment keys ('first'/'last'/'total', '1q'..'4q'/'all').
	A sub-phase ('first'/'last') is read from the phase split over the full band; 'total'
	is read from the frequency split, as for single-FRB segments.
	"""
	if not isinstance(measures_x, dict):
		return np.array([], dtype=float)
	try:
		if phase_key != "total":
			col = measures_x["phase"][phase_key][quantity]
		else:
			col = measures_x["freq"][freq_key][quantity]
	except (KeyError, TypeError):
		n = len(measures_x.get("onpulse_bins", ()))
		return np.full(n, np.nan)
	return np.asarray(col, dtype=float)


# --------------------------------------------------------------------------- merging

def _concat_tree(a, b, na, nb):
	"""
	Concatenate the array leaves of two nested dicts holding na and nb realisations. A key
	present on one side only is padded with NaN on the other, so realisations stay aligned.
	"""
	if isinstance(a, dict) or isinstance(b, dict):
		a = a or {}
		b = b or {}
		return {k: _concat_tree(a.get(k), b.get(k), na, nb) for k in list(a) + [k for k in b if k not in a]}
	if a is not None and b is not None:
		return np.concatenate([np.asarray(a), np.asarray(b)])
	full = np.asarray(a if a is not None else b)
	fill = np.full((na if a is None else nb,) + full.shape[1:], -1 if full.dtype.kind == "i" else np.nan,
				   dtype=full.dtype if full.dtype.kind == "i" else float)
	return np.concatenate([fill, full]) if a is None else np.concatenate([full, fill])


def merge_sweep_results(results):
	"""
	Merge sweep result dicts (v1 or v2) into one v2 dict: xvals are united and sorted, and the
	per-realisation arrays of each x are concatenated in input order. Non-dict entries are
	skipped. xname, sweep_mode, plot_mode, dspec_params and run_info come from the first result.
	"""
	head = None
	measures, V_params, exp_vars, snrs, seeds = {}, {}, {}, {}, {}
	order = []
	for obj in results:
		if not isinstance(obj, dict):
			continue
		obj = normalise_sweep_result(obj)
		if head is None:
			head = obj
		obj_seeds = obj.get("seeds", {}) or {}
		for v in obj.get("xvals", []):
			n = len(obj.get("snrs", {}).get(v, ()))
			if v not in measures:
				order.append(v)
				measures[v] = obj["measures"].get(v, {})
				V_params[v] = dict(obj["V_params"].get(v, {}))
				exp_vars[v] = dict(obj["exp_vars"].get(v, {}))
				snrs[v] = np.asarray(obj["snrs"].get(v, []), dtype=float)
				seeds[v] = np.asarray(obj_seeds.get(v, np.full(n, -1)), dtype=int)
				continue
			n_old = len(snrs[v])
			measures[v] = _concat_tree(measures[v], obj["measures"].get(v, {}), n_old, n)
			V_params[v] = _concat_tree(V_params[v], obj["V_params"].get(v, {}), n_old, n)
			for k, e in obj["exp_vars"].get(v, {}).items():
				if not np.isfinite(exp_vars[v].get(k, np.nan)):
					exp_vars[v][k] = e
			snrs[v] = np.concatenate([snrs[v], np.asarray(obj["snrs"].get(v, []), dtype=float)])
			seeds[v] = np.concatenate([seeds[v], np.asarray(obj_seeds.get(v, np.full(n, -1)), dtype=int)])
	head = head or {}
	return {
		"format": SWEEP_FORMAT,
		"format_version": SWEEP_FORMAT_VERSION,
		"xname": head.get("xname"),
		"sweep_mode": head.get("sweep_mode"),
		"xvals": sorted(order),
		"measures": measures,
		"V_params": V_params,
		"exp_vars": exp_vars,
		"snrs": snrs,
		"seeds": seeds,
		"dspec_params": head.get("dspec_params"),
		"plot_mode": head.get("plot_mode"),
		"run_info": head.get("run_info", {}),
	}
