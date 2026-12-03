"""
Sweep results: what a parameter sweep records, how it is stored on disk, and how it is read back.

On disk (fires-sweep format_version 4) a sweep is one ``.npz`` written with
np.savez_compressed. It opens with ``np.load(path, allow_pickle=False)`` and needs no FIRES
import. Arrays are stacked over the nx sweep values and padded to the largest realisation
count nr; rows at or past ``n_real[i]`` are padding (NaN, or -1 for integers)::

    format, format_version      "fires-sweep", 4
    xname, sweep_mode, plot_mode swept parameter, "mean" | "sd", plot-mode name
    xvals (nx,), n_real (nx,)   sweep values and realisations per value
    windows (nw,)               "first", "last", "1q", "2q", "3q", "4q", "all"
                                (phase "total" is not stored; readers fill it from freq "all")
    quantities (nq,)            "Vpsi" (PA variance -(1/2) ln(R2) in deg^2), "Lfrac", "Vfrac",
                                "n_psi" (PA samples behind Vpsi), "R2" (|<exp(2i psi)>| over
                                the same samples)
    measures (nx, nr, nw, nq)   per-realisation measurements
    onpulse_bins (nx, nr, 2)    on-pulse window (time bins) of each realisation
    seeds (nx, nr), snrs (nx, nr)
    micro_var (nx, nr, nk), micro_var_keys (nk,)   sample variance of the drawn microshot
                                parameters ("meas_var_<param>_i")
    exp_var_PA, exp_var_PA_basic (nx,)   analytic expected PA variance (detailed, basic)
    freq_mhz, time_ms           simulation grid
    dspec_json                  the dspecParams fields as JSON (arrays as lists)
    run_info_json               provenance: FIRES version, git commit, time, emission model,
                                nfold, target S/N, sefd, baseline_correct, nseed, seed,
                                logstep, param_overrides, config, pa_var_definition

In memory (what generate_frb returns and ``load_sweep`` gives back, layout version 2) a sweep
is a dict keyed by sweep value::

    measures[x]  {"phase": {"first"|"last"|"total": {q: (n,)}}, "freq": {"1q".."all": {q: (n,)}},
                  "onpulse_bins": (n, 2)}
    V_params[x]  {"meas_var_<param>_i": (n,)}
    exp_vars[x]  {"exp_var_PA": float, "exp_var_PA_basic": float}
    snrs[x], seeds[x]   (n,)
    plus xname, sweep_mode, xvals, dspec_params (fires.utils.utils.dspecParams), plot_mode
    and run_info. Entry i of every per-x array is realisation i.

``load_sweep`` also reads the pickles of earlier FIRES versions (layout 1: lists of
compute_segments dicts; layout 2: the in-memory dict above) without importing the classes
they reference, including the paper-era dspecParams without prop_dict.

V(psi) definition: files written before format 4 (all pickles, format-3 .npz) store
Vpsi = (180/pi)^2 (1 - R)/4. ``load_sweep`` converts them once to the current
Vpsi = -(1/2) ln(R) (180/pi)^2 (exactly: from the stored R2, otherwise via
R = 1 - 4 Vpsi (pi/180)^2) and marks the result with run_info["pa_var_definition"].
"""

from __future__ import annotations

import copy
import datetime
import json
import os
import pickle
import re
import subprocess

import numpy as np

SWEEP_FORMAT = "fires-sweep"
SWEEP_FORMAT_VERSION = 2   # in-memory layout
NPZ_FORMAT_VERSION = 4     # on-disk .npz (4: Vpsi = -ln(R)/2; 3: Vpsi = (1 - R)/4, converted on load)
READABLE_NPZ_VERSIONS = (3, 4)
# run_info marker of the current V(psi) definition, -(1/2) ln(R) (180/pi)^2. Sweeps without it
# store the older (1 - R)/4 (180/pi)^2 and are converted by load_sweep.
PA_VAR_DEFINITION = "neg_half_ln_R"

PHASE_KEYS = ("first", "last", "total")
FREQ_KEYS = ("1q", "2q", "3q", "4q", "all")
NPZ_WINDOWS = ("first", "last", "1q", "2q", "3q", "4q", "all")
QUANTITIES = ("Vpsi", "Lfrac", "Vfrac", "n_psi", "R2")
SWEEP_FILE_SUFFIXES = (".npz", ".pkl")


# --------------------------------------------------------------------------- building

def _float_or_nan(v):
	try:
		f = float(v)
	except (TypeError, ValueError):
		return np.nan
	return f


def columnar_measures(seg_list):
	"""
	Turn a list of per-realisation compute_segments dicts into the columnar layout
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
		# Fresh measurements always use the current V(psi) definition
		"run_info": {**(run_info or {}), "pa_var_definition": PA_VAR_DEFINITION},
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


def _current_key(key):
	"""Current name of an older V_params/exp_vars key: meas_var_tau_ms_i -> meas_var_tau_i, exp_var_width_ms -> exp_var_width."""
	return re.sub(r'_ms(_i)?$', lambda m: m.group(1) or '', key) if key.startswith(("meas_var_", "exp_var_")) else key


def _legacy_exp_vars(exp_x):
	"""v1 exp_vars[x] ({key: [per-realisation value]}, PA as [detailed, basic]) -> v2 scalars."""
	out = {}
	for key, vals in (exp_x or {}).items():
		key = _current_key(key)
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
		"V_params": {v: {_current_key(k): np.array([_float_or_nan(a) for a in arr], dtype=float)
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


# --------------------------------------------------------------------------- V(psi) definition

_RAD2_TO_DEG2 = (180.0 / np.pi) ** 2


def vpsi_from_r(r):
	"""Current V(psi) in deg^2 from the resultant length R = |<exp(2i psi)>| (inf at R = 0)."""
	r = np.asarray(r, dtype=float)
	with np.errstate(divide="ignore", invalid="ignore"):
		return _RAD2_TO_DEG2 * -0.5 * np.log(r)


def r_from_legacy_vpsi(vpsi):
	"""R from an older V(psi) = (180/pi)^2 (1 - R)/4 in deg^2 (exact inverse, clipped to [0, 1])."""
	return np.clip(1.0 - 4.0 * np.asarray(vpsi, dtype=float) / _RAD2_TO_DEG2, 0.0, 1.0)


def convert_legacy_vpsi(result):
	"""
	Convert the Vpsi columns of a sweep (or multi-run dict of sweeps) from the older
	(1 - R)/4 definition to -(1/2) ln(R), in place, and return it. Uses the stored R2 where it
	is finite and the exact inverse of the old definition otherwise. A sweep already marked
	with run_info["pa_var_definition"] == PA_VAR_DEFINITION is left alone, so it is safe to call
	more than once.
	"""
	if not isinstance(result, dict):
		return result
	if not is_sweep_result(result):
		if result and all(is_sweep_result(v) for v in result.values()):
			for v in result.values():
				convert_legacy_vpsi(v)
		return result
	run_info = result.get("run_info")
	if not isinstance(run_info, dict):
		run_info = {}
		result["run_info"] = run_info
	if run_info.get("pa_var_definition") == PA_VAR_DEFINITION:
		return result
	for m in (result.get("measures") or {}).values():
		if not isinstance(m, dict):
			continue
		for group in ("phase", "freq"):
			for win in (m.get(group) or {}).values():
				if not isinstance(win, dict) or "Vpsi" not in win:
					continue
				vpsi = np.asarray(win["Vpsi"], dtype=float)
				r2 = np.asarray(win.get("R2", np.full(vpsi.shape, np.nan)), dtype=float)
				r = np.where(np.isfinite(r2), r2, r_from_legacy_vpsi(vpsi))
				win["Vpsi"] = np.where(np.isfinite(vpsi) | np.isfinite(r2), vpsi_from_r(r), np.nan)
	run_info["pa_var_definition"] = PA_VAR_DEFINITION
	run_info["pa_var_converted_from"] = "(1 - R)/4"
	return result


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


# --------------------------------------------------------------------------- dspec_params <-> JSON

_DSPEC_FIELDS = ('gdict', 'sd_dict', 'scint_dict', 'prop_dict', 'freq_mhz', 'freq_res_mhz', 'time_ms',
				 'time_res_ms', 'seed', 'nseed', 'sefd', 'ref_freq_mhz', 'phase_window', 'freq_window',
				 'buffer_frac', 'sweep_mode')
# Paper-era dspecParams: no prop_dict, scattering index stored after sefd
_PAPER_DSPEC_FIELDS = ('gdict', 'sd_dict', 'scint_dict', 'freq_mhz', 'freq_res_mhz', 'time_ms', 'time_res_ms',
					   'seed', 'nseed', 'sefd', 'scattering_index', 'ref_freq_mhz', 'phase_window',
					   'freq_window', 'buffer_frac', 'sweep_mode')


def _json_default(o):
	if isinstance(o, np.ndarray):
		return o.tolist()
	if isinstance(o, np.generic):
		return o.item()
	if isinstance(o, (datetime.date, datetime.time)):
		return o.isoformat()
	return repr(o)


def _to_json(obj):
	return json.dumps(obj, default=_json_default)


def _arrays_from_lists(d):
	"""Numeric lists of a gdict/sd_dict back to float arrays (dicts and strings unchanged)."""
	if not isinstance(d, dict):
		return d
	out = {}
	for k, v in d.items():
		if isinstance(v, list) and all(isinstance(e, (int, float)) or e is None for e in v):
			out[k] = np.asarray([np.nan if e is None else e for e in v], dtype=float)
		else:
			out[k] = v
	return out


def dspec_params_to_json(dspec_params):
	"""JSON string of a dspecParams (or None); freq_mhz and time_ms are stored as separate arrays."""
	if dspec_params is None:
		return "null"
	fields = {f: getattr(dspec_params, f) for f in _DSPEC_FIELDS if f not in ('freq_mhz', 'time_ms')}
	return _to_json(fields)


def dspec_params_from_json(text, freq_mhz=None, time_ms=None):
	from fires.utils.utils import dspecParams
	fields = json.loads(text)
	if fields is None:
		return None
	fields['gdict'] = _arrays_from_lists(fields.get('gdict'))
	fields['sd_dict'] = _arrays_from_lists(fields.get('sd_dict'))
	fields['freq_mhz'] = None if freq_mhz is None else np.asarray(freq_mhz)
	fields['time_ms'] = None if time_ms is None else np.asarray(time_ms)
	return dspecParams(**{f: fields.get(f) for f in _DSPEC_FIELDS})


def _default_prop_dict(scattering_index):
	return {'scattering_index': float(scattering_index), 'scattering_screen': 'thin', 'scattering_drm_dt': 0.0,
			'RM': 0.0, 'order': 'pre', 'chain': None, 'derotate': True}


def _dspec_params_from_args(args):
	"""dspecParams from the constructor args of a pickled one, current or paper-era layout."""
	from fires.utils.utils import dspecParams
	args = list(args)
	if len(args) == len(_DSPEC_FIELDS) and (isinstance(args[3], dict) or args[3] is None):
		return dspecParams(*args)
	if len(args) == len(_PAPER_DSPEC_FIELDS):
		old = dict(zip(_PAPER_DSPEC_FIELDS, args))
		old['prop_dict'] = _default_prop_dict(old.pop('scattering_index'))
		return dspecParams(**old)
	raise ValueError(f"Unrecognised dspecParams layout with {len(args)} fields")


# --------------------------------------------------------------------------- .npz (format 3)

def sweep_npz_path(path):
	"""``path`` with its extension replaced by .npz."""
	return os.path.splitext(path)[0] + ".npz"


def write_sweep_npz(result, path):
	"""
	Write an in-memory sweep dict (any layout) to ``path`` as a format-4 .npz; returns the path.
	A sweep without the current V(psi) run_info marker is converted first (on a copy).
	"""
	r = normalise_sweep_result(result)
	if (r.get("run_info") or {}).get("pa_var_definition") != PA_VAR_DEFINITION:
		r = convert_legacy_vpsi(copy.deepcopy(r))
	xvals = np.asarray(r["xvals"], dtype=float)
	nx = xvals.size
	n_real = np.array([len(r["snrs"].get(v, ())) for v in xvals], dtype=np.int64)
	nr = int(n_real.max()) if nx else 0
	keys = []
	for v in xvals:
		keys += [k for k in r["V_params"].get(v, {}) if k not in keys]
	measures = np.full((nx, nr, len(NPZ_WINDOWS), len(QUANTITIES)), np.nan)
	bins = np.full((nx, nr, 2), -1, dtype=np.int64)
	seeds = np.full((nx, nr), -1, dtype=np.int64)
	snrs = np.full((nx, nr), np.nan)
	micro = np.full((nx, nr, len(keys)), np.nan)
	exp_pa = np.full(nx, np.nan)
	exp_basic = np.full(nx, np.nan)
	for i, v in enumerate(xvals):
		n = n_real[i]
		m = r["measures"].get(v, {})
		for w, win in enumerate(NPZ_WINDOWS):
			group = "phase" if win in ("first", "last") else "freq"
			for q, quantity in enumerate(QUANTITIES):
				col = m.get(group, {}).get(win, {}).get(quantity)
				if col is not None:
					measures[i, :n, w, q] = col
		if "onpulse_bins" in m:
			bins[i, :n] = m["onpulse_bins"]
		seed_col = r.get("seeds", {}).get(v)
		if seed_col is not None and len(seed_col) == n:
			seeds[i, :n] = seed_col
		snrs[i, :n] = r["snrs"][v]
		for j, k in enumerate(keys):
			col = r["V_params"].get(v, {}).get(k)
			if col is not None:
				micro[i, :n, j] = col
		e = r["exp_vars"].get(v, {})
		exp_pa[i] = _float_or_nan(e.get("exp_var_PA"))
		exp_basic[i] = _float_or_nan(e.get("exp_var_PA_basic"))
	dsp = r.get("dspec_params")
	grid = {}
	if dsp is not None:
		grid = {"freq_mhz": np.asarray(dsp.freq_mhz, dtype=float), "time_ms": np.asarray(dsp.time_ms, dtype=float)}
	np.savez_compressed(
		path,
		format=np.array(SWEEP_FORMAT), format_version=np.array(NPZ_FORMAT_VERSION),
		xname=np.array(str(r.get("xname"))), sweep_mode=np.array(str(r.get("sweep_mode"))),
		plot_mode=np.array(str(r.get("plot_mode"))),
		xvals=xvals, n_real=n_real, windows=np.array(NPZ_WINDOWS), quantities=np.array(QUANTITIES),
		measures=measures, onpulse_bins=bins, seeds=seeds, snrs=snrs,
		micro_var=micro, micro_var_keys=np.array(keys, dtype=str),
		exp_var_PA=exp_pa, exp_var_PA_basic=exp_basic,
		dspec_json=np.array(dspec_params_to_json(dsp)),
		run_info_json=np.array(_to_json(r.get("run_info", {}))),
		**grid,
	)
	return path


def _optional_str(a):
	s = str(a)
	return None if s == "None" else s


def read_sweep_npz(path):
	"""Read a format-3 or -4 .npz into the in-memory sweep dict (Vpsi as stored, not converted)."""
	with np.load(path, allow_pickle=False) as z:
		d = {k: z[k] for k in z.files}
	if str(d.get("format")) != SWEEP_FORMAT or int(d["format_version"]) not in READABLE_NPZ_VERSIONS:
		raise ValueError(f"{path} is not a fires-sweep format {READABLE_NPZ_VERSIONS} file")
	windows = [str(w) for w in d["windows"]]
	quantities = [str(q) for q in d["quantities"]]
	keys = [str(k) for k in d["micro_var_keys"]]
	xvals = np.asarray(d["xvals"], dtype=float)
	out = {
		"format": SWEEP_FORMAT, "format_version": SWEEP_FORMAT_VERSION,
		"xname": _optional_str(d["xname"]), "sweep_mode": _optional_str(d["sweep_mode"]),
		"xvals": xvals, "measures": {}, "V_params": {}, "exp_vars": {}, "snrs": {}, "seeds": {},
		"dspec_params": dspec_params_from_json(str(d["dspec_json"]), d.get("freq_mhz"), d.get("time_ms")),
		"plot_mode": _optional_str(d["plot_mode"]),
		"run_info": json.loads(str(d["run_info_json"])),
	}
	for i, v in enumerate(xvals):
		n = int(d["n_real"][i])
		m = {"phase": {}, "freq": {}}
		for w, win in enumerate(windows):
			group = "phase" if win in ("first", "last") else "freq"
			m[group][win] = {q: d["measures"][i, :n, w, j].copy() for j, q in enumerate(quantities)}
		m["phase"]["total"] = {q: a.copy() for q, a in m["freq"]["all"].items()}
		m["onpulse_bins"] = d["onpulse_bins"][i, :n].copy()
		out["measures"][v] = m
		out["V_params"][v] = {k: d["micro_var"][i, :n, j].copy() for j, k in enumerate(keys)}
		out["exp_vars"][v] = {"exp_var_PA": float(d["exp_var_PA"][i]), "exp_var_PA_basic": float(d["exp_var_PA_basic"][i])}
		out["snrs"][v] = d["snrs"][i, :n].copy()
		out["seeds"][v] = d["seeds"][i, :n].copy()
	return out


# --------------------------------------------------------------------------- old pickles

class _Stub:
	"""Stand-in for a FIRES class in an old pickle: keeps its constructor args and state."""
	_fires_name = None

	def __new__(cls, *args, **kwargs):
		obj = object.__new__(cls)
		obj._args = args
		return obj

	def __setstate__(self, state):
		if isinstance(state, dict):
			self.__dict__.update(state)


class _FiresFreeUnpickler(pickle.Unpickler):
	"""Unpickler that replaces every fires.* class or function with a _Stub subclass."""
	def find_class(self, module, name):
		if module == "fires" or module.startswith("fires."):
			return type(name, (_Stub,), {"_fires_name": f"{module}.{name}"})
		return super().find_class(module, name)


def _unstub(obj):
	"""Turn stubs inside a loaded sweep back into plain values (dspecParams, plot-mode name)."""
	if isinstance(obj, dict):
		obj = dict(obj)
		dsp = obj.get("dspec_params")
		if isinstance(dsp, _Stub):
			obj["dspec_params"] = _dspec_params_from_args(dsp._args)
		pm = obj.get("plot_mode")
		if isinstance(pm, _Stub):
			obj["plot_mode"] = getattr(pm, "name", None)
	return obj


def _read_sweep_pickle(path):
	with open(path, "rb") as f:
		obj = _FiresFreeUnpickler(f).load()
	if isinstance(obj, dict) and not is_sweep_result(obj) and obj and all(is_sweep_result(v) for v in obj.values()):
		return type(obj)((k, normalise_sweep_result(_unstub(v))) for k, v in obj.items())
	return normalise_sweep_result(_unstub(obj))


def load_sweep(path):
	"""
	Load a sweep file into the in-memory dict: a format-3/4 .npz, or a pickle written by any
	earlier FIRES version (read without importing the FIRES classes it names). Vpsi of older
	files is converted to the current definition (convert_legacy_vpsi).
	"""
	if str(path).endswith(".npz"):
		return convert_legacy_vpsi(read_sweep_npz(path))
	return convert_legacy_vpsi(_read_sweep_pickle(path))

