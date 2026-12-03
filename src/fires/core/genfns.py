# -----------------------------------------------------------------------------
# genfns.py
# FIRES: The Fast, Intense Radio Emission Simulator
#
# This module provides core functions for generating FRB dynamic spectra,
# applying Faraday rotation, dispersion, noise, and polarisation effects.
# It includes both single-Gaussian and multi-Gaussian (micro-shot) models,
# as well as helper routines for Stokes parameter calculation.
#
# Author: JB
# Date: 2025-05-20
# -----------------------------------------------------------------------------

#	--------------------------	Import modules	---------------------------


import copy
import functools
import logging

import numpy as np

from fires.core.dspec import (compute_segments, derotate_measured_rm, measure_rm,
							  scatter_dspec, stokes_consistency_diagnostics)
from fires.core.efield import efield_from_mean_stokes
from fires.core.noise import add_noise, correct_baseline, scale_dspec_to_target_snr
from fires.core.rm import faraday_dispersion_dspec, rm_correct_dspec
from fires.scint.lib_ScintillationMaker import simulate_scintillation
from fires.utils.profiles import boxcar_width
from fires.utils.utils import gaussian_model, speed_of_light_cgs

logging.basicConfig(level=logging.INFO)

GAUSSIAN_FWHM_FACTOR = 2 * np.sqrt(2 * np.log(2)) 
_AMP_DIST_LOGGED = False

#    --------------------------	Functions ---------------------------

def apply_chain(dspec, chain_steps, freq_mhz, time_res_ms, ref_freq_mhz):
	"""
	Apply an ordered list of propagation screens (scatter + RM) sequentially.

	chain_steps is a list of dicts ('scatter' or 'rm') as produced by
	_chain_to_internal in genfrb.py. Operations are applied to the whole
	(4, nf, nt) dspec in the given order:

	  scatter:  convolve each frequency channel with the selected screen kernel.
	               tau(f) = tau_ms * (freq / ref_freq) ** index
	  rm:       rotate Q/U by -2 * RM * (lambda^2 - lambda_ref^2).

	All operations are linear in the Stokes sum, so applying the chain to the
	summed dspec is equivalent to per-component application.
	"""
	if not chain_steps:
		return dspec
	dspec = np.asarray(dspec, dtype=float).copy()
	for step in chain_steps:
		stype = str(step.get("type", "")).strip().lower()
		if stype == "scatter":
			screen = str(step.get("screen", "thin"))
			index = float(step.get("index", -4.0))
			tau_ms = float(step.get("tau_ms", 0.0))
			drm_dt = float(step.get("drm_dt", 0.0) or 0.0)
			if tau_ms > 0:
				tau_cms = tau_ms * (freq_mhz / float(ref_freq_mhz)) ** index
				dspec = scatter_dspec(dspec, time_res_ms, tau_cms, screen=screen,
									  drm_dt=drm_dt, freq_mhz=freq_mhz)
		elif stype == "rm":
			rm_val = float(step.get("RM", 0.0))
			if rm_val != 0.0:
				dspec = rm_correct_dspec(dspec, freq_mhz, -rm_val, ref_freq_mhz=ref_freq_mhz)
			sig_rm = float(step.get("sigma_RM", 0.0) or 0.0)
			if sig_rm > 0.0:
				dspec = faraday_dispersion_dspec(dspec, freq_mhz, sig_rm)
		else:
			raise ValueError(f"Unknown chain step type '{stype}': choose 'scatter' or 'rm'")
	return dspec


def _log_chain(chain_steps, ref_freq_mhz):
	"""Log the ordered chain of screens for a single-FRB run."""
	parts = []
	for i, step in enumerate(chain_steps):
		stype = str(step.get("type", ""))
		if stype == "scatter":
			parts.append(
				f"[{i}] scatter(screen={step.get('screen')}, tau_ms={step.get('tau_ms')}, "
				f"index={step.get('index')}, drm_dt={step.get('drm_dt', 0.0)})"
			)
		else:
			parts.append(f"[{i}] rm(RM={step.get('RM')})")
	logging.info("Applied ordered screen chain (ref=%.1f MHz): %s", ref_freq_mhz, " -> ".join(parts))


def _calculate_dispersion_delay(DM, freq, ref_freq):
	return 4.15 * DM * ((1.0e3 / freq) ** 2 - (1.0e3 / ref_freq) ** 2)


def _roll_rows(arr: np.ndarray, shifts: np.ndarray) -> np.ndarray:
	"""Vectorised np.roll for a (n_rows, n_cols) array with per-row integer shifts."""
	arr = np.asarray(arr)
	nr, nc = arr.shape
	sh = np.asarray(shifts, dtype=int).reshape(nr, 1)
	idx = (np.arange(nc)[None, :] - sh) % nc  # positive shift -> right roll
	return np.take_along_axis(arr, idx, axis=1)


def apply_scintillation(dspec, freq_mhz, time_ms, scint_dict, ref_freq_mhz, plot_multiple_frb=False):
	"""
	Apply diffractive scintillation as a multiplicative gain field to all Stokes.

	scint_dict keys (with defaults):
		t_s        : scintillation timescale (seconds)
		nu_s       : scintillation bandwidth   (Hz)
		N_im       : number of phasor screen components (default 1000)
		th_lim     : angular truncation parameter (default 3.0)
		seed       : optional RNG seed (for reproducibility)
		field      : if True return complex field (else only gain)
		mod_scale  : optional factor to scale modulation index (gain -> 1 + (gain-1)*mod_scale)

	Returns:
		gain (nf, nt) applied in-place to dspec.
	"""
	t_s          = float(scint_dict.get("t_s"))
	nu_s         = float(scint_dict.get("nu_s"))
	N_im         = int(scint_dict.get("N_im", 1000))
	th_lim       = float(scint_dict.get("th_lim", 3.0))
	return_field = bool(scint_dict.get("field", False))

	# Convert grids
	t_sec = time_ms * 1e-3
	nu_hz = freq_mhz * 1e6
	ref_freq_hz = ref_freq_mhz * 1e6

	if not plot_multiple_frb:
		logging.info(f"Applying scintillation: t_s={t_s}s, nu_s={np.round(nu_s,2)}Hz, N_im={N_im}, th_lim={th_lim}")

	# Simulate complex field: shape (N_t, N_nu)
	E = simulate_scintillation(t_sec, nu_hz, t_s=t_s, nu_s=nu_s, N_im=N_im, th_lim=th_lim, ref_freq_hz=ref_freq_hz)

	# Intensity gain
	gain_tn = np.abs(E) ** 2
	gain_tn /= np.mean(gain_tn)

	# Reorder to (nf, nt)
	gain_fn = gain_tn.T  # (N_nu, N_t)

	# Apply in-place to all Stokes
	dspec *= gain_fn[None, :, :]

	if return_field:
		return gain_fn, E.T  # (nf, nt) each
	return gain_fn, None


def _init_seed(seed: int | None, plot_multiple_frb: bool) -> int:
	"""
	Ensure a concrete seed. If None, draw one from OS entropy, set NumPy RNG, and print it.
	Returns the seed used.
	"""
	if seed is None:
		seed = int(np.random.SeedSequence().generate_state(1)[0])
		np.random.seed(seed)
		if not plot_multiple_frb:
			logging.info(f"Using random seed: {seed}")
	else:
		np.random.seed(seed)
	return seed
	

def _disable_micro_variance_for_swept_base(sd_dict, xname):
	"""
	If sweeping a base parameter (e.g., 'tau'), disable its random micro-variance
	by zeroing the corresponding 'sd_*' entry (e.g., 'sd_tau') so the sweep
	reflects only the base change.
	Returns a modified copy of sd_dict (shallow copy; values may be arrays).
	"""
	if xname is None or xname.startswith("sd_"):
		return sd_dict

	var_key = f"sd_{xname}"
	if var_key not in sd_dict:
		return sd_dict

	# Shallow copy dict; copy value to avoid in-place side effects
	new_sd_dict = dict(sd_dict)
	val = new_sd_dict[var_key]
	arr = np.array(val, dtype=float, copy=True)
	if arr.ndim == 0:
		arr = np.array([arr], dtype=float)
	arr[:] = 0.0
	new_sd_dict[var_key] = arr
	return new_sd_dict


def _make_scattering_kernel(t_ms: np.ndarray, tau: float) -> np.ndarray:
	"""
	Exponential scattering kernel h(t) = (1/tau) exp(-t/tau) for t>=0; delta if tau<=0.
	"""
	if tau is None or tau <= 0:
		h = np.zeros_like(t_ms, dtype=float)
		h[np.argmin(np.abs(t_ms))] = 1.0
		return h
	h = np.zeros_like(t_ms, dtype=float)
	mask = t_ms >= 0.0
	# Avoid division by zero in very small tau
	den = max(float(tau), 1e-12)
	h[mask] = np.exp(-t_ms[mask] / den) / den
	return h


def _gaussian_on_grid(t_ms: np.ndarray, sigma_ms: float, normalise: str) -> np.ndarray:
	"""
	normalise: 'area' -> unit area (sum*dt=1); 'peak' -> unit peak (max=1).
	If sigma<=0, returns a discrete delta at 0 with value 1.0.
	"""
	t = np.asarray(t_ms, dtype=float)
	if sigma_ms is None or sigma_ms <= 0:
		g = np.zeros_like(t, dtype=float)
		g[np.argmin(np.abs(t))] = 1.0
		return g

	# Raw Gaussian shape (amp=1 at mean)
	g = gaussian_model(t, amp=1.0, mean=0.0, stddev=float(sigma_ms))

	if normalise == "area":
		dt = float(t[1] - t[0])
		norm = np.sum(g) * dt
		return g / norm if norm > 0 else g
	elif normalise == "peak":
		mx = float(np.max(g))
		return g / mx if mx > 0 and np.isfinite(mx) else g
	else:
		return g 


def _unit_fluence_response(t_ms: np.ndarray, sigma_w_ms: float, tau: float) -> np.ndarray:
	"""
	Build unit-fluence (unit-area) temporal response h_tau(t; w):
	  1) s(t; w) = unit-area Gaussian (fluence-normalised)
	  2) k_tau(t) = unit-area exponential scattering kernel (or delta if tau<=0)
	  3) h = (s * k_tau) · dt  (automatically unit area since both are)
	"""
	t = np.asarray(t_ms, dtype=float)
	dt = float(t[1] - t[0])

	# s: unit-area Gaussian
	s = _gaussian_on_grid(t, float(sigma_w_ms), normalise="area")

	# k: unit-area scattering kernel (delta if tau<=0)
	tau_eff = float(tau) if (tau is not None and float(tau) > 0) else 0.0
	k = _make_scattering_kernel(t, tau_eff)

	# Convolution (integral)
	h = np.convolve(s, k, mode="same") * dt

	# Normalise area again (numerical drift)
	area = np.sum(h) * dt
	if area > 0 and np.isfinite(area):
		h /= area
	else:
		h = np.zeros_like(t)
		h[np.argmin(np.abs(t))] = 1.0
	return h



def _triple_convolution_with_width_pdf(
	t_ms: np.ndarray,
	tau: float,
	f_arrival: np.ndarray,
	width_mean_fwhm_ms: float,
	mg_width_low: float | None,
	mg_width_high: float | None,
	n_width_samples: int = 31,
) -> tuple[np.ndarray, np.ndarray]:
	"""
	Compute (h*f*g)(t) and (h^2*f*g)(t) where:
	  - h is unit-peak temporal response after scattering,
	  - f is the arrival-time Gaussian PDF (unit area),
	  - g is the width PDF (unit area), here approximated by a uniform PDF over [w_lo, w_hi].

	Returns:
		hf (nt,), h2f (nt,)
	"""
	t = np.asarray(t_ms, dtype=float)
	dt = float(t[1] - t[0])

	# Width sampling (uniform g(w) over [w_lo, w_hi])
	w0 = float(width_mean_fwhm_ms)
	if mg_width_low is None or mg_width_high is None:
		w_samples = np.array([w0], dtype=float)
	else:
		w_lo = max(1e-12, w0 * float(mg_width_low) / 100.0)
		w_hi = max(w_lo,   w0 * float(mg_width_high) / 100.0)
		if np.isclose(w_lo, w_hi):
			w_samples = np.array([w0], dtype=float)
		else:
			nw = max(1, int(n_width_samples))
			w_samples = np.linspace(w_lo, w_hi, nw, dtype=float)

	hf_list, h2f_list, area_list = [], [], []
	for w in w_samples:
		sigma_w = float(w) / GAUSSIAN_FWHM_FACTOR
		h_w = _unit_fluence_response(t, sigma_w_ms=sigma_w, tau=tau)
		area = np.sum(h_w) * dt
		hf_w  = np.convolve(h_w,    f_arrival, mode="same") * dt
		h2f_w = np.convolve(h_w**2, f_arrival, mode="same") * dt

		hf_list.append(hf_w)
		h2f_list.append(h2f_w)
		area_list.append(area)

	area_arr = np.array(area_list)
	hf_arr = np.stack(hf_list, axis=0)
	h2f_arr = np.stack(h2f_list, axis=0)

	# Fluence-weighted averages (see derivation)
	hf  = np.average(area_arr[:, None] * hf_arr, axis=0)
	h2f = np.average((area_arr[:, None]**2) * h2f_arr, axis=0)
	return hf, h2f


def _amplitude_bounds(dist, mean_amp, cfg):
	"""
	(A_lo, A_hi) in Jy of a power-law or uniform amplitude distribution: the configured A_min/A_max,
	or, for configs using the deprecated *_scale keys, those multiples of amplitude_Jy.
	"""
	if dist not in ("powerlaw", "uniform"):
		raise ValueError(f"_amplitude_bounds: no bounds for distribution '{dist}'")
	if cfg.get(f"{dist}_A_min") is not None:
		return float(cfg[f"{dist}_A_min"]), float(cfg[f"{dist}_A_max"])
	base = abs(float(mean_amp))
	if dist == "powerlaw":
		lo = max(1e-12, max(base, 1e-12) * float(cfg.get("powerlaw_xmin_scale", 0.1)))
		hi = max(lo * (1.0 + 1e-9), max(base, 1e-12) * float(cfg.get("powerlaw_xmax_scale", 10.0)))
		return lo, hi
	lo, hi = base * float(cfg.get("uniform_low_scale", 0.0)), base * float(cfg.get("uniform_high_scale", 2.0))
	return min(lo, hi), max(lo, hi)


def _per_comp(value, g):
	"""Component g's value of a per-component quantity (scalars and length-1 arrays apply to all)."""
	arr = np.atleast_1d(np.asarray(value, dtype=float))
	return float(arr[g] if arr.size > 1 else arr[0])


def _amp_cfg(amp_sampling, g):
	"""Component g's amplitude-distribution dict (a single dict applies to all components)."""
	if isinstance(amp_sampling, (list, tuple)):
		return amp_sampling[g] if len(amp_sampling) > 1 else amp_sampling[0]
	return amp_sampling if isinstance(amp_sampling, dict) else {}


def _draw_amplitudes(rng, n, mean_amp, sd_amp, amp_sampling):
	"""n microshot amplitudes from the configured distribution, using a local Generator.

	Mirrors _sample_amplitude but never touches the global NumPy RNG, so evaluating the
	expectation does not change the simulated realisation.
	"""
	cfg = amp_sampling if isinstance(amp_sampling, dict) else {}
	dist = str(cfg.get("dist") or "normal").strip().lower().replace("-", "_")
	dist = {"gaussian": "normal", "log_normal": "lognormal", "power_law": "powerlaw"}.get(dist, dist)
	mean_amp, sd_amp = float(mean_amp), float(sd_amp)
	if dist == "powerlaw":
		alpha = float(cfg.get("powerlaw_alpha", 3.0))
		xmin, xmax = _amplitude_bounds("powerlaw", mean_amp, cfg)
		u = rng.uniform(size=n)
		if alpha == 1:
			return xmin * (xmax / xmin) ** u
		pw = 1.0 - alpha
		return (xmin ** pw + u * (xmax ** pw - xmin ** pw)) ** (1.0 / pw)
	if dist == "lognormal":
		sigma = cfg.get("lognormal_sigma")
		sigma = max(float(sigma) if sigma is not None else sd_amp, 0.0)
		mu = np.log(max(mean_amp, 1e-12)) - 0.5 * sigma ** 2
		return rng.lognormal(mu, sigma, size=n)
	if dist == "uniform":
		lo, hi = _amplitude_bounds("uniform", mean_amp, cfg)
		return rng.uniform(lo, hi, size=n)
	return rng.normal(mean_amp, sd_amp, size=n) if sd_amp > 0 else np.full(n, mean_amp)


def _band_averaged_responses(widths_ms, tau_ms, sc_idx, sc_screen, freq_mhz, ref_freq_mhz, spec_idx,
							 lag_ms, dl):
	"""
	(n_width, n_lag) band-averaged response of an unscattered unit-peak Gaussian of each FWHM,
	scattered channel by channel with the FIRES kernel and averaged over the band with
	(nu/nu_ref)**spec_idx weights, i.e. what one microshot contributes to the
	frequency-averaged profile. Unit peak, so each row carries the microshot fluence a(w).
	"""
	freq_mhz = np.asarray(freq_mhz, dtype=float)
	wts = (freq_mhz / float(ref_freq_mhz)) ** float(spec_idx)
	wts = wts / np.sum(wts)
	out = np.empty((len(widths_ms), lag_ms.size))
	for j, w in enumerate(widths_ms):
		s = np.exp(-0.5 * (lag_ms / (w / GAUSSIAN_FWHM_FACTOR)) ** 2)
		if tau_ms > 0:
			tau_cms = float(tau_ms) * (freq_mhz / float(ref_freq_mhz)) ** float(sc_idx)
			s = wts @ scatter_dspec(np.repeat(s[None, :], freq_mhz.size, axis=0), dl, tau_cms, screen=sc_screen)
		out[j] = s
	return out


@functools.lru_cache(maxsize=256)
def _pa_variance_geometric_factor(comps, time_key, sc_idx, sc_screen, freq_key, ref_freq_mhz,
								  n_draws=200, n_width=11, oversample=4, frac=0.95, seed=12345):
	"""
	Geometric factor G of the expected within-burst PA variance (see _expected_pa_variance),

	    G = E[ (1/n) sum_k sum_i p_ik^2 - sum_i pbar_i^2 ],   p_ik = A_i h_i(t_k) / sum_j A_j h_j(t_k),

	where p_ik is microshot i's share of the frequency-averaged intensity in on-pulse bin k and
	pbar_i its mean over the on-pulse window (the 95 per cent boxcar of the realised profile).
	G depends only on the microshot arrival times, widths, amplitudes and the scattering, not on
	the PA spread, so it is cached and shared by every point of a PA-spread sweep. The expectation
	over the population is evaluated by drawing n_draws populations with a fixed local seed.

	comps : tuple of (N, t0, width, w_lo_frac, w_hi_frac, tau, spec_idx, A_mean, A_sd, amp_key) per
	component, amp_key being the component's amplitude-distribution settings as a sorted item tuple.
	"""
	t = np.asarray(time_key, dtype=float)
	freq = np.asarray(freq_key, dtype=float)
	nt = t.size
	dt = float(t[1] - t[0])
	dl = dt / oversample
	nl = oversample * (nt - 1)
	lag = (np.arange(2 * nl + 1) - nl) * dl
	rng = np.random.default_rng(seed)

	tables = []
	for (N, t0, width, w_lo, w_hi, tau, spec_idx, A_mean, A_sd, _amp) in comps:
		wgrid = np.linspace(w_lo * width, w_hi * width, n_width) if w_hi > w_lo else np.array([w_lo * width])
		H = _band_averaged_responses(wgrid, tau, sc_idx, sc_screen, freq, ref_freq_mhz, spec_idx, lag, dl)
		tables.append((wgrid, H))

	vals = []
	for _ in range(int(n_draws)):
		Wt = np.zeros((0, nt))
		for (N, t0, width, w_lo, w_hi, tau, spec_idx, A_mean, A_sd, amp_key), (wgrid, H) in zip(comps, tables):
			N = int(N)
			if N <= 0:
				continue
			t_i = rng.normal(t0, width / GAUSSIAN_FWHM_FACTOR, N)
			w_i = width * rng.uniform(w_lo, w_hi, N)
			A_i = _draw_amplitudes(rng, N, A_mean, A_sd, dict(amp_key))
			if wgrid.size > 1:
				j = np.clip(np.rint((w_i - wgrid[0]) / (wgrid[1] - wgrid[0])).astype(int), 0, wgrid.size - 1)
			else:
				j = np.zeros(N, dtype=int)
			sh = np.clip(np.rint((t[None, :] - t_i[:, None]) / dl).astype(int) + nl, 0, 2 * nl)
			Wt = np.vstack([Wt, A_i[:, None] * H[j[:, None], sh]])
		I = Wt.sum(axis=0)
		if not np.any(I > 0):
			continue
		left, right = boxcar_width(I, frac=frac)
		P = Wt[:, left:right + 1] / np.maximum(I[left:right + 1], 1e-300)
		vals.append(np.mean(np.sum(P ** 2, axis=0)) - np.sum(np.mean(P, axis=1) ** 2))
	return float(np.mean(vals)) if vals else np.nan


def _expected_pa_variance(sigma_deg, comps, time_ms, sc_idx=-4.0, sc_screen="thin", freq_mhz=None,
						  ref_freq_mhz=1000.0, amp_sampling=None, **kw):
	"""
	Expected (noiseless) PA variance in deg^2, as measured by FIRES: V(psi) = -ln(R)/2 of psi(t)
	across the on-pulse bins of one burst (pa_variance_deg2), averaged over realisations.

	Conditional on the microshot amplitudes, arrival times and widths, linearising psi(t) about the
	mean PA and averaging over Gaussian microshot PAs gives a within-burst variance
	S^2 = sinh(4 sigma^2) G / 4, with G from _pa_variance_geometric_factor. For Gaussian PA
	deviations R = exp(-2 S^2), so V(psi) = S^2. See Appendix A of the FIRES paper.
	"""
	if freq_mhz is None:
		freq_mhz = np.array([float(ref_freq_mhz)])
	def key(cfg):
		return tuple(sorted((k, v) for k, v in (cfg or {"dist": "normal"}).items()
							if isinstance(v, (int, float, str, type(None)))))
	comps = tuple(tuple(float(x) for x in c[:9]) + (key(_amp_cfg(amp_sampling, g) if len(c) < 10 else c[9]),)
				  for g, c in enumerate(comps))
	G = _pa_variance_geometric_factor(comps, tuple(np.asarray(time_ms, dtype=float)), float(sc_idx),
									  str(sc_screen), tuple(np.asarray(freq_mhz, dtype=float)),
									  float(ref_freq_mhz), **kw)
	s = np.deg2rad(float(sigma_deg))
	S2 = 0.25 * np.sinh(4.0 * s ** 2) * G
	return float(np.rad2deg(np.rad2deg(S2))), G


def _expected_pa_variance_basic(
	width,
	mg_width_low,
	mg_width_high,
	tau,
	sigma_deg,
	N,
	time_res_ms
) -> float:
	"""
	Basic PA-variance estimator using broadened widths and an effective shots-per-time argument.

	Assumptions:
	  - Macro width W and micro width w are FWHM-like measures.
	  - Scattering broadens both: W_tot = sqrt(W^2 + tau^2), w_tot = sqrt(w^2 + tau^2).
	  - Effective number per time: N_eff_t = N * (w_tot / W_tot).
	  - PA_rms ~ sigma_deg / sqrt(N_eff_t), Var[PA] ~ PA_rms^2.

	Returns:
	  var_PA_deg2 (float).
	"""
	W_fwhm = float(np.nanmean(np.asarray(width, dtype=float)))
	frac_micro = np.clip(0.5 * (float(mg_width_low) + float(mg_width_high)) / 100.0, 1e-6, None)
	w_fwhm = W_fwhm * frac_micro

	tau = float(np.nanmean(np.asarray(tau, dtype=float)))
	# Convert FWHM → σ
	sigma_W = W_fwhm / GAUSSIAN_FWHM_FACTOR
	sigma_w = w_fwhm / GAUSSIAN_FWHM_FACTOR

	# Variance addition (ex-Gaussian variance = σ_g^2 + τ^2)
	sigma_W_tot = np.sqrt(sigma_W**2 + tau**2)
	sigma_w_tot = np.sqrt(sigma_w**2 + tau**2)

	# Effective number scaling ~ fraction of independent shots per macro duration
	ratio = sigma_w_tot / max(sigma_W_tot, 1e-12)
	N_eff_t = float(N) * ratio

	# Resolution correction in σ space
	sigma_res = time_res_ms / GAUSSIAN_FWHM_FACTOR
	if sigma_w_tot < sigma_res:
		N_eff_t *= sigma_w_tot / sigma_res

	# DOF correction for mean-subtracted variance: (M-1)/M = 1 - w_tot/W_tot
	dof_factor = max(0.0, 1.0 - ratio)

	sigma_pa = float(sigma_deg)
	var_PA_deg2 = (sigma_pa**2 / max(N_eff_t, 1e-12)) * dof_factor

	return var_PA_deg2


def _resolve_polarisation(lfrac_i_raw, vfrac_i_raw):
	"""
	Convert user-facing inputs into physical (L/I, V/I) with quadrature constraint.

	Inputs
	------
	lfrac_i_raw : desired linear fraction L/I (can be any real; may exceed physical bounds)
	vfrac_i_raw : desired circular fraction V/I (same)

	Returns
	-------
	lfrac_phys, vfrac_phys : actual L/I, V/I obeying sqrt(L^2+V^2)/I <= 1
	"""
	l = float(lfrac_i_raw)
	v = float(vfrac_i_raw)

	# If both zero → unpolarised
	if l == 0.0 and v == 0.0:
		return 0.0, 0.0

	# Total polarised fraction in amplitude space
	p2 = l**2 + v**2

	# If within physical region, keep as-is
	if p2 <= 1.0:
		return l, v

	# Otherwise rescale to lie on the unit circle in (L/I, V/I) space
	scale = 1.0 / np.sqrt(p2)
	return l * scale, v * scale


def _rvm_pa_swing_deg(time_ms: np.ndarray, swing_cfg: dict) -> np.ndarray:
	"""
	Compute an RVM-like PA swing in degrees as a function of time.

	The angle is evaluated with the standard rotating-vector model form:
	psi(t) = psi0 + arctan2(sin(alpha) * sin(phi),
							sin(zeta) * cos(alpha) - cos(zeta) * sin(alpha) * cos(phi))
	where zeta = alpha + beta and phi = 2*pi*(t - phase0)/period.
	"""
	alpha_deg = float(swing_cfg.get("alpha_deg", 0.0))
	beta_deg = float(swing_cfg.get("beta_deg", 0.0))
	period_ms = float(swing_cfg.get("period_ms", 0.0))
	phase0_ms = float(swing_cfg.get("phase0_ms", 0.0))
	psi0_deg = float(swing_cfg.get("psi0_deg", 0.0))

	if not np.isfinite(period_ms) or period_ms <= 0:
		raise ValueError("RVM swing requires a positive 'period_ms' value.")

	alpha = np.deg2rad(alpha_deg)
	beta = np.deg2rad(beta_deg)
	zeta = alpha + beta
	phi = 2.0 * np.pi * (np.asarray(time_ms, dtype=float) - phase0_ms) / period_ms

	numerator = np.sin(alpha) * np.sin(phi)
	denominator = np.sin(zeta) * np.cos(alpha) - np.cos(zeta) * np.sin(alpha) * np.cos(phi)
	swing_rad = np.arctan2(numerator, denominator)
	return np.rad2deg(swing_rad) + psi0_deg


def _apply_rvm_swing_to_dspec(dspec: np.ndarray, time_ms: np.ndarray, swing_cfg: dict) -> np.ndarray:
	"""Rotate the summed Q/U dynamic spectrum by an RVM-like PA swing."""
	if not bool(swing_cfg.get("enable", False)):
		return dspec

	pa_swing_deg = _rvm_pa_swing_deg(time_ms, swing_cfg)
	pa_swing_rad = np.deg2rad(pa_swing_deg)
	cos2 = np.cos(2.0 * pa_swing_rad)[None, :]
	sin2 = np.sin(2.0 * pa_swing_rad)[None, :]

	q_ft = np.array(dspec[1], copy=True)
	u_ft = np.array(dspec[2], copy=True)
	dspec[1] = q_ft * cos2 - u_ft * sin2
	dspec[2] = q_ft * sin2 + u_ft * cos2
	return dspec


def sample_powerlaw(alpha, xmin, xmax, size=None):
	u = np.random.uniform(0, 1, size=size)

	if alpha == 1:
		return xmin * (xmax / xmin) ** u

	pow = 1 - alpha
	return (xmin**pow + u * (xmax**pow - xmin**pow)) ** (1 / pow)


def sample_lognormal(mean, sigma, size=None):
	"""
	Draw samples from a log-normal distribution.

	Parameters
	----------
	mean : float
		Mean amplitude in linear space (approximate).
	sigma : float
		Log-space standard deviation.
	size : int or tuple, optional
		Number of samples.

	Returns
	-------
	ndarray or float
		Log-normal random samples.
	"""

	mu = np.log(mean) - 0.5 * sigma**2
	return np.random.lognormal(mean=mu, sigma=sigma, size=size)


def _sample_amplitude(mean_amp, sd_amp, amp_sampling, plot_multiple_frb=False):
	"""Draw micro-shot amplitude according to configured distribution."""
	global _AMP_DIST_LOGGED
	dist = "normal"
	cfg = amp_sampling if isinstance(amp_sampling, dict) else {}
	if cfg.get("dist") is not None:
		dist = str(cfg.get("dist")).strip().lower().replace("-", "_")
	if dist == "gaussian":
		dist = "normal"
	elif dist == "log_normal":
		dist = "lognormal"
	elif dist == "power_law":
		dist = "powerlaw"

	mean_amp = float(mean_amp)
	sd_amp = float(sd_amp)

	if not _AMP_DIST_LOGGED and not plot_multiple_frb:
		if dist == "normal":
			logging.info("Amplitude distribution: normal (mean=%.6g, sd=%.6g)", mean_amp, sd_amp)
		elif dist == "lognormal":
			sigma = cfg.get("lognormal_sigma")
			sigma = float(sigma) if sigma is not None else sd_amp
			logging.info("Amplitude distribution: lognormal (mean=%.6g, sigma=%.6g)", mean_amp, max(sigma, 0.0))
		elif dist in ("powerlaw", "uniform"):
			lo, hi = _amplitude_bounds(dist, mean_amp, cfg)
			extra = f", alpha={float(cfg.get('powerlaw_alpha', 3.0)):.6g}" if dist == "powerlaw" else ""
			logging.info("Amplitude distribution: %s (bounds=[%.6g, %.6g] Jy%s)", dist, lo, hi, extra)
		_AMP_DIST_LOGGED = True

	if dist == "normal":
		return float(np.random.normal(mean_amp, sd_amp)) if sd_amp > 0 else mean_amp

	if dist == "lognormal":
		sigma = cfg.get("lognormal_sigma")
		sigma = float(sigma) if sigma is not None else sd_amp
		sigma = max(sigma, 0.0)
		if sigma == 0.0:
			return max(mean_amp, 0.0)
		return float(sample_lognormal(max(mean_amp, 1e-12), sigma))

	if dist == "powerlaw":
		xmin, xmax = _amplitude_bounds("powerlaw", mean_amp, cfg)
		return float(sample_powerlaw(alpha=float(cfg.get("powerlaw_alpha", 3.0)), xmin=xmin, xmax=xmax))

	if dist == "uniform":
		low, high = _amplitude_bounds("uniform", mean_amp, cfg)
		if np.isclose(high, low):
			return float(low)
		return float(np.random.uniform(low, high))

	raise ValueError(f"Unsupported amplitude distribution '{dist}'")


MICROSHOT_PARAM_KEYS = (
	't0_i', 'A_i', 'mg_width_i', 'spec_idx_i', 'tau_i', 'PA_i', 'DM_i', 'RM_i',
	'lfrac_i', 'vfrac_i', 'dPA_i', 'band_centre_mhz_i', 'band_width_mhz_i',
)

# Target size (elements) of one (shots x time) work array in the vectorised synthesis.
_SYNTH_CHUNK_ELEMENTS = 4_000_000


def _draw_microshots(n_shots, t0, width, A, mg_width_low, mg_width_high, spec_idx, tau,
					 PA, DM, RM, lfrac, vfrac, dPA, band_centre_mhz, band_width_mhz,
					 sd_dict, amp_sampling, plot_multiple_frb, g=0):
	"""
	Draw the per-microshot parameters of emission component g, using that component's
	microshot spreads (sd_dict values hold one entry per component) and amplitude distribution.

	Draws are made shot by shot in a fixed order so that a given seed always yields the same
	population (the order matches every earlier FIRES release). Returns a dict of 1-D arrays
	keyed by MICROSHOT_PARAM_KEYS.
	"""
	normal = np.random.normal
	amp_sampling = _amp_cfg(amp_sampling, g)
	sd = {k: _per_comp(sd_dict[k], g) for k in ('sd_A', 'sd_spec_idx', 'sd_tau', 'sd_PA', 'sd_DM', 'sd_RM',
								  'sd_lfrac', 'sd_vfrac', 'sd_dPA', 'sd_band_centre_mhz',
								  'sd_band_width_mhz')}
	sigma_t0 = width / GAUSSIAN_FWHM_FACTOR
	w_lo, w_hi = mg_width_low / 100, mg_width_high / 100
	rows = np.empty((n_shots, len(MICROSHOT_PARAM_KEYS)), dtype=float)
	for i in range(n_shots):
		t0_i = normal(t0, sigma_t0)
		A_i = _sample_amplitude(A, sd['sd_A'], amp_sampling, plot_multiple_frb)
		mg_width_i = width * np.random.uniform(w_lo, w_hi)
		spec_idx_i = normal(spec_idx, sd['sd_spec_idx'])
		tau_i = normal(tau, sd['sd_tau'])
		PA_i = normal(PA, sd['sd_PA'])
		DM_i = normal(DM, sd['sd_DM'])
		RM_i = normal(RM, sd['sd_RM'])
		lfrac_i, vfrac_i = _resolve_polarisation(normal(lfrac, sd['sd_lfrac']),
												 normal(vfrac, sd['sd_vfrac']))
		dPA_i = normal(dPA, sd['sd_dPA'])
		band_centre_i = normal(band_centre_mhz, sd['sd_band_centre_mhz'])
		band_width_i = normal(band_width_mhz, sd['sd_band_width_mhz'])
		rows[i] = [np.squeeze(v) for v in (t0_i, A_i, mg_width_i, spec_idx_i, tau_i, PA_i, DM_i, RM_i,
										   lfrac_i, vfrac_i, dPA_i, band_centre_i, band_width_i)]
	return {key: rows[:, j] for j, key in enumerate(MICROSHOT_PARAM_KEYS)}


def _shot_spectra(shots, freq_mhz, ref_freq_mhz, band_width_mhz):
	"""(n_freq, n_shots) spectral amplitude of each shot: power law times optional Gaussian band."""
	f = freq_mhz[:, None]
	amp = shots['A_i'][None, :] * (f / ref_freq_mhz) ** shots['spec_idx_i'][None, :]
	if band_width_mhz != 0.:
		centre = np.where(shots['band_centre_mhz_i'] != 0., shots['band_centre_mhz_i'], np.median(freq_mhz))
		bw_sigma = shots['band_width_mhz_i'] / GAUSSIAN_FWHM_FACTOR
		has_band = bw_sigma > 0
		if np.any(has_band):
			with np.errstate(divide='ignore', invalid='ignore'):
				band = gaussian_model(f, 1.0, centre[None, :], bw_sigma[None, :])
			amp = np.where(has_band[None, :], amp * band, amp)
	return amp


def _synthesise_microshots(shots, freq_mhz, time_ms, time_res_ms, ref_freq_mhz, RM_mean,
						   band_width_mhz, tau, sd_tau, sc_idx, sc_screen, sc_drm_dt):
	"""
	Sum the microshots of one component into a (4, n_freq, n_time) Stokes dynamic spectrum.

	Each shot is separable in frequency and time apart from its Faraday angle, so the sum over
	shots is computed as a few (n_freq x n_shots) @ (n_shots x n_time) matrix products. Shots
	that are dispersed or individually scattered are not separable and use the per-shot path.
	"""
	tau_eff = np.maximum(shots['tau_i'] if sd_tau > 0 else np.full_like(shots['tau_i'], float(tau)), 0.0)
	if np.any(shots['DM_i'] != 0) or (sd_tau > 0 and np.any(tau_eff > 0)):
		return _synthesise_microshots_per_shot(shots, tau_eff, freq_mhz, time_ms, time_res_ms,
											   ref_freq_mhz, RM_mean, band_width_mhz, sd_tau,
											   sc_idx, sc_screen, sc_drm_dt)

	nf, nt = freq_mhz.size, time_ms.size
	out = np.zeros((4, nf, nt), dtype=float)
	n_shots = shots['t0_i'].size
	if n_shots == 0:
		return out

	amp = _shot_spectra(shots, freq_mhz, ref_freq_mhz, band_width_mhz)  # (nf, n)
	# Faraday angle per (channel, shot): each shot's own RM about lambda = 0 (the spread gives Burn-type dispersion)
	lambda_sq = (speed_of_light_cgs * 1.0e-8 / freq_mhz) ** 2
	phi = lambda_sq[:, None] * shots['RM_i'][None, :]   # Faraday angle RM_i lambda^2 (PA_i is the PA at lambda = 0)
	amp_c, amp_s = amp * np.cos(2 * phi), amp * np.sin(2 * phi)

	chunk = max(1, _SYNTH_CHUNK_ELEMENTS // max(nt, 1))
	for lo in range(0, n_shots, chunk):
		sl = slice(lo, lo + chunk)
		t_rel = time_ms[None, :] - shots['t0_i'][sl, None]
		sigma = (shots['mg_width_i'][sl] / GAUSSIAN_FWHM_FACTOR)[:, None]
		g = np.exp(-(t_rel ** 2) / (2 * sigma ** 2))                     # (n, nt) unit-peak profile
		chi = np.deg2rad(shots['PA_i'][sl, None] + t_rel * shots['dPA_i'][sl, None])
		lg = shots['lfrac_i'][sl, None] * g
		lg_c, lg_s = lg * np.cos(2 * chi), lg * np.sin(2 * chi)
		out[0] += amp[:, sl] @ g
		out[1] += amp_c[:, sl] @ lg_c - amp_s[:, sl] @ lg_s
		out[2] += amp_c[:, sl] @ lg_s + amp_s[:, sl] @ lg_c
		out[3] += amp[:, sl] @ (shots['vfrac_i'][sl, None] * g)
	return out


def _synthesise_microshots_per_shot(shots, tau_eff, freq_mhz, time_ms, time_res_ms, ref_freq_mhz,
									RM_mean, band_width_mhz, sd_tau, sc_idx, sc_screen, sc_drm_dt):
	"""Per-shot synthesis for dispersed and/or individually scattered microshots."""
	out = np.zeros((4, freq_mhz.size, time_ms.size), dtype=float)
	amp_all = _shot_spectra(shots, freq_mhz, ref_freq_mhz, band_width_mhz)
	lambda_sq = (speed_of_light_cgs * 1.0e-8 / freq_mhz[:, None]) ** 2
	for i in range(shots['t0_i'].size):
		t0_i, DM_i = shots['t0_i'][i], shots['DM_i'][i]
		base_gauss = gaussian_model(time_ms, 1.0, t0_i, shots['mg_width_i'][i] / GAUSSIAN_FWHM_FACTOR)
		I_ft = amp_all[:, i, None] * base_gauss[None, :]
		if DM_i != 0:
			shifts = np.round(_calculate_dispersion_delay(DM_i, freq_mhz, ref_freq_mhz) / time_res_ms).astype(int)
			I_ft = _roll_rows(I_ft, shifts)

		pol_angle_arr = shots['PA_i'][i] + (time_ms - t0_i) * shots['dPA_i'][i]
		faraday_angles = np.deg2rad(pol_angle_arr)[None, :] + shots['RM_i'][i] * lambda_sq

		lfrac_i = shots['lfrac_i'][i]
		shot = np.stack([I_ft,
						 I_ft * lfrac_i * np.cos(2 * faraday_angles),
						 I_ft * lfrac_i * np.sin(2 * faraday_angles),
						 I_ft * shots['vfrac_i'][i]], axis=0)
		if tau_eff[i] > 0 and sd_tau > 0:
			tau_cms = tau_eff[i] * (freq_mhz / ref_freq_mhz) ** sc_idx
			shot = scatter_dspec(shot, time_res_ms, tau_cms, screen=sc_screen,
								 drm_dt=sc_drm_dt, freq_mhz=freq_mhz)
		out += shot
	return out


def _positive_finite(value):
	"""True if value converts to a finite float above zero."""
	try:
		return value is not None and np.isfinite(float(value)) and float(value) > 0
	except (TypeError, ValueError):
		return False


def _apply_sweep_value(gdict, sd_dict, sweep_mode, xname, variation_parameter):
	"""
	Set the swept parameter in place: its micro standard deviation (sweep_mode 'sd') or its
	component mean (sweep_mode 'mean'). Nothing happens without a sweep value or with mode 'none'.
	"""
	if variation_parameter is None or xname is None or sweep_mode == "none":
		return
	if sweep_mode == "sd":
		var_key = f"sd_{xname}"
		if var_key not in sd_dict:
			raise ValueError(f"Variance key '{var_key}' not found for standard deviation sweep.\n",
							 f"Ensure {xname} exists in gparams.toml and can be varied.")
		arr = np.array(sd_dict[var_key], copy=True)
		if arr.ndim == 0:
			arr = np.array([arr], dtype=float)
		arr[:] = float(variation_parameter)   # every component (like a mean sweep)
		sd_dict[var_key] = arr
	elif sweep_mode == "mean":
		if xname not in gdict:
			raise ValueError(f"Base parameter '{xname}' not found in gdict for mean sweep.\n",
							 f"Ensure {xname} exists in gparams.toml.")
		base = np.array(gdict[xname], copy=True)
		if base.ndim == 0:
			gdict[xname] = float(variation_parameter)
		else:
			gdict[xname] = np.full_like(base, float(variation_parameter), dtype=float)


def _apply_legacy_propagation(comp_dsps, tau, sd_tau, RM_global, RM_order, freq_mhz, time_res_ms,
							  ref_freq_mhz, sc_idx, sc_screen, sc_drm_dt, plot_multiple_frb, RM_sigma=0.0):
	"""
	Without a propagation chain: global RM applied before scattering ('pre'), then each component
	scattered with its own tau (only when the microshots are not individually scattered). Modifies
	the list of component dspecs in place.
	"""
	if RM_global != 0.0 and RM_order == "pre":
		for g_b in range(len(comp_dsps)):
			comp_dsps[g_b] = rm_correct_dspec(comp_dsps[g_b], freq_mhz, -RM_global, ref_freq_mhz=ref_freq_mhz)
		if not plot_multiple_frb:
			logging.info("Applied global RM pre-scattering: RM=%.2f rad/m2 (ref=%.1f MHz)", RM_global, ref_freq_mhz)
	if RM_sigma > 0.0 and RM_order == "pre":
		for g_b in range(len(comp_dsps)):
			comp_dsps[g_b] = faraday_dispersion_dspec(comp_dsps[g_b], freq_mhz, RM_sigma)
		if not plot_multiple_frb:
			logging.info("Applied external Faraday dispersion pre-scattering: sigma_RM=%.2f rad/m2", RM_sigma)

	for g_b, buf in enumerate(comp_dsps):
		# components whose microshots were scattered individually (sd_tau > 0) are skipped
		if _per_comp(sd_tau, g_b) == 0 and float(tau[g_b]) > 0:
			tau_cms = float(tau[g_b]) * (freq_mhz / ref_freq_mhz) ** sc_idx
			comp_dsps[g_b] = scatter_dspec(buf, time_res_ms, tau_cms, screen=sc_screen,
										   drm_dt=sc_drm_dt, freq_mhz=freq_mhz)
			if not plot_multiple_frb:
				logging.info("Applied component %d scattering with tau=%.2f ms at %.1f MHz (index=%.2f, screen=%s, dRM/dt_delay=%.3g rad/m2/ms)",
							 g_b, float(tau[g_b]), ref_freq_mhz, sc_idx, sc_screen, sc_drm_dt)


def _measure_and_derotate_rm(dspec, freq_mhz, time_ms, intrinsic_width_bins, buffer_frac,
							 ref_freq_mhz, derotate, plot_multiple_frb):
	"""Measure the RM by RM synthesis and, if derotate, remove it (sign chosen by the larger L/I)."""
	try:
		measured_rm, measured_rm_err = measure_rm(dspec, freq_mhz, time_ms, intrinsic_width_bins, buffer_frac)
		if not derotate:
			if not plot_multiple_frb:
				logging.info("Measured RM = %.2f ± %.2f rad/m2; derotation disabled by config, leaving dspec unchanged.",
							 measured_rm, measured_rm_err)
		elif np.isfinite(measured_rm) and np.abs(measured_rm) > 0.0:
			dspec, chosen_sign, Lbest = derotate_measured_rm(dspec, freq_mhz, measured_rm, ref_freq_mhz)
			if not plot_multiple_frb:
				logging.info("Measured RM = %.2f ± %.2f rad/m2; applied derotation (ref=%.1f MHz, sign=%s); L/I=%.3f",
							 measured_rm, measured_rm_err, ref_freq_mhz, chosen_sign, Lbest)
		else:
			logging.info("Measured RM not significant; skipping RM correction")
	except Exception as e:
		logging.warning("RM measurement in psn_dspec failed (%s). Proceeding without RM correction.", str(e))
	return dspec


def _expected_pa_variances(A, width, tau, sd_PA, N_tot, mg_width_low, mg_width_high, time_ms, time_res_ms,
						   plot_multiple_frb, N=None, t0=None, spec_idx=None, sd_A=0.0, amp_sampling=None,
						   sc_idx=-4.0, sc_screen="thin", freq_mhz=None, ref_freq_mhz=1000.0):
	"""(detailed, basic) analytic expectations of the PA variance in deg^2, printed for single runs."""
	A, width, tau = (np.atleast_1d(np.asarray(x, dtype=float)) for x in (A, width, tau))
	ncomp = A.size
	per = lambda x, default: np.broadcast_to(np.atleast_1d(np.asarray(default if x is None else x, dtype=float)), (ncomp,))
	N_c = per(N, float(N_tot) / ncomp)
	t0_c = per(t0, float(np.median(time_ms)))
	lo_c = per(mg_width_low, 5.0) / 100.0
	hi_c = per(mg_width_high, 20.0) / 100.0
	si_c = per(spec_idx, 0.0)
	comps = [(N_c[g], t0_c[g], width[g], lo_c[g], hi_c[g], tau[g], si_c[g], A[g], _per_comp(sd_A, g))
			 for g in range(ncomp)]
	exp_V_PA_deg2, _ = _expected_pa_variance(
		float(np.atleast_1d(sd_PA)[0]), comps, time_ms, sc_idx=sc_idx, sc_screen=sc_screen, freq_mhz=freq_mhz,
		ref_freq_mhz=ref_freq_mhz, amp_sampling=amp_sampling,
	)
	exp_V_PA_deg2_basic = _expected_pa_variance_basic(
		width=float(np.nanmean(width)),
		mg_width_low=float(np.nanmean(mg_width_low)),
		mg_width_high=float(np.nanmean(mg_width_high)),
		tau=float(tau) if np.ndim(tau) == 0 else float(tau[0]),
		sigma_deg=float(np.atleast_1d(sd_PA)[0]),
		N=N_tot,
		time_res_ms=time_res_ms
	)
	if not plot_multiple_frb:
		print(f"tau={tau[0]:.2f}:"
			  f"Expected PA variance (detailed)={exp_V_PA_deg2:.2f}, "
			  f"Expected PA variance (basic)={exp_V_PA_deg2_basic:.2f}")
	return exp_V_PA_deg2, exp_V_PA_deg2_basic


def _swept_params(gdict, sd_dict, sweep_mode, xname, variation_parameter):
	"""
	Copies of gdict and sd_dict with the sweep value applied (see _apply_sweep_value). A mean
	sweep also zeroes the swept parameter's micro standard deviation, so only the mean changes.
	"""
	gdict = {
		k: (copy.deepcopy(v) if isinstance(v, (dict, list, tuple)) else np.array(v, copy=True))
		for k, v in gdict.items()
	}
	sd_dict = {k: np.array(v, dtype=float, copy=True) for k, v in sd_dict.items()}
	_apply_sweep_value(gdict, sd_dict, sweep_mode, xname, variation_parameter)
	if sweep_mode == "mean":
		sd_dict = _disable_micro_variance_for_swept_base(sd_dict, xname)
	return gdict, sd_dict


def _expected_from_params(gdict, sd_dict, time_ms, time_res_ms, print_result=False, freq_mhz=None,
						  ref_freq_mhz=1000.0, prop_dict=None):
	"""{'exp_var_PA', 'exp_var_PA_basic'} (deg^2) for these parameters; None when sd_PA = 0 or N <= 1."""
	prop_dict = prop_dict or {}
	sd_PA = sd_dict['sd_PA']
	N_tot = int(np.nansum(gdict['N']))
	if not (np.all(sd_PA > 0) and N_tot > 1):
		return {'exp_var_PA': None, 'exp_var_PA_basic': None}
	exp_detailed, exp_basic = _expected_pa_variances(
		gdict['A'], gdict['width'], gdict['tau'], sd_PA, N_tot, gdict['mg_width_low'], gdict['mg_width_high'],
		time_ms, time_res_ms, plot_multiple_frb=not print_result,
		N=gdict['N'], t0=gdict['t0'], spec_idx=gdict['spec_idx'],
		sd_A=sd_dict['sd_A'], amp_sampling=gdict.get('amp_sampling'),
		sc_idx=float(prop_dict.get('scattering_index', -4.0)), sc_screen=str(prop_dict.get('scattering_screen', 'thin')),
		freq_mhz=freq_mhz, ref_freq_mhz=ref_freq_mhz)
	return {'exp_var_PA': exp_detailed, 'exp_var_PA_basic': exp_basic}


def expected_pa_variance_at(dspec_params, xname=None, variation_parameter=None):
	"""
	Analytic expected PA variance (deg^2) of a psn burst with dspec_params at one sweep value:
	{'exp_var_PA': detailed model, 'exp_var_PA_basic': basic model}, None where undefined.
	Deterministic, so a sweep needs it once per value rather than once per realisation.
	"""
	gdict, sd_dict = _swept_params(dspec_params.gdict, dspec_params.sd_dict, dspec_params.sweep_mode,
								   xname, variation_parameter)
	return _expected_from_params(gdict, sd_dict, dspec_params.time_ms, dspec_params.time_res_ms,
								 freq_mhz=dspec_params.freq_mhz, ref_freq_mhz=dspec_params.ref_freq_mhz,
								 prop_dict=dspec_params.prop_dict)


def psn_dspec(
	dspec_params,
	plot_multiple_frb,
	variation_parameter=None,
	xname=None,
	target_snr=None,
	baseline_correct: bool = True,
	target_snr_mode: str = "analytic",  # NEW: 'analytic' | 'iter' | 'scale_intensity'
	diagnostics: bool = False,
	realise_efield: bool = False,  # if True, draw stochastic E-fields from the mean Stokes dspec
):
	"""
	Generate dynamic spectrum from microshots (polarised shot noise) with optional parameter sweeping.

	Sweep modes:
	  none      : Do not modify means or variances based on sweep values.
	  mean      : (Case 1) Replace the mean of the swept parameter with each sweep value
				  and force its micro variance to zero.
	  variance  : (Case 2) Keep mean fixed; set the micro variance (std dev) to the sweep value.
	"""

	gdict        = dspec_params.gdict
	sd_dict      = dspec_params.sd_dict
	scint_dict   = dspec_params.scint_dict
	prop_dict	 = dspec_params.prop_dict
	freq_mhz     = dspec_params.freq_mhz
	time_ms      = dspec_params.time_ms
	time_res_ms  = dspec_params.time_res_ms
	seed         = dspec_params.seed
	sefd         = dspec_params.sefd
	ref_freq_mhz = dspec_params.ref_freq_mhz
	buffer_frac  = dspec_params.buffer_frac
	sweep_mode   = dspec_params.sweep_mode

	seed = _init_seed(seed, plot_multiple_frb)

	gdict, sd_dict = _swept_params(gdict, sd_dict, sweep_mode, xname, variation_parameter)

	t0              = gdict['t0']
	width       	= gdict['width']
	A               = gdict['A']
	spec_idx        = gdict['spec_idx']
	tau 	   		= gdict['tau']
	PA              = gdict['PA']
	DM              = gdict['DM']
	RM              = gdict['RM']
	lfrac           = gdict['lfrac']
	vfrac           = gdict['vfrac']
	dPA             = gdict['dPA']
	band_centre_mhz = gdict['band_centre_mhz']
	band_width_mhz  = gdict['band_width_mhz']
	N		    	= gdict['N']
	mg_width_low    = gdict['mg_width_low']
	mg_width_high   = gdict['mg_width_high']

	sd_tau             = sd_dict['sd_tau']
	sd_rm              = sd_dict['sd_RM']
	amp_sampling        = gdict.get('amp_sampling', {'dist': 'normal'})
	pa_swing            = gdict.get('pa_swing', {'enable': False})
	
	sc_idx = prop_dict['scattering_index']
	sc_screen = prop_dict['scattering_screen']
	sc_drm_dt = float(prop_dict.get('scattering_drm_dt', 0.0) or 0.0)
			
	dspec = np.zeros((4, freq_mhz.shape[0], time_ms.shape[0]), dtype=float)
	all_params = {key: [] for key in MICROSHOT_PARAM_KEYS}

	comp_dsps = []
	for g in range(len(t0)):
		shots = _draw_microshots(
			int(N[g]), t0[g], width[g], A[g], mg_width_low[g], mg_width_high[g], spec_idx[g], tau[g],
			PA[g], DM[g], RM[g], lfrac[g], vfrac[g], dPA[g], band_centre_mhz[g], band_width_mhz[g],
			sd_dict, amp_sampling, plot_multiple_frb, g=g,
		)
		for key in MICROSHOT_PARAM_KEYS:
			all_params[key].extend(shots[key].tolist())
		comp_dsps.append(_synthesise_microshots(
			shots, freq_mhz, time_ms, time_res_ms, ref_freq_mhz, RM[g], band_width_mhz[g],
			tau[g], _per_comp(sd_tau, g), sc_idx, sc_screen, sc_drm_dt,
		))

	if isinstance(pa_swing, dict) and bool(pa_swing.get('enable', False)):
		for g_b in range(len(comp_dsps)):
			comp_dsps[g_b] = _apply_rvm_swing_to_dspec(comp_dsps[g_b], time_ms, pa_swing)
		if not plot_multiple_frb:
			logging.info(
				"Applied RVM-like PA swing: enable=%s alpha=%.2f beta=%.2f period=%.2f ms",
				pa_swing.get('enable', False),
				float(pa_swing.get('alpha_deg', 0.0)),
				float(pa_swing.get('beta_deg', 0.0)),
				float(pa_swing.get('period_ms', 0.0)),
			)

	RM_global = prop_dict['RM']
	RM_order = prop_dict['order']
	RM_sigma = float(prop_dict.get('RM_sigma', 0.0) or 0.0)
	chain_steps = prop_dict.get('chain')  # ordered screen chain; None => legacy scattering/RM
	derotate = bool(prop_dict.get('derotate', True))  # global auto-detect + derotation switch

	# When a chain is configured it takes precedence over the legacy
	# scattering/rm sections: all screens are applied in the chain order below.
	if chain_steps is None:
		_apply_legacy_propagation(comp_dsps, tau, sd_tau, RM_global, RM_order, freq_mhz, time_res_ms,
								  ref_freq_mhz, sc_idx, sc_screen, sc_drm_dt, plot_multiple_frb, RM_sigma=RM_sigma)

	for buf in comp_dsps:
		dspec += buf
	if chain_steps is None:
		# ADD GLOBAL RM POST-SCATTERING (if specified)
		if RM_global != 0.0 and RM_order == "post":
			dspec = rm_correct_dspec(dspec, freq_mhz, -RM_global, ref_freq_mhz=ref_freq_mhz)
			if not plot_multiple_frb:
				logging.info("Applied global RM post-scattering: RM=%.2f rad/m2 (ref=%.1f MHz)", RM_global, ref_freq_mhz)
		if RM_sigma > 0.0 and RM_order == "post":
			dspec = faraday_dispersion_dspec(dspec, freq_mhz, RM_sigma)
			if not plot_multiple_frb:
				logging.info("Applied external Faraday dispersion post-scattering: sigma_RM=%.2f rad/m2", RM_sigma)
	else:
		# Test mode: apply the ordered chain of scattering/RM screens to the sum.
		dspec = apply_chain(dspec, chain_steps, freq_mhz, time_res_ms, ref_freq_mhz)
		if not plot_multiple_frb:
			_log_chain(chain_steps, ref_freq_mhz)

	if scint_dict is not None:
		scint_enabled = bool(scint_dict.get("enable", True))
		has_scint_params = (scint_dict.get("t_s") is not None) and (scint_dict.get("nu_s") is not None)
		if scint_enabled and has_scint_params:
			apply_scintillation(dspec, freq_mhz, time_ms, scint_dict, ref_freq_mhz, plot_multiple_frb=plot_multiple_frb)

	if realise_efield:
		# Single draw after all microshots (keeps the RNG stream identical to psn up to here)
		# Independent complex-field samples per pixel: channel width x time resolution (Nyquist = 1)
		nsamp = abs(freq_mhz[1] - freq_mhz[0]) * 1e6 * time_res_ms * 1e-3
		if nsamp < 1 and not plot_multiple_frb:
			logging.warning("efield: dnu*dt = %.3g < 1 (oversampled); self-noise correlation not modelled", nsamp)
		dspec = np.stack(efield_from_mean_stokes(dspec[0], dspec[1], dspec[2], dspec[3], nsamp=nsamp), axis=0)

	intrinsic_width_bins = gdict["width"][0] / time_res_ms
	if diagnostics and not plot_multiple_frb:
		stokes_consistency_diagnostics(dspec, buffer_frac, intrinsic_width_bins, label="pre-noise",
									 plot_multiple_frb=plot_multiple_frb, snr_min=5.0)

	V_params = {}
	for key, values in all_params.items():
		arr = np.asarray(values, dtype=float)
		var = float(np.nanvar(arr)) if arr.size else np.nan
		V_params[f"meas_var_{key}"] = var

	# Apply target-SNR scaling only when a positive target is explicitly provided.
	if _positive_finite(target_snr):
		sefd = scale_dspec_to_target_snr(target_snr_mode, float(target_snr), dspec_params, dspec, freq_mhz,
										 time_res_ms, buffer_frac, sefd, plot_multiple_frb, time_ms)

	if sefd > 0:
		dspec, _, snr = add_noise(dspec_params,
			dspec, sefd,
			(freq_mhz[1] - freq_mhz[0]) * 1e6,
			time_res_ms / 1000.0,
			plot_multiple_frb, buffer_frac=buffer_frac, n_pol=2
		)
		if diagnostics and not plot_multiple_frb:
			stokes_consistency_diagnostics(dspec, buffer_frac, intrinsic_width_bins, label="post-noise",
									 plot_multiple_frb=plot_multiple_frb, snr_min=5.0)
	else:
		snr = None
	

	if np.any(np.asarray(RM, dtype=float) != 0.0) or np.any(np.asarray(sd_rm, dtype=float) != 0.0)  or RM_global != 0.0:
		dspec = _measure_and_derotate_rm(dspec, freq_mhz, time_ms, intrinsic_width_bins, buffer_frac,
										 ref_freq_mhz, derotate, plot_multiple_frb)

	# Off-pulse baseline correction (per Stokes, per frequency channel)
	if baseline_correct is not None:
		try:
			dspec = correct_baseline(dspec, intrinsic_width_bins, buffer_frac, baseline_correct, plot_multiple_frb, dspec_params)

		except Exception as e:
			logging.warning("Baseline correction failed; continuing without it (%s).", str(e))



	# The analytic PA variance depends only on the parameters, not the draw: single runs print it
	# here; sweeps compute it once per sweep value (expected_pa_variance_at) instead.
	exp_vars = {'exp_var_PA': None, 'exp_var_PA_basic': None}
	if diagnostics and not plot_multiple_frb:
		exp_vars = _expected_from_params(gdict, sd_dict, time_ms, time_res_ms, print_result=True,
										 freq_mhz=freq_mhz, ref_freq_mhz=ref_freq_mhz, prop_dict=prop_dict)

	segments = compute_segments(dspec, freq_mhz, time_ms, dspec_params, buffer_frac, skip_rm=True)
	return dspec, snr, V_params, exp_vars, segments


def efield_dspec(dspec_params, plot_multiple_frb, **kwargs):
	"""
	E-field emission model: ``psn_dspec`` mean Stokes dynamic spectrum, realised once
	as stochastic complex fields (see ``fires.core.efield``) before noise/S/N scaling.
	Microshot draws, dispersion, scattering, RM and scintillation act on the mean
	state exactly as in ``psn_dspec``, so the same seed gives the same population.
	"""
	return psn_dspec(dspec_params, plot_multiple_frb, realise_efield=True, **kwargs)



def fold_dspec(
	dspec_params,
	variation_parameter=None,
	xname=None,
	target_snr=None,
	baseline_correct: bool = True,
	target_snr_mode: str = "analytic",
	diagnostics: bool = False,
	fold_params: dict | None = None,
):
	from tqdm import tqdm

	nfold = int(fold_params.get("nfold", 10)) if fold_params else 10
	base_seed = dspec_params.seed

	if not hasattr(fold_dspec, "_fold_logged"):
		logging.info("FOLD mode enabled: stacking %d independent PSN realisations", nfold)
		fold_dspec._fold_logged = True

	folded = None
	all_snrs = []
	fold_V_params = []
	last_exp_vars = {}

	for i in tqdm(range(nfold), desc="Folding", unit="fold", leave=False):
		current_seed = (base_seed * nfold + i) if base_seed is not None else None
		local_params = dspec_params._replace(seed=current_seed)

		dspec, snr, V_params, exp_vars, _ = psn_dspec(
			dspec_params=local_params,
			variation_parameter=variation_parameter,
			xname=xname,
			plot_multiple_frb=True,
			target_snr=target_snr,
			baseline_correct=baseline_correct,
			target_snr_mode=target_snr_mode,
			diagnostics=False,
		)

		if folded is None:
			folded = np.zeros_like(dspec)

		folded += dspec
		all_snrs.append(snr)
		fold_V_params.append(V_params)
		last_exp_vars = exp_vars

	folded /= nfold
	# The folded burst holds the microshots of every fold, so report each microshot-parameter
	# variance as its mean over the folds (each fold draws the same number of shots).
	V_params = {key: float(np.nanmean([vp.get(key, np.nan) for vp in fold_V_params]))
				for key in fold_V_params[0]} if fold_V_params else {}

	snr_mean = float(np.nanmean([s for s in all_snrs if s is not None])) if any(s is not None for s in all_snrs) else None

	segments = compute_segments(folded, dspec_params.freq_mhz, dspec_params.time_ms, dspec_params, dspec_params.buffer_frac, skip_rm=True)

	return folded, snr_mean, V_params, last_exp_vars, segments

