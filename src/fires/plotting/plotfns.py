# -----------------------------------------------------------------------------
# plotfns.py
# FIRES: The Fast, Intense Radio Emission Simulator
#
# This module provides plotting functions for visualizing FRB simulation results,
# including Stokes parameter profiles, dynamic spectra, polarisation angle,
# and derived quantities as a function of simulation parameters.
#
# Author: JB
# Date: 2025-05-20
# -----------------------------------------------------------------------------

#	--------------------------	Import modules	---------------------------

import logging
import os

import matplotlib.colors as mpl_colors
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

from fires.core.basicfns import (on_off_pulse_masks_from_profile,
                                 pa_variance_deg2, print_global_stats,
                                 wrap_pa_deg)
from fires.plotting.plot_helper import (draw_plot_text, get_plot_param,
                                        get_pub_col, pub_figsize,
                                        pub_grid_figsize, savefig)
from fires.utils.utils import normalise_phase_window

logger = logging.getLogger(__name__)
#	----------------------------------------------------------------------------------------------------------

def _dynamic_spectrum_norm(dspec, plot_config, fixed_limits=True,
							noise_spec=None, stokes_index=0):
	"""
	Build a dynamic-spectrum Matplotlib normalization from plotparams.

	Supported scales are:
	- linear: fixed or percentile limits
	- asinh: preserves faint structure while retaining strong components
	- log: logarithmic positive-valued scaling
	"""
	general = plot_config.get('general', {}) if plot_config else {}
	scale = str(general.get('dspec_scale', 'linear')).lower()
	lower_pct = general.get('dspec_lower_percentile', None)
	upper_pct = general.get('dspec_upper_percentile', 99)

	finite = np.asarray(dspec)[np.isfinite(dspec)]

	config_vmin = general.get('dspec_vmin', None) if fixed_limits else None
	config_vmax = general.get('dspec_vmax', None) if fixed_limits else None

	# Lower limit: dspec_vmin, else the dspec_lower_percentile of the data, else 0 (the default)
	vmin = float(np.nanpercentile(finite, lower_pct)) if (lower_pct is not None and finite.size) else 0.0
	if config_vmin is not None:
		vmin = float(config_vmin)
	vmax = np.nanpercentile(finite, upper_pct) if finite.size else 1.0
	if config_vmax is not None:
		vmax = float(config_vmax)

	if vmax <= vmin:
		vmax = vmin + 1.0

	if scale == 'asinh':
		sigma_off = None
		if noise_spec is not None:
			noise_spec = np.asarray(noise_spec)
			if noise_spec.ndim == 2 and stokes_index < noise_spec.shape[0]:
				per_channel = noise_spec[stokes_index]
				per_channel = per_channel[np.isfinite(per_channel)]
				if per_channel.size:
					sigma_off = float(np.nanmedian(per_channel))
		if sigma_off is not None and np.isfinite(sigma_off):
			vmin = max(vmin, 0.7 * sigma_off)

		span = vmax - vmin
		linear_width = general.get('dspec_linear_width', None)
		if linear_width is None:
			linear_width = span / 100.0
		linear_width = max(float(linear_width), span * 1e-6)

		norm = mpl_colors.AsinhNorm(
		    vmin=vmin,
		    vmax=vmax,
		    linear_width=linear_width,
		)

		return norm

	if scale == 'log':
		positive = finite[finite > 0]
		log_vmin = max(float(vmin), float(np.nanmin(positive)) if positive.size else np.finfo(float).eps)
		return mpl_colors.LogNorm(vmin=log_vmin, vmax=vmax)
	return mpl_colors.Normalize(vmin=vmin, vmax=vmax)


def plot_stokes(fname, outdir, dspec, iquvt, fmhzarr, tmsarr, save, figsize,
				show_plots, extension, dspec_params=None, plot_config=None,
				display_text=None, t_scrunch=1, f_scrunch=1, noise_spec=None):
	"""Plot I, Q, U, and V dynamic spectra in a 2x2 grid."""
	if figsize is None:
		figsize = pub_grid_figsize(2, ncol=get_pub_col())

	fig, axs = plt.subplots(2, 2, sharex=True, sharey=True, figsize=figsize,
							gridspec_kw={"hspace": 0.08, "wspace": 0.08})
	labels = ("I", "Q", "U", "V")
	hide_y_axes = bool(get_plot_param(plot_config, 'general', 'hide_y_axes', False))

	for index, (ax, label) in enumerate(zip(axs.ravel(), labels)):
		if dspec[index].size:
			cmap = "plasma" if index == 0 else "seismic"
			norm = _dynamic_spectrum_norm(
				dspec[index], plot_config, noise_spec=noise_spec,
				stokes_index=index,
			)
			ax.imshow(dspec[index], aspect='auto', interpolation='none', origin='lower',
					  cmap=cmap, norm=norm,
					  extent=[tmsarr[0], tmsarr[-1], fmhzarr[0], fmhzarr[-1]])
		ax.text(0.97, 0.92, label, transform=ax.transAxes, ha='right', va='top',
				fontsize=10, fontweight='bold')
		ax.tick_params(axis='both', direction='in')
		ax.grid(False)
		draw_plot_text(ax, display_text, 'general', plot_config)
		ax.set_xlim(tmsarr[0], tmsarr[-1])
		ax.set_ylim(fmhzarr[0], fmhzarr[-1])
		ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4, prune='both'))
		ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=5, prune='both'))

	for ax in axs[1, :]:
		ax.set_xlabel("Time [ms]")
	for ax in axs[:, 0]:
		ax.set_ylabel("Freq. [MHz]")
	if hide_y_axes:
		for ax in axs.ravel():
			ax.tick_params(axis='y', labelcolor='white')
			ax.yaxis.label.set_color('white')

	fig.tight_layout()
	_show_and_save(fig, show_plots, save, os.path.join(outdir, fname + "_stokes." + extension))


def plot_qu(dspec, dspec_params, plot_config, freq_mhz, time_ms, save, fname, outdir,
			tsdata, figsize, tau, show_plots, extension, legend, buffer_frac,
			show_onpulse, show_offpulse, segments=None, display_text=None,
			show_spectrum=True, t_scrunch=1, f_scrunch=1):
	"""Plot Stokes Q above U using the LV/LVPA dynamic-spectrum layout."""
	if figsize is None:
		figsize = pub_grid_figsize(2, ncol=get_pub_col())

	fig, axs = plt.subplots(
		nrows=2, ncols=1, sharex=True,
		height_ratios=[1, 1], figsize=figsize,
		gridspec_kw={"hspace": 0.0},
	)
	fig.set_constrained_layout(False)
	fig.subplots_adjust(hspace=0.0, right=0.92, top=0.98, bottom=0.08)
	hide_y_axes = bool(get_plot_param(plot_config, 'general', 'hide_y_axes', False))

	# By default show Q/L and U/L, which removes scintillation and intensity structure so that
	# changes in PA (sign or ratio of Q and U) are visible. Pixels with L below snr_min times the
	# per-channel noise are masked. Set [qu] normalise = false in the plot config for raw Q and U.
	normalise = bool(get_plot_param(plot_config, 'qu', 'normalise', True))
	cmap = plt.get_cmap("seismic").copy()
	cmap.set_bad(color="0.85")
	if normalise:
		Qd, Ud = np.asarray(dspec[1], float), np.asarray(dspec[2], float)
		L = np.hypot(Qd, Ud)
		def _mad(x):
			return 1.4826 * np.nanmedian(np.abs(x - np.nanmedian(x, axis=1, keepdims=True)), axis=1)
		sig = np.sqrt(0.5 * (_mad(Qd) ** 2 + _mad(Ud) ** 2))
		snr_min = float(get_plot_param(plot_config, 'qu', 'snr_min', 3.0))
		bad = ~(L > snr_min * sig[:, None])
		with np.errstate(invalid='ignore', divide='ignore'):
			planes = {1: np.where(bad, np.nan, Qd / L), 2: np.where(bad, np.nan, Ud / L)}
		vmin, vmax = -1.0, 1.0
		labels = (r"$Q/L$", r"$U/L$")
	else:
		planes = {1: dspec[1], 2: dspec[2]}
		qu_values = np.concatenate((np.ravel(dspec[1]), np.ravel(dspec[2])))
		qu_values = qu_values[np.isfinite(qu_values)]
		vmax = float(np.nanmax(np.abs(qu_values))) if qu_values.size else 1.0
		vmin = -vmax
		labels = ("Q", "U")
	for ax, stokes_index, label in zip(axs, (1, 2), labels):
		if not np.isfinite(vmin) or not np.isfinite(vmax):
			vmin, vmax = None, None
		im = ax.imshow(planes[stokes_index], aspect='auto', interpolation='none', origin='lower',
					   cmap=cmap, vmin=vmin, vmax=vmax,
					   extent=[time_ms[0], time_ms[-1], freq_mhz[0], freq_mhz[-1]])
		ax.set_xlim(time_ms[0], time_ms[-1])
		ax.set_ylabel("Freq. [MHz]")
		ax.text(0.95, 0.92, label, transform=ax.transAxes, ha='right', va='top',
				fontsize=14, fontweight='bold', color='k')
		ax.tick_params(axis='both', direction='in')
		ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5, prune='both'))
		ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=5, prune='both'))
		ax.tick_params(axis='x', labelbottom=stokes_index == 2)
		draw_plot_text(ax, display_text, 'general', plot_config)

	if fname == "FRB_250607_htr":
		# Mark the edges of the hand-picked components
		for (lo, hi), colour, _ in _COMPONENT_WINDOWS[fname]:
			for raw_index in (lo, hi):
				index = _scrunched_index(raw_index, t_scrunch, time_ms.size)
				for ax in axs:
					ax.axvline(time_ms[index], color=colour, linestyle='--', linewidth=0.8, alpha=0.9, zorder=5)

	ax_dspec = axs[1]
	ax_dspec.set_xlabel("Time [ms]")
	if hide_y_axes:
		for ax in axs:
			ax.tick_params(axis='y', labelcolor='white')
			ax.yaxis.label.set_color('white')
	if legend:
		axs[0].legend(loc='upper right')

	bottom_pos = axs[1].get_position()
	top_pos = axs[0].get_position()
	cbar_ax = fig.add_axes([
		bottom_pos.x1 + 0.015,
		bottom_pos.y0,
		0.018,
		top_pos.y1 - bottom_pos.y0,
	])
	cbar = fig.colorbar(im, cax=cbar_ax)
	cbar.set_label("Normalised Stokes parameter" if normalise else r"Polarised Intensity [arb.]")

	_show_and_save(fig, show_plots, save, os.path.join(outdir, fname + f"_t_{tau[0]}" + "_QU." + extension))


#	----------------------------------------------------------------------------------------------------------

def plot_dpa(fname, outdir, noise_stokes, frbdat, tmsarr, ntp, save, figsize, show_plots, extension):
	"""
	Plot PA profile and dPA/dt.
	Inputs:
		- fname, outdir: Directory to save the plot
		- noise_stokes: Noise levels for each Stokes parameter
		- frbdat: FRB data object
		- tmsarr: Time array in ms
		- fsize: Figure size
		- ntp: Number of points for slope calculation
	"""
	logging.info("Calculating dpa slope from %d points \n" % (2 * ntp + 1))

	phits = frbdat.phits.copy()  # masked below; leave the caller's profile untouched
	ephits = frbdat.ephits.copy()
	iquvt = frbdat.iquvt

		
	dpadt = np.zeros(phits.shape, dtype=float)
	edpadt = np.zeros(phits.shape, dtype=float)	
	dpadt[:ntp] = np.nan
	edpadt[:ntp] = np.nan
	dpadt[-ntp:] = np.nan
	edpadt[-ntp:] = np.nan
	
	phits[iquvt[0] < 10.0 * noise_stokes[0]] = np.nan
	ephits[iquvt[0] < 10.0 * noise_stokes[0]] = np.nan
	
	for ti in range(ntp, len(phits) - ntp):
		phi3 = phits[ti - ntp:ti + ntp + 1]
		dphi3 = ephits[ti - ntp:ti + ntp + 1]
		tarr3 = tmsarr[ti - ntp:ti + ntp + 1]
		
		if np.count_nonzero(np.isfinite(phi3)) == (2 * ntp + 1):
			popt, pcov = np.polyfit(tarr3, phi3, deg=1, w=1.0 / dphi3, cov=True)
			perr = np.sqrt(np.diag(pcov))
			dpadt[ti] = popt[0]
			edpadt[ti] = perr[0]
		else:
			dpadt[ti] = np.nan
			edpadt[ti] = np.nan
	
	dpamax = np.nanargmax(dpadt)

	logging.info("Max (dPA/dt) = %.2f +/- %.2f deg/ms \n" % (dpadt[dpamax], edpadt[dpamax]))

	if figsize is None:
		figsize = pub_grid_figsize(2, ncol=get_pub_col())
	fig = plt.figure(figsize=(figsize[0], figsize[1]))
	ax = fig.add_axes([0.15, 0.48, 0.83, 0.50])
	ax.tick_params(axis="both", direction="in", bottom=True, right=True, top=True, left=True)
	ax2 = ax.twinx()	
	ax2.axhline(c='c', ls='--', lw=0.25)
	ax2.plot(tmsarr, frbdat.iquvt[0] / np.nanmax(frbdat.iquvt[0]), 'c-', lw=0.5)
	ax2.set_xlim([np.amin(tmsarr), np.amax(tmsarr)])
	ax2.set_ylim([-0.1, 1.1])
	ax2.set_yticks([])
	
	ax.errorbar(tmsarr, phits, ephits, fmt='b*', markersize=5, lw=0.5, capsize=2)
	
	ax.set_xlim([np.amin(tmsarr), np.amax(tmsarr)])
	ax.set_xticklabels([])
	ax.set_ylabel(r'PA (deg)')
	ax.yaxis.set_label_coords(-0.12, 0.5)	
	
	ax1 = fig.add_axes([0.15, 0.10, 0.83, 0.38])
	ax1.tick_params(axis="both", direction="in", bottom=True, right=True, top=True, left=True)
	
	ax1.errorbar(tmsarr, dpadt, edpadt, fmt='ro', markersize=3, lw=0.5, capsize=2)
	
	ax1.set_xlim([np.amin(tmsarr), np.amax(tmsarr)])
	ax1.set_xlabel(r'Time (ms)')
	ax1.set_ylabel(r'Rate (deg / ms)')
	ax1.yaxis.set_label_coords(-0.12, 0.5)
	
	_show_and_save(fig, show_plots, save,os.path.join(outdir, fname + "_dpa." + extension))


#	----------------------------------------------------------------------------------------------------------

# Hand-picked emission components (raw time-bin windows, colour, label x-offset in ms) marked on
# the LV profile, and on the QU panels for FRB 250607, for specific bursts in the paper figures.
_COMPONENT_WINDOWS = {
	"FRB_190611_htr": (((56, 68), '#ffb000', 0.0), ((127, 147), '#785ef0', 0.0)),
	"FRB_210407_htr": (((151, 378), '#ffb000', 0.0), ((381, 623), '#785ef0', 0.0)),
	"FRB_250607_htr": (((321, 482), '#ffb000', 0.0), ((491, 880), '#785ef0', -0.15)),
}


def _scrunched_index(raw_index, t_scrunch, n_time):
	"""Time-bin index after scrunching by t_scrunch, clipped to [0, n_time - 1]."""
	return min(max(int(round(raw_index / t_scrunch)), 0), n_time - 1)


def _annotate_components(ax, fname, I, time_ms, t_scrunch):
	"""Shade and label (C_1, C_2, ...) the hand-picked component windows of a known burst."""
	windows = _COMPONENT_WINDOWS.get(fname)
	if windows is None:
		return
	for (lo, hi), colour, _ in windows:
		left_idx = _scrunched_index(lo, t_scrunch, time_ms.size)
		right_idx = _scrunched_index(hi, t_scrunch, time_ms.size)
		if left_idx < right_idx:
			ax.axvspan(time_ms[left_idx], time_ms[right_idx], color=colour, alpha=0.15, zorder=0)
	label_y = 0.82 * np.nanmax(I) if np.any(np.isfinite(I)) else 0
	for n, ((lo, _), _, dx) in enumerate(windows, start=1):
		ax.text(time_ms[min(int(round(lo / t_scrunch)), time_ms.size - 1)] + dx,
				label_y, rf'$C_{n}$', fontsize=10, fontweight='bold',
				color='black', ha='left', va='bottom', zorder=10)


def _log_window_stats(dspec_params, segments):
	"""Log V(psi), L/I and V/I for the requested phase window, and the global on/off-pulse stats."""
	phase_win = getattr(dspec_params, "phase_window", None)
	phase_key = normalise_phase_window(phase_win, "segments") if phase_win else "total"
	window = segments["phase"].get(phase_key, {})
	logging.info("Var(psi) [%s]: %.3f deg^2  | L/I=%.3f  V/I=%.3f", phase_key,
				 window.get("Vpsi", np.nan), window.get("Lfrac", np.nan), window.get("Vfrac", np.nan))
	print_global_stats(segments["global"], logger=True)


def _fwhm_bounds(I):
	"""(left, right) time bins where I first drops to half its peak on each side, or None."""
	if not np.any(np.isfinite(I)):
		logger.warning("Cannot estimate FWHM: I profile has no finite values.")
		return None
	peak_idx = int(np.nanargmax(I))
	peak_val = I[peak_idx]
	if not (np.isfinite(peak_val) and peak_val > 0):
		logger.warning("Cannot estimate FWHM: non-finite or non-positive I peak.")
		return None
	half_max = 0.5 * peak_val
	left_idx = peak_idx
	while left_idx > 0:
		if not np.isfinite(I[left_idx]) or I[left_idx] <= half_max:
			break
		left_idx -= 1
	right_idx = peak_idx
	while right_idx < (I.size - 1):
		if not np.isfinite(I[right_idx]) or I[right_idx] <= half_max:
			break
		right_idx += 1
	if left_idx < peak_idx and right_idx > peak_idx:
		return (left_idx, right_idx)
	return None


def _profile_figure(nrows, height_ratios, figsize, wide_right):
	"""Stacked profile + dynamic-spectrum figure; leaves room on the right for the spectrum panel."""
	if figsize is None:
		figsize = pub_grid_figsize(nrows, ncol=get_pub_col())
	fig, axs = plt.subplots(nrows=nrows, ncols=1, sharex=True, height_ratios=height_ratios,
							figsize=figsize, gridspec_kw={"hspace": 0.0})
	fig.set_constrained_layout(False)
	fig.subplots_adjust(hspace=0.0, right=0.86 if wide_right else 0.98, top=0.98, bottom=0.08)
	return fig, axs


def _plot_ilv(ax, time_ms, I, L, V):
	"""I, L and V profiles with a zero line."""
	ax.hlines(0, time_ms[0], time_ms[-1], color='Gray', lw=0.5)
	ax.plot(time_ms, I, markersize=1, label='I', color='Black', linewidth=0.8)
	ax.plot(time_ms, L, markersize=1, label='L', color='Red', linewidth=0.5, alpha=0.8)
	ax.plot(time_ms, V, markersize=1, label='V', color='Blue', linewidth=0.5, alpha=0.8)
	ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=3, prune='both'))
	ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=7, prune='both'))
	ax.tick_params(axis='x', labelbottom=False)
	ax.grid(True, which='major', axis='both', alpha=0.25, linewidth=0.5)


def _shade_on_off(ax, I, time_ms, dspec_params, buffer_frac, show_onpulse, show_offpulse):
	"""Highlight the on-pulse window and/or the off-pulse bins."""
	if not (show_onpulse or show_offpulse):
		return
	init_width = dspec_params.gdict["width"][0] / dspec_params.time_res_ms
	_, off_mask, (left, right) = on_off_pulse_masks_from_profile(I, init_width, frac=0.95, buffer_frac=buffer_frac)
	if show_onpulse:
		ax.axvspan(time_ms[left], time_ms[right], color='lightblue', alpha=0.35, zorder=0)
	if show_offpulse:
		ax.fill_between(time_ms, 0, 1, where=off_mask, color='lightcoral', alpha=0.15,
						transform=ax.get_xaxis_transform(), zorder=0, label='Off-pulse')


def _plot_dspec_panel(ax, dspec_I, time_ms, freq_mhz, cmap, plot_config, noise_spec):
	"""Stokes I dynamic spectrum with white in-ticks and readable labels."""
	ax.imshow(dspec_I, aspect='auto', interpolation='none', origin='lower', cmap=cmap,
			  norm=_dynamic_spectrum_norm(dspec_I, plot_config, noise_spec=noise_spec),
			  extent=[time_ms[0], time_ms[-1], freq_mhz[0], freq_mhz[-1]])
	ax.set_xlabel("Time [ms]")
	ax.set_ylabel("Freq. [MHz]")
	ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5, prune='both'))
	ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=5, prune='both'))
	ax.tick_params(axis='both', which='major', colors='white', labelcolor='black')
	ax.tick_params(axis='both', which='minor', colors='white')
	ax.tick_params(axis='x', labelbottom=True)


def _hide_y_labels(axs):
	"""Hide y labels and tick labels (white on white) while keeping the layout."""
	for ax in axs:
		ax.yaxis.label.set_color('white')
		ax.tick_params(axis='y', labelcolor='white')


def _add_fwhm_spectrum(fig, ax_dspec, dspec_I, fwhm_bounds, freq_mhz, hide_y_axes):
	"""Side panel with the spectrum averaged over the FWHM time window, right of ax_dspec."""
	fwhm_left, fwhm_right = fwhm_bounds
	spec = np.nanmean(dspec_I[:, fwhm_left:fwhm_right + 1], axis=1)
	if not np.any(np.isfinite(spec)):
		logger.warning("Cannot plot FWHM spectrum: spectrum is all non-finite.")
		return
	pos = ax_dspec.get_position()
	ax_spec = fig.add_axes([pos.x1 + 0.01, pos.y0, pos.width * 0.22, pos.height])
	ax_spec.plot(spec, freq_mhz, color='black', lw=0.8)
	ax_spec.set_ylim(freq_mhz[0], freq_mhz[-1])
	ax_spec.tick_params(axis='both', direction='in')
	if hide_y_axes:
		_hide_y_labels([ax_spec])
	else:
		ax_spec.set_yticklabels([])
	ax_spec.set_xlabel(r"$S$ [arb.]")
	ax_spec.grid(True, which='major', axis='both', alpha=0.25, linewidth=0.5)
	if hide_y_axes:
		ax_spec.set_ylabel("")


def _pa_inset_ylim(inset_ax, pa_values):
	"""Tight y-range around the finite PA values (at least +/-3 deg), or the full range."""
	finite_pa = pa_values[np.isfinite(pa_values)]
	if finite_pa.size > 1:
		ypad = max(3.0, 0.1 * (np.nanmax(finite_pa) - np.nanmin(finite_pa)))
		inset_ax.set_ylim(np.nanmin(finite_pa) - ypad, np.nanmax(finite_pa) + ypad)
	else:
		inset_ax.set_ylim(-90, 90)


def _c1_dspec_inset(ax, dspec_I, time_ms, freq_mhz, t_scrunch, plot_config, noise_spec):
	"""Dynamic-spectrum inset of component C_1 of FRB 250607 (raw bins 270-482)."""
	c1_left = min(max(int(round(270 / t_scrunch)), 0), dspec_I.shape[1] - 1)
	c1_right = min(max(int(round(482 / t_scrunch)), 0), dspec_I.shape[1] - 1)
	t_slice = slice(c1_left, c1_right + 1)
	c1_dspec = dspec_I[:, t_slice]
	c1_time = time_ms[t_slice]
	c1_norm = _dynamic_spectrum_norm(c1_dspec, plot_config, fixed_limits=False, noise_spec=noise_spec)
	inset_ax = ax.inset_axes([0.05, 0.55, 0.20, 0.40])
	inset_ax.imshow(c1_dspec, aspect='auto', interpolation='none', origin='lower', cmap='plasma',
					norm=c1_norm, extent=[c1_time[0], c1_time[-1], freq_mhz[0], freq_mhz[-1]])
	inset_ax.set_xlabel('')
	inset_ax.set_ylabel('')
	inset_ax.tick_params(axis='both', labelsize=6, colors='white', labelcolor='black', direction='in')
	inset_ax.xaxis.set_major_locator(ticker.MaxNLocator(3, prune='both'))
	inset_ax.yaxis.set_major_locator(ticker.MaxNLocator(3, prune='both'))
	inset_ax.set_xticks([])
	inset_ax.set_yticks([])


def _show_and_save(fig, show_plots, save, out_path):
	if show_plots:
		plt.show()
	if save:
		savefig(out_path, dpi=600, bbox_inches='tight', fig=fig)
		logging.info("Saved figure to %s \n" % (out_path))


def plot_lv(dspec, dspec_params, plot_config, freq_mhz, time_ms, save, fname, outdir, tsdata, figsize, tau, show_plots, extension,
			legend, buffer_frac, show_onpulse, show_offpulse, segments=None, display_text=None,
			show_spectrum=True, inset=False, t_scrunch=1, f_scrunch=1, noise_spec=None):
	"""
	Plot I, L, V and dynamic spectrum (no PA panel).
	"""
	_log_window_stats(dspec_params, segments)

	I, Q, U, V = tsdata.iquvt / 1e3
	L = tsdata.Lts / 1e3
	fwhm_bounds = _fwhm_bounds(I)
	show_fwhm = show_spectrum and fwhm_bounds is not None

	fig, axs = _profile_figure(2, [0.6, 1], figsize, wide_right=show_fwhm)
	hide_y_axes = bool(get_plot_param(plot_config, 'general', 'hide_y_axes', False))

	_plot_ilv(axs[0], time_ms, I, L, V)
	if show_fwhm:
		axs[0].axvspan(time_ms[fwhm_bounds[0]], time_ms[fwhm_bounds[1]], color='gold', alpha=0.18, zorder=0)
	axs[0].set_xlim(time_ms[0], time_ms[-1])
	axs[0].set_ylabel(r"$S$ [arb.]")
	axs[0].set_yticklabels([])
	_annotate_components(axs[0], fname, I, time_ms, t_scrunch)
	draw_plot_text(axs[0], display_text, 'general', plot_config)
	_shade_on_off(axs[0], I, time_ms, dspec_params, buffer_frac, show_onpulse, show_offpulse)

	if inset:
		# PA over the leading edge (on-pulse start to I peak)
		init_width = dspec_params.gdict["width"][0] / dspec_params.time_res_ms
		_, _, (left, right) = on_off_pulse_masks_from_profile(I, init_width, frac=0.95, buffer_frac=buffer_frac)
		peak_idx = int(np.nanargmax(I)) if np.any(np.isfinite(I)) else None
		if peak_idx is not None and peak_idx > left:
			phits = wrap_pa_deg(np.rad2deg(tsdata.phits))
			pa_err_deg = np.rad2deg(tsdata.ephits)
			t_slice = slice(left, peak_idx + 1)
			inset_ax = axs[0].inset_axes([0.57, 0.15, 0.39, 0.33])
			inset_ax.scatter(time_ms[t_slice], phits[t_slice], c='black', s=7, zorder=3)
			inset_ax.errorbar(time_ms[t_slice], phits[t_slice], yerr=pa_err_deg[t_slice],
							  fmt='none', ecolor='black', elinewidth=0.5, capsize=1, zorder=2)
			inset_ax.set_xlim(time_ms[left], time_ms[peak_idx])
			_pa_inset_ylim(inset_ax, phits[t_slice])
			inset_ax.tick_params(axis='both', labelsize=9, direction='in', length=3)
			inset_ax.grid(True, which='major', axis='both', alpha=0.25, linewidth=0.5)
			axs[0].axvspan(time_ms[left], time_ms[peak_idx], color='gray', alpha=0.12, zorder=1)

	_plot_dspec_panel(axs[1], dspec[0], time_ms, freq_mhz, 'magma', plot_config, noise_spec)
	if hide_y_axes:
		_hide_y_labels(axs)
	if show_fwhm:
		_add_fwhm_spectrum(fig, axs[1], dspec[0], fwhm_bounds, freq_mhz, hide_y_axes)
	if inset and fname == "FRB_250607_htr":
		_c1_dspec_inset(axs[1], dspec[0], time_ms, freq_mhz, t_scrunch, plot_config, noise_spec)

	if legend:
		axs[0].legend(loc='upper right')
	_show_and_save(fig, show_plots, save, os.path.join(outdir, fname + f"_t_{tau[0]}" + "_LV." + extension))


def plot_ilv_pa_ds(dspec, dspec_params, plot_config, freq_mhz, time_ms, save, fname, outdir, tsdata, figsize, tau, show_plots, extension,
					legend, buffer_frac, show_onpulse, show_offpulse, segments=None, display_text=None,
					inset=False, show_spectrum=True, t_scrunch=1, f_scrunch=1, noise_spec=None):
	"""
	Plot PA, I/L/V profiles and the Stokes I dynamic spectrum, top to bottom.
	tsdata is the time-series object from process_dspec; noise_spec the per-channel noise.
	"""
	_log_window_stats(dspec_params, segments)

	I, Q, U, V = tsdata.iquvt / 1e3  # Convert from Jy to kJy
	L = tsdata.Lts / 1e3
	fwhm_bounds = _fwhm_bounds(I)
	show_fwhm = show_spectrum and fwhm_bounds is not None

	fig, axs = _profile_figure(3, [0.5, 0.5, 1], figsize, wide_right=show_fwhm)
	hide_y_axes = bool(get_plot_param(plot_config, 'general', 'hide_y_axes', False))

	# Polarisation angle, keeping points with a PA error below 5 deg
	pa_deg = np.rad2deg(tsdata.phits)
	pa_err_deg = np.rad2deg(tsdata.ephits)
	mask_pa = np.isfinite(pa_deg) & np.isfinite(pa_err_deg) & (pa_err_deg < 5)
	phits = wrap_pa_deg(pa_deg)
	axs[0].scatter(time_ms[mask_pa], phits[mask_pa], c='black', s=2.5, zorder=8)
	axs[0].errorbar(time_ms[mask_pa], phits[mask_pa], yerr=pa_err_deg[mask_pa],
					fmt='none', ecolor='black', elinewidth=0.5, capsize=1, zorder=7)
	axs[0].set_xlim(time_ms[0], time_ms[-1])
	if np.any(mask_pa):
		axs[0].set_ylim(np.min(phits[mask_pa])-10, np.max(phits[mask_pa])+10)
	else:
		logger.warning("No PA points with error < 5 deg; showing the full PA range.")
		axs[0].set_ylim(-90, 90)
	axs[0].set_ylabel(r"$\psi$ [deg.]")
	axs[0].tick_params(axis='x', labelbottom=False)
	axs[0].yaxis.set_major_locator(ticker.MaxNLocator(nbins=3, prune='both'))
	axs[0].grid(True, which='major', axis='both', alpha=0.25, linewidth=0.5)
	draw_plot_text(axs[0], display_text, 'general', plot_config)

	_plot_ilv(axs[1], time_ms, I, L, V)
	axs[1].set_yticklabels([])
	if show_fwhm:
		axs[1].axvspan(time_ms[fwhm_bounds[0]], time_ms[fwhm_bounds[1]], color='gold', alpha=0.18, zorder=0)
	axs[1].set_xlim(time_ms[0], time_ms[-1])
	axs[1].set_ylabel(r"$S$ [arb.]")
	_shade_on_off(axs[1], I, time_ms, dspec_params, buffer_frac, show_onpulse, show_offpulse)

	if inset:
		_pa_leading_edge_inset(axs[0], I, time_ms, phits, pa_err_deg, dspec_params, buffer_frac)

	_plot_dspec_panel(axs[2], dspec[0], time_ms, freq_mhz, 'plasma', plot_config, noise_spec)
	if hide_y_axes:
		_hide_y_labels(axs)
	if show_fwhm:
		_add_fwhm_spectrum(fig, axs[2], dspec[0], fwhm_bounds, freq_mhz, hide_y_axes)

	if legend:
		axs[1].legend(loc='upper right')
	_show_and_save(fig, show_plots, save, os.path.join(outdir, fname + f"_t_{tau[0]}" + "_ILVPA." + extension))


def _pa_leading_edge_inset(ax, I, time_ms, phits, pa_err_deg, dspec_params, buffer_frac):
	"""LVPA inset: PA from the on-pulse start to the I peak, with the region marked on ax."""
	init_width = dspec_params.gdict["width"][0] / dspec_params.time_res_ms
	_, _, (left, right) = on_off_pulse_masks_from_profile(I, init_width, frac=0.95, buffer_frac=buffer_frac)
	if not np.any(np.isfinite(I)):
		logging.warning("Cannot build PA leading-edge inset: I profile is all non-finite.")
		return
	peak_idx = int(np.nanargmax(I))
	peak_time = time_ms[peak_idx]
	left_time = time_ms[max(left - 1, 0)]  # one bin before the window, but not wrapping to the end
	if left > peak_idx:
		logging.warning("Cannot build PA leading-edge inset: on-pulse left edge is after I peak.")
		return
	if peak_idx <= left:
		return

	inset_ax = ax.inset_axes([0.57, 0.15, 0.39, 0.33])
	t_slice = slice(left, peak_idx + 1)
	pa_inset = phits[t_slice]
	inset_ax.scatter(time_ms[t_slice], pa_inset, c='black', s=7, zorder=3)
	inset_ax.errorbar(time_ms[t_slice], pa_inset, yerr=pa_err_deg[t_slice],
					  fmt='none', ecolor='black', elinewidth=0.5, capsize=1, zorder=2)
	inset_ax.set_xlim(left_time, peak_time)
	_pa_inset_ylim(inset_ax, pa_inset)
	inset_ax.tick_params(axis='both', labelsize=9, direction='in', length=3)
	inset_ax.minorticks_off()
	inset_ax.tick_params(axis='y', pad=1)
	inset_ax.tick_params(axis='x', pad=1)
	inset_ax.grid(True, which='major', axis='both', alpha=0.25, linewidth=0.5)
	for spine in inset_ax.spines.values():
		spine.set_linewidth(0.7)

	ax.axvspan(left_time, peak_time, color='gray', alpha=0.12, zorder=1)
	ax.axvline(left_time, color='gray', ls='--', lw=0.6, zorder=1)
	ax.axvline(peak_time, color='gray', ls='--', lw=0.6, zorder=1)


#	----------------------------------------------------------------------------------------------------------


def plot_pa_profile(fname, outdir, tsdata, time_ms, save, figsize, show_plots, extension, xlim=None, ylim=None):
	"""
	Plot only the PA profile vs. time (deg), similar to the PA panel in lvpa.

	Inputs:
		- fname, outdir: output naming and directory
		- tsdata: time series data object (expects .phits [rad], .ephits [rad])
		- time_ms: time array in ms
		- save: save figure if True
		- figsize: figure size tuple or None (defaults to (7, 3))
		- show_plots: show figure interactively if True
		- extension: output file extension (e.g., 'pdf', 'png')
	"""
	pa_rad = tsdata.phits
	pa_deg = np.rad2deg(pa_rad)

	phits = wrap_pa_deg(pa_deg)
	pa_err_rad = tsdata.ephits
	pa_err_deg = np.rad2deg(pa_err_rad)

	# Log variance info (deg^2) if finite
	finite_pa = pa_rad[np.isfinite(pa_rad)]
	finite_pa_err = pa_err_rad[np.isfinite(pa_err_rad)]
	if finite_pa.size == 0:
		pa_var_deg2 = np.nan
	else:
		pa_var_deg2 = pa_variance_deg2(finite_pa)
	epa_deg2 = pa_variance_deg2(finite_pa_err) if finite_pa_err.size > 0 else np.nan
	logging.info("Var(psi) = %.3f +/- %.3f deg^2", pa_var_deg2, epa_deg2)

	if figsize is None:
		figsize = pub_figsize(ncol=get_pub_col())

	fig, ax = plt.subplots(nrows=1, ncols=1, figsize=figsize)
	fig.subplots_adjust(left=0.12, right=0.98, bottom=0.20, top=0.95)

	# Scatter points and error bars (mirror lvpa style)
	ax.scatter(time_ms, phits, c='black', s=6, zorder=3)
	ax.errorbar(time_ms, phits, yerr=pa_err_deg, fmt='none',
				ecolor='black', elinewidth=0.6, capsize=1, zorder=2)

	if xlim is not None:
		ax.set_xlim(xlim)
	else:
		ax.set_xlim(time_ms[0], time_ms[-1])
	if ylim is not None:
		ax.set_ylim(ylim)
	else:
		ax.set_ylim(-90, 90)
	ax.set_xlabel("Time [ms]")
	ax.set_ylabel(r"$\psi$ [deg.]")
	ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5))
	ax.tick_params(axis='x', direction='in', length=3)
	ax.tick_params(axis='y', direction='in', length=3)

	if show_plots:
		plt.show()

	if save:
		fpath = os.path.join(outdir, f"{fname}_pa.{extension}")
		savefig(fpath, dpi=600, bbox_inches='tight', fig=fig)
		logging.info("Saved figure to %s \n", fpath)


def plot_pa_li_scatter(
	fname,
	outdir,
	tsdata,
	time_ms,
	noise_stokes=None,
	save=True,
	figsize=None,
	show_plots=False,
	extension="png",
	snr_cut=2.0,
	use_onpulse=True,
):
	"""
	Scatter plot of:
		x = PA - <PA>
		y = (L/I) - <L/I>

	Inputs:
		- tsdata: object with .iquvt, .phits (rad), .ephits (rad), .Lts
		- time_ms: time array
		- noise_stokes: optional noise levels [I, Q, U, V]
		- snr_cut: mask points below S/N threshold (in I)
		- use_onpulse: restrict to on-pulse region
	"""

	from scipy.stats import pearsonr, rankdata, spearmanr

	# --- Extract data ---
	I, Q, U, V = tsdata.iquvt
	L = tsdata.Lts

	# --- Compute PA (deg, wrapped) ---
	pa_deg = np.rad2deg(tsdata.phits)
	pa_wrapped = wrap_pa_deg(pa_deg)

	# --- Compute L/I safely ---
	with np.errstate(divide='ignore', invalid='ignore'):
		li = L / I
	li[~np.isfinite(li)] = np.nan

	# --- Masking ---
	mask = np.isfinite(pa_wrapped) & np.isfinite(li)

	# S/N cut
	if noise_stokes is not None:
		mask &= I > snr_cut * noise_stokes[0]

	# On-pulse mask
	if use_onpulse:
		on_mask, _, _ = on_off_pulse_masks_from_profile(
			I, intrinsic_width_bins=1, frac=0.95, buffer_frac=None
		)
		mask &= on_mask

	if np.count_nonzero(mask) < 10:
		logger.warning("Not enough valid points for PA–L/I scatter.")
		return

	# --- Apply mask ---
	pa = pa_wrapped[mask]
	li = li[mask]

	# --- Compute mean PA properly (circular mean!) ---
	pa_rad = np.deg2rad(pa)
	mean_pa_rad = 0.5 * np.angle(np.nanmean(np.exp(1j * 2 * pa_rad)))

	# --- Compute ΔPA correctly (circular residual) ---
	delta_pa = 0.5 * np.rad2deg(
		np.angle(np.exp(1j * 2 * (pa_rad - mean_pa_rad)))
	)

	# --- Compute Δ(L/I) ---
	mean_li = np.nanmean(li)
	delta_li = li - mean_li

	# Pulse-profile peak (max I) projected into this ΔPA–Δ(L/I) space
	peak_idx = None
	peak_delta_pa = np.nan
	peak_delta_li = np.nan
	if np.any(np.isfinite(I)):
		peak_idx = int(np.nanargmax(I))
		peak_pa = pa_wrapped[peak_idx]
		peak_li = (L / I)[peak_idx] if np.isfinite(I[peak_idx]) and I[peak_idx] != 0 else np.nan
		if np.isfinite(peak_pa) and np.isfinite(peak_li):
			peak_pa_rad = np.deg2rad(peak_pa)
			peak_delta_pa = 0.5 * np.rad2deg(
				np.angle(np.exp(1j * 2 * (peak_pa_rad - mean_pa_rad)))
			)
			peak_delta_li = peak_li - mean_li

	# --- Correlations and test stack ---
	def _safe_spearman_stat(xvals, yvals):
		"""Return Spearman rho robustly across SciPy versions."""
		try:
			res = spearmanr(xvals, yvals)
			if hasattr(res, "statistic"):
				return float(res.statistic), float(res.pvalue)
			return float(res[0]), float(res[1])
		except Exception:
			return np.nan, np.nan

	def _partial_spearman_time(xvals, yvals, tvals):
		"""Partial Spearman between x and y after linear control for time ranks."""
		xr = rankdata(xvals)
		yr = rankdata(yvals)
		tr = rankdata(tvals)

		A = np.column_stack((np.ones_like(tr), tr))
		rx = xr - A @ np.linalg.lstsq(A, xr, rcond=None)[0]
		ry = yr - A @ np.linalg.lstsq(A, yr, rcond=None)[0]
		return pearsonr(rx, ry)

	try:
		pear_r, pear_p = pearsonr(delta_pa, delta_li)
	except Exception:
		pear_r, pear_p = np.nan, np.nan

	spear_r, spear_p = _safe_spearman_stat(delta_pa, delta_li)

	# Circular-shift permutation test for Spearman rho (preserves 1D time structure).
	# Use all unique non-zero circular lags exactly once: 1..(N-1).
	npts = delta_pa.size
	rng = np.random.default_rng(42)
	if npts > 2 and np.isfinite(spear_r):
		lags = np.arange(1, npts, dtype=int)
		n_perm = int(lags.size)
		perm_rhos = np.full(n_perm, np.nan, dtype=float)
		for ii, lag in enumerate(lags):
			y_shift = np.roll(delta_li, lag)
			perm_rhos[ii], _ = _safe_spearman_stat(delta_pa, y_shift)
		valid_perm = np.isfinite(perm_rhos)
		n_valid_perm = int(np.count_nonzero(valid_perm))
		if n_valid_perm > 0:
			perm_p = (1.0 + np.count_nonzero(np.abs(perm_rhos[valid_perm]) >= np.abs(spear_r))) / (n_valid_perm + 1.0)
		else:
			perm_p = np.nan
	else:
		n_perm = 0
		n_valid_perm = 0
		perm_p = np.nan

	# Bootstrap CI for Spearman rho
	n_boot = 10000
	boot_rhos = np.full(n_boot, np.nan, dtype=float)
	if npts > 2:
		for ii in range(n_boot):
			idx = rng.integers(0, npts, size=npts)
			boot_rhos[ii], _ = _safe_spearman_stat(delta_pa[idx], delta_li[idx])
		valid_boot = boot_rhos[np.isfinite(boot_rhos)]
		if valid_boot.size > 0:
			spear_ci_lo, spear_ci_hi = np.percentile(valid_boot, [2.5, 97.5])
		else:
			spear_ci_lo, spear_ci_hi = np.nan, np.nan
	else:
		spear_ci_lo, spear_ci_hi = np.nan, np.nan

	# Partial Spearman controlling for time
	t_plot = time_ms[mask]
	try:
		partial_r, partial_p = _partial_spearman_time(delta_pa, delta_li, t_plot)
	except Exception:
		partial_r, partial_p = np.nan, np.nan

	logger.info(
		"PA-L/I correlation: Pearson r=%.3f (p=%.2e), Spearman r=%.3f (p=%.2e)",
		pear_r, pear_p, spear_r, spear_p
	)
	logger.info(
		"PA-L/I test stack: Spearman perm p=%.2e (n_perm=%d, valid=%d), Spearman 95%% CI=[%.3f, %.3f], partial Spearman|time r=%.3f (p=%.2e)",
		perm_p, n_perm, n_valid_perm, spear_ci_lo, spear_ci_hi, partial_r, partial_p
	)

	# --- Plot ---
	if figsize is None:
		figsize = pub_figsize(ncol=get_pub_col())

	# Use time as colour (only masked points)

	# 2D PA-L/I scatter (existing output)
	fig, ax = plt.subplots(figsize=figsize)
	sc = ax.scatter(
		delta_pa,
		delta_li,
		c=t_plot,
		s=8,
		alpha=0.7
	)

	if np.isfinite(peak_delta_pa) and np.isfinite(peak_delta_li):
		ax.scatter(
			peak_delta_pa,
			peak_delta_li,
			marker='*',
			s=150,
			color='pink',
			edgecolor='red',
			linewidth=1.0,
			zorder=5,
			label='I peak'
		)

	cbar = plt.colorbar(sc, ax=ax, orientation='vertical')
	cbar.set_label("Time [ms]")

	ax.axhline(0, lw=0.5)
	ax.axvline(0, lw=0.5)
	ax.set_xlabel(r'$\Delta \psi$ [deg]')
	ax.set_ylabel(r'$\Delta \Pi_L$')
	ax.tick_params(direction="in", top=True, right=True)

	if save:
		fpath = os.path.join(outdir, f"{fname}_pa_li_scatter.{extension}")
		savefig(fpath, dpi=600, bbox_inches='tight', fig=fig)
		logger.info("Saved figure to %s \n", fpath)

	# Additional 3D PA-L/I-time scatter with time as an explicit axis
	fig3d = plt.figure(figsize=figsize)
	ax3d = fig3d.add_subplot(111, projection='3d')

	ax3d.scatter(
		t_plot,
		delta_pa,
		delta_li,
		c=t_plot,
		s=8,
		alpha=0.75
	)

	if np.isfinite(peak_delta_pa) and np.isfinite(peak_delta_li):
		peak_time = time_ms[peak_idx] if peak_idx is not None else np.nan
		if np.isfinite(peak_time):
			ax3d.scatter(
				peak_time,
				peak_delta_pa,
				peak_delta_li,
				marker='*',
				s=150,
				color='pink',
				edgecolor='red',
				linewidth=1.0,
				zorder=200,
				label='I peak'
			)


	ax3d.set_xlabel("Time [ms]", labelpad=15)
	ax3d.set_ylabel(r'$\Delta \psi$ [deg]', labelpad=10)
	ax3d.set_zlabel(r'$\Delta \Pi_L$', labelpad=15)
	ax3d.xaxis.set_major_locator(ticker.MaxNLocator(nbins=5))
	ax3d.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4))
	ax3d.zaxis.set_major_locator(ticker.MaxNLocator(nbins=4))
	# Emphasise time axis and use a view where both PA and L/I axes are visible.
	try:
		ax3d.set_box_aspect((1.45, 1.0, 1.0))
	except Exception:
		pass
	ax3d.view_init(elev=24, azim=-58)
	ax3d.tick_params(direction="in")

	if save:
		fpath3d = os.path.join(outdir, f"{fname}_pa_li_scatter_3d.{extension}")
		# For mplot3d, tight bbox can clip z-axis labels; use explicit margins instead.
		fig3d.subplots_adjust(left=0.06, right=0.88, bottom=0.08, top=0.97)
		savefig(fpath3d, dpi=600, bbox_inches=None, fig=fig3d)
		logger.info("Saved figure to %s \n", fpath3d)

	if show_plots:
		plt.show()


def plot_pads(dspec, freq_mhz, time_ms, save, fname, outdir, figsize, show_plots, extension,
			  plot_config=None, display_text=None):
	"""
	Plot the full polarisation-angle (PA) dynamic spectrum.
	PA(freq, time) = 0.5 * arctan2(U, Q) for each pixel, displayed as a 2D
	colour map with a cyclic colour bar.
	"""
	Q = dspec[1]
	U = dspec[2]
	with np.errstate(invalid='ignore', divide='ignore'):
		pa_rad = 0.5 * np.arctan2(U, Q)
	pa_deg = np.rad2deg(pa_rad)

	finite_mask = np.isfinite(pa_deg)
	if not np.any(finite_mask):
		logger.error("All PA values are non-finite. Nothing to plot.")
		return

	vmin = np.nanpercentile(pa_deg, 2)
	vmax = np.nanpercentile(pa_deg, 98)
	if not np.isfinite(vmin):
		vmin = -90
	if not np.isfinite(vmax):
		vmax = 90

	if figsize is None:
		figsize = pub_figsize(ncol=get_pub_col())

	fig, ax = plt.subplots(figsize=figsize)
	fig.subplots_adjust(left=0.12, right=0.90, bottom=0.10, top=0.95)

	im = ax.imshow(pa_deg, aspect='auto', interpolation='none', origin='lower',
				   cmap='twilight_shifted',
				   vmin=vmin, vmax=vmax,
				   extent=[time_ms[0], time_ms[-1], freq_mhz[0], freq_mhz[-1]])

	cbar = fig.colorbar(im, ax=ax, pad=0.02)
	cbar.set_label(r"$\psi$ [deg.]")

	ax.set_xlabel("Time [ms]")
	ax.set_ylabel("Freq. [MHz]")
	ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5, prune='both'))
	ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=5, prune='both'))

	draw_plot_text(ax, display_text, 'general', plot_config)

	_show_and_save(fig, show_plots, save, os.path.join(outdir, fname + "_PA_dynspec." + extension))