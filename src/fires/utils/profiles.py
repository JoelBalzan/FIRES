import numpy as np


def boxcar_width(profile, frac=0.95):
    """
    Narrowest window (start, end) holding frac of the total flux. For each start, end is the
    first bin where the cumulative flux reaches the start's flux plus frac of the total.
    Returns (0, n-1) when no narrower window qualifies.
    """
    prof = np.nan_to_num(np.squeeze(profile))
    n = len(prof)
    if n == 0:
        return 0, n - 1
    target_flux = frac * np.sum(prof)
    cumsum = np.cumsum(prof)
    start_flux = np.concatenate(([0.0], cumsum[:-1]))
    # The first index where cumsum >= t is the first index where its running maximum >= t;
    # the running maximum is monotonic, so all starts can be searched at once.
    ends = np.searchsorted(np.maximum.accumulate(cumsum), start_flux + target_flux, side='left')
    widths = np.where(ends < n, ends - np.arange(n) + 1, n)
    best = int(np.argmin(widths))
    if widths[best] >= n:
        return 0, n - 1
    return best, ends[best]


def make_onpulse_mask(n_time, left, right):
    on_mask = np.zeros(int(n_time), dtype=bool)
    l = max(0, int(left))
    r = min(int(n_time) - 1, int(right))
    if r >= l:
        on_mask[l:r+1] = True
    return on_mask


def make_offpulse_mask(n_time, left, right, buffer_bins=0):
    n = int(n_time)
    l_on = max(0, int(left))
    r_on = min(n - 1, int(right))
    buf = max(0, int(buffer_bins))
    l_excl = max(0, l_on - buf)
    r_excl = min(n - 1, r_on + buf)
    off_mask = np.ones(n, dtype=bool)
    if r_excl >= l_excl:
        off_mask[l_excl:r_excl+1] = False
    return off_mask


def on_off_pulse_masks_from_profile(profile, intrinsic_width_bins, frac=0.95, buffer_frac=None):
    prof = np.asarray(profile, dtype=float)
    n = prof.size
    left, right = boxcar_width(prof, frac=frac)
    buffer_bins = int(float(buffer_frac) * intrinsic_width_bins) if buffer_frac is not None else 0
    on_mask = make_onpulse_mask(n, left, right)
    off_mask = np.zeros(n, dtype=bool)
    # Off-pulse: the bins before the on-pulse window less the buffer (none if the pulse starts too early)
    end_off = left - buffer_bins - 1
    if end_off >= 0:
        off_mask[0:end_off + 1] = True
    return on_mask, off_mask, (left, right)
