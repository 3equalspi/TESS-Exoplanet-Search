"""Dependency-light helpers for periodic transit triage and coverage."""

import numpy as np


def bls_pretriage(lc, period_min, period_max, short_durations,
                  long_durations, split_days=3.0, n_periods=30_000,
                  min_snr=5.0, durations=None):
    """Recall-oriented BLS screen on frequency-spaced short/long duration bands."""
    from astropy.timeseries import BoxLeastSquares

    t = np.asarray(lc.time.value, dtype=float)
    y = np.asarray(lc.flux.value, dtype=float)
    dy = np.asarray(lc.flux_err.value, dtype=float)
    period_max = min(period_max, (t[-1] - t[0]) / 2)
    if period_max <= period_min:
        return False, 0.0, np.nan
    model = BoxLeastSquares(t, y, dy)
    if durations is not None:
        duration_bands = [(period_min, period_max, np.asarray(durations, dtype=float))]
    else:
        duration_bands = []
        short_hi = min(period_max, split_days)
        if short_hi > period_min:
            durs = np.asarray(short_durations, dtype=float)
            durs = durs[durs < 0.8 * period_min]
            if len(durs):
                duration_bands.append((period_min, short_hi, durs))
        long_lo = max(period_min, split_days)
        if period_max > long_lo:
            durs = np.asarray(long_durations, dtype=float)
            durs = durs[durs < 0.8 * long_lo]
            if len(durs):
                duration_bands.append((long_lo, period_max, durs))
        if not duration_bands:
            durs = np.asarray(short_durations, dtype=float)
            durs = durs[durs < 0.8 * period_min]
            duration_bands.append((period_min, period_max, durs))

    results = []
    total_freq_span = sum(1 / lo - 1 / hi for lo, hi, _ in duration_bands)
    for p_lo, p_hi, durs in duration_bands:
        if p_hi <= p_lo or len(durs) == 0:
            continue
        freq_span = 1 / p_lo - 1 / p_hi
        n_grid = max(1000, int(round(n_periods * freq_span / total_freq_span)))
        period_grid = 1 / np.linspace(1 / p_hi, 1 / p_lo, n_grid)
        results.append(model.power(period_grid, durs, oversample=5))
    if not results:
        return False, 0.0, np.nan
    power = np.concatenate([np.asarray(result.power, dtype=float) for result in results])
    if not np.isfinite(power).any():
        return True, np.nan, np.nan
    med = np.nanmedian(power)
    mad = np.nanmedian(np.abs(power - med)) * 1.4826 + 1e-12
    peak_snr = (np.nanmax(power) - med) / mad
    periods = np.concatenate([np.asarray(result.period, dtype=float) for result in results])
    return peak_snr >= min_snr, float(peak_snr), float(periods[np.nanargmax(power)])


def transit_coverage(lc, tls_results):
    """Count events in observed time segments, not in long TESS data gaps."""
    period = float(tls_results.period)
    epoch = float(tls_results.T0)
    duration = float(tls_results.duration)
    if not np.isfinite(period) or period <= 0 or not np.isfinite(duration) or duration <= 0:
        return 0.0, 0
    t = np.asarray(lc.time.value, dtype=float)
    t = np.sort(t[np.isfinite(t)])
    if len(t) < 2:
        return 0.0, 0
    cad = float(np.median(np.diff(t)))
    half_dur = 0.5 * duration
    gap_limit = max(0.75, 5 * cad)
    cuts = np.flatnonzero(np.diff(t) > gap_limit) + 1
    segments = np.split(t, cuts)
    opportunities = set()
    observed = 0
    for segment in segments:
        if len(segment) < 2 or segment[-1] - segment[0] < duration:
            continue
        k0 = int(np.ceil((segment[0] + half_dur - epoch) / period))
        k1 = int(np.floor((segment[-1] - half_dur - epoch) / period))
        for k in range(k0, k1 + 1):
            tc = epoch + k * period
            opportunities.add(k)
            lo, hi = np.searchsorted(segment, [tc - half_dur, tc + half_dur])
            if hi - lo >= 2:
                observed += 1
    fraction = observed / len(opportunities) if opportunities else 0.0
    return fraction, observed
