"""Local single-event and two-event transit-like dip search.

This is a candidate generator, not a planet classifier. Events are measured
against a local linear baseline and require human and follow-up review.
"""

from itertools import combinations

import numpy as np


def search_dip_events(time, flux, flux_err=None, durations=None, min_snr=6.0,
                      max_candidates=250):
    """Find isolated, box-like dips without assuming a period.

    Centers are sampled at no more than one quarter of each trial duration.
    A local linear baseline is fitted to points 1.5--3 durations from the
    center. Returned event estimates are deliberately conservative summaries;
    they are not transit-model fits.
    """
    t = np.asarray(time, dtype=float)
    y = np.asarray(flux, dtype=float)
    if flux_err is None:
        dy = np.full_like(y, np.nan)
    else:
        dy = np.asarray(flux_err, dtype=float)
    good = np.isfinite(t) & np.isfinite(y)
    if flux_err is not None:
        good &= np.isfinite(dy) & (dy > 0)
    t, y = t[good], y[good]
    if len(t) < 30:
        return []
    order = np.argsort(t)
    t, y = t[order], y[order]
    cadence = float(np.nanmedian(np.diff(t)))
    if not np.isfinite(cadence) or cadence <= 0:
        return []
    if durations is None:
        # Long, smooth stellar variability is frequently mistaken for a single
        # transit when the search allows half-day boxes. Keep this event scan
        # focused on the duration range typical of transit-like dips; wider
        # variability remains visible in the light curve and is handled by the
        # periodic/variability checks.
        durations = np.array([0.5, 1, 2, 3, 4, 6, 8], dtype=float) / 24
    durations = np.asarray(durations, dtype=float)
    durations = durations[np.isfinite(durations) & (durations >= 2 * cadence)]
    events = []
    for duration in durations:
        step = max(1, int(duration / (4 * cadence)))
        # Two interleaved center grids reduce misses from an event between
        # sampled centers without making the search cadence-by-cadence.
        offsets = sorted({0, step // 2})
        for offset in offsets:
            for center_i in range(offset, len(t), step):
                center = float(t[center_i])
                i0, i1 = np.searchsorted(t, [center - duration / 2, center + duration / 2])
                l0, l1 = np.searchsorted(t, [center - 3 * duration, center - 1.5 * duration])
                r0, r1 = np.searchsorted(t, [center + 1.5 * duration, center + 3 * duration])
                inside = np.arange(i0, i1)
                left = np.arange(l0, l1)
                right = np.arange(r0, r1)
                outside = np.concatenate((left, right))
                # Do not score a box whose apparent depth is based on a few
                # points or whose event window crosses an observing gap. A
                # gap can otherwise leave one short cluster of low points
                # looking like a well-measured dip.
                expected_inside = duration / cadence
                if (len(inside) < max(3, int(np.ceil(0.6 * expected_inside)))
                        or len(left) < 4 or len(right) < 4):
                    continue
                if len(inside) > 1 and np.max(np.diff(t[inside])) > 2.5 * cadence:
                    continue
                xo = t[outside] - center
                yo = y[outside]
                # Robustly clip local baseline outliers before the linear fit.
                med = float(np.median(yo))
                scatter = 1.4826 * float(np.median(np.abs(yo - med)))
                if not np.isfinite(scatter) or scatter <= 0:
                    scatter = float(np.std(yo, ddof=1))
                if not np.isfinite(scatter) or scatter <= 0:
                    continue
                quick_depth = med - float(np.median(y[inside]))
                # This is only a cheap rejection gate. Keep it from assuming
                # every cadence is independent; the final score below uses
                # an explicit correlated-noise floor.
                quick_snr = quick_depth / max(
                    scatter / np.sqrt(min(len(inside), 10)), 1e-12
                )
                if quick_snr < 0.5 * min_snr:
                    continue
                keep = np.abs(yo - med) <= 5 * scatter
                if keep.sum() >= 4:
                    slope, intercept = np.polyfit(xo[keep], yo[keep], 1)
                else:
                    slope, intercept = 0.0, med
                local_base = slope * (t[inside] - center) + intercept
                depth = float(np.median(local_base - y[inside]))
                resid = yo - (slope * xo + intercept)
                local_noise = 1.4826 * float(np.median(np.abs(resid - np.median(resid))))
                if local_noise <= 0 or not np.isfinite(local_noise):
                    local_noise = scatter
                white_error = local_noise * np.sqrt(1 / len(inside) + 1 / len(outside))

                # Estimate correlated noise on transit-like time scales.
                # Cadence-level scatter alone makes smooth stellar waves look
                # artificially significant because thousands of adjacent
                # samples are not independent measurements.
                block_residuals = []
                for seg0, seg1 in ((l0, l1), (r0, r1)):
                    if seg1 - seg0 < 3:
                        continue
                    for block in np.array_split(np.arange(seg0, seg1), 3):
                        if len(block) < 2:
                            continue
                        block_base = slope * (t[block] - center) + intercept
                        block_residuals.append(float(np.median(y[block] - block_base)))
                if len(block_residuals) >= 3:
                    block_residuals = np.asarray(block_residuals, dtype=float)
                    block_center = float(np.median(block_residuals))
                    red_noise = 1.4826 * float(np.median(np.abs(block_residuals - block_center)))
                else:
                    red_noise = 0.0
                # ``red_noise`` is already the scatter of time-binned
                # residuals on roughly the event timescale. Dividing it by
                # sqrt(number of baseline blocks) treated correlated stellar
                # variability as independent and made long smooth wiggles
                # appear at enormous SNR. Retain it as a noise floor.
                red_error = red_noise
                depth_err = float(np.hypot(white_error, red_error))
                snr = depth / max(depth_err, 1e-12)
                if depth <= 0 or snr < min_snr:
                    continue
                events.append({
                    "mid_time_btjd": center,
                    "duration_days": float(duration),
                    "depth": depth,
                    "depth_err": float(depth_err),
                    "snr": float(snr),
                    "red_noise": float(red_noise),
                    "n_in": int(len(inside)),
                    "n_out": int(len(outside)),
                    "baseline_flux": float(np.median(local_base)),
                })

    # Merge detections of the same physical dip across center and duration grids.
    events.sort(key=lambda event: event["snr"], reverse=True)
    unique = []
    for event in events:
        if any(abs(event["mid_time_btjd"] - prior["mid_time_btjd"])
               <= 0.5 * (event["duration_days"] + prior["duration_days"])
               for prior in unique):
            continue
        unique.append(event)
        if len(unique) >= max_candidates:
            break
    return sorted(unique, key=lambda event: event["mid_time_btjd"])


def pair_dip_events(events, max_period=100.0, min_period=0.5,
                    depth_ratio_range=(0.5, 2.0), max_pairs=50):
    """Pair similar isolated dips; the separation is only an upper bound on P.

    Two events separated by ``delta_t`` can be one or more orbital cycles
    apart. The returned period aliases list includes those integer divisors.
    Pair combinations are ranked by event significance and depth agreement;
    only the best ``max_pairs`` are returned because weak-event combinations
    grow quadratically and are not independent evidence.
    """
    paired = []
    ordered = sorted(events, key=lambda event: event["mid_time_btjd"])
    for first, second in combinations(ordered, 2):
        delta = second["mid_time_btjd"] - first["mid_time_btjd"]
        if delta < 3 * max(first["duration_days"], second["duration_days"]):
            continue
        ratio = first["depth"] / max(second["depth"], 1e-12)
        if not depth_ratio_range[0] <= ratio <= depth_ratio_range[1]:
            continue
        combined_err = np.hypot(first["depth_err"], second["depth_err"])
        if abs(first["depth"] - second["depth"]) > max(3 * combined_err, 0.5 * max(first["depth"], second["depth"])):
            continue
        first_cycle = max(1, int(np.ceil(delta / max_period)))
        last_cycle = int(np.floor(delta / min_period))
        aliases = [delta / cycles for cycles in range(first_cycle, last_cycle + 1)
                   if min_period <= delta / cycles <= max_period]
        if not aliases:
            continue
        depth_mismatch = abs(first["depth"] - second["depth"]) / max(combined_err, 1e-12)
        paired.append({
            "first_event_btjd": first["mid_time_btjd"],
            "second_event_btjd": second["mid_time_btjd"],
            "separation_days": float(delta),
            "period_aliases_days": aliases,
            "depth": float((first["depth"] + second["depth"]) / 2),
            "duration_days": float((first["duration_days"] + second["duration_days"]) / 2),
            "snr_min": float(min(first["snr"], second["snr"])),
            "_rank": float(min(first["snr"], second["snr"]) - 0.25 * depth_mismatch),
        })
    paired.sort(key=lambda pair: pair["_rank"], reverse=True)
    for pair in paired:
        pair.pop("_rank", None)
    return paired[:max(0, int(max_pairs))]
