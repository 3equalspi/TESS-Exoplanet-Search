#!/usr/bin/env python3
import argparse
import os
import sys
import glob
import csv
import time
import re
import shutil
import signal
import warnings
from contextlib import contextmanager
from types import SimpleNamespace
import numpy as np
import matplotlib

# TLS uses multiprocessing. Avoid inheriting a GUI toolkit (for example Tk)
# into worker processes when plotting is enabled or the user's backend is GUI.
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import lightkurve as lk

# Spawn workers rather than forking a process that has imported plotting/UI
# libraries. TLS reads this setting when it creates its worker pool.
os.environ.setdefault("TLS_MP_START_METHOD", "spawn")
from transitleastsquares import transitleastsquares
from vetting import primary_transit_passes
from lightcurve_io import download_search_result, looks_transient
from transit_event_search import search_dip_events, pair_dip_events
from search_helpers import bls_pretriage, transit_coverage

class StepTimeout(Exception):
    pass

@contextmanager
def time_limit(seconds, label="step"):
    # SIGALRM is unavailable on Windows; continue without a hard timeout there.
    if not hasattr(signal, "SIGALRM"):
        yield
        return
    def _handler(signum, frame):
        raise StepTimeout(f"{label} exceeded its {seconds//60:.0f}-minute budget")
    old_handler = signal.signal(signal.SIGALRM, _handler)
    signal.alarm(int(seconds))
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)


#Settings
SDE_THRESHOLD = 7.0
PERIOD_MIN = 0.5
PERIOD_MAX = 100.0
MIN_TRANSITS = 3
TRANSIT_DEPTH_MIN = 0.0001
FLATTEN_WINDOW_DAYS = 5.0
MAX_POINTS = 200_000
MIN_OBSERVED_TRANSITS = 3
MIN_DURATION_CADENCES = 6.0
MIN_TRANSIT_COVERAGE_FRAC = 0.2
SHORT_LONG_SPLIT_DAYS = 3.0
SHORT_REGIME_DURATIONS = np.linspace(0.02, 0.3, 8)
LONG_REGIME_DURATIONS = np.linspace(0.1, 0.8, 8)
# Avoid an unnecessary coarse second bin before TLS.
TLS_MAX_POINTS = MAX_POINTS
TLS_OVERSAMPLING_FACTOR = 1
QUALITY_BITMASK = "hard"
CATASTROPHIC_FLUX_LOW = 0.5
CATASTROPHIC_FLUX_HIGH = 1.5
USE_BLS_PRETRIAGE = True
BLS_PEAK_SNR_MIN = 5.0
BLS_N_PERIODS = 30_000
EVENT_SEARCH_MIN_SNR = 6.0
EVENT_SEARCH_MAX_CANDIDATES = 250
MASK_AND_RESEARCH_PASSES = 3
CACHE_DIR = "tess_lc_cache"
SAVE_DIR = os.environ.get("TESS_PLOT_DIR", "tess_candidate_plots_v2")
PLOT_ALL = True
BLS_TIMEOUT_S = 10 * 60
TLS_TIMEOUT_S = 40 * 60

warnings.filterwarnings("ignore", category=lk.LightkurveWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# -----------------------------------------------------------------
# Your target list
# -----------------------------------------------------------------
TARGET_LIST = [
    25117273,
    30537037,
    32089054,
    32152605,
    37302368,
    38846471,
    41232189,
    41483281,
    55557836,
    65541415,
    140757590,
    140938247,
    141412532,
    141770047,
    149120276,
    149154927,
    149542947,
    150066631,
    150100627,
    150165657,
    150441015,
    167344197,
    177082055
]

# -----------------------------------------------------------------
# Functions
# -----------------------------------------------------------------
def _purge_cache_for_tic(tic_id):
    pattern = os.path.join(CACHE_DIR, "**", f"*{int(tic_id):016d}*")
    removed = 0
    for path in glob.glob(pattern, recursive=True):
        if os.path.isfile(path):
            try:
                os.remove(path)
                removed += 1
            except OSError:
                pass
    return removed


def _cleanup_downloads_for_tic(tic_id):
    """Remove this target's downloaded MAST products, preserving all ledgers."""
    download_root = os.path.join(CACHE_DIR, "mastDownload")
    pattern = os.path.join(download_root, "*", f"*{int(tic_id):016d}*")
    removed_files = 0
    removed_bytes = 0
    for path in glob.glob(pattern):
        if not os.path.exists(path):
            continue
        try:
            if os.path.isdir(path):
                for root, _, files in os.walk(path):
                    for name in files:
                        file_path = os.path.join(root, name)
                        try:
                            removed_bytes += os.path.getsize(file_path)
                            removed_files += 1
                        except OSError:
                            pass
                shutil.rmtree(path)
            else:
                removed_bytes += os.path.getsize(path)
                os.remove(path)
                removed_files += 1
        except OSError as exc:
            print(f"  -> Could not remove cached download {path}: {exc}", flush=True)
    return removed_files, removed_bytes

def _looks_transient(msg):
    return looks_transient(msg)

DOWNLOAD_MAX_ATTEMPTS = 4
DOWNLOAD_RETRY_BACKOFF = [15, 45, 120]
DOWNLOAD_STEP_TIMEOUT_S = 900
CLEAN_STEP_TIMEOUT_S = 180

def get_stitched_lc(tic_id):
    last_err = None
    stage = "MAST catalog search"
    for attempt in range(1, DOWNLOAD_MAX_ATTEMPTS + 1):
        try:
            suffix = f" (attempt {attempt}/{DOWNLOAD_MAX_ATTEMPTS})" if attempt > 1 else ""
            print(f"  -> Searching MAST...{suffix}", flush=True)
            stage = "MAST SPOC catalog search"
            search = lk.search_lightcurve(f"TIC {tic_id}", mission="TESS", author="SPOC")
            source = "SPOC"
            if len(search) == 0:
                # QLP FFI light curves cover many more stars than the SPOC
                # short-cadence target list and power the expanded target pool.
                stage = "MAST QLP catalog search"
                search = lk.search_lightcurve(f"TIC {tic_id}", mission="TESS", author="QLP")
                source = "QLP"
            if len(search) == 0:
                print(f"  -> No SPOC or QLP data for TIC {tic_id}")
                return None, None

            print(f"  -> Downloading {len(search)} {source} sector(s)...", flush=True)
            t0 = time.time()
            stage = f"{source} light-curve product download"
            try:
                with time_limit(DOWNLOAD_STEP_TIMEOUT_S, "download"):
                    lc_coll = download_search_result(
                        search, lk, CACHE_DIR, QUALITY_BITMASK
                    )
            except Exception as spoc_download_error:
                if source != "SPOC":
                    raise
                print(f"  -> SPOC products failed ({spoc_download_error}); trying QLP products...", flush=True)
                stage = "MAST QLP catalog search"
                qlp_search = lk.search_lightcurve(f"TIC {tic_id}", mission="TESS", author="QLP")
                if len(qlp_search) == 0:
                    raise RuntimeError(f"SPOC product download failed and no QLP products were found: {spoc_download_error}") from spoc_download_error
                print(f"  -> Downloading {len(qlp_search)} QLP sector(s)...", flush=True)
                source = "QLP"
                stage = "QLP light-curve product download"
                with time_limit(DOWNLOAD_STEP_TIMEOUT_S, "QLP download"):
                    lc_coll = download_search_result(
                        qlp_search, lk, CACHE_DIR, QUALITY_BITMASK
                    )
            print(f"  -> Download done ({time.time()-t0:.1f}s)", flush=True)
            if lc_coll is None:
                return None, None
            t_step = time.time()
            with time_limit(CLEAN_STEP_TIMEOUT_S, "stitch"):
                lc = lc_coll.stitch()
            print(f"     stitched: {len(lc)} points ({time.time()-t_step:.1f}s)", flush=True)
            if len(lc.time) > MAX_POINTS:
                factor = -(-len(lc.time) // MAX_POINTS)  # ceiling division
                t_step = time.time()
                with time_limit(CLEAN_STEP_TIMEOUT_S, "pre-bin"):
                    lc = lc.bin(binsize=factor)
                    lc = lc.remove_nans()
                print(f"     pre-binned by {factor}: {len(lc)} points ({time.time()-t_step:.1f}s)", flush=True)

            t_step = time.time()
            with time_limit(CLEAN_STEP_TIMEOUT_S, "clean pass 1"):
                lc = lc.remove_nans().remove_outliers(sigma_lower=15, sigma_upper=5)
            print(f"     cleaned (pass 1): {len(lc)} points ({time.time()-t_step:.1f}s)", flush=True)

            # Preserve a pre-flattened normalized copy for isolated-event
            # searches; aggressive flattening can attenuate long single dips.
            lc_events = lc.copy().normalize()

            t_step = time.time()
            with time_limit(CLEAN_STEP_TIMEOUT_S, "flatten"):
                cadence = float(np.nanmedian(np.diff(lc.time.value)))
                window_length = max(101, int(round(FLATTEN_WINDOW_DAYS / cadence)))
                if window_length % 2 == 0:
                    window_length += 1
                max_odd_window = len(lc) if len(lc) % 2 else len(lc) - 1
                window_length = min(window_length, max(3, max_odd_window))
                lc = lc.flatten(window_length=window_length)
            print(f"     flattened: {len(lc)} points ({time.time()-t_step:.1f}s)", flush=True)
            t_step = time.time()
            with time_limit(CLEAN_STEP_TIMEOUT_S, "clean pass 2"):
                lc = lc.remove_nans().remove_outliers(sigma_lower=15, sigma_upper=5)
            print(f"     cleaned (pass 2): {len(lc)} points ({time.time()-t_step:.1f}s)", flush=True)

            t_step = time.time()
            with time_limit(CLEAN_STEP_TIMEOUT_S, "normalize"):
                lc = lc.normalize()
            print(f"     normalized ({time.time()-t_step:.1f}s)", flush=True)
            yv = np.asarray(lc.flux.value, dtype=float)
            finite = np.isfinite(yv)
            finite_fraction = float(finite.mean()) if len(yv) else 0.0
            if finite_fraction < 0.95:
                print(f"     -> WARNING: only {finite_fraction*100:.1f}% of normalized flux is finite", flush=True)
            yv = yv[finite]
            if len(yv) < 100:
                print("  -> Too few finite normalized cadences; skipping this light curve.", flush=True)
                return None, None
            q01, q99 = np.percentile(yv, [1, 99])
            med_flux = float(np.median(yv))
            robust_scatter = 1.4826 * float(np.median(np.abs(yv - med_flux)))
            print(f"     flux diagnostics: mean={np.mean(yv):.4f} median={med_flux:.4f} "
                  f"robust_scatter={robust_scatter*1e3:.2f} ppt p1={q01:.4f} p99={q99:.4f}", flush=True)
            if abs(med_flux - 1.0) > 0.05:
                print("     -> WARNING: normalized median is more than 5% from unity; inspect sector normalization.", flush=True)
            n_catastrophic = int(np.sum((yv < CATASTROPHIC_FLUX_LOW) | (yv > CATASTROPHIC_FLUX_HIGH)))
            if n_catastrophic > 0:
                print(f"     -> removing {n_catastrophic} catastrophic point(s) "
                      f"(flux < {CATASTROPHIC_FLUX_LOW} or > {CATASTROPHIC_FLUX_HIGH})", flush=True)
                keep = np.isfinite(lc.flux.value) & (lc.flux.value >= CATASTROPHIC_FLUX_LOW) & (lc.flux.value <= CATASTROPHIC_FLUX_HIGH)
                lc = lc[keep]
            if n_catastrophic / max(1, len(yv)) > 0.01:
                print("     -> WARNING: more than 1% of cadences were outside the broad catastrophic-flux limits; retaining the usable curve for review.", flush=True)
            if len(lc.time) < 100:
                print("  -> Too few cadences remain after removing non-finite/extreme values; skipping this light curve.", flush=True)
                return None, None

            return lc, lc_events

        except StepTimeout as e:
            last_err = e
            print(f"  -> {e} for TIC {tic_id}.", flush=True)
            if attempt < DOWNLOAD_MAX_ATTEMPTS:
                wait = DOWNLOAD_RETRY_BACKOFF[min(attempt - 1, len(DOWNLOAD_RETRY_BACKOFF) - 1)]
                print(f"     Retrying in {wait}s...", flush=True)
                time.sleep(wait)
                continue
            raise RuntimeError(f"{stage} repeatedly timed out for TIC {tic_id}: {e}") from e

        except Exception as e:
            last_err = e
            msg = str(e)

            if "corrupt" in msg.lower() or "truncated" in msg.lower():
                n = _purge_cache_for_tic(tic_id)
                print(f"  -> Cached file for TIC {tic_id} looks corrupted (likely an "
                      f"interrupted download from a previous Ctrl-C). Removed {n} file(s) "
                      f"from the cache, retrying immediately...", flush=True)
                continue  # no backoff needed, this is a local fix, not a server issue

            if attempt < DOWNLOAD_MAX_ATTEMPTS and _looks_transient(msg):
                wait = DOWNLOAD_RETRY_BACKOFF[min(attempt - 1, len(DOWNLOAD_RETRY_BACKOFF) - 1)]
                print(f"  -> {msg}\n     Looks like a transient MAST connection issue - "
                      f"waiting {wait}s before retrying...", flush=True)
                time.sleep(wait)
                continue

            raise RuntimeError(f"{stage} failed for TIC {tic_id}: {type(e).__name__}: {e}") from e

    raise RuntimeError(f"{stage} failed for TIC {tic_id} after {DOWNLOAD_MAX_ATTEMPTS} attempts: {last_err}")

TLS_USE_DY = False

def run_tls(lc, period_min=PERIOD_MIN, period_max=PERIOD_MAX):
    if len(lc.time) > TLS_MAX_POINTS:
        factor = -(-len(lc.time) // TLS_MAX_POINTS)  # ceiling division
        print(f"  -> Light curve has {len(lc.time)} points; binning by {factor} "
              f"for TLS (cap={TLS_MAX_POINTS}) to keep runtime reasonable...", flush=True)
        lc = lc.bin(binsize=factor)
        lc = lc.remove_nans()

    t = np.array(lc.time.value, dtype=float)
    y = np.array(lc.flux.value, dtype=float)
    dy = np.array(lc.flux_err.value, dtype=float)

    good = np.isfinite(t) & np.isfinite(y) & np.isfinite(dy)
    t, y, dy = t[good], y[good], dy[good]
    med = np.nanmedian(y)
    y = y / med
    dy = dy / med
    if TLS_USE_DY:
        tls = transitleastsquares(t, y, dy)
    else:
        tls = transitleastsquares(t, y)

    results = tls.power(
        period_min=period_min,
        period_max=min(period_max, (t[-1] - t[0]) / 2),
        n_transits_min=MIN_TRANSITS,
        transit_depth_min=TRANSIT_DEPTH_MIN,
        oversampling_factor=TLS_OVERSAMPLING_FACTOR,
    )
    return results


def refit_short_tls_duration(lc, tls_results, expected_duration_hours=None):
    """Refit a short TLS duration at its period over a broader BLS duration grid.

    TLS can select a cadence-scale feature even when a longer, coherent transit
    is present. This fixed-period BLS refit searches transit phase and duration
    again; callers still run the full vetter on its result before accepting it.
    """
    from astropy.timeseries import BoxLeastSquares

    period = float(tls_results.period)
    time = np.asarray(lc.time.value, dtype=float)
    flux = np.asarray(lc.flux.value, dtype=float)
    flux_err = np.asarray(lc.flux_err.value, dtype=float)
    good = np.isfinite(time) & np.isfinite(flux)
    time, flux, flux_err = time[good], flux[good], flux_err[good]
    if len(time) < 100 or not np.isfinite(period) or period <= 0:
        return None

    cadence = float(np.nanmedian(np.diff(np.sort(time))))
    if not np.isfinite(cadence) or cadence <= 0:
        return None
    min_duration = max(MIN_DURATION_CADENCES * cadence, 0.1 / 24.0)
    max_duration = min(0.25 * period, 12.0 / 24.0)
    if max_duration <= min_duration:
        return None

    durations = np.geomspace(min_duration, max_duration, 48)
    durations = np.append(durations, float(tls_results.duration))
    if expected_duration_hours is not None and np.isfinite(expected_duration_hours):
        durations = np.append(durations, expected_duration_hours / 24.0)
    durations = np.unique(durations[(durations >= min_duration) & (durations <= max_duration)])
    if not len(durations):
        return None

    valid_err = np.isfinite(flux_err) & (flux_err > 0)
    dy = flux_err if np.all(valid_err) else None
    model = BoxLeastSquares(time, flux, dy=dy)
    result = model.power(np.asarray([period]), durations, objective="snr", oversample=10)
    power = np.asarray(result.power, dtype=float).reshape(-1)
    if not len(power) or not np.isfinite(power).any():
        return None
    best = int(np.nanargmax(power))

    def result_value(name, fallback=None):
        values = np.asarray(getattr(result, name, fallback), dtype=float).reshape(-1)
        return float(values[min(best, len(values) - 1)]) if len(values) else fallback

    fitted_duration = result_value("duration")
    fitted_depth = result_value("depth")
    fitted_epoch = result_value("transit_time")
    fitted_period = result_value("period", period)
    if (not all(np.isfinite(v) for v in (fitted_duration, fitted_depth, fitted_epoch, fitted_period))
            or fitted_depth <= 0):
        return None

    # Astropy reports the transit phase modulo the period. Put it on the cycle
    # nearest the TLS epoch so plots and later event masks use absolute BTJD.
    fitted_epoch += round((float(tls_results.T0) - fitted_epoch) / fitted_period) * fitted_period

    refined = SimpleNamespace(
        period=fitted_period,
        T0=fitted_epoch,
        duration=fitted_duration,
        depth=1.0 - fitted_depth,
        SDE=float(tls_results.SDE),
    )
    return refined, float(power[best])

def compare_transit_with_sinusoids(lc, tls_results):
    """Compare a fixed-ephemeris box model with sinusoids at P, P/2 and 2P.

    This is a caution diagnostic, not a rejection rule: active stars can host
    planets, and this simple comparison does not model quasi-periodic activity.
    """
    t = np.asarray(lc.time.value, dtype=float)
    y = np.asarray(lc.flux.value, dtype=float)
    good = np.isfinite(t) & np.isfinite(y)
    t, y = t[good], y[good]
    if len(t) < 30:
        return {"sinusoid_preferred": None, "best_sine_period": np.nan,
                "bic_improvement": np.nan, "oot_scatter_over_depth": np.nan}
    period = float(tls_results.period)
    duration = float(tls_results.duration)
    epoch = float(tls_results.T0)
    phase = ((t - epoch + period / 2) % period) - period / 2
    in_transit = np.abs(phase) <= duration / 2
    if in_transit.sum() < 2 or (~in_transit).sum() < 10:
        return {"sinusoid_preferred": None, "best_sine_period": np.nan,
                "bic_improvement": np.nan, "oot_scatter_over_depth": np.nan}
    box_x = np.column_stack((np.ones(len(t)), -in_transit.astype(float)))
    box_coef, *_ = np.linalg.lstsq(box_x, y, rcond=None)
    box_resid = y - box_x @ box_coef
    rss_box = max(float(np.sum(box_resid**2)), 1e-30)
    best = None
    for sine_period in (period / 2, period, 2 * period):
        angle = 2 * np.pi * (t - t[0]) / sine_period
        matrix = np.column_stack((np.ones(len(t)), np.sin(angle), np.cos(angle)))
        coef, *_ = np.linalg.lstsq(matrix, y, rcond=None)
        residual = y - matrix @ coef
        rss = max(float(np.sum(residual**2)), 1e-30)
        bic = len(t) * np.log(rss / len(t)) + 3 * np.log(len(t))
        if best is None or bic < best[0]:
            best = (bic, sine_period)
    bic_box = len(t) * np.log(rss_box / len(t)) + 2 * np.log(len(t))
    bic_improvement = float(bic_box - best[0])  # positive favors sine model
    median_out = float(np.median(y[~in_transit]))
    oot_scatter = 1.4826 * float(np.median(np.abs(y[~in_transit] - median_out)))
    depth = max(float(np.median(y[~in_transit]) - np.median(y[in_transit])), 1e-12)
    return {"sinusoid_preferred": bool(bic_improvement > 10),
            "best_sine_period": float(best[1]), "bic_improvement": bic_improvement,
            "oot_scatter_over_depth": float(oot_scatter / depth)}


def compare_folded_box_with_smooth(lc, tls_results, n_bins=120):
    """Compare a box-shaped transit against a smooth periodic folded profile.

    The cadence-level sine diagnostic can miss coherent-looking broad waves
    when sectors are separated by long gaps. Comparing robust phase-bin
    medians tests the morphology shown in the folded candidate plot directly.
    Positive delta-BIC favors the smooth model.
    """
    t = np.asarray(lc.time.value, dtype=float)
    y = np.asarray(lc.flux.value, dtype=float)
    valid = np.isfinite(t) & np.isfinite(y)
    t, y = t[valid], y[valid]
    period = float(tls_results.period)
    duration = float(tls_results.duration)
    epoch = float(tls_results.T0)
    empty = {"folded_smooth_preferred": None,
             "folded_smooth_bic_improvement": np.nan,
             "folded_shape_bins": 0}
    if len(t) < 100 or not np.isfinite(period) or period <= 0 or duration <= 0:
        return empty

    phase = ((t - epoch + 0.5 * period) % period) / period - 0.5
    phase_bins, flux_bins = _phase_bin_numpy(phase, y, n_bins)
    n = len(phase_bins)
    in_transit = np.abs(phase_bins) <= 0.5 * duration / period
    if n < 25 or in_transit.sum() < 2 or (~in_transit).sum() < 15:
        return {**empty, "folded_shape_bins": int(n)}

    box_design = np.column_stack((np.ones(n), -in_transit.astype(float)))
    box_coef, *_ = np.linalg.lstsq(box_design, flux_bins, rcond=None)
    box_residual = flux_bins - box_design @ box_coef
    rss_box = max(float(np.sum(box_residual ** 2)), 1e-30)

    columns = [np.ones(n)]
    for harmonic in (1, 2, 3):
        angle = 2.0 * np.pi * harmonic * phase_bins
        columns.extend((np.sin(angle), np.cos(angle)))
    smooth_design = np.column_stack(columns)
    smooth_coef, *_ = np.linalg.lstsq(smooth_design, flux_bins, rcond=None)
    smooth_residual = flux_bins - smooth_design @ smooth_coef
    rss_smooth = max(float(np.sum(smooth_residual ** 2)), 1e-30)

    bic_box = n * np.log(rss_box / n) + 2 * np.log(n)
    bic_smooth = n * np.log(rss_smooth / n) + smooth_design.shape[1] * np.log(n)
    improvement = float(bic_box - bic_smooth)
    return {"folded_smooth_preferred": bool(improvement > 10.0),
            "folded_smooth_bic_improvement": improvement,
            "folded_shape_bins": int(n)}


EVENT_LOG = os.path.join(CACHE_DIR, "event_candidates.csv")


def record_event_candidates(tic_id, events, pairs):
    if not events and not pairs:
        return
    os.makedirs(CACHE_DIR, exist_ok=True)
    fields = ["tic_id", "candidate_type", "event1_btjd", "event2_btjd",
              "separation_days", "period_aliases_days", "duration_hours",
              "depth_ppt", "snr", "red_noise_ppt", "n_in", "n_out", "status"]
    if os.path.exists(EVENT_LOG) and os.path.getsize(EVENT_LOG) > 0:
        try:
            with open(EVENT_LOG, newline="", encoding="utf-8-sig") as existing:
                reader = csv.DictReader(existing)
                old_fields = reader.fieldnames or []
                old_rows = list(reader)
            if any(field not in old_fields for field in fields):
                tmp_path = EVENT_LOG + ".tmp"
                with open(tmp_path, "w", newline="", encoding="utf-8") as migrated:
                    writer = csv.DictWriter(migrated, fieldnames=fields)
                    writer.writeheader()
                    for old_row in old_rows:
                        writer.writerow({field: old_row.get(field, "") for field in fields})
                os.replace(tmp_path, EVENT_LOG)
        except (OSError, csv.Error) as exc:
            raise RuntimeError(f"Could not safely update event log schema at {EVENT_LOG}: {exc}") from exc
    new_file = not os.path.exists(EVENT_LOG) or os.path.getsize(EVENT_LOG) == 0
    with open(EVENT_LOG, "a", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        if new_file:
            writer.writeheader()
        paired_centers = [value for pair in pairs
                          for value in (pair["first_event_btjd"], pair["second_event_btjd"])]
        for event in events:
            in_pair = any(abs(event["mid_time_btjd"] - center) < 1e-6 for center in paired_centers)
            writer.writerow({
                "tic_id": int(tic_id), "candidate_type": "event_in_pair" if in_pair else "single_event",
                "event1_btjd": event["mid_time_btjd"], "event2_btjd": "",
                "separation_days": "", "period_aliases_days": "",
                "duration_hours": event["duration_days"] * 24,
                "depth_ppt": event["depth"] * 1e3, "snr": event["snr"],
                "red_noise_ppt": event.get("red_noise", 0.0) * 1e3,
                "n_in": event["n_in"], "n_out": event["n_out"],
                "status": "PERIOD_UNCONSTRAINED_NEEDS_FOLLOWUP",
            })
        for pair in pairs:
            writer.writerow({
                "tic_id": int(tic_id), "candidate_type": "two_event_pair",
                "event1_btjd": pair["first_event_btjd"], "event2_btjd": pair["second_event_btjd"],
                "separation_days": pair["separation_days"],
                "period_aliases_days": ";".join(f"{p:.6f}" for p in pair["period_aliases_days"]),
                "duration_hours": pair["duration_days"] * 24,
                "depth_ppt": pair["depth"] * 1e3, "snr": pair["snr_min"],
                "red_noise_ppt": "",
                "n_in": "", "n_out": "", "status": "POSSIBLE_PAIR_PERIOD_ALIASES_NEED_FOLLOWUP",
            })


def plot_event_candidates(lc, events, tic_id):
    """Plot screened short-duration events for a vetted periodic target."""
    if not events:
        return
    t = np.asarray(lc.time.value, dtype=float)
    y = np.asarray(lc.flux.value, dtype=float)
    fig, (ax, list_ax) = plt.subplots(
        2, 1, figsize=(14, 7), gridspec_kw={"height_ratios": [3, 1.5]}
    )
    ax.plot(t, y, "k.", ms=1, alpha=0.4, rasterized=True)
    windows = sorted((event["mid_time_btjd"] - event["duration_days"] / 2,
                      event["mid_time_btjd"] + event["duration_days"] / 2)
                     for event in events)
    merged = []
    for start, end in windows:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    for start, end in merged:
        ax.axvspan(start, end, color="tab:red", alpha=0.16, linewidth=0)
    ax.set(xlabel="BTJD", ylabel="Normalized flux",
           title=f"TIC {tic_id}: short-duration event candidates (period not established)")

    ranked = sorted(events, key=lambda event: event["snr"], reverse=True)[:12]
    list_ax.axis("off")
    list_ax.text(0.0, 1.0,
                 "Top event candidates (full measurements are in event_candidates.csv)",
                 transform=list_ax.transAxes, va="top", fontsize=10, weight="bold")
    lines = ["rank   BTJD       duration   depth (ppt)   local SNR   red noise (ppt)"]
    lines.extend(
        f"{rank:>4}  {event['mid_time_btjd']:>9.2f}  "
        f"{event['duration_days']*24:>7.2f} h  "
        f"{event['depth']*1e3:>9.2f}      {event['snr']:>7.1f}  "
        f"{event.get('red_noise', 0.0)*1e3:>10.2f}"
        for rank, event in enumerate(ranked, 1)
    )
    list_ax.text(0.0, 0.86, "\n".join(lines), transform=list_ax.transAxes,
                 va="top", family="monospace", fontsize=9)
    fig.tight_layout()
    os.makedirs(SAVE_DIR, exist_ok=True)
    path = os.path.join(SAVE_DIR, f"TIC{tic_id}_event_candidates.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  -> Event-search plot saved to {path}")


MASK_MARGIN_FACTOR = 0.75  # mask +/- this many transit durations around each predicted center

def mask_transits(lc, period, epoch, duration, margin_factor=MASK_MARGIN_FACTOR):
    t = lc.time.value
    if period <= 0 or np.isnan(period) or duration <= 0 or np.isnan(duration):
        return lc
    half_window = margin_factor * duration
    phase = ((t - epoch + period / 2) % period) - period / 2
    in_transit = np.abs(phase) < half_window
    print(f"     masking {in_transit.sum()} of {len(t)} points in-transit "
          f"(P={period:.4f}d, dur={duration*24:.2f}h) before re-searching residual", flush=True)
    return lc[~in_transit]

def _phase_bin_numpy(phase, flux, n_bins, phase_range=None):
    phase = np.asarray(phase, dtype=float)
    flux = np.asarray(flux, dtype=float)

    valid = np.isfinite(phase) & np.isfinite(flux)

    phase = phase[valid]
    flux = flux[valid]

    if len(phase) == 0:
        return np.array([]), np.array([])

    if phase_range is None:
        phase = ((phase + 0.5) % 1.0) - 0.5
        phase_min, phase_max = -0.5, 0.5
    else:
        phase_min, phase_max = map(float, phase_range)
        in_range = (phase >= phase_min) & (phase <= phase_max)
        phase, flux = phase[in_range], flux[in_range]
        if len(phase) == 0 or phase_max <= phase_min:
            return np.array([]), np.array([])

    edges = np.linspace(phase_min, phase_max, int(n_bins) + 1)

    indices = np.digitize(phase, edges) - 1

    indices = np.clip(indices, 0, int(n_bins) - 1)

    binned_phase = []
    binned_flux = []

    for i in range(int(n_bins)):

        mask = indices == i

        if not np.any(mask):
            continue
        binned_phase.append(
            np.median(phase[mask])
        )

        binned_flux.append(
            np.median(flux[mask])
        )

    return (
        np.asarray(binned_phase),
        np.asarray(binned_flux),
    )


def _phase_distance(phase, center):
    return np.abs(
        ((phase - center + 0.5) % 1.0) - 0.5
    )


def vet_candidate(lc, tls_results):

    period = float(tls_results.period)
    epoch = float(tls_results.T0)
    duration = float(tls_results.duration)
    depth = 1.0 - float(tls_results.depth)
    cadence_days = float(np.nanmedian(np.diff(np.asarray(lc.time.value, dtype=float))))
    # A handful of samples is not enough to distinguish a transit from a
    # cadence-scale glitch or smooth variation.
    duration_cadences = duration / cadence_days if cadence_days > 0 else 0.0
    cadence_resolved = bool(
        np.isfinite(duration_cadences) and duration_cadences >= MIN_DURATION_CADENCES
    )

    if (
        not np.isfinite(period)
        or not np.isfinite(epoch)
        or not np.isfinite(duration)
        or period <= 0
        or duration <= 0
        or depth <= 0
    ):
        return {
            "period": period,
            "epoch": epoch,
            "depth": depth,
            "duration": duration,
            "odd_even_diff": np.nan,
            "secondary_depth": np.nan,
            "odd_even_ok": False,
            "secondary_ok": False,
            "passed": False,
            "resolvable": False,
            "cadence_days": cadence_days,
            "duration_cadences": duration_cadences,
            "cadence_resolved": False,
            "primary_depth": np.nan,
            "primary_ok": False,
        }

    MIN_BINS_ACROSS_TRANSIT = 6
    BIN_COUNT_CAP = 2000

    n_bins_2x = int(
        np.clip(
            MIN_BINS_ACROSS_TRANSIT * (2.0 * period) / duration,
            30,
            BIN_COUNT_CAP,
        )
    )

    n_bins_1x = int(
        np.clip(
            MIN_BINS_ACROSS_TRANSIT * period / duration,
            50,
            BIN_COUNT_CAP,
        )
    )

    print(
        f"     vetting phase bins: "
        f"2x={n_bins_2x}, 1x={n_bins_1x}",
        flush=True,
    )
    print(
        f"     fitted duration spans {duration_cadences:.2f} cadences "
        f"(need >={MIN_DURATION_CADENCES:.0f} for a resolved duration)", flush=True,
    )
    time = np.asarray(
        lc.time.value,
        dtype=float,
    )

    flux = np.asarray(
        lc.flux.value,
        dtype=float,
    )

    valid = (
        np.isfinite(time)
        & np.isfinite(flux)
    )

    time = time[valid]
    flux = flux[valid]

    if len(time) < 100:
        return {
            "period": period,
            "epoch": epoch,
            "depth": depth,
            "duration": duration,
            "odd_even_diff": np.nan,
            "secondary_depth": np.nan,
            "odd_even_ok": False,
            "secondary_ok": False,
            "passed": False,
            "resolvable": False,
            "cadence_days": cadence_days,
            "duration_cadences": duration_cadences,
            "cadence_resolved": False,
            "primary_depth": np.nan,
            "primary_ok": False,
        }

    phase_2x = (
        (time - epoch) / (2.0 * period)
    )

    phase_2x = (
        phase_2x + 0.5
    ) % 1.0 - 0.5

    phases_2x, flux_2x = _phase_bin_numpy(
        phase_2x,
        flux,
        n_bins_2x,
    )

    half_width_2x = (
        0.5 * duration / (2.0 * period)
    )

    primary_mask = (
        _phase_distance(
            phases_2x,
            0.0,
        )
        < half_width_2x
    )

    secondary_mask_2x = (
        _phase_distance(
            phases_2x,
            0.5,
        )
        < half_width_2x
    )

    outside_mask = (
        ~primary_mask
        & ~secondary_mask_2x
    )

    resolvable_2x = (
        np.any(primary_mask)
        and np.any(outside_mask)
    )

    if resolvable_2x:

        median_out = np.median(
            flux_2x[outside_mask]
        )

        depth_even = (
            median_out
            - np.median(flux_2x[primary_mask])
        )
        # Flat/noise-only folds fail even if odd/even and secondary checks are
        # trivially consistent. Compare primary depth with TLS and local scatter.
        scatter_out = 1.4826 * np.median(np.abs(flux_2x[outside_mask] - median_out))
        n_primary_bins = int(np.sum(primary_mask))
        primary_ok = primary_transit_passes(
            measured_depth=depth_even, fitted_depth=depth,
            out_of_transit_scatter=scatter_out, n_primary_bins=n_primary_bins,
            cadence_days=cadence_days, duration_days=duration,
        )

        # A positive depth against the global folded baseline is not enough:
        # smooth stellar variability can make a broad trough look transit-like.
        # Require the fitted transit core to be distinctly lower than nearby
        # phase-folded shoulders, outside ingress/egress but close enough to
        # represent the local continuum.
        distance_days_2x = _phase_distance(phases_2x, 0.0) * (2.0 * period)
        core_mask = distance_days_2x <= 0.25 * duration
        shoulder_mask = (
            (distance_days_2x >= 0.75 * duration)
            & (distance_days_2x <= 2.5 * duration)
            & outside_mask
        )
        core_values = flux_2x[core_mask & np.isfinite(flux_2x)]
        shoulder_values = flux_2x[shoulder_mask & np.isfinite(flux_2x)]
        if len(core_values) >= 2 and len(shoulder_values) >= 3:
            local_transit_depth = float(np.median(shoulder_values) - np.median(core_values))
            local_depth_noise = scatter_out / np.sqrt(len(core_values))
            local_shape_ok = bool(
                local_transit_depth >= max(0.25 * depth, 2.0 * local_depth_noise)
            )
        else:
            local_transit_depth = np.nan
            local_shape_ok = False

        if np.any(secondary_mask_2x):

            depth_odd = (
                median_out
                - np.median(flux_2x[secondary_mask_2x])
            )

            odd_even_diff = (
                abs(depth_even - depth_odd)
                / max(abs(depth_even), 1e-6)
            )

        else:

            depth_odd = np.nan
            odd_even_diff = np.nan
        if np.isfinite(odd_even_diff):

            odd_even_ok = (
                odd_even_diff < 0.5
            )

        else:

            odd_even_ok = False

    else:

        depth_even = np.nan
        depth_odd = np.nan
        odd_even_diff = np.nan
        odd_even_ok = False
        primary_ok = False
        local_transit_depth = np.nan
        local_shape_ok = False
    phase_1x = (
        (time - epoch) / period
    )

    phase_1x = (
        phase_1x + 0.5
    ) % 1.0 - 0.5

    phases_1x, flux_1x = _phase_bin_numpy(
        phase_1x,
        flux,
        n_bins_1x,
    )
    half_width_1x = (
        0.5 * duration / period
    )

    secondary_mask = (
        _phase_distance(
            phases_1x,
            0.5,
        )
        < half_width_1x
    )

    outside_secondary = (
        ~secondary_mask
    )

    resolvable_1x = (
        np.any(secondary_mask)
        and np.any(outside_secondary)
    )

    if resolvable_1x:

        median_out_s = np.median(
            flux_1x[outside_secondary]
        )

        secondary_depth = (
            median_out_s
            - np.median(flux_1x[secondary_mask])
        )
        secondary_depth_abs = abs(
            secondary_depth
        )

        secondary_ok = (
            secondary_depth_abs
            < 0.3 * abs(depth)
        )

    else:

        secondary_depth = np.nan
        secondary_ok = False
    resolvable = (
        resolvable_2x
        and resolvable_1x
    )

    passed = (
        resolvable
        and cadence_resolved
        and primary_ok
        and local_shape_ok
        and odd_even_ok
        and secondary_ok
    )
    print(
        f"     vetting depth: "
        f"{depth * 1e3:.3f} ppt",
        flush=True,
    )

    if np.isfinite(odd_even_diff):

        print(
            f"     odd/even difference: "
            f"{odd_even_diff:.3f}",
            flush=True,
        )

    else:

        print(
            "     odd/even difference: unresolved",
            flush=True,
        )

    if np.isfinite(secondary_depth):

        print(
            f"     secondary depth: "
            f"{secondary_depth * 1e3:.3f} ppt",
            flush=True,
        )

    else:

        print(
            "     secondary depth: unresolved",
            flush=True,
        )

    if np.isfinite(local_transit_depth):
        print(
            f"     local core-vs-shoulder depth: {local_transit_depth * 1e3:.3f} ppt "
            f"({'PASSED' if local_shape_ok else 'FAILED'})",
            flush=True,
        )
    else:
        print("     local core-vs-shoulder shape: unresolved", flush=True)

    print(
        f"     internal transit-shape screen: "
        f"{'PASSED' if passed else 'FAILED'} (novelty not checked)",
        flush=True,
    )

    return {
        "period": period,
        "epoch": epoch,
        "depth": depth,
        "duration": duration,
        "odd_even_diff": odd_even_diff,
        "secondary_depth": secondary_depth,
        "odd_even_ok": odd_even_ok,
        "secondary_ok": secondary_ok,
        "passed": passed,
        "resolvable": resolvable,
        "cadence_days": cadence_days,
        "duration_cadences": duration_cadences,
        "cadence_resolved": cadence_resolved,
        "primary_depth": depth_even,
        "primary_ok": primary_ok,
        "local_transit_depth": local_transit_depth,
        "local_shape_ok": local_shape_ok,
    }

def plot_candidate(lc, tls_results, vet, tic_id, pass_suffix=""):
    period = vet["period"]
    epoch = vet["epoch"]
    duration = vet["duration"]
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), gridspec_kw={'height_ratios': [1, 2]})
    t = lc.time.value
    y = lc.flux.value
    axes[0].plot(t, y, 'k.', markersize=1, alpha=0.6)
    cadence = float(vet.get("cadence_days", np.nan))
    transit_times = np.arange(epoch, t[-1] + period, period)
    transit_times = transit_times[(transit_times >= t[0]) & (transit_times <= t[-1])]
    # Mark only predicted transits with nearby observations; drawing thousands
    # of unobserved epochs across sector gaps turns the time series solid red.
    sorted_t = np.sort(np.asarray(t, dtype=float))
    tolerance = max(duration / 2 + (cadence if np.isfinite(cadence) else 0.0), 0.0)
    for tt in transit_times:
        pos = np.searchsorted(sorted_t, tt)
        nearest = min((abs(sorted_t[j] - tt) for j in (pos - 1, pos) if 0 <= j < len(sorted_t)),
                      default=np.inf)
        if nearest <= tolerance:
            axes[0].axvline(tt, color='r', alpha=0.22, lw=0.8)
    axes[0].set_xlabel("Time (BTJD)")
    axes[0].set_ylabel("Normalised flux")
    title_suffix = f" [{pass_suffix}]" if pass_suffix else ""
    axes[0].set_title(f"TIC {tic_id}{title_suffix}: P={period:.3f} d  Depth={vet['depth']*1e3:.2f} ppt")
    phase = ((np.asarray(t, dtype=float) - epoch + period / 2) % period) / period - 0.5
    flux = np.asarray(y, dtype=float)
    # Keep enough context to see an unexpectedly short fit against the full
    # transit shape; scale the binned view to the displayed window.
    window_half_phase = max(2 * duration / period, 0.06)
    in_view = np.abs(phase) <= window_half_phase
    axes[1].scatter(phase[in_view], flux[in_view], c='k', alpha=0.35, s=5,
                    rasterized=True, label=f"{int(in_view.sum())} cadences")
    plot_n_bins = 80
    binned_phase, binned_flux = _phase_bin_numpy(
        phase[in_view], flux[in_view], plot_n_bins,
        phase_range=(-window_half_phase, window_half_phase),
    )
    if len(binned_phase) > 0:
        axes[1].scatter(binned_phase, binned_flux, c='r', s=20, zorder=5,
                        label=f'{len(binned_phase)} occupied bins')
        axes[1].legend(loc='best')

    axes[1].set_xlabel("Phase")
    axes[1].set_ylabel("Normalised flux")
    axes[1].set_xlim(-window_half_phase, window_half_phase)
    duration_note = "duration under-resolved" if not vet.get("cadence_resolved", False) else "duration resolved"
    expected_hours = vet.get("expected_duration_hours")
    expected_note = (f"; expected {expected_hours:.2f} h "
                     f"({vet.get('duration_ratio_to_expected', np.nan):.2f}x fit/expected)"
                     if expected_hours is not None else "")
    axes[1].set_title(
        f"Folded transit: T14={duration*24:.2f} h ({duration_note}{expected_note}); "
        f"internal screen passed={vet['passed']}; novelty unchecked"
    )
    plt.tight_layout()
    os.makedirs(SAVE_DIR, exist_ok=True)
    fname_suffix = f"_{pass_suffix.replace(' ', '')}" if pass_suffix else ""
    fname = os.path.join(SAVE_DIR, f"TIC{tic_id}{fname_suffix}_candidate.png")
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  -> Plot saved to {fname}")

# -----------------------------------------------------------------
# Main
# -----------------------------------------------------------------
def load_targets_file(path):
    """Read a selector CSV with tic_id or a plain one-TIC-per-line list."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        sample = f.read(4096)
        f.seek(0)
        if "," in sample:
            reader = csv.DictReader(f)
            column = next((c for c in (reader.fieldnames or [])
                           if c and c.strip().lower().replace("_", " ") in ("tic id", "tic", "ticid")), None)
            values = [row.get(column, "") for row in reader] if column else []
        else:
            values = [line.strip() for line in f if line.strip()]
    targets = []
    for value in values:
        digits = "".join(ch for ch in str(value) if ch.isdigit())
        if digits and int(digits) > 0:
            targets.append(int(digits))
    return list(dict.fromkeys(targets))
RESULTS_LOG = os.path.join(CACHE_DIR, "processed_targets.csv")
CANDIDATE_LOG = os.path.join(CACHE_DIR, "candidate_signals.csv")

def load_processed():
    if not os.path.exists(RESULTS_LOG):
        return set()
    with open(RESULTS_LOG) as f:
        return {line.strip() for line in f if line.strip()}

def mark_processed(tic_id):
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(RESULTS_LOG, "a") as f:
        f.write(f"{tic_id}\n")

def record_candidate_signal(tic_id, search_pass, period, epoch, depth, duration, sde,
                           coverage_frac, n_obs, basic_gates_passed, vet=None, variability=None,
                           expected_duration_hours=None, duration_ratio_to_expected=None,
                           duration_matches_expected=None, folded_shape=None):
    """Persist TLS detections for follow-up review, including signals failing basic gates."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    fields = ["tic_id", "search_pass", "period_days", "epoch_btjd", "depth",
              "duration_days", "sde", "coverage_fraction", "observed_transits",
              "duration_cadences", "cadence_resolved", "tls_initial_duration_hours",
              "duration_refit_used", "duration_refit_snr",
              "expected_duration_hours", "duration_ratio_to_expected",
              "duration_matches_expected",
              "basic_gates_passed", "initial_vet_passed", "initial_vet_resolvable",
              "internal_transit_shape_passed", "novelty_status", "planet_status",
              "odd_even_diff", "secondary_depth", "sinusoid_preferred",
              "best_sine_period", "sinusoid_bic_improvement", "oot_scatter_over_depth",
              "folded_smooth_preferred", "folded_smooth_bic_improvement",
              "folded_shape_bins"]
    # Extend older candidate logs without discarding rows or misaligning CSV columns.
    if os.path.exists(CANDIDATE_LOG):
        try:
            with open(CANDIDATE_LOG, newline="", encoding="utf-8-sig") as existing:
                reader = csv.DictReader(existing)
                old_fields = reader.fieldnames or []
                old_rows = list(reader)
            if any(field not in old_fields for field in fields):
                tmp_path = CANDIDATE_LOG + ".tmp"
                with open(tmp_path, "w", newline="", encoding="utf-8") as migrated:
                    writer = csv.DictWriter(migrated, fieldnames=fields)
                    writer.writeheader()
                    for old_row in old_rows:
                        old_row.setdefault("internal_transit_shape_passed", old_row.get("initial_vet_passed", ""))
                        old_row.setdefault("novelty_status", "NOT_CHECKED")
                        old_row.setdefault("planet_status", "NOT_ESTABLISHED")
                        writer.writerow({field: old_row.get(field, "") for field in fields})
                os.replace(tmp_path, CANDIDATE_LOG)
        except (OSError, csv.Error) as exc:
            raise RuntimeError(f"Could not safely update candidate log schema at {CANDIDATE_LOG}: {exc}") from exc
    expected_key = (f"{float(expected_duration_hours):.3f}"
                    if expected_duration_hours is not None else "")
    key = (str(tic_id), str(search_pass), f"{float(period):.6f}", expected_key)
    if os.path.exists(CANDIDATE_LOG):
        try:
            with open(CANDIDATE_LOG, newline="") as existing:
                for old in csv.DictReader(existing):
                    if (old.get("tic_id"), old.get("search_pass"),
                        f"{float(old.get('period_days') or 0):.6f}",
                        f"{float(old.get('expected_duration_hours') or 0):.3f}"
                        if old.get("expected_duration_hours") else "") == key:
                        return
        except (OSError, ValueError, csv.Error):
            pass
    row = {
        "tic_id": int(tic_id), "search_pass": int(search_pass),
        "period_days": float(period), "epoch_btjd": float(epoch), "depth": float(depth),
        "duration_days": float(duration), "sde": float(sde),
        "coverage_fraction": float(coverage_frac), "observed_transits": int(n_obs),
        "duration_cadences": vet.get("duration_cadences", "") if vet else "",
        "cadence_resolved": vet.get("cadence_resolved", "") if vet else "",
        "tls_initial_duration_hours": vet.get("tls_initial_duration_hours", "") if vet else "",
        "duration_refit_used": vet.get("duration_refit_used", "") if vet else "",
        "duration_refit_snr": vet.get("duration_refit_snr", "") if vet else "",
        "expected_duration_hours": expected_duration_hours if expected_duration_hours is not None else "",
        "duration_ratio_to_expected": duration_ratio_to_expected if duration_ratio_to_expected is not None else "",
        "duration_matches_expected": duration_matches_expected if duration_matches_expected is not None else "",
        "basic_gates_passed": bool(basic_gates_passed),
        "initial_vet_passed": vet.get("passed", "") if vet else "",
        "initial_vet_resolvable": vet.get("resolvable", "") if vet else "",
        "internal_transit_shape_passed": vet.get("passed", "") if vet else "",
        "novelty_status": "NOT_CHECKED",
        "planet_status": "NOT_ESTABLISHED",
        "odd_even_diff": vet.get("odd_even_diff", "") if vet else "",
        "secondary_depth": vet.get("secondary_depth", "") if vet else "",
        "sinusoid_preferred": variability.get("sinusoid_preferred", "") if variability else "",
        "best_sine_period": variability.get("best_sine_period", "") if variability else "",
        "sinusoid_bic_improvement": variability.get("bic_improvement", "") if variability else "",
        "oot_scatter_over_depth": variability.get("oot_scatter_over_depth", "") if variability else "",
        "folded_smooth_preferred": folded_shape.get("folded_smooth_preferred", "") if folded_shape else "",
        "folded_smooth_bic_improvement": folded_shape.get("folded_smooth_bic_improvement", "") if folded_shape else "",
        "folded_shape_bins": folded_shape.get("folded_shape_bins", "") if folded_shape else "",
    }
    header = not os.path.exists(CANDIDATE_LOG) or os.path.getsize(CANDIDATE_LOG) == 0
    with open(CANDIDATE_LOG, "a", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        if header:
            writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Search TESS light curves for transit-like signals.")
    parser.add_argument(
        "--tic", nargs="+", metavar="TIC",
        help="Search one or more TIC IDs directly; separate IDs with spaces or commas",
    )
    parser.add_argument("--targets-file", help="CSV with tic_id or one TIC ID per line")
    parser.add_argument("--limit", type=int, default=0, help="Maximum targets to process")
    parser.add_argument("--period-max", type=float, default=PERIOD_MAX,
                        help=f"Maximum periodic-search period in days (default: {PERIOD_MAX:g}; capped by baseline)")
    parser.add_argument("--expected-duration-hours", type=float,
                        help="Known transit duration in hours for a benchmark; fitted durations outside the tolerance fail the basic gate")
    parser.add_argument("--duration-tolerance-frac", type=float, default=0.5,
                        help="Allowed fractional difference from --expected-duration-hours (default: 0.5)")
    parser.add_argument("--skip-event-search", action="store_true",
                        help="Skip the separate single/two-event dip scan")
    parser.add_argument("--fast", action="store_true",
                        help="Allow the BLS pre-triage to skip TLS when its quick scan is weak (faster, lower recall)")
    args = parser.parse_args()
    if not np.isfinite(args.period_max) or args.period_max < PERIOD_MIN:
        parser.error(f"--period-max must be finite and at least {PERIOD_MIN:g} days")
    if args.expected_duration_hours is not None and (
            not np.isfinite(args.expected_duration_hours) or args.expected_duration_hours <= 0):
        parser.error("--expected-duration-hours must be finite and positive")
    if (not np.isfinite(args.duration_tolerance_frac)
            or not 0 <= args.duration_tolerance_frac < 1):
        parser.error("--duration-tolerance-frac must be finite and in [0, 1)")
    if args.tic is not None and args.targets_file:
        parser.error("use either --tic or --targets-file, not both")
    direct_targets = []
    if args.tic is not None:
        for group in args.tic:
            for value in group.split(","):
                value = value.strip()
                if not value:
                    continue
                match = re.fullmatch(r"(?:TIC)?(\d+)", value, flags=re.IGNORECASE)
                if not match or int(match.group(1)) <= 0:
                    parser.error(f"invalid TIC ID: {value!r}; use positive integers")
                direct_targets.append(int(match.group(1)))
        direct_targets = list(dict.fromkeys(direct_targets))
        if not direct_targets:
            parser.error("--tic requires at least one TIC ID")
    selected_targets = (direct_targets if args.tic is not None else
                        load_targets_file(args.targets_file) if args.targets_file else TARGET_LIST)
    if args.limit > 0:
        selected_targets = selected_targets[:args.limit]
    processed = load_processed()
    # An explicit single-TIC request is an intentional rerun even if it is in
    # the batch ledger; batch target lists continue to skip processed TICs.
    remaining = selected_targets if args.tic is not None else [t for t in selected_targets if str(t) not in processed]
    print(f"Searching {len(selected_targets)} stars "
          f"({len(processed)} already done in a previous run, {len(remaining)} remaining).\n")
    for i, tic_id in enumerate(remaining):
        if i > 0:
            time.sleep(3)
        print(f"\n{'='*60}")
        print(f"Processing TIC {tic_id}...")

        download_succeeded = False
        event_plot_data = None
        try:
            try:
                lc, lc_events = get_stitched_lc(tic_id)
                download_succeeded = True
            except Exception as e:
                print(f"  -> Retrieval failed for TIC {tic_id}; it remains unprocessed and can be retried: {type(e).__name__}: {e}", flush=True)
                continue

            if lc is None or len(lc.time) < 100:
                print("  -> Skipped")
                continue

            if len(lc.time) > MAX_POINTS:
                factor = -(-len(lc.time) // MAX_POINTS)
                print(f"  -> Binning by {factor}")
                lc = lc.bin(binsize=factor)
                lc = lc.remove_nans()

            print(f"  -> Light curve: {len(lc.time)} points, span {lc.time[0].value:.2f} - {lc.time[-1].value:.2f}")
            baseline_days = lc.time.value[-1] - lc.time.value[0]
            median_cadence = float(np.median(np.diff(lc.time.value))) if len(lc.time) > 1 else 0.0
            duty_cycle = (len(lc.time) * median_cadence / baseline_days) if baseline_days > 0 else 0.0
            print(f"  -> Observational duty cycle: {duty_cycle*100:.1f}% of the {baseline_days:.0f}-day baseline has data")
            if not args.skip_event_search:
                try:
                    event_candidates = search_dip_events(
                        lc_events.time.value, lc_events.flux.value, lc_events.flux_err.value,
                        min_snr=EVENT_SEARCH_MIN_SNR,
                        max_candidates=EVENT_SEARCH_MAX_CANDIDATES,
                    )
                    event_pairs = pair_dip_events(event_candidates, max_period=args.period_max)
                    record_event_candidates(tic_id, event_candidates, event_pairs)
                    event_plot_data = (lc_events, event_candidates)
                    print(f"  -> Isolated-event scan: {len(event_candidates)} dip(s) above "
                          f"{EVENT_SEARCH_MIN_SNR:.1f} local SNR; showing the top "
                          f"{len(event_pairs)} depth-consistent pair(s) (maximum 50). "
                          "Pairs do not establish a period or planet.", flush=True)
                except Exception as exc:
                    print(f"  -> Isolated-event scan unavailable: {type(exc).__name__}: {exc}", flush=True)
            if duty_cycle < 0.25 * MIN_TRANSIT_COVERAGE_FRAC:
                print("  -> Low global duty cycle reflects long observing gaps; periodic search "
                      "will continue. Candidate coverage is checked within observed sectors.",
                      flush=True)
            lc_search = lc
            for search_pass in range(1, MASK_AND_RESEARCH_PASSES + 1):
                if search_pass > 1:
                    print(f"  -- Pass {search_pass}/{MASK_AND_RESEARCH_PASSES}: re-searching residual "
                          f"({len(lc_search.time)} points left after masking) --")

                if USE_BLS_PRETRIAGE:
                    print("  -> Running BLS pre-triage...", flush=True)
                    t_bls = time.time()
                    try:
                        with time_limit(BLS_TIMEOUT_S, "BLS pre-triage"):
                            bls_passed, peak_snr, best_bls_period = bls_pretriage(
                                lc_search, PERIOD_MIN, args.period_max,
                                SHORT_REGIME_DURATIONS, LONG_REGIME_DURATIONS,
                                split_days=SHORT_LONG_SPLIT_DAYS,
                                n_periods=BLS_N_PERIODS, min_snr=BLS_PEAK_SNR_MIN)
                    except StepTimeout as e:
                        print(f"  -> {e} - stopping search passes for this star.")
                        break
                    if np.isfinite(peak_snr) and np.isfinite(best_bls_period):
                        print(f"  -> BLS pre-triage: peak SNR={peak_snr:.1f} at P~{best_bls_period:.2f}d "
                              f"({time.time()-t_bls:.1f}s)")
                    else:
                        print("  -> BLS pre-triage produced no finite statistic; treating it as "
                              "inconclusive and continuing to TLS.", flush=True)
                    if np.isfinite(peak_snr) and not bls_passed and args.fast:
                        print("  -> BLS pre-triage below threshold; stopping this TLS pass because --fast is enabled.")
                        break
                    if np.isfinite(peak_snr) and not bls_passed:
                        print("  -> BLS pre-triage is weak; continuing to TLS in recall-first mode.")

                print("  -> Running TLS search (this can take several minutes)...", flush=True)
                t_tls = time.time()
                try:
                    with time_limit(TLS_TIMEOUT_S, "TLS search"):
                        tls_results = run_tls(lc_search, period_max=args.period_max)
                except StepTimeout as e:
                    print(f"  -> {e} - stopping search passes for this star.")
                    break
                except Exception as e:
                    print(f"  -> TLS failed: {e}")
                    break
                print(f"  -> TLS done ({time.time()-t_tls:.1f}s)")

                if np.isnan(tls_results.SDE) or tls_results.period == 0:
                    print("  -> No transit found.")
                    break

                period = tls_results.period
                depth = 1.0 - tls_results.depth
                duration = tls_results.duration
                sde = tls_results.SDE
                tls_initial_duration_hours = float(duration) * 24.0
                duration_refit_used = False
                duration_refit_snr = np.nan
                expected_duration_hours = args.expected_duration_hours
                cadence = float(np.nanmedian(np.diff(np.asarray(lc_search.time.value, dtype=float))))
                initial_duration_cadences = duration / cadence if cadence > 0 else 0.0
                if initial_duration_cadences < MIN_DURATION_CADENCES:
                    print(
                        f"  -> TLS duration is short ({initial_duration_cadences:.2f} cadences); "
                        "trying a fixed-period BLS refit over longer durations...", flush=True,
                    )
                    try:
                        with time_limit(CLEAN_STEP_TIMEOUT_S, "duration refit"):
                            refit = refit_short_tls_duration(
                                lc_search, tls_results,
                                expected_duration_hours=expected_duration_hours,
                            )
                    except Exception as exc:
                        refit = None
                        print(f"  -> Duration refit unavailable: {type(exc).__name__}: {exc}", flush=True)
                    if refit is not None:
                        refit_results, duration_refit_snr = refit
                        refit_cadences = refit_results.duration / cadence if cadence > 0 else 0.0
                        refit_depth = 1.0 - refit_results.depth
                        depth_ratio = refit_depth / max(depth, 1e-12)
                        # Do not accept a refit that merely lands on the
                        # minimum-duration search boundary; that is still an
                        # unresolved narrow feature, not evidence for a wider
                        # transit.
                        if (refit_cadences >= 1.15 * MIN_DURATION_CADENCES
                                and refit_results.duration >= 1.25 * duration
                                and 0.5 <= depth_ratio <= 2.0
                                and duration_refit_snr >= 5.0):
                            print(
                                f"  -> BLS duration refit accepted for vetting: "
                                f"{duration*24:.2f} h -> {refit_results.duration*24:.2f} h "
                                f"({refit_cadences:.1f} cadences; SNR={duration_refit_snr:.1f})",
                                flush=True,
                            )
                            tls_results = refit_results
                            period = tls_results.period
                            depth = refit_depth
                            duration = tls_results.duration
                            duration_refit_used = True
                        else:
                            print(
                                f"  -> No reliable wider-duration fit found "
                                f"({refit_results.duration*24:.2f} h, "
                                f"{refit_cadences:.1f} cadences, SNR={duration_refit_snr:.1f}); "
                                "keeping the TLS fit for vetting.", flush=True,
                            )

                coverage_frac, n_obs = transit_coverage(lc_search, tls_results)
                print(f"  -> Period: {period:.4f} d, SDE={sde:.2f}, Depth={depth*1e3:.2f} ppt, "
                      f"Duration={duration*24:.2f} h")
                print(f"  -> Transits with data: {n_obs} ({coverage_frac*100:.1f}%)")
                duration_ratio_to_expected = None
                duration_matches_expected = None
                if expected_duration_hours is not None:
                    duration_ratio_to_expected = duration * 24 / expected_duration_hours
                    duration_matches_expected = (
                        abs(duration_ratio_to_expected - 1.0) <= args.duration_tolerance_frac
                    )
                    print(f"  -> Known-duration check: fitted/expected="
                          f"{duration_ratio_to_expected:.2f} "
                          f"({'within tolerance' if duration_matches_expected else 'outside tolerance'})")
                if depth > 0.1 or depth < 0.0:
                    print(f"  -> NOTE: depth {depth*1e3:.1f} ppt is not a physically plausible "
                          f"planet transit - likely an eclipsing binary or residual normalization issue.")

                passed_all_gates = True
                if coverage_frac < MIN_TRANSIT_COVERAGE_FRAC:
                    print("  -> Coverage fraction too low, skipping.")
                    passed_all_gates = False
                elif n_obs < MIN_OBSERVED_TRANSITS:
                    print(f"  -> Only {n_obs} transits fall inside observing windows; need >= {MIN_OBSERVED_TRANSITS} for the periodic screen.")
                    passed_all_gates = False
                elif sde < SDE_THRESHOLD:
                    print("  -> SDE below threshold, skipping.")
                    passed_all_gates = False
                elif depth > 0.1 or depth < 0.0:
                    print("  -> Depth unrealistic, skipping.")
                    passed_all_gates = False
                elif duration > 0.3 * period:
                    print("  -> Duration too long, skipping.")
                    passed_all_gates = False

                if passed_all_gates:
                    vet = vet_candidate(lc_search, tls_results)
                    vet["tls_initial_duration_hours"] = tls_initial_duration_hours
                    vet["duration_refit_used"] = duration_refit_used
                    vet["duration_refit_snr"] = duration_refit_snr
                    vet["expected_duration_hours"] = expected_duration_hours
                    vet["duration_ratio_to_expected"] = duration_ratio_to_expected
                    vet["duration_matches_expected"] = duration_matches_expected
                    if duration_matches_expected is False:
                        vet["passed"] = False
                        print("  -> Fitted duration disagrees with the supplied known duration; "
                              "the candidate cannot pass this benchmark.")
                    variability = compare_transit_with_sinusoids(lc_search, tls_results)
                    folded_shape = compare_folded_box_with_smooth(lc_search, tls_results)
                    if folded_shape["folded_smooth_preferred"] is True:
                        vet["passed"] = False
                        print(
                            "  -> Folded-shape check FAILED: a smooth periodic model fits "
                            f"better than a transit box (ΔBIC={folded_shape['folded_smooth_bic_improvement']:.1f}); "
                            "the signal is treated as variability for now.", flush=True,
                        )
                    if variability["sinusoid_preferred"] is True:
                        print(f"  -> VARIABILITY CAUTION: sinusoid at {variability['best_sine_period']:.4f} d "
                              f"is preferred over the fixed transit box (ΔBIC={variability['bic_improvement']:.1f}); "
                              "review before prioritizing.")
                    print(f"  -> Out-of-transit scatter/depth: {variability['oot_scatter_over_depth']:.2f} "
                          "(diagnostic only)")
                    if not vet["cadence_resolved"]:
                        print("  -> Fitted duration is under-resolved by the cadence "
                              f"({vet['duration_cadences']:.2f} samples; need >="
                              f"{MIN_DURATION_CADENCES:.0f}).")
                    if vet["resolvable"]:
                        print(f"  -> Odd/even diff: {vet['odd_even_diff']:.2f}, "
                              f"Secondary depth: {vet['secondary_depth']*1e3:.2f} ppt")
                        print(f"  -> Internal transit-shape screen {'PASSED' if vet['passed'] else 'FAILED'}; catalog/literature novelty is not checked.")
                    else:
                        print("  -> Internal screen INCONCLUSIVE - transit too narrow relative to the "
                              "phase-folded bins to resolve odd/even or secondary-eclipse depth. "
                              "Catalog/literature novelty is not checked.")
                    record_candidate_signal(
                        tic_id, search_pass, period, tls_results.T0, depth, duration, sde,
                        coverage_frac, n_obs, passed_all_gates, vet=vet, variability=variability,
                        expected_duration_hours=expected_duration_hours,
                        duration_ratio_to_expected=duration_ratio_to_expected,
                        duration_matches_expected=duration_matches_expected,
                        folded_shape=folded_shape,
                    )
                    if PLOT_ALL and vet["passed"]:
                        plot_candidate(lc_search, tls_results, vet, tic_id,
                                        pass_suffix=f"pass{search_pass}" if search_pass > 1 else "")
                        if search_pass == 1 and event_plot_data is not None:
                            plot_event_candidates(event_plot_data[0], event_plot_data[1], tic_id)

                    if vet["passed"]:
                        # Only mask a signal that passed FULL vetting.
                        if search_pass < MASK_AND_RESEARCH_PASSES:
                            lc_search = mask_transits(lc_search, period, tls_results.T0, duration)
                            if len(lc_search.time) < 100:
                                print("  -> Too few points left after masking - stopping here.")
                                break
                        # If this is the last pass, nothing left to mask.
                    else:
                        print("  -> Vetting failed; not masking and stopping search passes.")
                        break
                else:
                    record_candidate_signal(
                        tic_id, search_pass, period, tls_results.T0, depth, duration, sde,
                        coverage_frac, n_obs, passed_all_gates,
                        expected_duration_hours=expected_duration_hours,
                        duration_ratio_to_expected=duration_ratio_to_expected,
                        duration_matches_expected=duration_matches_expected,
                    )
                    print("  -> Not masking - this result didn't pass the basic gates, so it "
                          "shouldn't get to delete data from the residual search.")
                    break
        finally:
            try:
                if download_succeeded:
                    mark_processed(tic_id)
            finally:
                removed_files, removed_bytes = _cleanup_downloads_for_tic(tic_id)
                if removed_files:
                    print(f"  -> Removed {removed_files} cached light-curve file(s) "
                          f"({removed_bytes / (1024 ** 3):.2f} GiB) for TIC {tic_id}; "
                          "search logs were kept.", flush=True)

    print("\nDone.")
