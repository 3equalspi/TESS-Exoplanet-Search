#!/usr/bin/env python3
"""Independent follow-up checks for a transit-like TESS signal.

This is a triage workflow, not an automated planet confirmation.  It checks
period aliases (including P/2 and 2P), alternating event depths, secondary
events, sector consistency, local phase significance, Gaia neighbours and
TESS pixel diagnostics.  Optional adapters run LEO-Vetter and TRICERATOPS
when installed.

Example for the current candidate:
    python3 post_search_vetting.py --tic 631902776

Optional published vetters (separate installations):
    python3 post_search_vetting.py --tic 631902776 --leo-vetter --triceratops

All conclusions are saved as evidence and flags.  A PASS means only that a
particular screening check did not flag the signal; it is not a planet verdict.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import re
import shutil
import warnings
from pathlib import Path

import lightkurve as lk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.timeseries import BoxLeastSquares

from lightcurve_io import download_search_result

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

DEFAULT_MANIFEST = Path("tess_lc_cache") / "candidate_signals.csv"
TESS_PIXEL_ARCSEC = 21.0


def finite_number(value, default=np.nan):
    try:
        value = float(value)
        return value if np.isfinite(value) else default
    except (TypeError, ValueError):
        return default


def catalog_number(row, key):
    """Read a possibly masked catalog value as a finite float or NaN."""
    try:
        value = row[key]
        if np.ma.is_masked(value):
            return np.nan
        return finite_number(value)
    except (KeyError, TypeError, ValueError):
        return np.nan


def source_id_string(value):
    # Gaia source IDs are 64-bit integers; converting through float can round
    # the last digits and make a target fail to match its own catalog row.
    text = str(value).strip()
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    return text


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def load_candidates(path):
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            try:
                row["tic_id"] = int(row["tic_id"])
                row["search_pass"] = int(row.get("search_pass") or 1)
                row["period_days"] = float(row["period_days"])
                row["epoch_btjd"] = float(row["epoch_btjd"])
                row["duration_days"] = float(row["duration_days"])
                row["depth"] = finite_number(row.get("depth"))
                row["sde"] = finite_number(row.get("sde"))
                if (row["tic_id"] > 0 and row["period_days"] > 0
                        and row["duration_days"] > 0):
                    rows.append(row)
            except (KeyError, TypeError, ValueError):
                continue
    return rows


def choose_candidate(rows, tic, search_pass, period_override=None,
                     epoch_override=None, duration_override=None):
    choices = [r for r in rows if r["tic_id"] == tic]
    if search_pass is not None:
        choices = [r for r in choices if r["search_pass"] == search_pass]
    if not choices and any(v is None for v in
                           (period_override, epoch_override, duration_override)):
        raise SystemExit(
            f"No candidate row for TIC {tic} (pass {search_pass}); supply "
            "--period, --epoch, and --duration to review a custom ephemeris."
        )
    if choices:
        choices.sort(key=lambda r: (r["search_pass"], -finite_number(r.get("sde"), -np.inf)))
        row = dict(choices[0])
    else:
        row = {"tic_id": tic, "search_pass": search_pass or 1,
               "period_days": np.nan, "epoch_btjd": np.nan,
               "duration_days": np.nan, "depth": np.nan, "sde": np.nan}
    for key, override in (("period_days", period_override),
                          ("epoch_btjd", epoch_override),
                          ("duration_days", duration_override)):
        if override is not None:
            row[key] = float(override)
    if not all(np.isfinite(row[k]) and row[k] > 0
               for k in ("period_days", "duration_days")):
        raise SystemExit("Period and duration must be positive finite values.")
    if not np.isfinite(row["epoch_btjd"]):
        raise SystemExit("Epoch must be finite.")
    return row


def search_and_download(tic, source, cache_dir, requested_sectors=None):
    sources = ([(source,)] if source != "auto" else [("SPOC",), ("QLP",)])
    errors = []
    for (author,) in sources:
        try:
            result = lk.search_lightcurve(f"TIC {tic}", mission="TESS", author=author)
            if len(result) == 0:
                continue
            if requested_sectors:
                seq = np.asarray(result.table["sequence_number"], dtype=int)
                keep = np.isin(seq, requested_sectors)
                result = result[keep]
                if len(result) == 0:
                    errors.append(f"{author}: no products in requested sectors")
                    continue
            print(f"  {author}: found {len(result)} light-curve product(s)")
            collection = download_search_result(
                result, lk, str(cache_dir), quality_bitmask="hard"
            )
            if collection is not None and len(collection):
                return list(collection), author
            errors.append(f"{author}: no products downloaded")
        except Exception as exc:
            errors.append(f"{author}: {type(exc).__name__}: {exc}")
            print(f"  {author} retrieval failed: {type(exc).__name__}: {exc}")
    raise RuntimeError("No SPOC or QLP light curves could be loaded. " + " | ".join(errors))


def phase_fold(time, period, epoch):
    return ((time - epoch + 0.5 * period) % period) - 0.5 * period


def detrend_one_sector(raw, period, epoch, duration, sector_fallback, window_days):
    lc = raw.remove_nans().remove_outliers(sigma_lower=15, sigma_upper=8)
    time = np.asarray(lc.time.value, float)
    flux = np.asarray(lc.flux.value, float)
    ferr = np.asarray(lc.flux_err.value, float)
    good = np.isfinite(time) & np.isfinite(flux) & (flux > 0)
    if good.sum() < 30:
        raise ValueError("fewer than 30 finite cadences")
    time, flux, ferr = time[good], flux[good], ferr[good]
    order = np.argsort(time)
    time, flux, ferr = time[order], flux[order], ferr[order]
    med = float(np.nanmedian(flux))
    normalized = flux / med
    ferr = ferr / med
    if not np.all(np.isfinite(ferr)) or np.nanmedian(ferr) <= 0:
        scatter = 1.4826 * np.nanmedian(np.abs(normalized - np.nanmedian(normalized)))
        ferr = np.full_like(normalized, max(scatter, 1e-6))

    # Mask all predicted events before estimating slow instrumental/stellar
    # trends.  The unflattened normalized series is retained for comparison.
    mask = np.abs(phase_fold(time, period, epoch)) < 1.5 * duration
    trend = np.ones_like(normalized)
    try:
        from wotan import flatten
        use = ~mask
        if use.sum() >= 30:
            _, fitted = flatten(
                time[use], normalized[use], method="biweight",
                window_length=window_days, return_trend=True,
                break_tolerance=0.5, edge_cutoff=0.0,
            )
            valid = np.isfinite(fitted) & (fitted > 0)
            if valid.sum() >= 5:
                trend = np.interp(time, time[use][valid], fitted[valid])
    except Exception:
        pass
    detrended = normalized / trend
    finite = np.isfinite(detrended) & np.isfinite(ferr)
    sector = raw.meta.get("SECTOR", getattr(raw, "sector", sector_fallback))
    try:
        sector = int(sector)
    except (TypeError, ValueError):
        sector = int(sector_fallback)
    return {"time": time[finite], "raw": normalized[finite],
            "flux": detrended[finite], "err": ferr[finite], "sector": sector}


def concatenate_sectors(curves, period, epoch, duration, window_days):
    pieces, failures = [], []
    for index, raw in enumerate(curves, start=1):
        try:
            pieces.append(detrend_one_sector(raw, period, epoch, duration, index, window_days))
        except Exception as exc:
            failures.append(f"product {index}: {type(exc).__name__}: {exc}")
    if not pieces:
        raise RuntimeError("No usable light-curve sectors: " + "; ".join(failures))
    arrays = {key: np.concatenate([p[key] for p in pieces])
              for key in ("time", "raw", "flux", "err")}
    arrays["sector"] = np.concatenate([
        np.full(len(piece["time"]), piece["sector"], dtype=int) for piece in pieces
    ])
    order = np.argsort(arrays["time"])
    arrays = {k: v[order] for k, v in arrays.items()}
    arrays["sectors"] = pieces
    arrays["failed_sectors"] = failures
    return arrays


def measure_event(time, flux, err, center, duration, period):
    dt = time - center
    half_window = min(max(2.5 * duration + 0.08, 0.18), 0.45 * period)
    inside = np.abs(dt) <= 0.5 * duration
    outside = (np.abs(dt) >= 0.8 * duration) & (np.abs(dt) <= half_window)
    if inside.sum() < 2 or outside.sum() < 6:
        return None
    # Local linear baseline keeps slow residual slopes from biasing event depth.
    try:
        coef = np.polyfit(dt[outside], flux[outside], 1)
        residual = flux[outside] - np.polyval(coef, dt[outside])
        baseline = np.polyval(coef, dt[inside])
        depth = float(np.nanmedian(baseline - flux[inside]))
        sigma = 1.4826 * np.nanmedian(np.abs(residual - np.nanmedian(residual)))
        depth_err = float(max(sigma, np.nanmedian(err[outside])) / np.sqrt(inside.sum()))
    except Exception:
        depth = float(np.nanmedian(flux[outside]) - np.nanmedian(flux[inside]))
        sigma = 1.4826 * np.nanmedian(np.abs(flux[outside] - np.nanmedian(flux[outside])))
        depth_err = float(max(sigma, np.nanmedian(err[outside])) / np.sqrt(inside.sum()))
    return {"center": float(center), "depth": depth, "error": max(depth_err, 1e-9),
            "n_in": int(inside.sum()), "n_out": int(outside.sum())}


def measure_events(time, flux, err, period, epoch, duration, phase_offset=0.0):
    first = int(np.ceil((np.nanmin(time) - epoch - phase_offset * period) / period))
    last = int(np.floor((np.nanmax(time) - epoch - phase_offset * period) / period))
    events = []
    for cycle in range(first, last + 1):
        center = epoch + (cycle + phase_offset) * period
        item = measure_event(time, flux, err, center, duration, period)
        if item:
            item["cycle"] = cycle
            events.append(item)
    return events


def median_and_error(events):
    if not events:
        return np.nan, np.nan
    vals = np.asarray([e["depth"] for e in events], float)
    errs = np.asarray([e["error"] for e in events], float)
    med = float(np.nanmedian(vals))
    robust = 1.4826 * np.nanmedian(np.abs(vals - med)) / np.sqrt(max(1, len(vals)))
    measurement = np.sqrt(np.nansum(errs ** 2)) / max(1, len(errs))
    return med, float(max(robust, measurement, 1e-9))


def phase_null_test(time, flux, err, period, epoch, duration, observed, trials=100, seed=631902776):
    rng = np.random.default_rng(seed)
    values = []
    for offset in rng.uniform(0.0, 1.0, trials):
        if min(offset, 1.0 - offset) * period < 1.7 * duration:
            continue
        events = measure_events(time, flux, err, period, epoch, duration,
                                phase_offset=float(offset))
        if len(events) >= 3:
            values.append(float(np.nanmedian([e["depth"] for e in events])))
    values = np.asarray(values, float)
    if not len(values):
        return np.nan, values
    return float((1 + np.sum(values >= observed)) / (1 + len(values))), values


def alias_bls(time, flux, err, period, duration):
    model = BoxLeastSquares(time, flux, err)
    result = {}
    for label, alias_period in (("P/2", period / 2.0), ("P", period), ("2P", period * 2.0)):
        if alias_period <= 0 or alias_period > (time[-1] - time[0]) / 2:
            result[label] = {"period": alias_period, "power": np.nan, "best_period": np.nan,
                             "best_duration": np.nan, "best_epoch": np.nan}
            continue
        grid = alias_period * np.linspace(0.97, 1.03, 41)
        max_duration = 0.4 * float(np.min(grid))
        durations = np.unique(np.clip([0.5 * duration, duration, 1.5 * duration],
                                      0.005, max_duration))
        try:
            power = model.power(grid, durations, oversample=5)
            idx = int(np.nanargmax(power.power))
            result[label] = {"period": float(alias_period),
                             "power": float(power.power[idx]),
                             "best_period": float(power.period[idx]),
                             "best_duration": float(power.duration[idx]),
                             "best_epoch": float(power.transit_time[idx])}
        except Exception as exc:
            result[label] = {"period": float(alias_period), "power": np.nan,
                             "best_period": np.nan, "best_duration": np.nan,
                             "best_epoch": np.nan, "error": str(exc)}
    return result


def catalog_context(tic, outdir, skip=False):
    if skip:
        return {"status": "skipped"}
    try:
        from astroquery.mast import Catalogs
        tab = Catalogs.query_criteria(catalog="TIC", ID=int(tic))
        if len(tab) == 0:
            raise RuntimeError("TIC not found in MAST catalog")
        row = tab[0]
        ra, dec = float(row["ra"]), float(row["dec"])
        info = {"tic_id": int(tic), "ra_deg": ra, "dec_deg": dec,
                "tmag": finite_number(row["Tmag"]), "teff_k": finite_number(row["Teff"]),
                "radius_solar": finite_number(row["rad"]), "mass_solar": finite_number(row["mass"]),
                "logg": finite_number(row["logg"]), "gaia_dr3_source_id": str(row["GAIA"])}
        coord = SkyCoord(ra * u.deg, dec * u.deg)
        try:
            from astroquery.gaia import Gaia
            # Include several TESS pixels so Gaia can identify an offset
            # source at the measured transit centroid, if one is catalogued.
            job = Gaia.cone_search_async(coord, radius=180 * u.arcsec)
            gaia = job.get_results()
            target_source = source_id_string(info["gaia_dr3_source_id"])
            gaia_rows = []
            for star in gaia:
                star_ra, star_dec = catalog_number(star, "ra"), catalog_number(star, "dec")
                if not np.isfinite(star_ra + star_dec):
                    continue
                sep = coord.separation(SkyCoord(star_ra * u.deg, star_dec * u.deg)).arcsec
                source_id = source_id_string(star["source_id"])
                astro = {
                    "source_id": source_id,
                    "ra_deg": star_ra,
                    "dec_deg": star_dec,
                    "parallax_mas": catalog_number(star, "parallax"),
                    "parallax_error_mas": catalog_number(star, "parallax_error"),
                    "pmra_masyr": catalog_number(star, "pmra"),
                    "pmra_error_masyr": catalog_number(star, "pmra_error"),
                    "pmdec_masyr": catalog_number(star, "pmdec"),
                    "pmdec_error_masyr": catalog_number(star, "pmdec_error"),
                }
                gaia_rows.append({"source_id": source_id, "separation_arcsec": float(sep),
                                  "astro": astro, "g_mag": catalog_number(star, "phot_g_mean_mag"),
                                  "ruwe": catalog_number(star, "ruwe")})
            target_row = next((item for item in gaia_rows if item["source_id"] == target_source), None)
            target_astrometry = target_row["astro"] if target_row else None
            neighbors = []
            for item in gaia_rows:
                if item["source_id"] == target_source:
                    continue
                astro = item["astro"]
                target_parallax = (target_astrometry or {}).get("parallax_mas", np.nan)
                target_parallax_error = (target_astrometry or {}).get("parallax_error_mas", np.nan)
                delta_parallax = astro["parallax_mas"] - target_parallax
                parallax_sigma = abs(delta_parallax) / math.hypot(
                    astro["parallax_error_mas"], target_parallax_error
                ) if np.isfinite(delta_parallax) and np.isfinite(
                    astro["parallax_error_mas"] + target_parallax_error
                ) and math.hypot(astro["parallax_error_mas"], target_parallax_error) > 0 else np.nan
                delta_pm = math.hypot(
                    astro["pmra_masyr"] - (target_astrometry or {}).get("pmra_masyr", np.nan),
                    astro["pmdec_masyr"] - (target_astrometry or {}).get("pmdec_masyr", np.nan),
                )
                pm_sigma = math.hypot(
                    astro["pmra_error_masyr"], astro["pmdec_error_masyr"],
                    (target_astrometry or {}).get("pmra_error_masyr", np.nan),
                    (target_astrometry or {}).get("pmdec_error_masyr", np.nan),
                )
                pm_significance = delta_pm / pm_sigma if np.isfinite(delta_pm + pm_sigma) and pm_sigma > 0 else np.nan
                parallax_similar = np.isfinite(parallax_sigma) and parallax_sigma < 3
                proper_motion_similar = np.isfinite(pm_significance) and pm_significance < 3
                neighbors.append({
                    **astro, "separation_arcsec": item["separation_arcsec"],
                    "g_mag": item["g_mag"], "ruwe": item["ruwe"],
                    "delta_parallax_mas": delta_parallax,
                    "parallax_difference_sigma": parallax_sigma,
                    "delta_pm_masyr": delta_pm,
                    "proper_motion_difference_sigma": pm_significance,
                    "astrometrically_similar_within_3sigma": bool(parallax_similar and proper_motion_similar),
                    "within_one_tess_pixel": bool(item["separation_arcsec"] < TESS_PIXEL_ARCSEC),
                })
            info["gaia_target_astrometry"] = target_astrometry
            neighbors.sort(key=lambda n: n["separation_arcsec"])
            if neighbors:
                with open(outdir / "gaia_neighbors.csv", "w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(neighbors[0]))
                    writer.writeheader(); writer.writerows(neighbors)
            info["gaia_neighbors"] = neighbors
            info["nearest_gaia_neighbor_arcsec"] = (neighbors[0]["separation_arcsec"]
                                                       if neighbors else None)
            info["subpixel_companion_present"] = any(n["within_one_tess_pixel"] for n in neighbors)
        except Exception as exc:
            info["gaia_query_status"] = f"unavailable: {type(exc).__name__}: {exc}"
        info["status"] = "available"
        return info
    except Exception as exc:
        return {"status": f"unavailable: {type(exc).__name__}: {exc}"}


def pixel_review(tic, coord, arrays, period, epoch, duration, outdir,
                 cache_dir, max_sectors=4):
    if coord is None:
        return {"status": "not_run", "reason": "target coordinates unavailable"}
    requested = sorted(set(int(x) for x in arrays["sector"]))[:max_sectors]
    errors, tpfs = [], []
    try:
        search = lk.search_targetpixelfile(f"TIC {tic}", mission="TESS", author="SPOC",
                                           sector=requested)
        if len(search):
            collection = search.download_all(download_dir=str(cache_dir), quality_bitmask="hard")
            if collection is not None:
                tpfs = [(tpf, "SPOC TPF") for tpf in collection]
    except Exception as exc:
        errors.append(f"SPOC target pixels: {type(exc).__name__}: {exc}")
    if not tpfs:
        try:
            search = lk.search_tesscut(coord, sector=requested)
            if len(search):
                collection = search.download_all(download_dir=str(cache_dir), cutout_size=11,
                                                 quality_bitmask="hard")
                if collection is not None:
                    tpfs = [(tpf, "TESScut FFI cutout") for tpf in collection]
        except Exception as exc:
            errors.append(f"TESScut: {type(exc).__name__}: {exc}")
    if not tpfs:
        return {"status": "unavailable", "errors": errors or ["no pixel products found"]}

    records, images = [], []
    for tpf, product_type in tpfs:
        try:
            t = np.asarray(tpf.time.value, float)
            cube = np.asarray(tpf.flux.value, float)
            if cube.ndim != 3 or len(t) != len(cube):
                continue
            ny, nx = cube.shape[1:]
            x0, y0 = tpf.wcs.world_to_pixel(coord)
            x0, y0 = float(x0), float(y0)
            if not (0 <= x0 < nx and 0 <= y0 < ny):
                x0, y0 = (nx - 1) / 2.0, (ny - 1) / 2.0
            try:
                sector = int(tpf.sector)
            except Exception:
                sector = int(tpf.meta.get("SECTOR", len(records) + 1))
            event_images = []
            first_cycle = int(np.ceil((np.nanmin(t) - epoch) / period))
            last_cycle = int(np.floor((np.nanmax(t) - epoch) / period))
            event_centers = [epoch + cycle * period for cycle in range(first_cycle, last_cycle + 1)]
            for center in event_centers:
                delta = np.abs(t - center)
                inside = (delta <= 0.4 * duration) & np.isfinite(cube).any(axis=(1, 2))
                outside = ((delta >= 0.8 * duration) &
                           (delta <= min(2.5 * duration + 0.08, 0.45 * period)) &
                           np.isfinite(cube).any(axis=(1, 2)))
                if inside.sum() < 2 or outside.sum() < 5:
                    continue
                # Out-of-transit minus in-transit makes a dimming source positive.
                diff = np.nanmedian(cube[outside], axis=0) - np.nanmedian(cube[inside], axis=0)
                if np.isfinite(diff).any():
                    event_images.append(diff)
            if not event_images:
                continue
            difference = np.nanmedian(np.asarray(event_images), axis=0)
            yy, xx = np.mgrid[:ny, :nx]
            finite_diff = difference[np.isfinite(difference)]
            background = float(np.nanmedian(finite_diff))
            noise = float(1.4826 * np.nanmedian(np.abs(finite_diff - background)))
            weights = np.where(np.isfinite(difference),
                               np.clip(difference - background - 2 * noise, 0, None), 0.0)
            if weights.sum() > 0:
                cx, cy = float((weights * xx).sum() / weights.sum()), float((weights * yy).sum() / weights.sum())
                offset = float(np.hypot(cx - x0, cy - y0) * TESS_PIXEL_ARCSEC)
            else:
                cx = cy = offset = np.nan
            centroid_ra = centroid_dec = np.nan
            if np.isfinite(cx + cy):
                try:
                    centroid_sky = tpf.wcs.pixel_to_world(cx, cy)
                    centroid_ra, centroid_dec = float(centroid_sky.ra.deg), float(centroid_sky.dec.deg)
                except Exception:
                    pass
            bootstrap = []
            rng = np.random.default_rng(42 + sector)
            ev = np.asarray(event_images)
            for _ in range(250):
                sample = ev[rng.integers(0, len(ev), len(ev))]
                d = np.nanmedian(sample, axis=0)
                d_background = float(np.nanmedian(d))
                d_noise = float(1.4826 * np.nanmedian(np.abs(d - d_background)))
                wgt = np.where(np.isfinite(d),
                               np.clip(d - d_background - 2 * d_noise, 0, None), 0.0)
                if wgt.sum() > 0:
                    bx, by = (wgt * xx).sum() / wgt.sum(), (wgt * yy).sum() / wgt.sum()
                    bootstrap.append(np.hypot(bx - x0, by - y0) * TESS_PIXEL_ARCSEC)
            offset_err = float(np.std(bootstrap, ddof=1)) if len(bootstrap) > 5 else np.nan

            aperture_depths = {}
            rr = np.hypot(xx - x0, yy - y0)
            for radius in (1.5, 2.5):
                aperture = rr <= radius
                series = np.nansum(cube[:, aperture], axis=1)
                med = np.nanmedian(series)
                if np.isfinite(med) and med != 0:
                    series = series / med
                    depths = [measure_event(t, series, np.full_like(series, 1e-5),
                                            center, duration, period) for center in event_centers]
                    vals = [d["depth"] for d in depths if d]
                    aperture_depths[str(radius)] = float(np.nanmedian(vals)) if vals else np.nan
            records.append({"sector": sector, "product": product_type,
                            "events_used": len(event_images), "centroid_x": cx,
                            "centroid_y": cy, "offset_arcsec": offset,
                            "offset_bootstrap_error_arcsec": offset_err,
                            "centroid_at_cutout_edge": bool(
                                np.isfinite(cx + cy) and
                                (cx <= 1.0 or cy <= 1.0 or cx >= nx - 2.0 or cy >= ny - 2.0)),
                            "centroid_ra_deg": centroid_ra, "centroid_dec_deg": centroid_dec,
                            "aperture_depths": aperture_depths})
            images.append({"sector": sector, "difference": difference,
                           "x0": x0, "y0": y0, "cx": cx, "cy": cy,
                           "offset": offset, "err": offset_err})
        except Exception as exc:
            errors.append(f"pixel sector: {type(exc).__name__}: {exc}")

    if not records:
        return {"status": "unavailable", "errors": errors or ["too few cadences around transit events"]}
    fig, axes = plt.subplots(1, len(images), figsize=(5 * len(images), 4.5), squeeze=False)
    for ax, item in zip(axes[0], images):
        im = ax.imshow(item["difference"], origin="lower", cmap="magma")
        ax.plot(item["x0"], item["y0"], "c+", ms=14, mew=2, label="TIC target")
        if np.isfinite(item["cx"]):
            ax.plot(item["cx"], item["cy"], "wx", ms=11, mew=2, label="dip centroid")
        ax.set_title(f"Sector {item['sector']} — offset {item['offset']:.1f}\u2033")
        ax.set_xlabel("TESS pixel column"); ax.set_ylabel("TESS pixel row")
        ax.legend(fontsize=8); fig.colorbar(im, ax=ax, shrink=0.78, label="out − in flux deficit")
    fig.suptitle("Pixel-level transit difference images (diagnostic only)")
    fig.tight_layout()
    fig.savefig(outdir / "pixel_difference_images.png", dpi=160)
    plt.close(fig)
    depths_by_ap = [r["aperture_depths"] for r in records]
    changes = []
    for item in depths_by_ap:
        small, large = item.get("1.5", np.nan), item.get("2.5", np.nan)
        if np.isfinite(small) and np.isfinite(large) and abs(small) > 1e-8:
            changes.append(abs(large - small) / abs(small))
    return {"status": "available", "pixel_scale_arcsec": TESS_PIXEL_ARCSEC,
            "records": records, "max_aperture_depth_fractional_change":
            float(max(changes)) if changes else None,
            "unresolved_below_pixel_scale": None, "errors": errors}


def run_triceratops(tic, sectors, time, flux, err, epoch, period, depth,
                    source, draws, cache_dir, outdir):
    try:
        from triceratops.triceratops import target as TRICERATOPS
    except Exception as exc:
        return {"status": "not_installed", "detail":
                f"Install TRICERATOPS in this environment to enable it: {type(exc).__name__}: {exc}"}
    sectors = np.asarray(sorted(set(int(s) for s in sectors)), dtype=int)
    if len(sectors) == 0:
        return {"status": "not_run", "detail": "No TESS sectors were identified."}
    try:
        model = TRICERATOPS(int(tic), sectors=sectors,
                            lightkurve_cache_dir=str(cache_dir),
                            background_population_source="gaia")
        dilution_corrected = source == "SPOC"
        model.calc_depths(float(depth), dilution_corrected=dilution_corrected)
        model.calc_probs(time=time - epoch, flux_0=flux,
                         flux_err_0=float(np.nanmedian(err)), P_orb=float(period),
                         N=int(draws), parallel=False, verbose=1,
                         dilution_corrected=dilution_corrected)
        if getattr(model, "probs", None) is not None:
            model.probs.to_csv(outdir / "triceratops_scenarios.csv", index=False)
        try:
            model.plot_fits(time=time - epoch, flux_0=flux,
                            flux_err_0=float(np.nanmedian(err)), save=True,
                            fname=str(outdir / "triceratops_fits"))
        except Exception:
            pass
        return {"status": "completed_degenerate" if getattr(model, "FPP_degenerate", False)
                else "completed", "FPP": finite_number(getattr(model, "FPP", np.nan)),
                "NFPP": finite_number(getattr(model, "NFPP", np.nan)),
                "draws": int(draws), "dilution_corrected_input": dilution_corrected,
                "interpretation": "Model-dependent statistical scenario comparison; not independent confirmation."}
    except Exception as exc:
        return {"status": "failed", "detail": f"{type(exc).__name__}: {exc}"}


def run_leo_vetter(tic, stellar, coord, sectors, time, raw, flux, err,
                   epoch, period, duration, outdir, run_pixels=False):
    try:
        from leo_vetter.main import TCELightCurve
        from leo_vetter.stellar import quadratic_ldc
        from leo_vetter.thresholds import check_thresholds
    except Exception as exc:
        return {"status": "not_installed", "detail":
                f"Install LEO-Vetter to enable it: {type(exc).__name__}: {exc}"}
    try:
        teff = stellar.get("teff_k")
        logg = stellar.get("logg")
        if not (np.isfinite(teff) and np.isfinite(logg)):
            raise ValueError("TIC Teff/logg missing; LEO needs stellar parameters")
        u1, u2 = quadratic_ldc(teff, logg)
        star = {"tic": int(tic), "ra": float(coord.ra.deg), "dec": float(coord.dec.deg),
                "Teff": teff, "logg": logg, "u1": float(u1), "u2": float(u2)}
        for name, key in (("rad", "radius_solar"), ("mass", "mass_solar")):
            star[name] = stellar.get(key, np.nan)
            err_name = "e_rad" if name == "rad" else "e_mass"
            star[err_name] = stellar.get("tic_errors", {}).get(err_name)
            if not np.isfinite(star.get(err_name, np.nan)) and np.isfinite(star[name]):
                star[err_name] = 0.15 * star[name]
        star["rho"] = (star["mass"] / star["rad"] ** 3
                       if star["rad"] > 0 else np.nan)
        star["e_rho"] = stellar.get("tic_errors", {}).get("e_rho", 0.2 * star["rho"])
        star["e_Teff"] = stellar.get("tic_errors", {}).get("e_Teff", 0.1 * teff)
        star["e_logg"] = stellar.get("tic_errors", {}).get("e_logg", 0.2)
        tlc = TCELightCurve(int(tic), time - epoch, raw, flux, err,
                            float(period), 0.0, float(duration), planetno=1)
        tlc.compute_flux_metrics(star, verbose=True)
        pixels = {"status": "not_requested"}
        if run_pixels:
            from leo_vetter.pixel import pixel_vetting
            _, good_sectors, _, centroids = pixel_vetting(
                tlc, star, np.asarray(sorted(set(int(s) for s in sectors)), dtype=int),
                tdi_dir=str(outdir), max_sectors=4,
            )
            pixels = {"status": "completed" if centroids else "no_centroids",
                      "sectors": list(map(int, good_sectors)), "centroids": centroids}
        fa = bool(check_thresholds(tlc.metrics, "FA", verbose=False))
        fp = bool(check_thresholds(tlc.metrics, "FP", verbose=False))
        with open(outdir / "leo_vetter_metrics.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["metric", "value"])
            writer.writerows((k, json.dumps(json_safe(v))) for k, v in tlc.metrics.items())
        return {"status": "completed", "false_alarm_flag": fa,
                "astrophysical_false_positive_flag": fp,
                "metrics_file": "leo_vetter_metrics.csv", "pixel_vetting": pixels,
                "caveat": "LEO thresholds are screening rules; interpret with cadence, stellar parameters, and pixel resolution."}
    except Exception as exc:
        return {"status": "failed", "detail": f"{type(exc).__name__}: {exc}"}


def cleanup_tic_downloads(cache_dir, tic, product_ids=()):
    root = cache_dir / "mastDownload"
    ids = {int(tic)}
    for product_id in product_ids:
        try:
            ids.add(int(product_id))
        except (TypeError, ValueError):
            pass
    removed_files = removed_bytes = 0
    paths = set()
    for product_id in ids:
        paths.update(glob.glob(str(root / "*" / f"*{product_id:016d}*")))
    for path in paths:
        if not os.path.exists(path):
            continue
        try:
            if os.path.isdir(path):
                for base, _, names in os.walk(path):
                    for name in names:
                        file_path = os.path.join(base, name)
                        try:
                            removed_bytes += os.path.getsize(file_path)
                            removed_files += 1
                        except OSError:
                            pass
                shutil.rmtree(path)
            else:
                removed_bytes += os.path.getsize(path)
                os.remove(path); removed_files += 1
        except OSError as exc:
            print(f"  Could not remove {path}: {exc}")
    return {"files_removed": removed_files, "bytes_removed": removed_bytes}


def write_report(summary, outdir):
    with open(outdir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(json_safe(summary), handle, indent=2, allow_nan=False)
    with open(outdir / "report.md", "w", encoding="utf-8") as handle:
        handle.write(f"# TESS signal review: TIC {summary['tic_id']}\n\n")
        handle.write("**This report is a vetting/triage record. It does not confirm a planet or establish novelty.**\n\n")
        handle.write(f"- Data source: {summary['data_source']}\n")
        handle.write(f"- Ephemeris: P={summary['period_days']:.8f} d; T0={summary['epoch_btjd']:.6f} BTJD; "
                     f"duration={summary['duration_hours']:.3f} h\n")
        handle.write(f"- Light curve: {summary['cadences']} cadences in sectors {summary['sectors']}\n")
        handle.write(f"- Review status: **{summary['assessment']}**\n\n")
        handle.write("## Checks\n\n| Check | Status | Result |\n|---|---|---|\n")
        for c in summary["checks"]:
            handle.write(f"| {c['name']} | {c['status']} | {c['detail']} |\n")
        handle.write("\n## Period aliases\n\n| Trial | Best local period (d) | BLS power |\n|---|---:|---:|\n")
        for name, item in summary["period_aliases"].items():
            handle.write(f"| {name} | {item.get('best_period')} | {item.get('power')} |\n")
        handle.write("\n## Files\n\n- `vetting_overview.png`\n- `sector_depths.csv`\n- `events.csv`\n- `gaia_neighbors.csv` (when available)\n- `pixel_difference_images.png` (when pixel data are available)\n")
        if summary.get("leo_vetter"):
            handle.write("- `leo_vetter_metrics.csv` (if LEO-Vetter ran)\n")
        if summary.get("triceratops"):
            handle.write("- `triceratops_scenarios.csv` (if TRICERATOPS ran)\n")
        handle.write("\n## Interpretation limits\n\n")
        handle.write("The event depths and local null estimate are screening statistics; cadence and red noise limit their interpretation. "
                     "A nearby Gaia source closer than one TESS pixel is unresolved in TESS imaging, so a centered difference-image centroid cannot identify which star hosts the event. "
                     "Any statistical false-positive probability depends on the software assumptions and input catalog completeness. Independent follow-up is still needed.\n")


def review_candidate(row, args):
    tic = int(row["tic_id"])
    period = float(row["period_days"])
    epoch = float(row["epoch_btjd"])
    duration = float(row["duration_days"])
    outdir = args.output_dir / f"TIC{tic}"
    outdir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== Reviewing TIC {tic}: P={period:.7f} d, T0={epoch:.5f}, T14={duration*24:.2f} h ===")
    curves, source = search_and_download(tic, args.source, args.cache_dir,
                                         args.sectors or None)
    args.download_product_ids = {
        int(finite_number(curve.meta.get("TICID"), tic)) for curve in curves
    }
    arrays = concatenate_sectors(curves, period, epoch, duration, args.detrend_window)
    t, raw, y, dy, sector = (arrays[k] for k in ("time", "raw", "flux", "err", "sector"))
    cad = float(np.nanmedian(np.diff(t))) if len(t) > 1 else np.nan
    events = measure_events(t, y, dy, period, epoch, duration)
    secondary = measure_events(t, y, dy, period, epoch, duration, phase_offset=0.5)
    depth, depth_err = median_and_error(events)
    sec_depth, sec_err = median_and_error(secondary)
    even = [e for e in events if e["cycle"] % 2 == 0]
    odd = [e for e in events if e["cycle"] % 2 != 0]
    even_depth, even_err = median_and_error(even)
    odd_depth, odd_err = median_and_error(odd)
    odd_even_sigma = (abs(even_depth - odd_depth) / math.hypot(even_err, odd_err)
                      if len(even) >= 2 and len(odd) >= 2 and np.isfinite(even_err + odd_err)
                      else np.nan)
    period_aliases = alias_bls(t, y, dy, period, duration)
    null_p, null_values = phase_null_test(t, y, dy, period, epoch, duration, depth)
    checks = []

    def add_check(name, status, detail):
        checks.append({"name": name, "status": status, "detail": str(detail)})
        print(f"  [{status}] {name}: {detail}")

    add_check("Data source", "INFO", f"{source}; {len(curves)} product(s)")
    add_check("Resolved event count", "PASS" if len(events) >= 3 else "WARN",
              f"{len(events)} events with at least two in-event and six baseline cadences")
    if len(events):
        positive = float(np.mean([e["depth"] > 0 for e in events]))
        event_depths = np.asarray([e["depth"] for e in events], dtype=float)
        left_out = (float(np.mean(np.delete(event_depths, int(np.argmax(event_depths)))))
                    if len(event_depths) > 1 else np.nan)
        persistence = left_out / depth if np.isfinite(depth) and depth > 0 else np.nan
        add_check("Event consistency", "PASS" if positive >= 0.8 and persistence >= 0.6 else "WARN",
                  f"{positive:.0%} events are dips; mean excluding deepest is {persistence:.2f} of median depth")
    else:
        add_check("Event consistency", "N/A", "no event windows had adequate local baseline")

    if len(even) >= 2 and len(odd) >= 2:
        status = "WARN" if odd_even_sigma >= 3 else "PASS"
        add_check("Alternating (odd/even) events", status,
                  f"under 2P: even depth {even_depth*1e3:.3f} ppt, odd depth {odd_depth*1e3:.3f} ppt; "
                  f"difference {odd_even_sigma:.1f} sigma; large differences can indicate a P/2 alias or eclipsing binary")
    else:
        add_check("Alternating (odd/even) events", "N/A", "fewer than two measured events in each parity")

    if len(secondary) >= 3 and np.isfinite(sec_depth):
        ratio = abs(sec_depth) / max(abs(depth), 1e-9)
        sec_snr = abs(sec_depth) / max(sec_err, 1e-9)
        status = "WARN" if sec_snr >= 3 and ratio >= 0.2 else "PASS"
        add_check("Secondary event at phase 0.5", status,
                  f"depth {sec_depth*1e3:.3f} ppt ({sec_snr:.1f} sigma; {ratio:.2f} of primary)")
    else:
        add_check("Secondary event at phase 0.5", "N/A", "not enough coverage to measure phase 0.5")

    best_alias = max(((key, val.get("power", np.nan)) for key, val in period_aliases.items()
                      if np.isfinite(val.get("power", np.nan))), key=lambda item: item[1], default=(None, np.nan))
    status = "WARN" if best_alias[0] in ("P/2", "2P") else "INFO"
    add_check("P/2, P, 2P search", status,
              f"strongest local BLS power is at {best_alias[0]} (power={best_alias[1]:.6g}); compare folds and event parity")
    add_check("Random-phase comparison", "PASS" if np.isfinite(null_p) and null_p < 0.01 else
              ("WARN" if np.isfinite(null_p) else "N/A"),
              f"fraction of random phases with equal/deeper median event={null_p:.3f}" if np.isfinite(null_p)
              else "insufficient valid random phases")

    sector_rows = []
    for sec in sorted(set(int(x) for x in sector)):
        m = sector == sec
        sec_events = measure_events(t[m], y[m], dy[m], period, epoch, duration)
        sd, se = median_and_error(sec_events)
        sector_rows.append({"sector": sec, "cadences": int(m.sum()),
                            "events_measured": len(sec_events),
                            "median_depth": sd, "depth_error": se})
    valid_sd = [r["median_depth"] for r in sector_rows if np.isfinite(r["median_depth"])]
    if len(valid_sd) >= 2:
        scatter = float(np.nanstd(valid_sd))
        relative = scatter / max(abs(float(np.nanmedian(valid_sd))), 1e-9)
        add_check("Sector-to-sector depth", "WARN" if relative > 0.5 else "PASS",
                  f"relative scatter {relative:.2f} over {len(valid_sd)} sectors")
    else:
        add_check("Sector-to-sector depth", "N/A", "fewer than two sectors have enough transit coverage")
    with open(outdir / "sector_depths.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sector", "cadences", "events_measured", "median_depth", "depth_error"])
        writer.writeheader(); writer.writerows(sector_rows)
    with open(outdir / "events.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["cycle", "center_btjd", "depth", "error", "n_in", "n_out"])
        writer.writeheader()
        for e in events:
            writer.writerow({"cycle": e["cycle"], "center_btjd": e["center"], "depth": e["depth"],
                             "error": e["error"], "n_in": e["n_in"], "n_out": e["n_out"]})

    outdir.mkdir(parents=True, exist_ok=True)
    catalog = catalog_context(tic, outdir, skip=args.skip_catalogs)
    ra, dec = catalog.get("ra_deg"), catalog.get("dec_deg")
    coord = SkyCoord(ra * u.deg, dec * u.deg) if ra is not None and dec is not None else None
    gaia_neighbors = catalog.get("gaia_neighbors", [])
    close = [n for n in gaia_neighbors if n.get("within_one_tess_pixel")]
    if close:
        nearest = min(n["separation_arcsec"] for n in close)
        add_check("Gaia sources within a TESS pixel", "WARN",
                  f"{len(close)} Gaia source(s) within 21 arcsec; nearest is {nearest:.2f} arcsec. "
                  "TESS cannot separate sources inside one pixel.")
    elif catalog.get("status") == "available":
        add_check("Gaia sources within a TESS pixel", "PASS", "no other Gaia DR3 source within 21 arcsec")
    else:
        add_check("Gaia sources within a TESS pixel", "N/A", catalog.get("status"))
    co_moving = [n for n in close if n.get("astrometrically_similar_within_3sigma")]
    if co_moving:
        nearest_co_moving = min(co_moving, key=lambda n: n["separation_arcsec"])
        add_check("Nearby Gaia astrometry", "WARN",
                  f"a source at {nearest_co_moving['separation_arcsec']:.2f} arcsec has parallax and proper motion "
                  "consistent within 3 sigma; this supports a likely associated companion, but Gaia astrometry alone "
                  "does not identify the transit host")

    pixel = {"status": "not_requested"}
    if not args.skip_pixels:
        pixel = pixel_review(tic, coord, arrays, period, epoch, duration,
                             outdir, args.cache_dir, max_sectors=args.max_pixel_sectors)
        if pixel.get("status") == "available":
            centroid_matches = []
            for record in pixel["records"]:
                if not (np.isfinite(record.get("centroid_ra_deg", np.nan)) and
                        np.isfinite(record.get("centroid_dec_deg", np.nan))):
                    continue
                centroid_coord = SkyCoord(record["centroid_ra_deg"] * u.deg,
                                          record["centroid_dec_deg"] * u.deg)
                positioned = [n for n in gaia_neighbors
                              if np.isfinite(n.get("ra_deg", np.nan) + n.get("dec_deg", np.nan))]
                if not positioned:
                    continue
                nearest = min(positioned, key=lambda n: centroid_coord.separation(
                    SkyCoord(n["ra_deg"] * u.deg, n["dec_deg"] * u.deg)).arcsec)
                separation = float(centroid_coord.separation(
                    SkyCoord(nearest["ra_deg"] * u.deg, nearest["dec_deg"] * u.deg)).arcsec)
                record["nearest_gaia_source_id_to_centroid"] = nearest["source_id"]
                record["nearest_gaia_source_g_mag_to_centroid"] = nearest["g_mag"]
                record["nearest_gaia_source_separation_arcsec_to_centroid"] = separation
                if separation <= TESS_PIXEL_ARCSEC:
                    centroid_matches.append((record, nearest, separation))
            offsets = [r["offset_arcsec"] for r in pixel["records"] if np.isfinite(r["offset_arcsec"])]
            edge_hits = sum(bool(r.get("centroid_at_cutout_edge")) for r in pixel["records"])
            add_check("TESS difference-image centroid", "WARN" if offsets else "N/A",
                      (f"offset(s) {', '.join(f'{x:.1f}\u2033' for x in offsets)}; "
                       f"{edge_hits} centroid(s) fall near a cutout edge; sub-pixel companions remain unresolved"
                       if offsets else "no measurable centroid"))
            if centroid_matches:
                nearest_record, nearest_star, centroid_sep = min(centroid_matches, key=lambda match: match[2])
                pm_sigma = nearest_star.get("proper_motion_difference_sigma", np.nan)
                pm_detail = (f" its proper motion differs from the TIC by {pm_sigma:.1f} sigma;"
                             if np.isfinite(pm_sigma) else "")
                add_check("Gaia source at transit centroid", "WARN",
                          f"Sector {nearest_record['sector']} centroid is {centroid_sep:.1f} arcsec from Gaia DR3 "
                          f"source {nearest_star['source_id']} (G={nearest_star['g_mag']:.2f}), "
                          f"{nearest_star['separation_arcsec']:.1f} arcsec from the TIC;{pm_detail} compare its location "
                          "with the target before attributing the dip to this star")
                distinct_sectors = {record["sector"] for record, star, _ in centroid_matches
                                    if star["source_id"] == nearest_star["source_id"] and
                                    record.get("offset_arcsec", 0) > TESS_PIXEL_ARCSEC}
                if len(distinct_sectors) >= 2 and nearest_star["separation_arcsec"] > TESS_PIXEL_ARCSEC:
                    add_check("Repeated off-target centroid", "WARN",
                              f"the same Gaia source is near the transit centroid in {len(distinct_sectors)} sectors, "
                              f"while the measured centroid is over one TESS pixel from TIC {tic}; this favors a "
                              "blended/off-target explanation over a transit on the TIC target, pending independent review")
            elif catalog.get("status") == "available":
                add_check("Gaia source at transit centroid", "N/A",
                          "no Gaia DR3 source within one TESS pixel of the measured pixel centroid")
            depths_change = pixel.get("max_aperture_depth_fractional_change")
            if depths_change is not None:
                add_check("Small/large aperture depth", "WARN" if depths_change > 0.3 else "PASS",
                          f"fractional depth change {depths_change:.2f}")
        else:
            add_check("TESS difference-image centroid", "N/A", pixel.get("errors", pixel.get("reason", pixel["status"])))

    triceratops = None
    if args.triceratops:
        triceratops = run_triceratops(tic, sector, t, y, dy, epoch, period,
                                      depth, source, args.triceratops_draws,
                                      args.cache_dir, outdir)
        add_check("TRICERATOPS", "INFO" if triceratops["status"].startswith("completed") else "N/A",
                  json.dumps(json_safe(triceratops), sort_keys=True))
    leo = None
    if args.leo_vetter:
        leo = run_leo_vetter(tic, catalog, coord, sector, t, raw, y, dy,
                             epoch, period, duration, outdir,
                             run_pixels=args.leo_pixels)
        add_check("LEO-Vetter", "INFO" if leo["status"] == "completed" else "N/A",
                  json.dumps(json_safe(leo), sort_keys=True))

    fig, axes = plt.subplots(3, 2, figsize=(15, 13), constrained_layout=True)
    ax = axes[0, 0]
    ax.plot(t, raw, ".", ms=1, alpha=0.35, color=".4", label="normalized input")
    ax.plot(t, y, ".", ms=1, alpha=0.5, color="black", label="masked detrend")
    for event in events:
        ax.axvline(event["center"], color="tab:red", alpha=0.2, lw=0.6)
    ax.set(title="Light curve and predicted events", xlabel="BTJD", ylabel="Relative flux")
    ax.legend(markerscale=3, fontsize=8)
    for ax, trial, label in ((axes[0, 1], period / 2.0, "P/2"),
                             (axes[1, 0], period, "P"),
                             (axes[1, 1], period * 2.0, "2P")):
        ph = phase_fold(t, trial, epoch)
        ax.plot(ph / trial, y, ".", ms=1, alpha=0.25, color=".2")
        ax.set_xlim(-0.25, 0.25)
        ax.set(title=f"Folded at {label} = {trial:.6f} d",
               xlabel="Orbital phase", ylabel="Relative flux")
    ax = axes[2, 0]
    if events:
        event_cycles = np.asarray([e["cycle"] for e in events])
        event_depths = np.asarray([e["depth"] for e in events]) * 1e3
        ax.scatter(event_cycles, event_depths, c=event_cycles % 2, cmap="coolwarm", s=28)
        ax.axhline(even_depth * 1e3, color="tab:blue", ls="--", alpha=0.7, label="even median")
        ax.axhline(odd_depth * 1e3, color="tab:red", ls=":", alpha=0.7, label="odd median")
        ax.legend(fontsize=8)
    ax.axhline(0, color=".5", lw=0.8)
    ax.set(title="Individual event depths (alternating colors)", xlabel="Cycle at reported P", ylabel="Depth (ppt)")
    ax = axes[2, 1]
    labels = ["P/2", "P", "2P"]
    powers = [period_aliases[x].get("power", np.nan) for x in labels]
    ax.bar(labels, powers, color=[".5", "tab:blue", ".5"])
    ax.set(title="Local BLS alias comparison", ylabel="BLS power")
    for i, pwr in enumerate(powers):
        if np.isfinite(pwr):
            ax.text(i, pwr, f"{pwr:.3g}", ha="center", va="bottom", fontsize=8)
    fig.suptitle(f"TIC {tic}: independent signal vetting — no planet verdict")
    fig.savefig(outdir / "vetting_overview.png", dpi=160)
    plt.close(fig)

    np.savetxt(outdir / "review_lightcurve.csv", np.column_stack((t, raw, y, dy, sector)),
               delimiter=",", header="time_btjd,normalized_input,flux_detrended,flux_error,sector", comments="")
    critical_fail = any(c["status"] == "FAIL" for c in checks)
    off_target = any(c["name"] == "Repeated off-target centroid" for c in checks)
    if off_target:
        assessment = "LIKELY OFF-TARGET / BLENDED SIGNAL — HOST NEEDS CONFIRMATION"
    elif critical_fail:
        assessment = "NEEDS FOLLOW-UP / POSSIBLE FALSE POSITIVE"
    else:
        assessment = "INCONCLUSIVE — PRIORITIZE FOLLOW-UP"
    summary = {
        "tic_id": tic, "search_pass": row["search_pass"], "data_source": source,
        "period_days": period, "epoch_btjd": epoch, "duration_days": duration,
        "duration_hours": duration * 24, "search_sde": row.get("sde"),
        "depth_from_manifest": row.get("depth"), "measured_median_depth": depth,
        "measured_depth_error": depth_err, "secondary_depth": sec_depth,
        "secondary_depth_error": sec_err, "odd_depth": odd_depth, "even_depth": even_depth,
        "odd_even_difference_sigma": odd_even_sigma, "resolved_events": len(events),
        "cadences": int(len(t)), "cadence_days": cad,
        "sectors": sorted(set(int(s) for s in sector)),
        "sector_failures": arrays["failed_sectors"], "period_aliases": period_aliases,
        "random_phase_p": null_p, "catalog": catalog, "pixel_review": pixel,
        "triceratops": triceratops, "leo_vetter": leo,
        "checks": checks, "assessment": assessment,
        "scientific_status": "transit-like signal; planet status and novelty not established",
    }
    cleanup = ({"status": "retained"} if args.keep_downloads else
               cleanup_tic_downloads(args.cache_dir, tic, args.download_product_ids))
    summary["download_cleanup"] = cleanup
    write_report(summary, outdir)
    print(f"\n=== {assessment} ===")
    print(f"Wrote report and figures to {outdir}")
    if not args.keep_downloads:
        print(f"Removed {cleanup['files_removed']} cached MAST file(s) "
              f"({cleanup['bytes_removed'] / 1e6:.1f} MB) for this TIC after processing.")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tic", type=int, default=631902776)
    parser.add_argument("--input", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--search-pass", type=int, default=1,
                        help="candidate pass to review (default: 1)")
    parser.add_argument("--period", type=float, help="override period in days")
    parser.add_argument("--epoch", type=float, help="override epoch in BTJD")
    parser.add_argument("--duration", type=float, help="override T14 in days")
    parser.add_argument("--source", choices=("auto", "SPOC", "QLP"), default="auto")
    parser.add_argument("--sectors", type=int, nargs="+",
                        help="limit light-curve products to these sector numbers")
    parser.add_argument("--cache-dir", type=Path, default=Path("tess_lc_cache"))
    parser.add_argument("--output-dir", type=Path, default=Path("tess_vetting_results"))
    parser.add_argument("--detrend-window", type=float, default=1.5,
                        help="masked biweight trend window in days")
    parser.add_argument("--max-pixel-sectors", type=int, default=4)
    parser.add_argument("--skip-pixels", action="store_true")
    parser.add_argument("--skip-catalogs", action="store_true")
    parser.add_argument("--triceratops", action="store_true",
                        help="run optional TRICERATOPS FPP/NFPP scenario analysis")
    parser.add_argument("--triceratops-draws", type=int, default=100000)
    parser.add_argument("--leo-vetter", action="store_true",
                        help="run optional LEO-Vetter flux-level checks")
    parser.add_argument("--leo-pixels", action="store_true",
                        help="also ask LEO-Vetter to make its pixel difference images")
    parser.add_argument("--keep-downloads", action="store_true",
                        help="retain downloaded MAST files for this target")
    args = parser.parse_args()
    if args.tic <= 0:
        parser.error("--tic must be a positive integer")
    if args.triceratops_draws < 1000:
        parser.error("--triceratops-draws must be at least 1000")
    if args.leo_pixels and not args.leo_vetter:
        parser.error("--leo-pixels requires --leo-vetter")
    if not args.input.exists():
        raise SystemExit(f"Candidate manifest not found: {args.input}")
    rows = load_candidates(args.input)
    row = choose_candidate(rows, args.tic, args.search_pass,
                           args.period, args.epoch, args.duration)
    try:
        summary = review_candidate(row, args)
    except Exception:
        # A failed run should not leave large MAST downloads in the cache.
        if not args.keep_downloads:
            cleanup_tic_downloads(args.cache_dir, args.tic,
                                  getattr(args, "download_product_ids", ()))
        raise
    return 0 if summary else 1


if __name__ == "__main__":
    raise SystemExit(main())
