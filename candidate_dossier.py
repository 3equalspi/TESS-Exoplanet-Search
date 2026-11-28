#!/usr/bin/env python3
"""
Candidate dossier for one TIC: light curve, search, transit fit and a battery of
vetting tests, written to a folder with figures, a CSV light curve, a JSON summary
and a markdown report.

It records every test, including the ones the signal fails. A candidate is only
as strong as its weakest passed check.

Needs vet_tic.py and vet_tic_159844477.py in the same folder.

Examples:
  python3 candidate_dossier.py --tic 126733209
  python3 candidate_dossier.py --tic 126733209 --sectors 8 9 --period 3.2145 --epoch 1520.31 --duration 0.12
"""
import argparse
import csv
import io
import json
import os
import urllib.parse
import urllib.request
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import lightkurve as lk
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.timeseries import BoxLeastSquares, LombScargle
from scipy.optimize import curve_fit

import vet_tic as w

v = w.v
warnings.filterwarnings("ignore", category=lk.LightkurveWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

PIXEL_ARCSEC = 21.0
TESS_ORBIT_D = 13.7
CHECKS = []          # (name, status, detail)
NUM = {}             # numbers for the JSON summary


def check(name, status, detail):
    CHECKS.append((name, status, detail))
    print(f"  [{status:4s}] {name}: {detail}")


def fl(x):
    try:
        f = float(x)
        return f if np.isfinite(f) else np.nan
    except Exception:
        return np.nan


def safe(name, fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except Exception as e:
        check(name, "N/A", f"could not run: {type(e).__name__}: {e}")
        return None


# ------------------------------------------------------------ catalogs
def tic_identity(tic):
    from astroquery.mast import Catalogs
    tab = Catalogs.query_criteria(catalog="TIC", ID=int(tic))
    if len(tab) == 0:
        raise SystemExit(f"TIC {tic} was not found in the TESS Input Catalog - check the ID.")
    r = tab[0]
    info = {k: fl(r[k]) for k in ("Teff", "rad", "mass", "logg", "Tmag", "plx", "contratio")}
    coord = SkyCoord(float(r["ra"]) * u.deg, float(r["dec"]) * u.deg)
    try:
        info["gaia_dr2"] = str(r["GAIA"])
    except Exception:
        info["gaia_dr2"] = ""
    return info, coord


def tic_neighbors(coord, tmag, tic, radius=63.0):
    from astroquery.mast import Catalogs
    tab = Catalogs.query_region(coord, radius=radius * u.arcsec, catalog="TIC")
    seen, out = set(), []
    for r in tab:
        if int(r["ID"]) == int(tic):
            continue
        key = (round(fl(r["ra"]), 5), round(fl(r["dec"]), 5))
        if key in seen:
            continue
        seen.add(key)
        tm = fl(r["Tmag"])
        if not np.isfinite(tm):
            continue
        sep = coord.separation(SkyCoord(float(r["ra"]) * u.deg, float(r["dec"]) * u.deg)).arcsec
        out.append((sep, int(r["ID"]), tm, 10 ** (-0.4 * (tm - tmag)), float(r["ra"]), float(r["dec"])))
    out.sort()
    return out


def toi_lookup(tic):
    url = "https://exofop.ipac.caltech.edu/tess/download_toi.php?sort=toi&output=csv"
    data = urllib.request.urlopen(url, timeout=90).read().decode("utf-8", "ignore")
    rows = list(csv.DictReader(io.StringIO(data)))
    key = next(k for k in rows[0] if k.strip().lower() == "tic id")
    return [r for r in rows if r[key].strip() == str(tic)]


def archive_lookup(tic):
    q = f"select pl_name,hostname,pl_orbper from pscomppars where tic_id='TIC {tic}'"
    url = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?" + urllib.parse.urlencode(
        {"query": q, "format": "csv"})
    data = urllib.request.urlopen(url, timeout=60).read().decode("utf-8", "ignore")
    return list(csv.DictReader(io.StringIO(data)))


def gaia_ruwe(coord):
    from astroquery.vizier import Vizier
    res = Vizier(columns=["Source", "RUWE", "Gmag"], row_limit=5).query_region(
        coord, radius=3 * u.arcsec, catalog="I/355/gaiadr3")
    if len(res) == 0 or len(res[0]) == 0:
        return np.nan
    return fl(res[0]["RUWE"][0])


# ------------------------------------------------------------ light-curve helpers
def expected_t14(P, info):
    r, m = info["rad"], info["mass"]
    if not (np.isfinite(r) and np.isfinite(m) and r > 0 and m > 0):
        return np.nan
    return 13.0 * (P / 365.25) ** (1 / 3) * (m / r ** 3) ** (-1 / 3) / 24.0


def fold_dt(t, T0, P):
    return ((t - T0 + P / 2) % P) - P / 2


def binned(x, y, edges):
    idx = np.digitize(x, edges) - 1
    bx, by, be = [], [], []
    for i in range(len(edges) - 1):
        m = idx == i
        if m.sum() >= 3:
            bx.append(x[m].mean())
            by.append(y[m].mean())
            be.append(y[m].std(ddof=1) / np.sqrt(m.sum()))
    return np.array(bx), np.array(by), np.array(be)


def event_table(t, y, T0, P, dur, cad):
    """Per-event depth with a local linear baseline. Columns: n, tc, depth, err, n_in."""
    rows = []
    need_in = max(2, int(0.5 * dur / cad))
    # Keep neighboring event windows separate for short-period signals.
    half = min(2.5 * dur + 0.1, 0.45 * P)
    n0 = int(np.floor((t[0] - T0) / P))
    n1 = int(np.ceil((t[-1] - T0) / P))
    for n in range(n0, n1 + 1):
        tc = T0 + n * P
        i0, i1 = np.searchsorted(t, [tc - half, tc + half])
        if i1 - i0 < need_in + 10:
            continue
        ts, ys = t[i0:i1] - tc, y[i0:i1]
        inn = np.abs(ts) < 0.5 * dur
        oot = np.abs(ts) > 0.75 * dur
        if inn.sum() < need_in or oot.sum() < 10:
            continue
        c = np.polyfit(ts[oot], ys[oot], 1)
        depth = np.mean(np.polyval(c, ts[inn]) - ys[inn])
        sig = np.std(ys[oot] - np.polyval(c, ts[oot])) / np.sqrt(inn.sum())
        rows.append((n, tc, depth, sig, int(inn.sum())))
    return np.array(rows)


def null_test(t, y, T0, P, dur, cad, observed, n_trials=300, seed=1):
    rng = np.random.default_rng(seed)
    means = []
    for off in rng.uniform(0, P, n_trials):
        if min(off, P - off) < 1.5 * dur:
            continue
        tab = event_table(t, y, T0 + off, P, dur, cad)
        if len(tab) >= 3:
            means.append(tab[:, 2].mean())
    means = np.array(means)
    return (float(np.mean(means >= observed)) if len(means) else np.nan), means


def trapezoid(x, t0, depth, T14, ing):
    T14 = abs(T14)
    tau = max(1e-4, min(ing, 0.5) * T14)
    ax = np.abs(x - t0)
    flat = T14 / 2 - tau
    m = np.where(ax <= flat, depth, np.where(ax < T14 / 2, depth * (T14 / 2 - ax) / tau, 0.0))
    return 1.0 - m


def fit_transit(t, y, dy, T0, P, dur, depth0):
    x = fold_dt(t, T0, P)
    sel = np.abs(x) < 3 * dur
    x, yy, ee = x[sel], y[sel], dy[sel]
    if len(x) < 30:
        return None
    p0 = [0.0, min(max(depth0, 1e-4), 0.4), dur, 0.2]
    # Keep the fitted event transit-like. The old upper bound let T14 expand
    # beyond the orbital period when BLS selected a duration at its grid edge.
    max_t14 = min(3 * dur, 0.2 * P)
    if max_t14 <= 0.3 * dur:
        return None
    lo, hi = [-0.5 * dur, 0.0, 0.3 * dur, 0.01], [0.5 * dur, 0.5, max_t14, 0.5]
    popt, pcov = curve_fit(trapezoid, x, yy, p0=p0, sigma=ee, bounds=(lo, hi), max_nfev=20000)
    perr = np.sqrt(np.abs(np.diag(pcov)))
    chi2r = np.sum(((yy - trapezoid(x, *popt)) / ee) ** 2) / max(1, len(x) - 4)
    return {"popt": popt, "err": perr, "chi2r": float(chi2r)}


def bls_search(t, y, dy, durs, pmin, pmax):
    model = BoxLeastSquares(t, y, dy)
    # Astropy's default grid scales as baseline**2 / min(duration). For a
    # multi-year TESS baseline this can allocate hundreds of millions of
    # trial periods before a post-hoc size check can run. Estimate its size
    # first, then ask Astropy for a bounded grid directly.
    baseline = float(np.nanmax(t) - np.nanmin(t))
    if baseline <= 0 or not len(durs):
        raise ValueError("BLS needs a positive time baseline and at least one duration")
    max_period_trials = 250000
    estimated_default = 1 + (1 / pmin - 1 / pmax) * baseline**2 / float(np.min(durs))
    ff = max(1.0, estimated_default / max_period_trials)
    periods = model.autoperiod(durs, minimum_period=pmin, maximum_period=pmax,
                               minimum_n_transit=3, frequency_factor=ff)
    print(f"  BLS grid: {len(periods):,} trial periods (frequency factor {ff:.1f})")
    res = model.power(periods, durs, oversample=5)
    p = np.asarray(res.power)
    i = int(np.nanargmax(p))
    med = np.nanmedian(p)
    mad = np.nanmedian(np.abs(p - med)) * 1.4826 + 1e-12
    best = {"period": float(res.period[i]), "t0": float(res.transit_time[i]),
            "duration": float(res.duration[i]), "depth": float(res.depth[i]),
            "sde": float((p[i] - np.nanmean(p)) / (np.nanstd(p) + 1e-12)),
            "peak_snr": float((p[i] - med) / mad)}
    # distinct alternative peaks
    alts, order = [], np.argsort(p)[::-1]
    for j in order:
        if all(abs(res.period[j] - a_) / a_ > 0.02 for a_ in alts):
            alts.append(float(res.period[j]))
        if len(alts) == 5:
            break
    return best, res, alts


def orbit_alias(P):
    hits = []
    for k in (1, 2):
        for m in (1, 2, 3, 4):
            ref = TESS_ORBIT_D * k / m
            if abs(P - ref) / ref < 0.03:
                hits.append(f"{ref:.2f} d")
    return hits


# ------------------------------------------------------------ difference imaging
def target_pixel(tpf, coord, nx, ny):
    try:
        x0, y0 = (float(c) for c in tpf.wcs.world_to_pixel(coord))
        if 0 <= x0 < nx and 0 <= y0 < ny:
            return x0, y0
    except Exception:
        pass
    return (nx - 1) / 2, (ny - 1) / 2


def ffi_bkg_subtract(flux, x0, y0, inner=3.0):
    n, ny, nx = flux.shape
    yy, xx = np.mgrid[:ny, :nx]
    outer = np.hypot(xx - x0, yy - y0) > inner
    med = np.nanmedian(flux, axis=0)
    bmask = outer & (med <= np.nanpercentile(med[outer], 50))
    return flux - np.nanmedian(flux[:, bmask], axis=1)[:, None, None]


def diff_centroid(D, x0, y0):
    yy, xx = np.mgrid[:D.shape[0], :D.shape[1]]
    near = np.hypot(xx - x0, yy - y0) <= 3.5
    j = np.unravel_index(np.argmax(np.where(near, D, -np.inf)), D.shape)
    sel = np.hypot(xx - j[1], yy - j[0]) <= 1.5
    wts = np.clip(D[sel], 0, None)
    if wts.sum() <= 0:
        return np.nan, np.nan
    return (xx[sel] * wts).sum() / wts.sum(), (yy[sel] * wts).sum() / wts.sum()


def diff_image_sector(tpf, kind, coord, T0, P, dur):
    t = np.asarray(tpf.time.value, float)
    flux = np.asarray(tpf.flux.value, float)
    n, ny, nx = flux.shape
    x0, y0 = target_pixel(tpf, coord, nx, ny)
    flux[:, ~np.isfinite(flux).all(axis=0)] = 0.0
    if kind == "ffi":
        flux = ffi_bkg_subtract(flux, x0, y0)
    fin = np.isfinite(t) & np.isfinite(flux.reshape(n, -1)).all(axis=1)
    events = []
    n0, n1 = int(np.floor((np.nanmin(t) - T0) / P)), int(np.ceil((np.nanmax(t) - T0) / P))
    half = min(2.5 * dur + 0.1, 0.45 * P)
    for k in range(n0, n1 + 1):
        tc = T0 + k * P
        dt = np.abs(t - tc)
        inn = (dt < 0.4 * dur) & fin
        oot = (dt > 0.75 * dur) & (dt < half) & fin
        if inn.sum() < 3 or oot.sum() < 10:
            continue
        Y = flux[oot].reshape(oot.sum(), -1)
        c = np.polyfit(t[oot] - tc, Y, 1)
        base = c[0][None, :] * (t[inn] - tc)[:, None] + c[1][None, :]
        D = (base.mean(0) - flux[inn].reshape(inn.sum(), -1).mean(0)).reshape(ny, nx)
        events.append(D)
    if len(events) < 3:
        return None
    ev = np.array(events)
    D = ev.mean(0)
    cx, cy = diff_centroid(D, x0, y0)
    rng = np.random.default_rng(3)
    boots = []
    for _ in range(300):
        b = ev[rng.integers(0, len(ev), len(ev))].mean(0)
        bx, by = diff_centroid(b, x0, y0)
        if np.isfinite(bx):
            boots.append((bx, by))
    boots = np.array(boots)
    err = (np.hypot(boots[:, 0].std(), boots[:, 1].std()) * PIXEL_ARCSEC) if len(boots) > 10 else np.nan
    off = np.hypot(cx - x0, cy - y0) * PIXEL_ARCSEC if np.isfinite(cx) else np.nan
    return {"D": D, "x0": x0, "y0": y0, "cx": cx, "cy": cy, "offset": off, "err": err,
            "n_events": len(ev), "tpf": tpf}


def load_tpfs(a, coord, source, sec, tab_by_sector):
    sectors = a.sectors
    if not sectors and sec is not None and tab_by_sector:
        ranked = sorted(tab_by_sector, key=lambda s: -tab_by_sector[s])
        sectors = [int(s) for s in ranked[: a.max_diff_sectors]]
    kw = {"sector": sectors} if sectors else {}
    if source in ("SPOC", "QLP"):
        try:
            sr = lk.search_targetpixelfile(f"TIC {a.tic}", mission="TESS", author="SPOC", **kw)
            if len(sr):
                if not sectors:
                    sr = sr[: a.max_diff_sectors]
                return [(t_, "spoc") for t_ in sr.download_all(quality_bitmask="hard")]
        except Exception as e:
            print(f"  SPOC pixel files unavailable ({e}); using TESScut")
    sr = lk.search_tesscut(coord, **kw)
    if not sectors:
        sr = sr[: a.max_diff_sectors]
    return [(t_, "ffi") for t_ in sr.download_all(cutout_size=a.cutout_size, quality_bitmask="hard")]


# ------------------------------------------------------------ plots
def plot_overview(t, y, yflat, trend, sec, T0, P, path, title):
    groups = sorted(set(sec.tolist()))[:8] if sec is not None else [None]
    fig, axes = plt.subplots(len(groups), 2, figsize=(15, 2.6 * len(groups)), squeeze=False)
    for i, g in enumerate(groups):
        m = np.ones_like(t, bool) if g is None else sec == g
        axes[i, 0].plot(t[m], y[m], "k.", ms=1.5, alpha=0.5)
        axes[i, 0].plot(t[m], trend[m], "c-", lw=1)
        axes[i, 1].plot(t[m], yflat[m], "k.", ms=1.5, alpha=0.5)
        for tc in T0 + P * np.arange(np.ceil((t[m].min() - T0) / P), np.floor((t[m].max() - T0) / P) + 1):
            axes[i, 1].axvline(tc, color="r", alpha=0.35, lw=1)
        axes[i, 0].set_ylabel("flux" if g is None else f"S{g}")
    axes[0, 0].set_title(f"{title}: raw (cyan = trend)")
    axes[0, 1].set_title("detrended; red = predicted transits")
    axes[-1, 0].set_xlabel("BTJD"); axes[-1, 1].set_xlabel("BTJD")
    plt.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def plot_periodograms(freq, ls, res, alts, P, path):
    fig, axes = plt.subplots(1, 2, figsize=(15, 4))
    axes[0].plot(1 / freq, ls, "b-", lw=0.8)
    for ref, lab in ((P, "P"), (P / 2, "P/2"), (2 * P, "2P")):
        axes[0].axvline(ref, color="r", ls="--", alpha=0.6)
        axes[0].text(ref, ls.max(), lab, color="r")
    axes[0].set_xscale("log"); axes[0].set_xlabel("period (d)"); axes[0].set_title("Lomb-Scargle (un-flattened)")
    axes[1].plot(res.period, res.power, "k-", lw=0.5)
    for ref in (P / 2, P, 2 * P):
        axes[1].axvline(ref, color="r", ls="--", alpha=0.5)
    axes[1].axvspan(TESS_ORBIT_D * 0.97, TESS_ORBIT_D * 1.03, color="orange", alpha=0.3, label="TESS orbit")
    axes[1].set_xscale("log"); axes[1].set_xlabel("period (d)"); axes[1].legend(); axes[1].set_title("BLS")
    plt.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def plot_folds(t, yflat, dy, sec, T0, P, dur, fit, tab, null_means, obs_mean, path):
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    x = fold_dt(t, T0, P)
    edges = np.linspace(-3 * dur, 3 * dur, 41)
    ax = axes[0, 0]
    s = np.abs(x) < 3 * dur
    ax.plot(x[s], yflat[s], ".", color="0.7", ms=2)
    bx, by, be = binned(x[s], yflat[s], edges)
    ax.errorbar(bx, by, be, fmt="ro", ms=4)
    if fit is not None:
        xs = np.linspace(-3 * dur, 3 * dur, 400)
        ax.plot(xs, trapezoid(xs, *fit["popt"]), "b-")
    ax.set_title("primary (trapezoid fit)"); ax.set_xlabel("days from mid-transit")
    ax = axes[0, 1]
    n = np.round((t - T0) / P).astype(int)
    for par, col, lab in ((1, "tab:orange", "odd"), (0, "tab:blue", "even")):
        m = (n % 2 == par) & s
        if m.sum() > 10:
            bx, by, be = binned(x[m], yflat[m], edges)
            ax.errorbar(bx, by, be, fmt="o-", color=col, ms=4, label=lab)
    ax.legend(); ax.set_title("odd vs even"); ax.set_xlabel("days")
    ax = axes[0, 2]
    x2 = fold_dt(t, T0 + P / 2, P)
    s2 = np.abs(x2) < 3 * dur
    bx, by, be = binned(x2[s2], yflat[s2], edges)
    ax.plot(x2[s2], yflat[s2], ".", color="0.8", ms=2)
    ax.errorbar(bx, by, be, fmt="go", ms=4)
    ax.set_title("secondary (phase 0.5)"); ax.set_xlabel("days")
    ax = axes[1, 0]
    plotted = False
    if sec is not None:
        for g in sorted(set(sec.tolist())):
            m = (sec == g) & s
            if m.sum() > 10:
                bx, by, be = binned(x[m], yflat[m], np.linspace(-3 * dur, 3 * dur, 21))
                if len(bx):
                    ax.plot(bx, by, "o-", ms=3, label=f"S{g}")
                    plotted = True
        if plotted:
            ax.legend(fontsize=7)
    if not plotted:
        ax.text(0.5, 0.5, "No sector folds available", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("per-sector folds"); ax.set_xlabel("days")
    ax = axes[1, 1]
    if len(tab):
        ax.errorbar(tab[:, 1], tab[:, 2] * 1e3, tab[:, 3] * 1e3, fmt="ko", ms=4)
    ax.axhline(0, color="gray"); ax.set_title("individual event depths (ppt)"); ax.set_xlabel("BTJD")
    ax = axes[1, 2]
    if len(null_means):
        ax.hist(null_means * 1e3, bins=30, color="0.7")
        ax.axvline(obs_mean * 1e3, color="r")
    else:
        ax.text(0.5, 0.5, "Random-phase test unavailable", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("mean depth at random phases (red = candidate)"); ax.set_xlabel("ppt")
    plt.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def plot_diff_images(results, neigh, coord, path):
    if not results:
        return
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 5), squeeze=False)
    for ax, r in zip(axes[0], results):
        ax.imshow(r["D"], origin="lower", cmap="viridis")
        ax.plot(r["x0"], r["y0"], "r+", ms=16, mew=2, label="target")
        if np.isfinite(r["cx"]):
            ax.plot(r["cx"], r["cy"], "wx", ms=12, mew=2, label="diff. centroid")
        ny, nx = r["D"].shape
        for sep, tn, tm, ratio, ra, dec in neigh:
            if ratio < 0.1 or sep > 50:
                continue
            try:
                px, py = r["tpf"].wcs.world_to_pixel(SkyCoord(ra * u.deg, dec * u.deg))
                if 0 <= px < nx and 0 <= py < ny:
                    ax.plot(px, py, "o", mfc="none", mec="orange", ms=9)
                    ax.text(px + 0.2, py + 0.2, f"{tm:.1f}", color="orange", fontsize=7)
            except Exception:
                pass
        ax.set_title(f"S{getattr(r['tpf'], 'sector', '?')}: off={r['offset']:.0f}\" +/- {r['err']:.0f}\"")
        ax.legend(fontsize=7, loc="upper right")
    plt.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


# ------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tic", type=int, help="TESS Input Catalog identifier; if omitted, you will be prompted")
    ap.add_argument("--source", choices=["auto", "spoc", "ffi"], default="auto")
    ap.add_argument("--sectors", type=int, nargs="+")
    ap.add_argument("--period", type=float)
    ap.add_argument("--epoch", type=float)
    ap.add_argument("--duration", type=float, help="days")
    ap.add_argument("--pmin", type=float, default=0.5)
    ap.add_argument("--pmax", type=float, default=20.0)
    ap.add_argument("--window", type=float, default=1.0, help="biweight window in days")
    ap.add_argument("--cutout-size", type=int, default=11)
    ap.add_argument("--aperture-radius", type=float, default=1.5)
    ap.add_argument("--bkg-inner", type=float, default=3.0)
    ap.add_argument("--bin-minutes", type=float, default=30.0)
    ap.add_argument("--max-diff-sectors", type=int, default=4)
    ap.add_argument("--skip-diff", action="store_true", help="skip pixel-level difference imaging")
    ap.add_argument("--skip-catalogs", action="store_true", help="skip TOI/archive/Gaia lookups")
    ap.add_argument("--out", default="candidate_dossiers")
    a = ap.parse_args()
    if a.tic is None:
        try:
            entered = input("Enter TIC ID to verify: ").strip()
            a.tic = int(entered)
        except (EOFError, ValueError):
            raise SystemExit("Please enter a valid integer TIC ID, or pass --tic TIC_ID.")
    if a.tic <= 0:
        raise SystemExit("TIC ID must be a positive integer.")
    tic = a.tic
    outdir = os.path.join(a.out, f"TIC{tic}")
    os.makedirs(outdir, exist_ok=True)

    print(f"=== Candidate dossier: TIC {tic} ===")
    print("\n[0] Identity and surroundings")
    info, coord = tic_identity(tic)
    print(f"  {coord.to_string('hmsdms')}  Tmag={info['Tmag']:.2f}  Teff={info['Teff']:.0f} K  "
          f"R={info['rad']:.2f} Rsun  M={info['mass']:.2f} Msun  plx={info['plx']:.2f} mas")
    NUM["tic"] = tic
    NUM["stellar"] = {k: (None if not np.isfinite(val) else val) for k, val in info.items() if k != "gaia_dr2"}
    neigh = tic_neighbors(coord, info["Tmag"], tic)
    ap_arcsec = a.aperture_radius * PIXEL_ARCSEC
    R_ap = sum(n_[3] for n_ in neigh if n_[0] <= ap_arcsec)
    bright = [n_ for n_ in neigh if n_[3] >= 0.1 and n_[0] <= 63]
    print(f"  {len(bright)} neighbours within 63\" at >=10% of the target flux (brightest 8):")
    for sep, tn, tm, ratio, _, _ in sorted(bright, key=lambda r: -r[3])[:8]:
        print(f"    TIC {tn}: {sep:5.1f}\"  Tmag {tm:5.2f}  {ratio:7.2f}x target")
    print(f"  neighbour flux inside a {ap_arcsec:.0f}\" aperture: {R_ap:.2f}x the target")

    # ---- light curve
    print("\n[1] Light curve")
    lc, source = None, None
    if a.source in ("auto", "spoc"):
        try:
            lc, source = v.load_lc(tic, w.QUALITY_BITMASK)
        except Exception as e:
            print(f"  no SPOC/QLP light curve ({e})")
            if a.source == "spoc":
                raise SystemExit(1)
    if lc is None:
        lc = w.load_ffi(coord, a.cutout_size, a.aperture_radius, a.bkg_inner, a.bin_minutes, a.sectors)
        source = "FFI"
    lc = v.clean(lc)
    t = np.asarray(lc.time.value, float)
    y = np.asarray(lc.flux.value, float)
    dy = v.safe_dy(lc, y)
    sec = np.asarray(lc["sector"], int) if "sector" in lc.columns else None
    order = np.argsort(t)
    t, y, dy = t[order], y[order], dy[order]
    sec = sec[order] if sec is not None else None
    cad = float(np.median(np.diff(t)))
    base = t[-1] - t[0]
    p2p = 1.4826 * np.median(np.abs(np.diff(y))) / np.sqrt(2)
    print(f"  source {source}: {len(t)} points, cadence {cad*1440:.1f} min, span {base:.0f} d"
          + (f", sectors {sorted(set(sec.tolist()))}" if sec is not None else ""))
    print(f"  point-to-point scatter {p2p*1e3:.2f} ppt")
    NUM["light_curve"] = {"source": source, "n_points": int(len(t)), "cadence_min": cad * 1440,
                          "scatter_ppt": p2p * 1e3}

    # ---- LS
    freq = np.linspace(0.05, 12, 30000)
    ls = LombScargle(t, y, dy).power(freq)
    peaks = []
    for i in np.argsort(ls)[::-1]:
        if all(abs(freq[i] - f) > 0.08 for f in peaks):
            peaks.append(freq[i])
        if len(peaks) == 5:
            break
    print("  top Lomb-Scargle periods of the un-flattened curve (d): " + ", ".join(f"{1/f:.3f}" for f in peaks))

    # ---- search
    print("\n[2] Period search")
    if a.period and a.epoch and a.duration:
        P, T0, dur = a.period, a.epoch, a.duration
        res, alts, sde, peak_snr = None, [], np.nan, np.nan
        print("  using the ephemeris you supplied")
    else:
        yf0, _ = v.biweight_detrend(t, y, a.window)
        pmax = min(a.pmax, base / 3)
        durs = np.array([0.04, 0.07, 0.1, 0.15, 0.2, 0.3])
        durs = durs[durs < 0.9 * a.pmin]
        best, res, alts = bls_search(t, yf0, dy, durs, a.pmin, pmax)
        P, T0, dur = best["period"], best["t0"], best["duration"]
        if a.period:
            P = a.period
        sde, peak_snr = best["sde"], best["peak_snr"]
        print(f"  BLS: P={P:.5f} d, duration {dur*24:.2f} h, depth {best['depth']*1e3:.2f} ppt, "
              f"SDE {sde:.1f}, peak SNR {peak_snr:.1f}")
        print("  distinct strongest periods: " + ", ".join(f"{p:.4f}" for p in alts))
        if dur >= durs.max() - 1e-9:
            print("  note: the best duration sits at the edge of the search grid")
    search_duration = dur
    max_screen_duration = 0.2 * P
    if search_duration >= max_screen_duration:
        check("Search duration vs period", "FAIL",
              f"BLS duration {search_duration*24:.2f} h is at least 20% of P={P:.5f} d; "
              f"using {max_screen_duration*24:.2f} h only to continue diagnostic plots")
        dur = max_screen_duration
    else:
        check("Search duration vs period", "PASS",
              f"BLS duration {search_duration*24:.2f} h is within 20% of P={P:.5f} d")
    cadence_ok = cad <= dur / 3
    NUM["ephemeris"] = {"P": P, "T0": T0, "duration_d": dur,
                        "search_duration_d": search_duration,
                        "sde": None if res is None else sde}

    # ---- detrend with the transits masked
    mask = v.in_transit_mask(t, P, T0, dur, 1.0)
    yflat, trend = v.biweight_detrend(t, y, a.window, mask)
    tab = event_table(t, yflat, T0, P, dur, cad)
    d_depth0 = float(np.mean(tab[:, 2])) if len(tab) else 1e-3
    fit = safe("Transit fit", fit_transit, t, yflat, dy, T0, P, dur, d_depth0)

    print("\n[3] Transit fit and physical plausibility")
    if fit is not None:
        dt0, depth, T14, ing = fit["popt"]
        derr = fit["err"][1] * np.sqrt(max(1.0, fit["chi2r"]))
        T0 = T0 + dt0
        dur_fit = T14
        depth_corr = depth * (1 + R_ap) if source == "FFI" else depth
        rp_rs = np.sqrt(max(depth_corr, 0))
        rp_rj = rp_rs * info["rad"] * 109.08 / 11.21 if np.isfinite(info["rad"]) else np.nan
        print(f"  trapezoid fit: depth {depth*1e3:.2f} +/- {derr*1e3:.2f} ppt, T14 {T14*24:.2f} h, "
              f"ingress fraction {ing:.2f}, chi2_red {fit['chi2r']:.2f}")
        if source == "FFI":
            print(f"  FFI aperture is not crowding-corrected: depth on target = {depth_corr*1e3:.2f} ppt")
        print(f"  Rp/Rs = {rp_rs:.3f}  ->  Rp = {rp_rj:.2f} R_Jup" if np.isfinite(rp_rj) else f"  Rp/Rs = {rp_rs:.3f}")
        NUM["fit"] = {"depth_ppt": depth * 1e3, "depth_err_ppt": derr * 1e3, "T14_h": T14 * 24,
                      "rp_rs": rp_rs, "rp_rjup": None if not np.isfinite(rp_rj) else rp_rj}
        t14max = expected_t14(P, info)
        snr_fit = depth / derr if derr > 0 else np.nan
        # ---- checks
        if np.isfinite(snr_fit):
            st = "PASS" if snr_fit >= 7.1 and (res is None or sde >= 9) else ("WARN" if snr_fit >= 7.1 else "FAIL")
            check("Signal significance", st, f"depth SNR {snr_fit:.1f}" + ("" if res is None else f", BLS SDE {sde:.1f}"))
        period_fraction = T14 / P
        duration_status = "FAIL" if period_fraction >= 0.198 else "PASS"
        check("Transit duration vs period", duration_status,
              f"T14 is {period_fraction*100:.1f}% of the orbital period (screening limit 20%)")
        if np.isfinite(t14max):
            ratio = T14 / t14max
            st = "PASS" if ratio <= 1.3 else ("WARN" if ratio <= 1.6 else "FAIL")
            check("Duration vs stellar density", st, f"T14 {T14*24:.2f} h vs max central {t14max*24:.2f} h (x{ratio:.2f})")
        if np.isfinite(rp_rj):
            st = "PASS" if rp_rj <= 1.5 else ("WARN" if rp_rj <= 2.2 else "FAIL")
            check("Implied planet size", st, f"{rp_rj:.2f} R_Jup (limb darkening ignored)")
        if not cadence_ok:
            check("Cadence", "WARN", f"cadence {cad*1440:.0f} min gives <3 points per transit")
    dur = dur_fit if fit is not None else dur

    # ---- aliases / systematics
    print("\n[4] Aliases and systematics")
    hits = orbit_alias(P)
    check("TESS orbit alias", "FAIL" if hits else "PASS", f"P near {', '.join(hits)}" if hits else f"P={P:.3f} d not near the 13.7 d orbit")
    related = [(i, f"{1/f:.3f} d ~ {lab}") for i, f in enumerate(peaks)
               for lab, ref in (("P", P), ("P/2", P / 2), ("2P", 2 * P), ("P/3", P / 3), ("3P", 3 * P))
               if abs(1 / f - ref) / ref < 0.05]
    st = "FAIL" if any(i == 0 for i, _ in related) else ("WARN" if related else "PASS")
    check("Rotation/pulsation harmonic", st, "; ".join(r for _, r in related) if related else "no LS peak matches P or a harmonic")
    if np.isfinite(info["Teff"]) and info["Teff"] > 6700:
        check("Stellar type", "WARN", f"Teff {info['Teff']:.0f} K is in the delta Scuti/gamma Dor range; check for pulsations")
    stab = {}
    for win in (0.75, 1.0, 1.5):
        yv, _ = v.biweight_detrend(t, y, win, mask)
        tb = event_table(t, yv, T0, P, dur, cad)
        stab[win] = float(tb[:, 2].mean()) if len(tb) else np.nan
    vals = np.array(list(stab.values()))
    if np.all(np.isfinite(vals)):
        spread = (vals.max() - vals.min()) / max(abs(vals.mean()), 1e-9)
        st = "FAIL" if np.any(vals <= 0) else ("PASS" if spread < 0.3 else "WARN")
        check("Detrending stability", st, "mean depth " + ", ".join(f"{k} d: {val*1e3:.2f} ppt" for k, val in stab.items()))

    # ---- event-level
    print("\n[5] Event-level tests")
    tab = event_table(t, yflat, T0, P, dur, cad)
    null_means, obs_mean = np.array([]), np.nan
    if len(tab) >= 3:
        d = tab[:, 2]
        obs_mean = float(d.mean())
        worst = int(np.argmax(d)); keep = np.arange(len(d)) != worst
        frac_pos = float(np.mean(d > 0))
        lo = float(d[keep].mean() / d.mean()) if d.mean() > 0 else 0.0
        st = "PASS" if len(tab) >= 5 else "WARN"
        check("Number of events", st, f"{len(tab)} events with data")
        st = "PASS" if frac_pos >= 0.8 and lo >= 0.7 else ("FAIL" if frac_pos < 0.6 or lo < 0.5 else "WARN")
        check("Event consistency", st, f"{frac_pos*100:.0f}% of events positive; mean without deepest = {lo*100:.0f}% of full mean")
        odd, even = d[tab[:, 0] % 2 == 1], d[tab[:, 0] % 2 == 0]
        if len(odd) > 1 and len(even) > 1:
            sg = np.hypot(odd.std(ddof=1) / np.sqrt(len(odd)), even.std(ddof=1) / np.sqrt(len(even)))
            z = abs(odd.mean() - even.mean()) / max(sg, 1e-12)
            check("Odd/even depth", "PASS" if z < 3 else "FAIL", f"odd {odd.mean()*1e3:.2f} vs even {even.mean()*1e3:.2f} ppt ({z:.1f} sigma)")
        else:
            check("Odd/even depth", "N/A", "too few events per parity")
        sec_tab = event_table(t, yflat, T0 + P / 2, P, dur, cad)
        if len(sec_tab) >= 3:
            ds = float(sec_tab[:, 2].mean())
            es = float(sec_tab[:, 2].std(ddof=1) / np.sqrt(len(sec_tab)))
            st = "PASS" if (ds < 0.3 * obs_mean or abs(ds) < 3 * es) else ("FAIL" if ds > 0.5 * obs_mean else "WARN")
            check("Secondary eclipse", st, f"{ds*1e3:.2f} +/- {es*1e3:.2f} ppt at phase 0.5 (primary {obs_mean*1e3:.2f})")
        pval, null_means = null_test(t, yflat, T0, P, dur, cad, obs_mean)
        if np.isfinite(pval):
            check("Random-phase null test", "PASS" if pval < 0.01 else ("WARN" if pval < 0.05 else "FAIL"),
                  f"{pval*100:.1f}% of random phases give an equal or larger mean depth")
        if sec is not None and len(set(sec.tolist())) > 1:
            good, tot = 0, 0
            for g in sorted(set(sec.tolist())):
                m = sec == g
                tb = event_table(t[m], yflat[m], T0, P, dur, cad)
                if len(tb) >= 2:
                    tot += 1
                    z = tb[:, 2].mean() / (tb[:, 2].std(ddof=1) / np.sqrt(len(tb)) + 1e-12)
                    good += int(z >= 2)
                    print(f"    sector {g}: {tb[:,2].mean()*1e3:.2f} ppt ({len(tb)} events, {z:.1f} sigma)")
            if tot:
                check("Per-sector recovery", "PASS" if good / tot >= 0.75 else ("WARN" if good / tot >= 0.5 else "FAIL"),
                      f"signal at >=2 sigma in {good}/{tot} sectors")
    else:
        check("Number of events", "FAIL", "fewer than 3 usable events at this ephemeris")

    # ---- crowding
    print("\n[6] Crowding and pixel-level checks")
    if source == "FFI":
        st = "PASS" if R_ap < 0.3 else ("WARN" if R_ap < 1.5 else "FAIL")
        check("Crowding", st, f"neighbours contribute {R_ap:.2f}x the target flux in the aperture (FFI, not corrected)")
    else:
        cr = info["contratio"]
        check("Crowding", "PASS" if not np.isfinite(cr) or cr < 0.3 else "WARN",
              f"TIC contamination ratio {cr:.3f}; SPOC PDCSAP already corrects for crowding" if np.isfinite(cr)
              else "no TIC contamination ratio; SPOC PDCSAP already corrects for crowding")
    diff_results = []
    if not a.skip_diff and len(tab) >= 3:
        by_sector = {}
        if sec is not None:
            for g in sorted(set(sec.tolist())):
                m = sec == g
                by_sector[g] = len(event_table(t[m], yflat[m], T0, P, dur, cad))
        try:
            for tpf, kind in load_tpfs(a, coord, source, sec, by_sector):
                r = diff_image_sector(tpf, kind, coord, T0, P, dur)
                if r is not None:
                    diff_results.append(r)
                    print(f"    sector {getattr(tpf, 'sector', '?')}: difference-image centroid offset "
                          f"{r['offset']:.1f}\" +/- {r['err']:.1f}\" from the target ({r['n_events']} events)")
        except Exception as e:
            check("Difference imaging", "N/A", f"pixel files unavailable: {type(e).__name__}: {e}")
        if diff_results:
            statuses = []
            for r in diff_results:
                if not np.isfinite(r["offset"]):
                    continue
                sig = r["offset"] / r["err"] if r["err"] and np.isfinite(r["err"]) and r["err"] > 0 else np.inf
                statuses.append("PASS" if r["offset"] < 10 else ("PASS" if sig < 2 else ("WARN" if r["offset"] < 21 else "FAIL")))
            if statuses:
                st = "FAIL" if "FAIL" in statuses else ("WARN" if "WARN" in statuses else "PASS")
                check("Difference-image centroid", st,
                      ", ".join(f"{r['offset']:.0f}\"" for r in diff_results) + " offset from the target per sector")
            safe("Difference-image figure", plot_diff_images, diff_results, neigh, coord,
                 os.path.join(outdir, "fig_difference_images.png"))
        elif not any(c[0] == "Difference imaging" for c in CHECKS):
            check("Difference imaging", "N/A", "too few events with pixel data")

    # ---- catalogs
    if not a.skip_catalogs:
        print("\n[7] Catalog checks")
        ruwe = safe("Gaia RUWE", gaia_ruwe, coord)
        if ruwe is not None and np.isfinite(ruwe):
            check("Gaia RUWE", "PASS" if ruwe < 1.4 else "WARN", f"RUWE {ruwe:.2f}" + ("" if ruwe < 1.4 else " (possible unresolved companion)"))
            NUM["ruwe"] = ruwe
        tois = safe("TOI catalog", toi_lookup, tic)
        if tois is not None:
            if tois:
                k = lambda r, name: next((r[c] for c in r if c.strip().lower() == name), "")
                check("TOI catalog", "INFO", "ALREADY LISTED: " + "; ".join(
                    f"TOI {k(r, 'toi')} P={k(r, 'period (days)')} d disp={k(r, 'tfopwg disposition') or k(r, 'tess disposition')}" for r in tois))
            else:
                check("TOI catalog", "INFO", "no TOI for this TIC on ExoFOP")
        known = safe("NASA Exoplanet Archive", archive_lookup, tic)
        if known is not None:
            check("NASA Exoplanet Archive", "INFO",
                  ("confirmed: " + ", ".join(r.get("pl_name", "?") for r in known)) if known else "no confirmed planet for this TIC")

    # ---- figures and files
    print("\n[8] Writing outputs")
    safe("Overview figure", plot_overview, t, y, yflat, trend, sec, T0, P, os.path.join(outdir, "fig_overview.png"), f"TIC {tic}")
    if res is not None:
        safe("Periodogram figure", plot_periodograms, freq, ls, res, alts, P, os.path.join(outdir, "fig_periodograms.png"))
    safe("Fold figure", plot_folds, t, yflat, dy, sec, T0, P, dur, fit, tab, null_means, obs_mean,
         os.path.join(outdir, "fig_folds.png"))
    np.savetxt(os.path.join(outdir, "lightcurve.csv"),
               np.column_stack([t, y, yflat, dy, sec if sec is not None else np.zeros_like(t)]),
               delimiter=",", header="time_btjd,flux,flux_detrended,flux_err,sector", comments="")
    counts = {s: sum(1 for c in CHECKS if c[1] == s) for s in ("PASS", "WARN", "FAIL", "N/A", "INFO")}
    critical = {name: next((status for check_name, status, _ in CHECKS if check_name == name), "N/A")
                for name in ("Signal significance", "Search duration vs period",
                             "Transit duration vs period", "Detrending stability",
                             "Event consistency", "Number of events")}
    if any(status == "FAIL" for status in critical.values()):
        assessment = "NOT PROMISING: one or more core transit checks failed"
    elif all(status == "PASS" for status in critical.values()):
        assessment = "PROMISING FOR FOLLOW-UP: core automated checks passed"
    else:
        assessment = "INCONCLUSIVE: core checks are incomplete or need manual review"
    print(f"\n=== Automated assessment: {assessment} ===")
    NUM["assessment"] = assessment
    NUM["core_checks"] = critical
    NUM["checks"] = [{"name": n_, "status": s_, "detail": d_} for n_, s_, d_ in CHECKS]
    with open(os.path.join(outdir, "summary.json"), "w") as f:
        json.dump(NUM, f, indent=2, default=float)
    with open(os.path.join(outdir, "report.md"), "w") as f:
        f.write(f"# Vetting dossier: TIC {tic}\n\n")
        f.write("This is a record of the evidence, including the tests the signal fails. "
                "It does not by itself establish a planet.\n\n")
        f.write(f"- Position: {coord.to_string('hmsdms')}\n- Tmag {info['Tmag']:.2f}, Teff {info['Teff']:.0f} K, "
                f"R {info['rad']:.2f} Rsun, M {info['mass']:.2f} Msun\n")
        f.write(f"- Light curve: {source}, {len(t)} points over {base:.0f} d\n")
        f.write(f"- Ephemeris: P = {P:.5f} d, T0 = {T0:.4f} BTJD, duration = {dur*24:.2f} h\n\n")
        f.write(f"## Automated assessment\n\n**{assessment}.** This is a prioritization screen, not confirmation of a planet.\n\n")
        f.write("| Check | Result | Detail |\n|---|---|---|\n")
        for n_, s_, d_ in CHECKS:
            f.write(f"| {n_} | {s_} | {d_} |\n")
        f.write("\n## Figures\n- fig_overview.png\n- fig_periodograms.png\n- fig_folds.png\n- fig_difference_images.png\n\n")
        f.write("## Not checked here\n- TESS Eclipsing Binary catalog, Gaia DR3 variability classes, VSX\n"
                "- SPOC/QLP data-validation reports\n- Limb-darkened fit with MCMC and proper uncertainties\n"
                "- Ground-based photometry, imaging and spectroscopy follow-up\n")
    print(f"\n=== Result: {counts['PASS']} PASS, {counts['WARN']} WARN, {counts['FAIL']} FAIL "
          f"({counts['N/A']} could not run) ===")
    for n_, s_, d_ in CHECKS:
        if s_ in ("FAIL", "WARN"):
            print(f"  {s_}: {n_} - {d_}")
    print(f"\nOutputs in {outdir}/")


if __name__ == "__main__":
    main()
