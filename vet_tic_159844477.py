#!/usr/bin/env python3
"""
Follow-up vetting for a single TIC (default: 159844477), reusing the data
loading/cleaning conventions of the main search script.

Tests:
  1. Detrending audit: window length of flatten(401) in days.
  2. Lomb-Scargle on the un-flattened light curve: is the candidate period (or
     P/2, 2P) a rotation period/harmonic?
  3. Re-detrending (biweight at several windows with the candidate masked, and
     sinusoid pre-whitening) followed by a fresh BLS search.
  4. Per-event depths, odd/even, leave-worst-out, random-phase null test.
  5. Quality flags, background and centroid behaviour around each event.
  6. TIC parameters and the expected vs. observed transit duration.

Usage:
  python vet_tic_159844477.py
  python vet_tic_159844477.py --tic 159844477 --period 1.72617 --epoch 1325.6 --duration 0.155
"""
import argparse
import csv
import os
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import lightkurve as lk
from astropy.timeseries import BoxLeastSquares, LombScargle

from lightcurve_io import download_search_result

warnings.filterwarnings("ignore", category=lk.LightkurveWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

CACHE_DIR = "tess_lc_cache"
SAVE_DIR = os.environ.get("TESS_PLOT_DIR", "tess_candidate_plots")
CANDIDATE_LOG = os.path.join(CACHE_DIR, "candidate_signals.csv")
FLATTEN_WINDOW = 401              # same as the main pipeline
BIWEIGHT_WINDOWS_D = [0.5, 0.75, 1.0]
BLS_DURATIONS = np.array([0.04, 0.08, 0.12, 0.16, 0.20])


# ---------------------------------------------------------------- loading
def load_lc(tic, bitmask):
    """Download + stitch like the main script, but WITHOUT flattening."""
    search = lk.search_lightcurve(f"TIC {tic}", mission="TESS", author="SPOC")
    source = "SPOC"
    if len(search) == 0:
        search = lk.search_lightcurve(f"TIC {tic}", mission="TESS", author="QLP")
        source = "QLP"
    if len(search) == 0:
        raise RuntimeError(f"No SPOC or QLP data for TIC {tic}")
    try:
        sectors = list(search.table["sequence_number"])
    except Exception:
        sectors = "?"
    print(f"  {source}: {len(search)} product(s), sectors {sectors}")
    coll = download_search_result(search, lk, CACHE_DIR, bitmask)
    lc = coll.stitch().remove_nans()
    return lc, source


def clean(lc):
    return lc.remove_nans().remove_outliers(sigma_lower=15, sigma_upper=5).normalize()


def safe_dy(lc, y):
    dy = np.asarray(lc.flux_err.value, dtype=float)
    if not np.all(np.isfinite(dy)) or np.nanmedian(dy) <= 0:
        dy = np.full_like(y, 1.4826 * np.median(np.abs(y - np.median(y))))
    return dy


# ---------------------------------------------------------- ephemeris
def get_ephemeris(tic, period, epoch, duration):
    if period and epoch and duration:
        return period, epoch, duration
    if os.path.exists(CANDIDATE_LOG):
        with open(CANDIDATE_LOG, newline="", encoding="utf-8-sig") as f:
            rows = [r for r in csv.DictReader(f) if r.get("tic_id") == str(tic)]
        if rows:
            if period:
                rows.sort(key=lambda r: abs(float(r["period_days"]) - period))
            r = rows[0]
            print(f"  ephemeris from {CANDIDATE_LOG}: P={float(r['period_days']):.5f}")
            return (period or float(r["period_days"]),
                    epoch or float(r["epoch_btjd"]),
                    duration or float(r["duration_days"]))
    return period, epoch, duration


# ---------------------------------------------------------- detrending
def in_transit_mask(t, P, T0, dur, factor=1.0):
    phase = ((t - T0 + P / 2) % P) - P / 2
    return np.abs(phase) < factor * dur


def biweight_detrend(t, y, window, mask=None):
    from wotan import flatten
    use = np.ones_like(t, bool) if mask is None else ~mask
    _, trend = flatten(t[use], y[use], method="biweight", window_length=window,
                       return_trend=True, break_tolerance=0.5, edge_cutoff=0.0)
    ok = np.isfinite(trend)
    trend_all = np.interp(t, t[use][ok], trend[ok])
    return y / trend_all, trend_all


def prewhiten(t, y, n_freq=8, fmin=0.05, fmax=12.0):
    """Iteratively remove the strongest sinusoids (cycles/day)."""
    f_grid = np.linspace(fmin, fmax, 20000)
    yc = y - np.mean(y)
    resid, freqs, model = yc.copy(), [], np.zeros_like(y)
    for _ in range(n_freq):
        power = LombScargle(t, resid).power(f_grid)
        freqs.append(f_grid[np.argmax(power)])
        cols = []
        for f in freqs:
            cols += [np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t)]
        A = np.vstack(cols).T
        coef, *_ = np.linalg.lstsq(A, yc, rcond=None)
        model = A @ coef
        resid = yc - model
    return y - model, freqs


# ---------------------------------------------------------- searches
def run_bls(t, y, dy, pmin=0.5, pmax=10.0, n=20000):
    pmax = min(pmax, (t[-1] - t[0]) / 2)
    periods = np.exp(np.linspace(np.log(pmin), np.log(pmax), n))
    res = BoxLeastSquares(t, y, dy).power(periods, BLS_DURATIONS, oversample=5)
    p = res.power
    med = np.nanmedian(p)
    mad = np.nanmedian(np.abs(p - med)) * 1.4826 + 1e-12
    i = int(np.nanargmax(p))
    return {"period": float(res.period[i]), "t0": float(res.transit_time[i]),
            "duration": float(res.duration[i]), "depth": float(res.depth[i]),
            "depth_snr": float(res.depth_snr[i]), "peak_snr": float((p[i] - med) / mad)}, res


def event_table(t, y, T0, P, dur):
    """Per-event depth with a local linear baseline. Columns: n, tc, depth, err, n_in."""
    rows = []
    n0 = int(np.floor((t.min() - T0) / P))
    n1 = int(np.ceil((t.max() - T0) / P))
    for n in range(n0, n1 + 1):
        tc = T0 + n * P
        dt = np.abs(t - tc)
        inn = dt < 0.5 * dur
        oot = (dt > 0.75 * dur) & (dt < 2.5 * dur + 0.1)
        if inn.sum() < 5 or oot.sum() < 10:
            continue
        c = np.polyfit(t[oot] - tc, y[oot], 1)
        depth = np.mean(np.polyval(c, t[inn] - tc) - y[inn])
        sig = np.std(y[oot] - np.polyval(c, t[oot] - tc)) / np.sqrt(inn.sum())
        rows.append((n, tc, depth, sig, inn.sum()))
    return np.array(rows)


def null_test(t, y, T0, P, dur, observed, n_trials=400, seed=1):
    """Mean event depth at random phases of the same period (captures red noise)."""
    rng = np.random.default_rng(seed)
    means = []
    for off in rng.uniform(0, P, n_trials):
        if min(off, P - off) < 1.5 * dur:
            continue
        tab = event_table(t, y, T0 + off, P, dur)
        if len(tab) >= 5:
            means.append(tab[:, 2].mean())
    means = np.array(means)
    return float(np.mean(means >= observed)), means


# ---------------------------------------------------------- diagnostics
def event_diagnostics(lc_diag, T0, P, dur):
    t = lc_diag.time.value
    have = [c for c in ("sap_bkg", "mom_centr1", "mom_centr2", "quality") if c in lc_diag.columns]
    if not have:
        print("  (no background/centroid/quality columns in this product)")
        return
    col = {c: np.asarray(lc_diag[c].value if hasattr(lc_diag[c], "value") else lc_diag[c], float)
           for c in have}
    def rsig(x):
        return 1.4826 * np.nanmedian(np.abs(x - np.nanmedian(x))) + 1e-12
    print(f"  {'epoch':>5} {'tc':>9} {'n_flagged':>9} {'bkg_sig':>8} {'cen1_sig':>9} {'cen2_sig':>9}")
    n0 = int(np.floor((t.min() - T0) / P)); n1 = int(np.ceil((t.max() - T0) / P))
    for n in range(n0, n1 + 1):
        tc = T0 + n * P
        w = np.abs(t - tc) < dur
        if w.sum() < 3:
            continue
        out = []
        for c in ("sap_bkg", "mom_centr1", "mom_centr2"):
            if c in col:
                out.append((np.nanmean(col[c][w]) - np.nanmedian(col[c])) / rsig(col[c]))
            else:
                out.append(np.nan)
        flagged = int(np.sum(col["quality"][w] > 0)) if "quality" in col else -1
        print(f"  {n:5d} {tc:9.3f} {flagged:9d} {out[0]:8.1f} {out[1]:9.1f} {out[2]:9.1f}")
    print("  (sigma = robust deviation of the event window from the sector median;"
          " |sigma| >> 3 at the deepest events is suspicious)")


def tic_parameters(tic, P):
    try:
        from astroquery.mast import Catalogs
        cat = Catalogs.query_criteria(catalog="TIC", ID=int(tic))
        r = cat[0]
        info = {k: (float(r[k]) if r[k] is not None and np.isfinite(float(r[k])) else np.nan)
                for k in ("Teff", "rad", "mass", "logg", "Tmag", "contratio", "plx")}
        print("  TIC: " + ", ".join(f"{k}={v:.3g}" for k, v in info.items()))
        if np.isfinite(info["rad"]) and np.isfinite(info["mass"]) and info["rad"] > 0:
            rho = info["mass"] / info["rad"] ** 3
            t14 = 13.0 * (P / 365.25) ** (1 / 3) * rho ** (-1 / 3) / 24.0  # days, b=0
            print(f"  expected max central duration ~ {t14*24:.2f} h (rho={rho:.2f} rho_sun)")
            return info, t14
        return info, np.nan
    except Exception as e:
        print(f"  TIC lookup failed: {type(e).__name__}: {e}")
        return {}, np.nan


# ---------------------------------------------------------- plotting
def fold_panel(ax, t, y, T0, P, title):
    ph = ((t - T0 + P / 2) % P) - P / 2
    sel = np.abs(ph) < 0.5
    ax.plot(ph[sel], y[sel], "k.", ms=1, alpha=0.4)
    edges = np.linspace(-0.5, 0.5, 41)
    idx = np.digitize(ph[sel], edges) - 1
    bx = [np.median(ph[sel][idx == i]) for i in range(40) if np.any(idx == i)]
    by = [np.median(y[sel][idx == i]) for i in range(40) if np.any(idx == i)]
    ax.plot(bx, by, "ro", ms=4)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("days from mid-transit")


# ---------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tic", type=int, default=159844477)
    ap.add_argument("--period", type=float, default=1.72617)
    ap.add_argument("--epoch", type=float, default=None)
    ap.add_argument("--duration", type=float, default=None, help="days")
    a = ap.parse_args()

    print(f"=== Vetting TIC {a.tic} ===")
    lc_raw, source = load_lc(a.tic, "hard")
    lc_raw = clean(lc_raw)
    t = np.asarray(lc_raw.time.value, float)
    y = np.asarray(lc_raw.flux.value, float)
    dy = safe_dy(lc_raw, y)
    cad = float(np.median(np.diff(t)))
    print(f"  {len(t)} points, cadence {cad*24*60:.1f} min, span {t[0]:.2f}-{t[-1]:.2f}")

    # ---- 1. pipeline flatten audit
    print("\n[1] Pipeline detrending audit")
    print(f"  flatten(window_length={FLATTEN_WINDOW}) = {FLATTEN_WINDOW*cad:.2f} d "
          f"({FLATTEN_WINDOW*cad*24:.1f} h) at this cadence")
    y_pipe = np.asarray(clean(lc_raw.flatten(window_length=FLATTEN_WINDOW)).flux.value, float)
    t_pipe = np.asarray(clean(lc_raw.flatten(window_length=FLATTEN_WINDOW)).time.value, float)

    # ---- ephemeris
    P, T0, dur = get_ephemeris(a.tic, a.period, a.epoch, a.duration)
    if not (P and T0 and dur):
        print("  no stored ephemeris: running BLS on 0.75 d biweight to get one")
        yf, _ = biweight_detrend(t, y, 0.75)
        best, _ = run_bls(t, yf, dy, pmin=1.3, pmax=2.2)
        P, T0, dur = best["period"], best["t0"], best["duration"]
    print(f"  using P={P:.5f} d, T0={T0:.4f}, duration={dur*24:.2f} h")

    # ---- 2. Lomb-Scargle on the un-flattened curve
    print("\n[2] Lomb-Scargle on the UN-flattened light curve")
    freq = np.linspace(0.05, 12, 30000)
    ls = LombScargle(t, y, dy).power(freq)
    order = np.argsort(ls)[::-1]
    peaks = []
    for i in order:
        if all(abs(freq[i] - f) > 0.08 for f in peaks):
            peaks.append(freq[i])
        if len(peaks) == 5:
            break
    print("  top LS periods (d): " + ", ".join(f"{1/f:.3f}" for f in peaks))
    related = []
    for f in peaks:
        for label, ref in (("P", P), ("P/2", P / 2), ("2P", 2 * P), ("P/3", P / 3)):
            if abs(1 / f - ref) / ref < 0.05:
                related.append(f"{1/f:.3f} d ~ {label}")
    print("  LS peaks matching the candidate period or a harmonic: "
          + (", ".join(related) if related else "none"))

    # ---- 3. re-detrend + fresh BLS
    print("\n[3] Re-detrending variants and fresh BLS (0.5-10 d)")
    mask = in_transit_mask(t, P, T0, dur, 1.0)
    variants = {"pipeline flatten": (t_pipe, y_pipe, np.interp(t_pipe, t, dy))}
    for w in BIWEIGHT_WINDOWS_D:
        yf, _ = biweight_detrend(t, y, w, mask)
        variants[f"biweight {w} d (masked)"] = (t, yf, dy)
    ypw, used = prewhiten(t, y)
    variants["prewhitened 8 sinusoids"] = (t, ypw, dy)
    print("  prewhitened periods (d): " + ", ".join(f"{1/f:.3f}" for f in used))
    near = [f"{1/f:.3f}" for f in used
            if any(abs(f - k / P) / (k / P) < 0.04 for k in (0.5, 1, 2, 3))]
    print("  of which at/near k/P (k=0.5,1,2,3): " + (", ".join(near) if near else "none"))

    results, bls_res = {}, {}
    for name, (tv, yv, dyv) in variants.items():
        best, res = run_bls(tv, yv, dyv)
        results[name], bls_res[name] = best, res
        near_P = abs(best["period"] - P) / P < 0.03
        print(f"  {name:28s} best P={best['period']:.4f} d  dur={best['duration']*24:4.1f} h  "
              f"depth={best['depth']*1e3:5.2f} ppt  peakSNR={best['peak_snr']:5.1f}  "
              f"{'<- candidate period' if near_P else ''}")

    # ---- 4. event-level tests (on best-detrended series)
    print("\n[4] Event-level tests (biweight 0.75 d, masked)")
    yv = variants["biweight 0.75 d (masked)"][1]
    tab = event_table(t, yv, T0, P, dur)
    snr = tab[:, 2] / tab[:, 3]
    print(f"  {'epoch':>5} {'tc':>9} {'depth_ppt':>10} {'err_ppt':>8} {'snr':>6}")
    for r, s in zip(tab, snr):
        print(f"  {int(r[0]):5d} {r[1]:9.3f} {r[2]*1e3:10.2f} {r[3]*1e3:8.2f} {s:6.1f}")
    d = tab[:, 2]
    worst = int(np.argmax(d))
    keep = np.arange(len(d)) != worst
    print(f"  mean depth {d.mean()*1e3:.2f} ppt, median {np.median(d)*1e3:.2f} ppt, "
          f"mean without deepest event (epoch {int(tab[worst,0])}) {d[keep].mean()*1e3:.2f} ppt")
    print(f"  events with depth > 0 at >1 sigma: {np.sum(snr > 1)}/{len(d)}; "
          f"events with depth <= 0: {np.sum(d <= 0)}/{len(d)}")
    odd, even = d[tab[:, 0] % 2 == 1], d[tab[:, 0] % 2 == 0]
    if len(odd) > 1 and len(even) > 1:
        sig = np.hypot(odd.std(ddof=1) / np.sqrt(len(odd)), even.std(ddof=1) / np.sqrt(len(even)))
        print(f"  odd {odd.mean()*1e3:.2f} vs even {even.mean()*1e3:.2f} ppt "
              f"(diff {abs(odd.mean()-even.mean())/sig:.1f} sigma)")
    pval, null_means = null_test(t, yv, T0, P, dur, d.mean())
    print(f"  random-phase null: fraction of random phases with mean depth >= observed = {pval:.3f}")
    # re-run BLS with the deepest event masked
    bad_tc = tab[worst, 1]
    keepmask = np.abs(t - bad_tc) > 0.5
    best_m, _ = run_bls(t[keepmask], yv[keepmask], dy[keepmask])
    print(f"  BLS after masking +/-0.5 d around epoch {int(tab[worst,0])}: P={best_m['period']:.4f} d, "
          f"depth={best_m['depth']*1e3:.2f} ppt, peakSNR={best_m['peak_snr']:.1f}")

    # ---- 5. flags / background / centroid
    print("\n[5] Quality flags, background and centroids at each event (hard mask off)")
    try:
        lc_diag, _ = load_lc(a.tic, "none")
        event_diagnostics(lc_diag, T0, P, dur)
    except Exception as e:
        print(f"  skipped: {type(e).__name__}: {e}")

    # ---- 6. stellar parameters
    print("\n[6] TIC parameters")
    info, t14 = tic_parameters(a.tic, P)

    # ---- verdict
    print("\n[Summary]")
    flags = []
    if related:
        flags.append("LS peak coincides with candidate period/harmonic -> rotation likely")
    if np.isfinite(t14) and dur > 1.5 * t14:
        flags.append(f"duration {dur*24:.1f} h exceeds expected max {t14*24:.1f} h")
    survives = [n for n, r in results.items()
                if n != "pipeline flatten" and abs(r["period"] - P) / P < 0.03 and r["peak_snr"] > 7]
    if not survives:
        flags.append("BLS peak at the candidate period does not survive re-detrending")
    if np.sum(d <= 0) > len(d) / 4:
        flags.append("many individual events have zero/negative depth")
    if d[keep].mean() < 0.5 * d.mean():
        flags.append("depth is dominated by a single event")
    if pval > 0.05:
        flags.append("depth not significant against random phases (red noise)")
    print("  " + ("\n  ".join(f"- {f}" for f in flags) if flags else "no red flags raised by these tests"))

    # ---- figure
    os.makedirs(SAVE_DIR, exist_ok=True)
    fig = plt.figure(figsize=(16, 22))
    gs = fig.add_gridspec(5, 2)
    ax = fig.add_subplot(gs[0, :])
    ax.plot(t, y, "k.", ms=1, alpha=0.5, label="raw (normalised)")
    for w in BIWEIGHT_WINDOWS_D[1:2]:
        ax.plot(t, y / biweight_detrend(t, y, w, mask)[0], "c-", lw=1, label=f"biweight {w} d trend")
    for tc in T0 + P * np.arange(-1, int((t[-1] - T0) / P) + 2):
        if t[0] <= tc <= t[-1]:
            ax.axvline(tc, color="r", alpha=0.25)
    ax.set_title(f"TIC {a.tic}: raw light curve ({source}); red lines = candidate epochs")
    ax.legend(loc="upper right")
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(1 / freq, ls, "b-", lw=1)
    for ref, lab in ((P, "P"), (P / 2, "P/2"), (2 * P, "2P")):
        ax.axvline(ref, color="r", ls="--", alpha=0.6); ax.text(ref, ls.max(), lab, color="r")
    ax.set_xscale("log"); ax.set_xlabel("period (d)"); ax.set_ylabel("LS power")
    ax.set_title("Lomb-Scargle (un-flattened)")
    ax = fig.add_subplot(gs[1, 1])
    for name, res in bls_res.items():
        ax.plot(res.period, res.power, lw=0.8, label=name)
    ax.axvline(P, color="k", ls=":"); ax.set_xscale("log")
    ax.set_xlabel("period (d)"); ax.set_ylabel("BLS power"); ax.legend(fontsize=7)
    ax.set_title("BLS after each detrending")
    slots = [(2, 0), (2, 1), (3, 0), (3, 1), (4, 0)]
    for (name, (tv, yvv, _)), (r, c) in zip(variants.items(), slots):
        fold_panel(fig.add_subplot(gs[r, c]), tv, yvv, T0, P, f"fold: {name}")
    ax = fig.add_subplot(gs[4, 1])
    for name, (tv, yvv, _) in variants.items():
        tb = event_table(tv, yvv, T0, P, dur)
        if len(tb):
            ax.plot(tb[:, 0], tb[:, 2] * 1e3, "o-", ms=4, lw=0.6, label=name)
    ax.axhline(0, color="gray"); ax.set_xlabel("epoch"); ax.set_ylabel("depth (ppt)")
    ax.legend(fontsize=7); ax.set_title("per-event depths")
    plt.tight_layout()
    out = os.path.join(SAVE_DIR, f"TIC{a.tic}_vetting.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"\nFigure saved to {out}")


if __name__ == "__main__":
    main()
