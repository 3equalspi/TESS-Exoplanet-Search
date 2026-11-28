#!/usr/bin/env python3
"""
Vet any TIC, including faint stars that have no SPOC/QLP light curve.

Needs vet_tic_159844477.py in the same folder (its helper functions are reused).

Light-curve source (--source auto):
  1. SPOC / QLP products via the same loader as before
  2. otherwise a TESScut full-frame-image cutout + simple aperture photometry
     (circular aperture on the target, background from the faintest outer pixels)

Extra checks for crowded fields (--neighbors-csv, the ExoFOP "nearby stars" table):
  - flux ratios of neighbours, how much of the aperture flux is not the target,
  - what a given observed depth would imply if the signal is on the target or on a neighbour.

Usage:
  python3 vet_tic.py --tic 126578018 --neighbors-csv neighbors.csv
  python3 vet_tic.py --tic 126578018 --ra 09:07:19.39 --dec=-51:51:45.35 --sectors 9 10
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
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.timeseries import LombScargle

import vet_tic_159844477 as v

warnings.filterwarnings("ignore", category=lk.LightkurveWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

PIXEL_ARCSEC = 21.0
QUALITY_BITMASK = "hard"


# ------------------------------------------------------------ neighbours
def _f(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return np.nan


def read_neighbors(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [{(k or "").strip(): (val or "").strip() for k, val in r.items()}
                for r in csv.DictReader(f)]


def neighbor_report(rows, tic, ap_radius_px):
    tgt = next((r for r in rows if r.get("TIC ID") == str(tic)), None)
    if tgt is None:
        print(f"  TIC {tic} not found in the neighbours table")
        return None, [], np.nan, 0.0
    tt = _f(tgt.get("TESS Mag"))
    coord = SkyCoord(tgt["RA"], tgt["Dec"], unit=(u.hourangle, u.deg))
    seen, neigh = set(), []
    for r in rows:
        if r.get("TIC ID") == str(tic):
            continue
        key = (r.get("RA"), r.get("Dec"))
        if key in seen:      # ExoFOP lists some stars twice under merged TIC IDs
            continue
        seen.add(key)
        sep, tm = _f(r.get("Separation (arcsec)")), _f(r.get("TESS Mag"))
        if np.isfinite(sep) and np.isfinite(tm):
            neigh.append((sep, int(r["TIC ID"]), tm, 10 ** (-0.4 * (tm - tt))))
    neigh.sort()
    ap_arcsec = ap_radius_px * PIXEL_ARCSEC
    R_ap = sum(r for sep, _, _, r in neigh if sep <= ap_arcsec)
    print(f"  target Tmag {tt:.2f} at {tgt['RA']} {tgt['Dec']}")
    print(f"  neighbours within 63\" (3 px) with flux >= 5% of the target:")
    print(f"  {'TIC':>10} {'sep"':>6} {'Tmag':>6} {'flux/target':>12}")
    for sep, tn, tm, r in neigh:
        if sep <= 63 and r >= 0.05:
            print(f"  {tn:10d} {sep:6.1f} {tm:6.2f} {r:12.2f}")
    r21 = sum(r for sep, _, _, r in neigh if sep <= PIXEL_ARCSEC)
    print(f"  flux of neighbours within 1 px (21\"): {r21:.2f} x target "
          f"-> target is ~{100/(1+r21):.0f}% of the light there (ignores the PSF shape)")
    print(f"  flux of neighbours inside the {ap_arcsec:.0f}\" aperture: {R_ap:.2f} x target")
    return coord, neigh, tt, R_ap


def dilution_report(depth_obs, neigh, R_ap, ap_arcsec):
    print(f"  observed depth {depth_obs*1e3:.2f} ppt in an aperture where the target is "
          f"1/(1+{R_ap:.1f}) of the flux")
    print(f"    -> intrinsic depth if the signal is on the TARGET: {depth_obs*(1+R_ap)*1e3:.1f} ppt")
    for sep, tn, tm, r in [n for n in neigh if n[0] <= ap_arcsec and n[3] >= 0.05][:6]:
        print(f"    -> if on TIC {tn} ({sep:.0f}\", Tmag {tm:.1f}, {r:.2f}x target): "
              f"{depth_obs*(1+R_ap)/r*1e3:.2f} ppt")


# ------------------------------------------------------------ FFI photometry
def coord_from_tic(tic):
    from astroquery.mast import Catalogs
    r = Catalogs.query_criteria(catalog="TIC", ID=int(tic))[0]
    return SkyCoord(float(r["ra"]) * u.deg, float(r["dec"]) * u.deg)


def bin_series(t, vals, err, width):
    idx = np.floor((t - t[0]) / width).astype(int)
    _, inv, cnt = np.unique(idx, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    keep = cnt >= max(1, 0.5 * np.median(cnt))
    tb = np.bincount(inv, t) / cnt
    eb = np.sqrt(np.bincount(inv, np.where(np.isfinite(err), err, 0.0) ** 2)) / cnt
    out = {}
    for k, a in vals.items():
        fin = np.isfinite(a)
        s = np.bincount(inv, np.where(fin, a, 0.0))
        n = np.bincount(inv, fin.astype(float))
        out[k] = np.where(n > 0, s / np.maximum(n, 1), np.nan)[keep]
    return tb[keep], out, eb[keep]


def tpf_photometry(tpf, coord, radius, bkg_inner):
    flux = np.asarray(tpf.flux.value, float)
    ferr = np.asarray(tpf.flux_err.value, float)
    t = np.asarray(tpf.time.value, float)
    n, ny, nx = flux.shape
    try:
        x0, y0 = (float(c) for c in tpf.wcs.world_to_pixel(coord))
        if not (0 <= x0 < nx and 0 <= y0 < ny):
            raise ValueError
    except Exception:
        x0, y0 = (nx - 1) / 2, (ny - 1) / 2
    yy, xx = np.mgrid[:ny, :nx]
    dist = np.hypot(xx - x0, yy - y0)
    ap = dist <= radius
    if not ap.any():
        ap = dist <= dist.min() + 0.5
    outer = dist > bkg_inner
    med_img = np.nanmedian(flux, axis=0)
    bmask = outer & (med_img <= np.nanpercentile(med_img[outer], 50))   # faint outer pixels
    bkg = np.nanmedian(flux[:, bmask], axis=1)
    sub = flux - bkg[:, None, None]
    f_ap = np.nansum(sub[:, ap], axis=1)
    f_ap[np.all(~np.isfinite(flux[:, ap]), axis=1)] = np.nan
    e_ap = np.sqrt(np.nansum(ferr[:, ap] ** 2, axis=1))
    w = np.clip(np.nan_to_num(sub[:, ap]), 0, None)
    s = w.sum(axis=1)
    safe = np.where(s > 0, s, 1.0)
    c1 = np.where(s > 0, (w * xx[ap]).sum(axis=1) / safe, np.nan)
    c2 = np.where(s > 0, (w * yy[ap]).sum(axis=1) / safe, np.nan)
    print(f"    aperture: {int(ap.sum())} px around ({x0:.1f},{y0:.1f}); "
          f"background from {int(bmask.sum())} faint outer px")
    return t, f_ap, e_ap, bkg * ap.sum(), c1, c2


def load_ffi(coord, size, radius, bkg_inner, bin_minutes, sectors):
    kw = {"sector": sectors} if sectors else {}
    search = lk.search_tesscut(coord, **kw)
    if len(search) == 0:
        raise RuntimeError("No TESScut full-frame coverage for these coordinates")
    print(search)
    try:
        tpfs = search.download_all(cutout_size=size, quality_bitmask=QUALITY_BITMASK)
    except TypeError:
        tpfs = search.download_all(cutout_size=size)
    lcs = []
    for tpf in tpfs:
        sec = getattr(tpf, "sector", None)
        sec = int(sec) if sec is not None else 0
        print(f"  sector {sec}: {len(tpf.time)} cadences")
        t, f, e, bkg, c1, c2 = tpf_photometry(tpf, coord, radius, bkg_inner)
        good = np.isfinite(t) & np.isfinite(f)
        t, f, e, bkg, c1, c2 = (a[good] for a in (t, f, e, bkg, c1, c2))
        med = np.median(f) if len(f) else np.nan
        if len(t) < 50 or not np.isfinite(med) or med <= 0:
            print(f"    skipped: median aperture flux {med:.3g} <= 0 (target not above background)")
            continue
        cad = np.median(np.diff(t))
        vals = {"f": f / med, "bkg": bkg, "c1": c1, "c2": c2}
        e = e / med
        if bin_minutes / 1440.0 > 1.5 * cad:
            t, vals, e = bin_series(t, vals, e, bin_minutes / 1440.0)
        tt = tpf.time[0] + (t - np.asarray(tpf.time.value, float)[good][0]) * u.day
        lc_s = lk.LightCurve(time=tt, flux=vals["f"], flux_err=e)
        lc_s["sap_bkg"] = vals["bkg"]
        lc_s["mom_centr1"] = vals["c1"]
        lc_s["mom_centr2"] = vals["c2"]
        lc_s["quality"] = np.zeros(len(lc_s), dtype=int)
        lc_s["sector"] = np.full(len(lc_s), sec, dtype=int)
        lcs.append(lc_s)
    if not lcs:
        raise RuntimeError("No usable FFI sector (all had non-positive aperture flux)")
    return lk.LightCurveCollection(lcs).stitch(corrector_func=lambda x: x)


# ------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tic", type=int, required=True)
    ap.add_argument("--neighbors-csv", help="ExoFOP nearby-stars table saved as CSV")
    ap.add_argument("--ra", help="e.g. 09:07:19.39 (hours)")
    ap.add_argument("--dec", help="e.g. -51:51:45.35 (use --dec=-51:... with a leading minus)")
    ap.add_argument("--source", choices=["auto", "spoc", "ffi"], default="auto")
    ap.add_argument("--sectors", type=int, nargs="+")
    ap.add_argument("--cutout-size", type=int, default=11)
    ap.add_argument("--aperture-radius", type=float, default=1.5, help="pixels")
    ap.add_argument("--bkg-inner", type=float, default=3.0, help="pixels")
    ap.add_argument("--bin-minutes", type=float, default=30.0)
    ap.add_argument("--period", type=float)
    ap.add_argument("--epoch", type=float)
    ap.add_argument("--duration", type=float, help="days")
    a = ap.parse_args()
    tic = a.tic
    print(f"=== Vetting TIC {tic} ===")

    # ---- neighbours
    coord, neigh, R_ap = None, [], 0.0
    ap_arcsec = a.aperture_radius * PIXEL_ARCSEC
    if a.neighbors_csv:
        print("\n[0] Crowding")
        coord, neigh, _, R_ap = neighbor_report(read_neighbors(a.neighbors_csv), tic, a.aperture_radius)
    if coord is None and a.ra and a.dec:
        coord = SkyCoord(a.ra, a.dec, unit=(u.hourangle, u.deg))

    # ---- load
    print("\n[1] Light curve")
    lc, source = None, None
    if a.source in ("auto", "spoc"):
        try:
            lc, source = v.load_lc(tic, QUALITY_BITMASK)
        except Exception as e:
            print(f"  no SPOC/QLP light curve ({e})")
            if a.source == "spoc":
                raise SystemExit(1)
    if lc is None:
        if coord is None:
            coord = coord_from_tic(tic)
        print(f"  falling back to TESScut FFI cutouts at {coord.to_string('hmsdms')}")
        lc = load_ffi(coord, a.cutout_size, a.aperture_radius, a.bkg_inner, a.bin_minutes, a.sectors)
        source = "FFI/TESScut"
    lc = v.clean(lc)
    t = np.asarray(lc.time.value, float)
    y = np.asarray(lc.flux.value, float)
    dy = v.safe_dy(lc, y)
    sec = np.asarray(lc["sector"], int) if "sector" in lc.columns else None
    cad = float(np.median(np.diff(t)))
    print(f"  {source}: {len(t)} points, cadence {cad*24*60:.1f} min, span {t[0]:.2f}-{t[-1]:.2f}"
          + (f", sectors {sorted(set(sec.tolist()))}" if sec is not None else ""))
    p2p = 1.4826 * np.median(np.abs(np.diff(y))) / np.sqrt(2)
    print(f"  point-to-point scatter {p2p*1e3:.1f} ppt per cadence; "
          f"~{p2p/np.sqrt(max(1, 0.15/cad))*1e3:.1f} ppt per 3.6 h transit window "
          f"(compare with the depth you are chasing)")

    # ---- Lomb-Scargle
    print("\n[2] Lomb-Scargle (un-flattened)")
    freq = np.linspace(0.05, 12, 30000)
    ls = LombScargle(t, y, dy).power(freq)
    peaks = []
    for i in np.argsort(ls)[::-1]:
        if all(abs(freq[i] - f) > 0.08 for f in peaks):
            peaks.append(freq[i])
        if len(peaks) == 5:
            break
    print("  top LS periods (d): " + ", ".join(f"{1/f:.3f}" for f in peaks)
          + f"   (max LS power {ls.max():.3f})")

    # ---- ephemeris / candidate search
    print("\n[3] Candidate ephemeris")
    P, T0, dur = v.get_ephemeris(tic, a.period, a.epoch, a.duration)
    if not (P and T0 and dur):
        lo, hi = (P * 0.97, P * 1.03) if P else (0.5, 15.0)
        yf, _ = v.biweight_detrend(t, y, 0.75)
        best, _ = v.run_bls(t, yf, dy, pmin=lo, pmax=hi)
        P, T0, dur = best["period"], best["t0"], best["duration"]
        print(f"  BLS search ({lo:.2f}-{hi:.2f} d): P={P:.5f} d, depth {best['depth']*1e3:.2f} ppt, "
              f"depth SNR {best['depth_snr']:.1f}, peak SNR {best['peak_snr']:.1f}")
        if sec is not None and len(set(sec.tolist())) > 1:
            print("  independent per-sector BLS:")
            for s in sorted(set(sec.tolist())):
                m = sec == s
                yfs, _ = v.biweight_detrend(t[m], y[m], 0.75)
                b, _ = v.run_bls(t[m], yfs, dy[m], pmin=0.5, pmax=15.0)
                print(f"    sector {s}: P={b['period']:.4f} d, depth {b['depth']*1e3:.2f} ppt, "
                      f"peak SNR {b['peak_snr']:.1f}")
    print(f"  using P={P:.5f} d, T0={T0:.4f}, duration={dur*24:.2f} h")
    related = [f"{1/f:.3f} d ~ {lab}" for f in peaks
               for lab, ref in (("P", P), ("P/2", P / 2), ("2P", 2 * P), ("P/3", P / 3), ("3P", 3 * P))
               if abs(1 / f - ref) / ref < 0.05]
    print("  LS peaks matching P or a harmonic: " + (", ".join(related) if related else "none"))

    # ---- re-detrending
    print("\n[4] Re-detrending and fresh BLS")
    mask = v.in_transit_mask(t, P, T0, dur, 1.0)
    variants, trends = {}, {}
    for w in v.BIWEIGHT_WINDOWS_D:
        name = f"biweight {w} d (masked)"
        variants[name], trends[name] = v.biweight_detrend(t, y, w, mask)
    variants["prewhitened 8 sinusoids"], used = v.prewhiten(t, y)
    print("  prewhitened periods (d): " + ", ".join(f"{1/f:.3f}" for f in used))
    results, bls_res = {}, {}
    for name, yv in variants.items():
        b, r = v.run_bls(t, yv, dy)
        results[name], bls_res[name] = b, r
        print(f"  {name:28s} best P={b['period']:.4f} d  dur={b['duration']*24:4.1f} h  "
              f"depth={b['depth']*1e3:6.2f} ppt  peakSNR={b['peak_snr']:5.1f}"
              f"{'  <- candidate period' if abs(b['period']-P)/P < 0.03 else ''}")

    # ---- event-level tests
    print("\n[5] Event-level tests (biweight 0.75 d, masked)")
    key = "biweight 0.75 d (masked)"
    yv = variants[key]
    tab = v.event_table(t, yv, T0, P, dur)
    flags = []
    if len(tab) >= 3:
        d, snr = tab[:, 2], tab[:, 2] / tab[:, 3]
        for r, s_ in zip(tab, snr):
            print(f"  epoch {int(r[0]):4d} tc={r[1]:9.3f} depth={r[2]*1e3:7.2f} ppt  err={r[3]*1e3:5.2f}  snr={s_:5.1f}")
        worst = int(np.argmax(d))
        keep = np.arange(len(d)) != worst
        print(f"  mean {d.mean()*1e3:.2f} ppt, median {np.median(d)*1e3:.2f} ppt, "
              f"mean without deepest event {d[keep].mean()*1e3:.2f} ppt; "
              f"depth<=0 in {np.sum(d <= 0)}/{len(d)} events")
        odd, even = d[tab[:, 0] % 2 == 1], d[tab[:, 0] % 2 == 0]
        if len(odd) > 1 and len(even) > 1:
            sg = np.hypot(odd.std(ddof=1) / np.sqrt(len(odd)), even.std(ddof=1) / np.sqrt(len(even)))
            print(f"  odd {odd.mean()*1e3:.2f} vs even {even.mean()*1e3:.2f} ppt "
                  f"({abs(odd.mean()-even.mean())/sg:.1f} sigma)")
        pval, _ = v.null_test(t, yv, T0, P, dur, d.mean())
        print(f"  random-phase null: fraction of random phases with mean depth >= observed = {pval:.3f}")
        if sec is not None and len(set(sec.tolist())) > 1:
            for s in sorted(set(sec.tolist())):
                m = sec == s
                tb = v.event_table(t[m], yv[m], T0, P, dur)
                if len(tb) >= 3:
                    print(f"  sector {s}: mean depth {tb[:,2].mean()*1e3:.2f} +/- "
                          f"{tb[:,2].std(ddof=1)/np.sqrt(len(tb))*1e3:.2f} ppt ({len(tb)} events)")
        if np.sum(d <= 0) > len(d) / 4:
            flags.append("many events have zero/negative depth")
        if d[keep].mean() < 0.5 * d.mean():
            flags.append("depth dominated by one event")
        if pval > 0.05:
            flags.append("depth not significant against random phases (red noise)")
        if neigh:
            print("\n[6] Dilution / which star is varying?")
            dilution_report(float(d.mean()), neigh, R_ap, ap_arcsec)
    else:
        print("  fewer than 3 usable events at this ephemeris")
        flags.append("too few usable events")

    # ---- diagnostics
    print("\n[7] Flags, background and centroids at each event")
    try:
        lc_diag = lc if source == "FFI/TESScut" else v.load_lc(tic, "none")[0]
        v.event_diagnostics(lc_diag, T0, P, dur)
    except Exception as e:
        print(f"  skipped: {type(e).__name__}: {e}")

    print("\n[8] TIC parameters")
    v.tic_parameters(tic, P)

    # ---- summary
    print("\n[Summary]")
    if related:
        flags.append("LS peak coincides with the candidate period or a harmonic")
    if not [n for n, r in results.items()
            if abs(r["period"] - P) / P < 0.03 and r["peak_snr"] > 7]:
        flags.append("BLS peak at the candidate period does not survive re-detrending")
    if neigh and R_ap > 1:
        flags.append(f"aperture is dominated by neighbours ({R_ap:.1f}x the target flux)")
    print("  " + ("\n  ".join(f"- {f}" for f in flags) if flags else "no red flags from these tests"))

    # ---- figure
    os.makedirs(v.SAVE_DIR, exist_ok=True)
    fig = plt.figure(figsize=(14, 14))
    gs = fig.add_gridspec(3, 2)
    ax = fig.add_subplot(gs[0, :])
    ax.plot(t, y, "k.", ms=2, alpha=0.5)
    ax.plot(t, trends[key], "c-", lw=1)
    for tc in T0 + P * np.arange(int((t[0] - T0) / P) - 1, int((t[-1] - T0) / P) + 2):
        if t[0] <= tc <= t[-1]:
            ax.axvline(tc, color="r", alpha=0.2)
    ax.set_title(f"TIC {tic} ({source}): normalised flux, cyan = biweight 0.75 d trend")
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(1 / freq, ls, "b-", lw=1)
    ax.axvline(P, color="r", ls="--")
    ax.set_xscale("log"); ax.set_xlabel("period (d)"); ax.set_title("Lomb-Scargle")
    ax = fig.add_subplot(gs[1, 1])
    for name, r in bls_res.items():
        ax.plot(r.period, r.power, lw=0.8, label=name)
    ax.axvline(P, color="k", ls=":"); ax.set_xscale("log"); ax.legend(fontsize=7)
    ax.set_xlabel("period (d)"); ax.set_title("BLS after each detrending")
    v.fold_panel(fig.add_subplot(gs[2, 0]), t, variants[key], T0, P, f"fold: {key}")
    v.fold_panel(fig.add_subplot(gs[2, 1]), t, variants["prewhitened 8 sinusoids"], T0, P, "fold: prewhitened")
    plt.tight_layout()
    out = os.path.join(v.SAVE_DIR, f"TIC{tic}_vetting.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"\nFigure saved to {out}")


if __name__ == "__main__":
    main()
