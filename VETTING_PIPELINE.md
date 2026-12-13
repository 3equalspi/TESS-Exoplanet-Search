# Candidate vetting workflow

`post_search_vetting.py` performs a repeatable, evidence-producing review of a
transit-like signal. Its default target is TIC 631902776, using the period,
epoch, and duration in `tess_lc_cache/candidate_signals.csv`:

```bash
python3 post_search_vetting.py --tic 631902776
```

The main workflow uses the project's Lightkurve, Astropy, Astroquery, Wotan,
NumPy, and Matplotlib environment. It searches SPOC and then QLP light curves,
unless `--source` selects one source explicitly. Catalog checks query the MAST
TIC and Gaia DR3 within 3 arcminutes so Gaia sources can be compared with an
offset transit centroid. Pixel checks use SPOC target pixels where available
and otherwise request small TESScut cutouts.

## Evidence generated

The output is written to `tess_vetting_results/TIC631902776/` by default:

- `report.md` and `summary.json`: review outcome, inputs, checks, and caveats.
- `vetting_overview.png`: time series, folds at P/2, P, and 2P, per-event
  depths, and local BLS comparison.
- `events.csv`, `sector_depths.csv`, `review_lightcurve.csv`: measurements
  needed to inspect or reproduce the checks.
- `gaia_neighbors.csv`: nearby Gaia sources, angular separations, and
  parallax/proper-motion comparisons when Gaia data are available.
- `pixel_difference_images.png`: transit difference images and centroid
  offsets when suitable pixel data are available.

The run removes downloaded MAST files for this TIC from the cache afterward to
limit storage use. Pass `--keep-downloads` to retain them. The pipeline does
not remove the report or other output files.

If the TIC is absent from the candidate manifest, provide a complete ephemeris:

```bash
python3 post_search_vetting.py --tic 631902776 \
  --period 2.127478 --epoch 1354.161457 --duration 0.096487
```

The values above are the current search result and are supplied as an example;
check the candidate manifest or your latest search output before overriding
them.

## Optional published vetters

The built-in checks run without these extra packages. To request additional
published vetting methods when their Python packages are installed in the
active environment, use:

```bash
python3 post_search_vetting.py --tic 631902776 --triceratops --leo-vetter
```

TRICERATOPS reports model-dependent false-positive and nearby-false-positive
probabilities over its astrophysical scenarios. LEO-Vetter reports flux-level
metrics and threshold flags; `--leo-pixels` additionally requests its pixel
vetting path. The code records a clear unavailable/error status if an optional
package cannot run. Installation and usage details are maintained by the
projects: [TRICERATOPS](https://github.com/stevengiacalone/triceratops) and
[LEO-Vetter](https://github.com/mkunimoto/LEO-Vetter). Carina also mentioned
[LATTE](https://github.com/noraeisner/LATTE); it is a separate diagnostic
reporting workflow and is not required by this script.

## Reading the result

This program is for candidate triage, not planet confirmation or a novelty
claim. A passed check means only that the particular diagnostic did not raise
its flag. Review the plots and measurements, inspect the TIC/Gaia source
context, and seek independent follow-up before describing the signal as a
validated planet.

For TIC 631902776, the reported Gaia neighbor at roughly 1 arcsecond is far
closer than TESS's approximately 21-arcsecond pixels. Gaia astrometry can show
whether nearby sources have similar parallax and proper motion, and TESS pixel
diagnostics can test for a larger centroid offset. Neither can reliably assign
a transit at 1 arcsecond to one component of the pair. A centered TESS
difference-image centroid does not resolve that host-star ambiguity. A centroid
near a cutout edge has additional position uncertainty from the truncated image;
its bootstrap error measures only event-to-event variation and does not include
that systematic uncertainty.
