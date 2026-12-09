# TESS-Exoplanet-Search

A Python/lightkurve workflow for searching TESS SPOC or QLP light curves for transit-like signals. The periodic search is complemented by a local single/two-event dip scan. The search stores completed TIC IDs in `tess_lc_cache/processed_targets.csv`, periodic detections in `tess_lc_cache/candidate_signals.csv`, and nonperiodic event candidates in `tess_lc_cache/event_candidates.csv`. These checks prioritize human review; they do not confirm planets.

## Find catalog-screened targets for independent transit vetting

Install the packages used by the scripts (`lightkurve`, `astropy`, `transitleastsquares`, `pandas`, `matplotlib`, `requests`, and `astroquery`), then run:

```bash
python unsearched_targets.py --limit 500
python tess_search.py --targets-file catalog_cache/undersearched_candidates.csv --period-max 100
python post_search_vetting.py
```

To run the search on one or more TICs directly (including TICs already in the batch ledger), use `--tic` with space-separated or comma-separated IDs. For example, `python tess_search.py --tic 126575647`, `python tess_search.py --tic 126575647 402026209`, or `python tess_search.py --tic TIC126575647,402026209`. Duplicate IDs are removed. A CSV or one-TIC-per-line file can still be passed with `--targets-file`. The default runs TLS even when BLS pre-triage is weak; add `--fast` to let the quick BLS screen skip TLS for lower runtime and lower recall.

For a confirmed-planet benchmark, supply a published transit duration in hours;
the search records the fitted/expected ratio and prevents a duration outside the
allowed range from passing the internal vetting screen. For example, WASP-4 b can be checked
with `python tess_search.py --tic 402026209 --expected-duration-hours 2.17`.
The default tolerance is 50%; adjust it with `--duration-tolerance-frac`.

The selector now defaults to MAST's sector-by-sector QLP full-frame target lists, which cover far more stars than the archived SPOC TCE catalog. It removes TICs found in the TOI and confirmed transiting-planet catalogs, and downloads all SPOC TCE-statistics files linked by MAST's live bulk-download index (including later sectors and multi-sector searches). It also coordinate-matches against ATLAS-VAR DR1's published variable-star catalog and TOI/confirmed-host positions within 10 arcseconds to catch missing or inconsistent TIC cross-identifications. The ATLAS-VAR catalog is cached locally after the first run (~74 MB). If a required catalog cannot be retrieved or parsed, selection stops rather than silently using a weaker screen. ATLAS-VAR is used under its public MAST HLSP terms; cite [Heinze et al. 2018](https://doi.org/10.17909/T9H98D) when publishing results that use it. It also skips TICs in the processed, candidate-signal, and persistent emitted-target ledgers. Its default sectors are 97–98; sectors 99–104 are skipped because MAST currently flags timing corrections there. Choose other sectors with `--sectors 1-96` or `--sectors 40-60,70-75`. If a requested sector target-list URL returns HTTP 404, the selector skips that sector with a warning and continues using available requested sectors; it stops if none are available. Each run emits up to 500 new TICs, ranked from fewer observed sectors toward more observed sectors, using sector count as a rough prioritization proxy. This favors targets with less TESS coverage while still letting you require multiple sectors.

```bash
python unsearched_targets.py --sectors 1-98 --min-sectors 2 --limit 1000
```

A catalog-screen pass is **not a new discovery** and does not prove that a star has never been studied. Because this selector starts from QLP-observed target lists, every selected target has already received QLP light-curve processing and large-scale transit-search coverage; this pool is not a way to find stars untouched by mass searches. Papers, private analyses, and signal lists absent from the queried records may also exist. Catalog screening only means no match was found in the queried TOI, confirmed-planet, SPOC TCE, and ATLAS-VAR records at the time of download. A transit-shape screen pass means only that the light-curve signal passed internal automated checks; novelty and planet status remain unverified and require literature/archive review, independent data, and expert follow-up. The selector's source is [MAST's QLP archive](https://archive.stsci.edu/hlsp/qlp), which publishes per-sector TIC target lists and light curves. Use `--source tce` to retain the legacy SPOC-TCE selection; that pool is smaller and consists of targets already associated with a SPOC transit-like event.

`--processed-file`, `--candidate-file`, and `--emitted-file` can point to alternate ledgers. `--output` changes the selected-target CSV. The selector writes emitted TICs to `tess_lc_cache/emitted_targets.csv` by default, so later runs do not repeat earlier batches. The candidate-signal CSV explicitly records `internal_transit_shape_passed`, `novelty_status=NOT_CHECKED`, and `planet_status=NOT_ESTABLISHED`; older logs are upgraded on the next write. The searcher uses SPOC light curves when present and falls back to QLP FFI light curves when needed. After each target finishes (including failed or interrupted processing), its downloaded MAST light-curve files are removed to limit disk use; the CSV ledgers are preserved. Explicitly rerunning a target downloads its products again. If a batch download fails, it retries the products one by one and keeps any sectors that download successfully. Temporary `Request failed` errors are retried with backoff; after a final retrieval failure, the TIC is left out of `tess_lc_cache/processed_targets.csv` so the same target file can be run again. Targets with no available products are still marked processed. Periodic candidate plots and the supporting event plot are saved only when the first periodic signal passes the internal transit-shape vetting screen. By default, new plots go to `tess_candidate_plots_v2`, leaving older plots in `tess_candidate_plots` untouched. Plots are closed after saving, so long runs do not open a window or wait for input. Set the `TESS_PLOT_DIR` environment variable to choose another output directory. Within the same sector-coverage tier, TICs are ordered by a stable hash so a limited batch is not just the numerically smallest IDs.

The initial search may still report no signal or noisy plots for most targets; that is normal for a transit search. Every plot and console pass is labeled as an internal transit-shape screen only: it does not establish a novel signal or a planet. A TESS light curve alone does not establish a planet. TLS analysis no longer applies an extra 60,000-point binning step after the initial cap. A signal is not automatically marked as passed unless the folded primary dip is positive, significant, agrees with the fitted depth, and spans at least six cadence samples. The vetter also compares robust phase-folded bins against a smooth three-harmonic profile; when the smooth profile is decisively preferred over a box-shaped transit, the signal is treated as stellar variability and fails the screen. When TLS returns a shorter duration, the search tries a fixed-period BLS refit over a wider duration grid; the refit must still pass the same vetting checks. Short or under-sampled signals without a reliable refit are failed/inconclusive and need a higher-cadence light curve or manual review. Transit-event plots merge overlapping display windows and show a short ranked list, while the CSV retains individual event measurements. Plot generation uses the noninteractive Agg backend, and TLS workers use the spawn start method to avoid GUI cleanup crashes in multiprocessing workers.

The periodic search defaults to a 0.5–100 day range, capped by the observed baseline. Its quick BLS screen uses frequency-spaced period grids and separate short/long duration bands. In the default recall-first mode, a weak BLS score is recorded but does not prevent TLS from running; pass `--fast` to make BLS a runtime-saving veto with lower recall. The periodic screen requires at least three observed events, so single- and two-event detections are searched separately and written to `event_candidates.csv`. The isolated-event scan searches 0.5–8 hour dips and inflates depth uncertainties using block-level red-noise estimates to reduce detections from smooth stellar variability. A two-event separation gives only possible integer-divisor period aliases, not a confirmed orbital period. Transit-like event candidates need follow-up. The light-curve mean is diagnostic only; finite-data, normalization, robust-scatter, and extreme-point summaries are reported without rejecting a curve based only on its mean.

## Light-curve retrieval troubleshooting

The console now identifies whether a failure occurred during the MAST catalog query, SPOC/QLP product download, or stitching. If all retries fail, inspect the full exception after “Retrieval failed”; a MAST outage, network certificate problem, or inaccessible product may need to be resolved outside the search code. Failed downloads are not marked as processed, so rerun the same target file after fixing the connection. Run the focused retrieval tests with:

```bash
python -m unittest test_lightcurve_io.py
```

## Review and benchmarks

Run the single-target candidate dossier and vetting workflow with:

```bash
python candidate_dossier.py
```

Enter a TIC ID when prompted. You can also provide it directly with
`python candidate_dossier.py --tic 126575647`. The workflow retrieves available
TESS light curves, searches for a periodic transit-like signal, creates plots and
a CSV/JSON/Markdown dossier, and runs event, detrending, odd/even, secondary
eclipse, crowding, pixel-centroid, and catalog checks where data are available.
The final assessment is **promising for follow-up**, **inconclusive**, or **not
promising** based on core checks. It is an automated prioritization screen and
does not confirm a planet.

```bash
python post_search_vetting.py --tic 123456789
python -m unittest test_target_selection.py
python benchmark_transit_search.py --injections 10 --controls 10
```

The review plot now includes a local BLS period scan around the recorded period, alongside folded light curves, sector depths, and per-event depths. The synthetic benchmark reports recovery for injected box-shaped transits and peak power on noise-only controls. It is a reproducible algorithm/code check, not an estimate of real-world planet yield or a calibrated false-positive rate. Candidates remain targets worth vetting, not planet claims.
