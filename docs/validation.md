# Performance and validation

The following measurements characterize specific datasets and settings on
Apple Silicon. Execution times depend on the hardware and the density
of the observed field.

## Solve time

The following timings come from a development build based on `e3a4092`
on macOS 27.2.1, before the 0.16.0 release.

The [first solve](getting-started/quickstart.md) extracts 9,936 centroids
from a 2048 × 2048 image acquired by NASA’s Transiting Exoplanet Survey
Satellite (TESS). The saved database occupies 20,396,415 bytes
on disk. The table measures Python calls on the same detections, excluding
file I/O, extraction and database generation. Each mode had one warm-up
and 30 measured calls with CPython 3.15.2 and `gaia-catalog` 0.1.3.

| Mode | Successful calls | Median | 95th percentile | Matches |
|---|---:|---:|---:|---:|
| Blind | 30/30 | 8.12 ms | 8.31 ms | 317 |
| Strict tracking | 30/30 | 3.58 ms | 3.89 ms | 195 |

Tracking uses the blind solution of the same frame as an ideal hint.
This measures repeatability on one exposure. It does not measure success
under motion or across different skies.

Continue from the Python example to repeat the timings.

```python
from time import perf_counter
import numpy as np

for hint in (None, result.quaternion):
    times = []
    for _ in range(31):
        start = perf_counter()
        attempt = db.solve_from_centroids(
            stars.centroids, image_shape=image.shape,
            fov_estimate_deg=12, fov_max_error_deg=0.5,
            attitude_hint=hint, strict_hint=hint is not None,
        )
        times.append(1000 * (perf_counter() - start))
        if not attempt:
            raise RuntimeError(attempt.status)
    print(np.percentile(times[1:], [50, 95]), "ms")
```

## Agreement with FITS headers

The 0.16.0 Rust integration tests exercise two different projections.

- **SkyView** — All ten 10° survey fields passed the pointing checks against
  their reference headers. Boresight differences ranged from 1.2 to 9.6 arcseconds.
- **TESS** — All ten sectors from camera 1, CCD 1 solved after four passes
  of shared polynomial calibration. Center positions differed from the FITS
  WCS by 0.62–1.33 arcseconds. Match RMSE ranged from 0.82 to 1.63 arcseconds.

The TESS test measures the detector center on the frames used for fitting.
It uses different database and calibration settings from the single-pass
timing example. These numbers describe agreement with the header at one
point and scatter over the field, respectively.

## Reproduce the tests

Run from the repository root. Missing fixtures download into `data/`.

```sh
cargo test --release --features image --test skyview_solve_test --test tess_solve_test -- --nocapture
cargo run --release --features image,parallel --example centroid_bench
```

The synthetic benchmark measures [centroid extraction](concepts/centroid-extraction.md#accuracy-and-performance)
against known positions. For [embedded targets](getting-started/installation.md#no_std),
measure elapsed time externally and bound search work with `max_patterns_checked`.

### Close-pair recovery

Compare automatic and full-resolution detection on the same synthetic frames.

```sh
T3_ONLY=auto,full T3_SEED=307 T3_FRAMES=5 cargo run --release --features image,parallel --example centroid_bench
```

The `pairs` scene uses a Gaussian width of 1.5 px and read-noise SNRs
of 100 and 60. Other scenes vary the flux ratio, brightness and background.
A pair counts as resolved when two distinct detections fall within 1.5 px
of their respective stars. Check the stricter 0.25 px column for position
accuracy. An unmatched midpoint of a blended pair can count as a false
detection. Check `elongated` for false splits of isolated stars and
`correlated` for detections on blank sky. Compare runtime on `mixed`
(about 5% binary systems) as well as the all-pair fields.

Use `T3_SCENE=pairs` to isolate one scene, `T3_CFG_PSF` to test an
incorrect width, and `T3_GAIN=1 T3_SCENE=noisy` to include simulated
photon noise in the position covariance.

### Checking resolved pairs against Gaia

After rebuilding the Python extension and running the Python FITS tests,
use a deeper Gaia DR3 binary in the same GDR3 format as the solver catalog.
The command below expects a local catalog complete to roughly G = 14.
It reads the available SkyView and TESS frames in `data/` and writes
`pairs.csv` and `solves.csv` to `data/centroid_validation/`.

```sh
python tools/validate_centroids.py --gaia data/gaia_merged_g14.bin
```

- **Pair audit** lists every pair of detections less than four pixels apart
  in fields with a reference WCS. Ranks start at one and precede the
  SkyView top-200 cut. A star can belong to multiple pairs. The FITS
  header maps both positions to the sky. A pair passes when the nearest
  Gaia IDs differ and each position is within 0.5 pixel. Positions use
  proper motions to the TESS observation month or J2000 as a proxy for
  the undated DSS images. This checks resolved neighbours only. It cannot
  count unresolved blends or establish a gravitationally bound binary.
- **Solve comparison** uses the same cached solver database and settings
  for ordinary extraction (`exclude_pairs=0`) and after removing both
  members of every close pair (`exclude_pairs=1`). The cut precedes
  SkyView input selection, so fainter stars may enter the top 200.
  For each TESS field the shared camera is calibrated on the other
  WCS-bearing sectors using ordinary extraction. `used` counts solver
  inputs before internal verification limits. In the ordinary run,
  `changed_matched` counts matched inputs removed by the cut.
- **Accuracy** uses a 5 × 5 grid against the FITS WCS and a separate test
  on common detections matched unambiguously to Gaia G > 10 within 8
  arcseconds using the header. Sources and centroids matched in either
  solve are excluded from this test. Angular errors are in arcseconds.
  `holdout_median` and `holdout_rms` include centroid measurement noise.
  `rmse` is the solver's own fit residual. Frames without a reference
  WCS have only solver statistics.

An optional `--deep` CSV from [Gaia DR3](https://dc.g-vo.org/tableinfo/gaia.dr3lite)
can check ambiguous fields below the local magnitude limit. Supply columns
`source_id,ra,dec,phot_g_mean_mag,pmra,pmdec` from cones covering the
candidates. The `deep_*` columns report nearest sources separately so
that deeper queries on selected cases do not change the uniform test.
