# Performance and validation

These measurements use the development checkout based on `e3a4092`
(0.15.0 manifests with unreleased changes) on macOS 27.2.1, Apple Silicon
arm64. They describe these fixtures and settings. Measure your own fields
and hardware before choosing a time budget.

## Solve time

The [first solve](getting-started/quickstart.md) extracts 9,936 centroids
from a 2048 × 2048 TESS image. The saved database occupies 20,396,415 bytes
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

The Rust integration tests exercise two different projections.

- **SkyView** — All ten 10° survey fields passed the pointing checks against
  their reference headers. Boresight differences ranged from 1.2 to 9.6 arcseconds.
- **TESS** — All ten sectors from camera 1, CCD 1 solved after four passes
  of shared polynomial calibration. Center positions differed from the FITS
  WCS by 0.11–1.34 arcseconds. Match RMSE ranged from 0.91 to 7.32 arcseconds.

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
