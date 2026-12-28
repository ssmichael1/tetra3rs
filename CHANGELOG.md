# Changelog

Only recent releases are listed. Older entries are in this file's git history (`git show vX.Y.Z:CHANGELOG.md`). Full detail for each change lives in the linked PR.

## Unreleased

### Added

- Rust’s `CentroidExtractor::extract_from_pixels` accepts packed grayscale u8, u16, i16 and f32 frames. ([#101](https://github.com/ssmichael1/tetra3rs/pull/101))

### Changed

- Rust and Python extract centroids from integer grayscale frames without a full-frame float copy. ([#101](https://github.com/ssmichael1/tetra3rs/pull/101))

### Fixed

- Centroid measurements account for local sky gradients that can bias star positions. ([#101](https://github.com/ssmichael1/tetra3rs/pull/101))

## 0.16.0 - 2026-12-28

**Upgrading from 0.15:** If you construct `CentroidExtractionConfig` in Rust, add `gain_e_per_adu: None` and `fit_psf: false` to exhaustive struct literals or use `..Default::default()`. Both options are off by default. Existing Python calls need no changes. ([#97](https://github.com/ssmichael1/tetra3rs/pull/97))

### Added

- Blind solving can try the brightest centroids first and retry with all detections within the same time and pattern budgets. ([#95](https://github.com/ssmichael1/tetra3rs/pull/95))
- Centroid extraction accepts `gain_e_per_adu` for photon noise and `fit_psf` for pixel-integrated Gaussian refinement. ([#97](https://github.com/ssmichael1/tetra3rs/pull/97))

### Changed

- **Breaking:** Rust’s `CentroidExtractionConfig` has two new public fields, so exhaustive struct literals must be updated. ([#97](https://github.com/ssmichael1/tetra3rs/pull/97))
- The README and guides now include runnable TESS examples in Rust and Python, and the Jupyter tutorials use percent-format Python files. ([#98](https://github.com/ssmichael1/tetra3rs/pull/98))
- The README and documentation explain the TESS observation, the catalog matches in the example figure, and the resulting sky coordinates. ([#100](https://github.com/ssmichael1/tetra3rs/pull/100))
- Centroid extraction reuses Python conversion buffers, batches regions, skips repeated hot-pixel checks and partially sorts capped results. ([#96](https://github.com/ssmichael1/tetra3rs/pull/96))

### Fixed

- The Python source distribution includes the Rust examples and tests declared in Cargo.toml so that Cargo can build the extension from the archive. ([#99](https://github.com/ssmichael1/tetra3rs/pull/99))
- Blind solves retain the calibrated pixel scale when the four-star estimate agrees, reducing pointing errors near the field edges. ([#97](https://github.com/ssmichael1/tetra3rs/pull/97))
- The centroid benchmark counts each detection once, reports resolved pairs separately, and shows median and p95 extraction times. ([#93](https://github.com/ssmichael1/tetra3rs/pull/93))
- WCS refinement now fits the final star matches before reporting attitude, residuals, and covariance. ([#90](https://github.com/ssmichael1/tetra3rs/pull/90))
- Multi-image calibration now returns an error when no distortion fit completes or successful solves split evenly on parity. With a strict majority, calibration still excludes images of the opposite parity. ([#88](https://github.com/ssmichael1/tetra3rs/pull/88))
- Multi-image calibration skips failed distortion inversions while preserving the original centroid indices. ([#89](https://github.com/ssmichael1/tetra3rs/pull/89))
- Corrected the interpretation of the verification score (`Solution.prob` in Rust, `SolveResult.probability` in Python). Lower scores indicate stronger evidence. The score and `match_threshold` provide no guaranteed false-positive rate. Scoring and defaults are unchanged. ([#88](https://github.com/ssmichael1/tetra3rs/pull/88))
- Centroid extraction rejects stars with non-finite pixels in the measurement core or center-of-mass region. ([#94](https://github.com/ssmichael1/tetra3rs/pull/94))
- Centroid extraction samples across the frame so a diagonal artifact cannot dominate the global noise estimate on 4096 × 4096 images. ([#91](https://github.com/ssmichael1/tetra3rs/pull/91))
- Saturated hot pixels now undergo the same rejection and repair as other isolated spikes, including spikes next to a star. ([#92](https://github.com/ssmichael1/tetra3rs/pull/92))

## 0.15.0 - 2026-12-24

**Upgrading from 0.14:** centroid extraction is a new pipeline — `sigma_threshold` is now a cut on a star's matched-filter signal-to-noise ratio, so values tuned for 0.14 are too high and need retuning, `psf_sigma` replaces `matched_filter_sigma`, and `extract_centroids_fast` and several arguments are gone (see Changed); Python pickles of `Centroid`, `ExtractionResult` and `SolveResult` from earlier versions do not load; Rust dependents that set `default-features = false` must add `std` (or `libm` for `no_std`); Python 3.10 is no longer supported.

### Added

- `no_std` support: `std` is now a (default) cargo feature; `default-features = false, features = ["libm"]` builds the solver, tracking, calibration and database (de)serialization for bare-metal targets — no file I/O and no solve clock (`solve_timeout_ms` ignored, `solve_time_ms` 0). New `SolverDatabase::generate_from_gaia_bytes` and `CameraModel::to_bytes` / `from_bytes`; CI lints the `thumbv7em-none-eabi` build. ([#86](https://github.com/ssmichael1/tetra3rs/pull/86))
- Python 3.15 wheels (cp315). ([#77](https://github.com/ssmichael1/tetra3rs/pull/77))
- Centroid extraction reports `psf_sigma_estimate` (the PSF width measured from the frame's bright stars), and each `Centroid` carries a `shape` (second moments, px²) next to its position covariance. ([#85](https://github.com/ssmichael1/tetra3rs/pull/85))
- `examples/centroid_bench.rs`: ground-truth benchmark — completeness, position error against the Cramér–Rao bound, false detections and timing on synthetic frames with hot pixels, close pairs, saturation and a background gradient. ([#85](https://github.com/ssmichael1/tetra3rs/pull/85))

### Changed

- **Breaking:** centroid extraction is one new pipeline replacing both the connected-component and the "fast" paths: matched-filter detection (optionally on the frame binned 2×2), background and a per-block noise map measured on the detection image, peaks within regions as candidates, and an iterative Gaussian-windowed centroid on the raw pixels. `CentroidExtractionConfig` is now `psf_sigma`, `sigma_threshold`, `bg_block_size`, `max_centroids`, `saturation_level`, `border_margin`, `max_pixels`, `max_elongation`, `reject_hot_pixels`, `detection_binning`; `extract_centroids_fast`, `FastCentroidConfig` and `DeblendMode` are removed (Python: `extract_centroids_fast` and the `min_pixels`, `local_bg_block_size`, `matched_filter_sigma`, `max_sharpness`, `deblend` arguments; everything after `sigma_threshold` is keyword-only). On synthetic 2048² frames (PSF σ 1.5 px, 8 cores) position error is within ~10% of the noise limit at every brightness (was ~3.3× for bright stars), pairs 7 px apart separate, and a frame takes 1.3 ms (was 4.1 ms default / 0.8 ms fast). ([#85](https://github.com/ssmichael1/tetra3rs/pull/85))
- **Breaking:** `Centroid::cov` is now the covariance of the *position* (what the solver's verification always read it as) instead of the blob's shape moments, which move to the new `Centroid::shape` field; the serialized `Centroid` layout changes, so Python pickles of `Centroid`, `ExtractionResult` and `SolveResult` from earlier versions do not load. ([#85](https://github.com/ssmichael1/tetra3rs/pull/85))
- **Breaking:** `Error::Io`, `*_from_file` / `save_to_file` and `generate_from_gaia` exist only with the `std` feature; the `image`, `parallel`, `profile` and `hipparcos` features now imply `std`. A dependent that already sets `default-features = false` must add `std` (or `libm`). ([#86](https://github.com/ssmichael1/tetra3rs/pull/86))
- **Breaking:** Python 3.10 support dropped (end-of-life October 2026); wheels are built for 3.11–3.15 and `requires-python` is `>=3.11`. ([#77](https://github.com/ssmichael1/tetra3rs/pull/77))
- Dependencies: `pyo3` 0.30.1, `numpy` (Rust) 0.30.0; `pyo3-log` replaced by a small in-tree `log` → Python `logging` bridge with the same logger names, level caching and `reset_log_cache()` behavior. ([#77](https://github.com/ssmichael1/tetra3rs/pull/77))
- CI: `cibuildwheel` 4.3.1 and current majors of all GitHub Actions (`checkout` v7, `setup-python` v7, `cache` v6, `upload-artifact` v7, `download-artifact` v8, `upload-pages-artifact` v5, `deploy-pages` v5). ([#77](https://github.com/ssmichael1/tetra3rs/pull/77))
- Python: the extension declares `gil_used = true`, so a source build on free-threaded Python (3.14t/3.15t) re-enables the GIL instead of running untested without it; no free-threaded wheels are published. ([#78](https://github.com/ssmichael1/tetra3rs/pull/78))
- **Breaking:** `extract_centroids_from_raw` / `_from_image` reject `sigma_threshold <= 0`. ([#83](https://github.com/ssmichael1/tetra3rs/pull/83))
- **Breaking:** `Error` is `#[non_exhaustive]`: a `match` on it needs a wildcard arm, and later variants are no longer breaking changes. ([#87](https://github.com/ssmichael1/tetra3rs/pull/87))
- **Breaking:** polynomial distortion fits need `2 * num_coeffs(order)` matched points (was `num_coeffs`, an exactly determined fit). ([#83](https://github.com/ssmichael1/tetra3rs/pull/83))
- docs.rs builds with all features, so the `image`-gated centroid extraction API is documented there, each gated item labelled with the feature it needs. ([#87](https://github.com/ssmichael1/tetra3rs/pull/87))
- Tests read FITS images with `fitskit`; `BreadthFirstCombinations` no longer keeps a dedup set (same order). ([#83](https://github.com/ssmichael1/tetra3rs/pull/83))

### Fixed

- Centroid extraction: a hot pixel on or next to a star no longer drags the star's centroid toward it or replaces the star in the output — with `reject_hot_pixels`, a pixel far above its four neighbours is measured as their mean. ([#85](https://github.com/ssmichael1/tetra3rs/pull/85))
- Centroid extraction: on black-clipped frames (sensor offset low enough that background pixels pile up at the minimum value) the noise σ comes from the pixel distribution above the clip instead of the spread of the clipped background, which put the threshold too low and flooded the output with false detections; reported position covariances on such frames are no longer too small. ([#85](https://github.com/ssmichael1/tetra3rs/pull/85))
- Centroid extraction: the noise σ is floored at the data's quantization step / √12, so integer frames with sub-count noise no longer threshold on the background. ([#83](https://github.com/ssmichael1/tetra3rs/pull/83))
- Centroid extraction: background blocks with no finite pixel take the mean of their filled neighbours instead of level 0. ([#83](https://github.com/ssmichael1/tetra3rs/pull/83))
- `undistort` (radial and polynomial) returns `(NaN, NaN)` when Newton does not converge instead of its last iterate. ([#83](https://github.com/ssmichael1/tetra3rs/pull/83))
- `calibrate_camera` errors instead of returning the radial fit's warm start when the fit never converges, and rejects `max_iterations == 0` and an image size different from the solves'. ([#83](https://github.com/ssmichael1/tetra3rs/pull/83))
- Catalogs: the Hipparcos parser skips non-finite records, the Gaia parser range-checks RA/Dec, and `generate_from_star_list` drops unrepresentable stars and sorts with a total order; zero `lattice_field_oversampling` / `patterns_per_lattice_field` is rejected. ([#83](https://github.com/ssmichael1/tetra3rs/pull/83))
- Python: the log-level cache is lock-free (`arc-swap`), so a `fork()` that lands while another thread is logging can no longer leave the child's cache permanently locked. ([#78](https://github.com/ssmichael1/tetra3rs/pull/78))

## 0.14.1 - 2026-11-15

**Upgrading:** regenerate any database built from the bundled catalog (`gaia-catalog` ≤ 0.1.2) — its star positions lack proper motion; upgrading the package does not fix databases already saved.

### Fixed

- Python: require `gaia-catalog>=0.1.3`. Earlier releases of the bundled catalog carried BP/RP magnitudes in the proper-motion fields, so stars stayed at their J2016.0 positions (3% of stars off by more than 1″ at epoch 2025, up to 93″); 0.1.3 has the real Gaia DR3 / Hipparcos proper motions. The test-data catalog is corrected too, with a regression test. Closes #80. ([#82](https://github.com/ssmichael1/tetra3rs/pull/82))

## 0.14.0 - 2026-10-01

**Upgrading from 0.13:** databases saved by this version (files and Python pickles) use format version 2, which 0.13 cannot read; 0.13 and earlier databases still load here, with a deprecation warning — re-save them with `save_to_file` to upgrade (format 1 stops loading at the next format change).

### Added

- Python: Rust log records now reach Python's `logging` (via `pyo3-log`) under logger names that follow the module path (`tetra3.solver.solve`, …); levels are cached so disabled messages never take the GIL, and `tetra3rs.reset_log_cache()` re-reads them after a level change. ([#71](https://github.com/ssmichael1/tetra3rs/pull/71))
- Python: `extract_centroids`, `extract_centroids_fast` and `CentroidExtractor.extract` take a keyword-only `threads` argument — `None` (default) uses every core (or `RAYON_NUM_THREADS`), with frames under ~512×512 kept on one thread; an integer uses exactly that many. Results are bit-identical for every setting. The thread pools are owned by the extension and rebuilt in forked children, so extraction and database loading / unpickling are safe under `multiprocessing`'s `fork` start method (rayon's global pool hangs there). ([#73](https://github.com/ssmichael1/tetra3rs/pull/73))

### Changed

- Database format version 2: the pattern table is serialized as an occupancy bitmap plus the occupied entries packed little-endian (22 bytes each) instead of a postcard `Vec` of every slot (half of them empty), and loads by bulk scatter straight from the file buffer — a 2–10°, mag-12 database (127M slots) loads in ~0.6 s instead of 2.0 s (warm cache, M3) and its file shrinks from 1.95 GB to 1.55 GB. Version-1 files (0.13 and earlier, with or without the header) still load through the old, slower path; re-save them with `save_to_file` to upgrade. Closes #69. ([#70](https://github.com/ssmichael1/tetra3rs/pull/70))
- **Breaking:** `PatternCatalog` is a succinct table — occupancy bitmap with an interleaved rank directory (64-byte blocks of 448 slots) plus the occupied entries packed as in the file — instead of a dense `Vec` with a sentinel per empty slot: `entries`, `with_capacity` and `get_mut` are gone, `get(i)` returns `Option<PatternEntry>`, and `build` / `from_dense` / `to_dense` / `iter` / `num_occupied` / `max_star_index` are new. A 127M-slot table holds 1.4 GB instead of 3.0 GB, generation no longer allocates the dense table, and solves are unchanged (1500-field golden dump identical); a random-probe microbenchmark is ~5–10% slower per lookup, no-match solves on that table within noise. File format unchanged. ([#74](https://github.com/ssmichael1/tetra3rs/pull/74))
- `SolverDatabase::from_vec` keeps the file buffer as the pattern table's storage instead of copying the table out of it; `load_from_file` uses it — the same database loads in 0.25 s (from 0.55 s) at 1.74 GB peak RSS (from 4.75 GB). ([#74](https://github.com/ssmichael1/tetra3rs/pull/74))
- Profiler knob `T3_DB=path` loads a saved database instead of generating one. ([#74](https://github.com/ssmichael1/tetra3rs/pull/74))
- `SolverDatabase::validate` bounds-checks pattern star indices with a branchless max-reduce (0.37 → 0.09 s on the same table), threaded under the `parallel` feature (0.04 s), which now also parallelizes the format-2 table scatter. ([#70](https://github.com/ssmichael1/tetra3rs/pull/70))
- Logging uses the `log` facade instead of `tracing`, so `env_logger`-style loggers see tetra3's messages; `tracing-subscriber` users still receive them through its default `tracing-log` bridge. Dev tests use `env_logger` (`RUST_LOG` now overrides each test's default level). ([#71](https://github.com/ssmichael1/tetra3rs/pull/71))
- Dependencies: `numeris` 0.6, `pyo3` 0.29.3. ([#71](https://github.com/ssmichael1/tetra3rs/pull/71))
- Python wheels are built with the `parallel` feature, so extraction is **multi-threaded by default** (pass `threads=1` for the previous single-threaded behavior, e.g. when running one process per core) and database loading / unpickling uses the threaded decode and validation; `RAYON_NUM_THREADS` caps both. From Python on 8 cores, 2048² default config 8.5 → 4.4 ms on a tracker-like frame and 20.8 → 8.4 ms on a dense TESS field, 1920×1080 4.0 → 2.2 ms. ([#73](https://github.com/ssmichael1/tetra3rs/pull/73))
- Python: `attitude_hint` matrices and `pixel_to_world` / `world_to_pixel` arrays accept any numeric dtype (e.g. float32), not just float64. ([#72](https://github.com/ssmichael1/tetra3rs/pull/72))
- CCL centroider (`extract_centroids_from_raw` / `_from_image`, `CentroidExtractor`): with local background and the matched filter on (the default), blobs are measured on the filter's input, clamped at zero as it is read, instead of on a second stored residual image (one 16 MB write stream less per 2048² frame; extractor buffers ~48 → ~32 MB); the noise estimate blends each sampled row once, gathers its subsample in row bands under `parallel`, and clips in one sweep per pass; the annulus gather no longer zero-fills its buffer per region; the run sweep (both extractors) keeps no per-row copies of the runs. Bit-identical output; 2048² default config: 8.4 → 7.2 ms serial and 4.4 → 3.7 ms parallel on a tracker-like frame, 21.7 → 19.8 ms and 8.6 → 7.9 ms on a dense TESS field. ([#73](https://github.com/ssmichael1/tetra3rs/pull/73))
- **Deprecated:** database format 1 (0.13 and earlier): loading one logs a warning to re-save it with `save_to_file`; support is removed at the next format change. ([#75](https://github.com/ssmichael1/tetra3rs/pull/75))

### Fixed

- Type stubs: `calibrate_camera` accepts `list[SolveResult]` and `list[list[Centroid]]` / `list[ndarray]` (list invariance) and is overloaded on single vs. list inputs; float vectors (`observer_velocity_km_s`, `attitude_hint`, `crpix`, polynomial coefficients) take tuples and ndarrays; centroid arrays take any numeric dtype. ([#72](https://github.com/ssmichael1/tetra3rs/pull/72))
- Docs: `SolveResult.pixel_to_world` / `world_to_pixel` were missing from the API reference (griffe drops overload-only stub methods). ([#72](https://github.com/ssmichael1/tetra3rs/pull/72))
- `scripts/download_gaia_flatiron.py`: fetches from the correct flathub URL (`…/api/gaiadr3/data/npy`) with `requests`; the flathub client's `Catalog.numpy()` drops the catalog name (HTTP 404), needs the `numpy.DataSource` NumPy 2.0 removed, and fails SSL verification on some installs. ([#75](https://github.com/ssmichael1/tetra3rs/pull/75))

## 0.13.0 - 2026-09-04

**Upgrading from 0.12:** `SolveConfig` gains `pattern_checking_stars` (Rust struct literals need the field or `..Default::default()`); pickled Python `SolveResult`s from earlier versions do not load; databases saved by 0.12 and earlier still load, but were built with cone queries that missed stars near the poles and on wide fields — regenerate them with `generate_from_gaia` to get full coverage; verification is now a likelihood ratio, so `prob` values differ from 0.12 while `match_threshold` keeps its meaning as a per-solve false-accept budget.

### Added

- `CentroidExtractor` (Rust `extract_from_raw` / `extract_from_image`; Python `CentroidExtractor().extract(...)`, same arguments as `extract_centroids`): the default extraction pipeline with its full-image working buffers (~48 MB at 2048²) kept between frames instead of re-allocated and first-touched per call (measured 0.4 ms per 1920×1080 and 0.9 ms per 2048² frame from Python, ~9% of extraction); results bit-identical to the free functions, which now delegate to a fresh extractor. Closes #58. ([#66](https://github.com/ssmichael1/tetra3rs/pull/66))
- `Solution::observer_velocity_km_s` (Python `observer_velocity_km_s`) records the velocity a solve corrected aberration for, and `calibrate_camera` corrects each image's catalog positions with it, so aberration is no longer fitted as camera geometry: on an aberrated synthetic sky the single-image fit put the whole ~20″ uniform shift into the optical center (0.79 px) and the multi-image fit kept the differential part (0.04 px at the corners of a 2048 px frame at 15°); both are now < 0.002 px. ([#65](https://github.com/ssmichael1/tetra3rs/pull/65))
- `Solution::attitude_cov_rad2` (Python `attitude_cov_rad2`, `attitude_sigma_rad`): 3×3 covariance of the refined attitude parameters `[θ, ξ₀, η₀]` (roll, boresight tangent-plane offsets) from the refinement's normal equations, `σ²·(JᵀJ)⁻¹` with `σ² = Σ residual² / (2n − 3)`; `Solution::attitude_sigma_rad()` gives the 1σ values. Pickled `SolveResult`s from earlier versions do not load (wire format changed). ([#64](https://github.com/ssmichael1/tetra3rs/pull/64))
- `tests/common`: shared synthetic-sky helpers (deterministic RNG, brute-force field projection, uniform sky, the profiler database config) used by the golden dump, the profiler example and the new `tests/spatial_index_test.rs`, which checks the catalog cone query against brute force over 1800 directions (300 within 5° of the poles) at radii 0.5°–80° and nside 4/16/64. Profiler knob `T3_FOV_DEG`. ([#64](https://github.com/ssmichael1/tetra3rs/pull/64))
- **Breaking:** `SolveConfig::pattern_checking_stars` (Python `pattern_checking_stars=`, default 24): only the brightest N well-separated centroids form 4-star patterns (fainter ones still verify), bounding a no-match lost-in-space search at C(N, 4) patterns per FOV value regardless of how many centroids survive cluster-buster thinning — on the profiler a no-match pass drops from 17–70 ms (120–1500 detections) to ~9 ms. Solved fields are unchanged (1500-field golden dump identical; SkyView/TESS suites pass; a cap of 12 lost 3/10 real SkyView fields, 20 is the minimum that passes). `u32::MAX` restores the unbounded search; < 4 fails `validate()`. Adds a field to an exhaustive struct → 0.13.0. ([#61](https://github.com/ssmichael1/tetra3rs/pull/61))
- Profiler knob `T3_PATTERN_STARS=N`. ([#61](https://github.com/ssmichael1/tetra3rs/pull/61))

### Changed

- WCS refinement's Phase-D re-association uses the catalog's cached unit vectors for its cone query instead of recomputing each candidate's with `sin`/`cos` (as verification already did): 6.7 → 3.4 µs per query, ~4% of an easy solve; solutions unchanged (1500-field golden dump identical). ([#66](https://github.com/ssmichael1/tetra3rs/pull/66))
- The lost-in-space search samples the wall clock every 256 pattern combinations instead of every one (the deadline overshoot is bounded by 256 combinations, well under a millisecond). ([#66](https://github.com/ssmichael1/tetra3rs/pull/66))
- Aberration correction (`observer_velocity_km_s`) is applied to catalog vectors on access (`StarVectors`) instead of copying and correcting the whole catalog per solve; bit-identical results, 60 → 41 µs per solve on the 21k-star profiler catalog (the copy scaled with catalog size, the view with the few hundred stars a solve touches). ([#63](https://github.com/ssmichael1/tetra3rs/pull/63))
- Serialized databases (`to_bytes` / `save_to_file` / pickle) carry a 6-byte header (`"T3DB"` + format version); `SolverDatabase::from_bytes` (new) and `load_from_file` reject unknown versions and truncated headers with a clear error and still load legacy pre-header files. ([#63](https://github.com/ssmichael1/tetra3rs/pull/63))
- `tests/golden_dump.rs` (ignored): solves 1500 deterministic synthetic fields and writes one line per solution for before/after diffing of refactors; documented in CONTRIBUTING.md. Profiler knob `T3_ABERRATION=1`. ([#63](https://github.com/ssmichael1/tetra3rs/pull/63))
- Verification scores a candidate attitude with a per-star likelihood ratio instead of the binomial match count: each matched centroid is weighted by how closely it fits (σ from the stage's expected residual plus the centroid's own covariance, when supplied) against the measured catalog density, and unmatched detections count against the attitude with a weight estimated from the field — severe for bright detections in a clean deep field, mild where the bright detections are demonstrably not catalog stars (galaxies, planets), always cheap for faint ones below the catalog cutoff. `1/Λ` is a valid p-value (Markov bound), so `match_threshold`, the sequential correction and `Solution.prob` keep their meaning; the fixed 5·RMSE / 2.5 px re-verify radius becomes σ = max(RMSE, 0.5 px). Same solutions on every previously solved field (1500-field golden dump; SkyView, TESS, Python suites); 5-star fields, which the binomial could never accept, now solve 95/300 with 0 wrong attitudes, 6-star fields 232 → 249/300; ≈ +1 µs per solve. ([#62](https://github.com/ssmichael1/tetra3rs/pull/62))
- Database generation sorts the pattern list before building the hash table, so a database is a pure function of its inputs; previously `HashSet` iteration order varied per process, changing hash-chain order and the candidates-tested divisor of `Solution.prob` between otherwise identical databases. ([#61](https://github.com/ssmichael1/tetra3rs/pull/61))
- The lost-in-space solve is split into explicit stages — `preprocess` → `PatternSearch` (hypothesis source: FOV sweep, hash lookup, SVD, parity) → `verify_attitude` → `accept_lis_candidate` (pre-gate, refine, re-verify, correction) — with the verification vectors carrying their pixel scale (`CentroidVectors`) so a stage needing a different scale rebuilds instead of silently testing at the wrong one; tracking is the second hypothesis source into the same verify/refine tail. Crate-private; results bit-identical on 1500 synthetic fields across plain, spurious, FOV-sweep, parity, hinted and aberration scenarios. ([#60](https://github.com/ssmichael1/tetra3rs/pull/60))
- WCS refinement projects catalog stars with the tangent-plane basis at CRVAL (dot products, as Phase-D re-association already did) instead of decoding each matched star to RA/Dec and evaluating per-star trig every pass; `wcs_refine` 16.9 → 12.2 µs per solve on the profiler field (mean solve 50 → 41 µs), results unchanged within f64 rounding. ([#59](https://github.com/ssmichael1/tetra3rs/pull/59))

### Fixed

- Docs: `mkdocs build` printed an "unclosed Div" warning per API page (mkdocs-jupyter probing `.md` pages as jupytext notebooks with pandoc installed); mkdocs-jupyter pinned ≥ 0.26.3 with `.md` ignored. Attitude covariance, recorded observer velocity and the database file header documented. ([#67](https://github.com/ssmichael1/tetra3rs/pull/67))
- `StarCatalog` cone queries missed stars for large radii and pole-wrapping cones (found by the new whole-sphere test): the RA span per latitude bin is now the exact spherical-trig width of the cone over the bin (a cone wrapping a pole is π wide at every declination out to its far edge, not only in the bin touching the pole — at dec −87°, 20° radius, nside 16, a ring of ~100 stars at dec −72° was dropped); the declination band is `sin(δc ± r)` instead of `sin δc ± sin r`, which is not a bound once r is large; and an RA range just short of a full turn whose ends fall in the same bin scanned one bin instead of all (angle comparison instead of bin-index comparison). Radii ≥ 90° scan every cell. Verification and re-association cones on 30° fields reach 20–32°, so wide-field databases built earlier should be regenerated. ([#64](https://github.com/ssmichael1/tetra3rs/pull/64))
- `StarCatalog` cone queries sized each latitude bin's RA span from the bin center, missing most stars within a few degrees of either pole (dec 88°: ~65% missed; dec 89.5°: ~85%) — verification, tracking, WCS re-association, and database generation all share the query, so polar fields solved with half the matches or not at all. The span is now bounded at the bin's polar edge; brute-force regression test added. Regenerate databases built before this fix. ([#59](https://github.com/ssmichael1/tetra3rs/pull/59))
- The post-refinement acceptance re-verify reused verification vectors built at the swept FOV whenever the measured-FOV rebuild was skipped, so on wide frames (≳3000 px) true edge matches fell outside the tightened 2.5 px radius floor and weakened the acceptance statistic; the re-verify now always uses vectors at the refined scale. ([#59](https://github.com/ssmichael1/tetra3rs/pull/59))

## 0.12.0 - 2026-08-30

### Changed

- `extract_centroids_fast` thresholds each row into a packed bit mask (per-column background plan precomputed once, `p > thr[c]` vectorized) and reads runs off the bits with `trailing_zeros`/`trailing_ones` instead of calling a per-pixel closure: ~6× faster on tracker-like frames (2048²: 7.3 → 1.2 ms), ~2.6× on dense survey frames; with `parallel` the mask is built row-parallel (2048²: 0.53 ms, ~13×). Output is bit-identical. ([#53](https://github.com/ssmichael1/tetra3rs/pull/53))
- `BackgroundGrid::build` streams each block row across its blocks (one task per block row under `parallel`) instead of a strided gather per block, and the brightness sort orders `(mass, index)` keys with an unstable sort; both bit-identical. ([#53](https://github.com/ssmichael1/tetra3rs/pull/53))
- The CCL centroider (`extract_centroids_from_raw` / `_from_image`) evaluates the background surface per row from the grid's column plan instead of per pixel, packs `filtered > threshold` into a bit mask and sweeps runs off the words (the annulus "not in a blob" test is a bit test on the same mask), and under `parallel` labels the mask in 64-row bands and runs the per-region annulus / moment / refine stage one task per region (`par::map_indices_init`) with a branch-free annulus gather; the matched-filter blur goes through numeris 0.5.19's `gaussian_blur_into` (no full-image intermediate). Bit-identical output; 2048² default config: 38 → 21 ms serial, 28 → 8 ms parallel on 8 cores. ([#54](https://github.com/ssmichael1/tetra3rs/pull/54))
- `to_grayscale_f32` reads `ImageLuma8` / `ImageLumaA8` buffers directly instead of cloning through `to_luma8()`. ([#54](https://github.com/ssmichael1/tetra3rs/pull/54))
- Python: `extract_centroids` / `extract_centroids_fast` convert C-contiguous numpy images straight from the flat slice (memcpy for f32), saving ~2.4 ms per 2048² frame; non-contiguous views keep the strided path, output unchanged ([#52](https://github.com/ssmichael1/tetra3rs/pull/52))

## 0.11.0 - 2026-08-30

### Added

- Browser wasm support (`wasm32-unknown-unknown`): the solver clock goes through `solver::clock::Instant` — `std::time::Instant` everywhere with a working clock, `web_time::Instant` (`performance.now()`) on `wasm32-unknown-unknown` where `std`'s `Instant::now()` aborts; WASI/Emscripten keep `std`; `profile`'s `timed!` uses the same clock; CI lints the wasm32 target. Based on #46 by @trams ([#46](https://github.com/ssmichael1/tetra3rs/pull/46), [#48](https://github.com/ssmichael1/tetra3rs/pull/48))
- `SolveConfig::max_patterns_checked` (Python `max_patterns_checked=`): a search budget in image patterns, summed over the FOV sweep, checked alongside `solve_timeout_ms` — whichever trips first ends the search with `SolveStatus::Timeout`; deterministic across machines and finite on clockless targets. Default 10 M (the 5 s timeout normally trips first natively); `None` = unbounded; `Some(0)` fails `validate()` ([#49](https://github.com/ssmichael1/tetra3rs/pull/49))

### Changed

- Distortion-fit sigma-clip estimates σ over all points (MAD) so the inlier set converges instead of shrinking onto bright stars; the fixed 5 px stage-2 recovery is removed (it re-admitted mismatches). TESS model residuals improve ~2×; inlier counts drop ~17%. ([#51](https://github.com/ssmichael1/tetra3rs/pull/51))
- Single- and multi-image calibration share one pooled fitter (`fit::fit_pooled`); the legacy `fit_polynomial_distortion` / `fit_radial_distortion` path is removed (crate-private; results unchanged). ([#51](https://github.com/ssmichael1/tetra3rs/pull/51))
- The CCL and fast centroiders share the region extent/border gate and the sharpness/refine/assembly tail (bit-identical output). ([#51](https://github.com/ssmichael1/tetra3rs/pull/51))

### Fixed

- Sigma-clip in polynomial/radial distortion fits used `k·σ` without the median offset on non-negative residual magnitudes, rejecting ~14% of good points per pass; now `median + k·σ` (matches `wcs_refine`), and a mask with fewer inliers than parameters is never committed. ([#51](https://github.com/ssmichael1/tetra3rs/pull/51))
- CCL centroid extraction turned a single `+inf`/`NaN` pixel into a `(NaN, NaN)` centroid with infinite mass ranked brightest; non-finite pixels are now background on every path. ([#51](https://github.com/ssmichael1/tetra3rs/pull/51))
- `calibrate_camera` fed non-finite centroids at matched indices through the WCS and pooled fits and returned `Ok` with an all-NaN model; such centroids are skipped, `solve_3x3` bails on NaN/inf, and the fitted `CameraModel` is validated before returning. ([#51](https://github.com/ssmichael1/tetra3rs/pull/51))
- `Some(NaN)` centroid mass reached the brightness sort's comparator (not a total order — std may panic); now treated as `None`. ([#51](https://github.com/ssmichael1/tetra3rs/pull/51))
- FOV sweep emitted values above π when `fov_max_error_rad` was large, each costing a full pattern search that could only be rejected later. ([#51](https://github.com/ssmichael1/tetra3rs/pull/51))
- `asin` arguments at the pole are clamped in `wcs_refine` (f32 rotation rows can round past ±1). ([#51](https://github.com/ssmichael1/tetra3rs/pull/51))
- Python: `calibrate_camera([res], [cents], ...)` (one-element list form) raised `TypeError`; `calibrate_camera` with zero image dimensions returned a model that could not be unpickled — both now behave like the single/solve forms. ([#51](https://github.com/ssmichael1/tetra3rs/pull/51))
- Docs: `CentroidExtractionConfig::max_elongation` default is `Some(3.0)`, not `None`. ([#51](https://github.com/ssmichael1/tetra3rs/pull/51))

## 0.10.0 - 2026-08-21

Robustness sweep: validate at every trust boundary (file load, pickle, public constructors) so corrupt data and degenerate arguments fail with a descriptive error instead of a deferred panic, hang, or silently-wrong result. No solver-algorithm changes; outputs on valid inputs are unchanged ([#47](https://github.com/ssmichael1/tetra3rs/pull/47)).

### Changed

- **Breaking (Rust):** `SolverDatabase::to_bytes` returns `crate::Result<Vec<u8>>`; new `SolveStatus::InvalidConfig` variant (appended last, wire values unchanged) returned by `solve_from_centroids` after the new public `SolveConfig::validate()` rejects a degenerate config (placeholder camera model, non-finite match/FOV/velocity params); Python `SolveFailure.status` gains `'invalid_config'` ([#47](https://github.com/ssmichael1/tetra3rs/pull/47))
- **Breaking:** `CameraModel::from_fov` and `StarCatalog::new` validate in release builds (documented panics; Python `ValueError`), as do zero image dimensions, degenerate `CameraModel` args, and non-finite distortion coefficients ([#47](https://github.com/ssmichael1/tetra3rs/pull/47))
- `calibrate_camera` argument errors (mismatched lengths, polynomial order outside `[2, 6]`) are `Err(InvalidInput)` instead of panics ([#47](https://github.com/ssmichael1/tetra3rs/pull/47))
- Generation limits: `catalog_nside ≤ 1024`, plausible `epoch_proper_motion_year`, lattice capped at 10⁸ points, `matched_filter_sigma ≤ 64` — errors instead of OOM ([#47](https://github.com/ssmichael1/tetra3rs/pull/47))
- Python releases the GIL during solve, generate, calibrate, load, and extraction ([#47](https://github.com/ssmichael1/tetra3rs/pull/47))
- numeris 0.5.14 → 0.5.17; pyo3 0.29.2, numpy 0.29.0 ([#47](https://github.com/ssmichael1/tetra3rs/pull/47))

### Fixed

- Corrupt/tampered database and camera files and every Python pickle are rejected at load by new `validate()` methods (`SolverDatabase`, `StarCatalog`, `CameraModel`, distortion types) instead of panicking out-of-bounds mid-solve or inflating the key enumeration without bound ([#47](https://github.com/ssmichael1/tetra3rs/pull/47))
- Infinite loop / unbounded memory in the FOV sweep with `fov_max_error_rad: Some(f32::INFINITY)`; candidates implying a FOV outside `(0, π)` are skipped ([#47](https://github.com/ssmichael1/tetra3rs/pull/47))
- Hipparcos parser panicked on multi-byte UTF-8 straddling a column boundary ([#47](https://github.com/ssmichael1/tetra3rs/pull/47))
- `PolynomialDistortion` order/coefficient mismatches panicked out-of-bounds (`num_coeffs` u32 wrap, incl. the Python `order=2**32-1` hole); orders bounded by `MAX_POLY_ORDER` (12) ([#47](https://github.com/ssmichael1/tetra3rs/pull/47))
- Single-image `calibrate_camera` returned a fabricated perfect result on a no-fit; now `InvalidInput` ([#47](https://github.com/ssmichael1/tetra3rs/pull/47))
- Gaia loader: 32-bit star-count truncation; non-finite records skipped with a warning; 32-bit `width*height` overflow in the extraction buffer check ([#47](https://github.com/ssmichael1/tetra3rs/pull/47))

## 0.9.0 - 2026-07-03

Verification statistics recalibrated, centroid-extraction overhaul, and a review-pass robustness sweep ([#45](https://github.com/ssmichael1/tetra3rs/pull/45)).

### Added

- Fast-path `max_pixels` (default 10000) and opt-in `max_elongation`; the fast path now populates `Centroid.cov` ([#45](https://github.com/ssmichael1/tetra3rs/pull/45))
- `border_margin` on both extraction configs: drop blobs whose bounding box touches the image edge ([#45](https://github.com/ssmichael1/tetra3rs/pull/45))
- `deblend: DeblendMode` (CCL path; Python `deblend="off" | "reject"`) rejects blobs with more than one intensity peak; deterministic sub-pixel accuracy ensemble test ([#45](https://github.com/ssmichael1/tetra3rs/pull/45))
- `max_sharpness` (default 0.9; DAOFIND-style hot-pixel gate — set `None` for undersampled PSFs) and `saturation_level` (skip parabola refine on clipped peaks) on both extraction configs ([#45](https://github.com/ssmichael1/tetra3rs/pull/45))

### Changed

- **Breaking (Rust):** `CentroidExtractionConfig.use_8_connectivity` removed — both extraction paths share one run-length union-find detection core (8-connected by construction); CCL extraction 71.5 → ~26 ms on 2048² TESS frames, bit-identical moments ([#45](https://github.com/ssmichael1/tetra3rs/pull/45))
- **Breaking (wire format):** `Solution.image_width` / `image_height` removed (use `Solution.camera_model`); Python `SolveResult` pickles from 0.8.0 do not load ([#45](https://github.com/ssmichael1/tetra3rs/pull/45))
- **Breaking:** `calibrate_camera` returns `Result<CalibrateResult>` (`InvalidInput` instead of a fabricated model; Python `ValueError`); `PolynomialDistortion::new` takes `(order, scale, a, b)` — `ap`/`bp` inverse coefficients are zero-filled (Python keeps them as ignored kwargs); `star_from_*`, `SolveConfig::pixel_scale`, `StarCatalog` index fields made crate-private; `GaiaStar::{pmra, pmdec}` are `f32` ([#45](https://github.com/ssmichael1/tetra3rs/pull/45))
- **Behavior:** `matched_filter_sigma` defaults to `Some(1.5)` with the threshold auto-scaled by the kernel's noise suppression (no retuning when toggling); the filter convolves the unclamped residual ([#45](https://github.com/ssmichael1/tetra3rs/pull/45))
- **Behavior:** verification uses a measured-density null model with π·r² disc area, excludes the 4 hypothesis stars, applies sequential Bonferroni over candidates actually tested (`match_threshold` is now a per-solve false-accept budget; `Solution.prob` is the corrected p-value), re-verifies the refined attitude, and rebuilds candidate vectors at the measured FOV (15%-wrong FOV solves in ~36 µs vs ~21–40 ms). Sparse 6-star fields 0 → 71% solvable; weakly-evidenced solves that passed only on the old optimism may now fail — raise `match_threshold` to accept them ([#45](https://github.com/ssmichael1/tetra3rs/pull/45))
- Sub-pixel peak refinement fits log intensity when all 3×3 samples are positive (TESS pooled residual 0.132 → 0.077 px) ([#45](https://github.com/ssmichael1/tetra3rs/pull/45))
- Python `solve_from_centroids` no longer requires `fov_estimate_*` / `image_*` when `camera_model` is given ([#45](https://github.com/ssmichael1/tetra3rs/pull/45))
- Performance: fused background pass on the CCL path (~40% faster), FOV sweep step doubled to `4·match_radius·fov` (no-match 28.6 → 12.8 ms), rotation-matrix Phase-D re-association (~14% off easy solves), candidate-key enumeration skips ratio-invariant violations ([#45](https://github.com/ssmichael1/tetra3rs/pull/45))

### Fixed

- CCL-path noise estimator ran ~40% low (RMS about the lower-half mean instead of the median); `sigma_threshold` now means true Gaussian sigmas — multiply old values by ≈0.6 to keep the same depth; `FastCentroidConfig` unaffected ([#45](https://github.com/ssmichael1/tetra3rs/pull/45))
- `matched_centroid_indices` were shifted whenever the solver dropped non-finite centroids; now always index the caller's input slice ([#45](https://github.com/ssmichael1/tetra3rs/pull/45))
- Lost-in-space requires ≥ 5 centroids (4 is all hypothesis, no evidence) and returns `TooFew` immediately ([#45](https://github.com/ssmichael1/tetra3rs/pull/45))
- `saturation_level` compared against the raw pixel value on the CCL path, not the residual ([#45](https://github.com/ssmichael1/tetra3rs/pull/45))
- Gaia binary loader tolerates trailing bytes again; `pattern_max_error` validation matches its documented `(0, 0.25]` range ([#45](https://github.com/ssmichael1/tetra3rs/pull/45))
- Python: `calibrate_camera` accepts `SolveFailure` items in its list; native-`f64` centroid arrays parse zero-copy again; typed exceptions instead of aborts; big-endian and non-`f64` arrays accepted; `attitude_hint` normalized/validated; type stubs reconciled with the bindings; `CatalogStar` pickles ([#45](https://github.com/ssmichael1/tetra3rs/pull/45))
- Robustness sweep: degenerate images / bad extraction config error instead of panic; NaN-safe medians; candidate-key enumeration capped; hash-probe walk bounded; `GenerateDatabaseConfig::validate`; Gaia header validated before allocating ([#45](https://github.com/ssmichael1/tetra3rs/pull/45))

## 0.8.0 - 2026-06-13

Binary databases and pickles saved by 0.7.x do not load (`SolveResult`, `RadialDistortion`, `CameraModel` wire formats changed) — regenerate and re-pickle.

### Added

- `extract_centroids_fast` / `FastCentroidConfig`: single-pass run-length + union-find extractor, ~4–5× faster than the CCL path on 2048² TESS frames with equal solve accuracy; drop-in `ExtractionResult` ([#41](https://github.com/ssmichael1/tetra3rs/pull/41))

### Changed

- **Breaking:** centroid origin moved to the geometric image center `(W−1)/2, (H−1)/2` (was `W/2, H/2`), matching FITS / astropy / astrometry.net / OpenCV; removes a ½-pixel bias against those tools (issue #28) ([#41](https://github.com/ssmichael1/tetra3rs/pull/41))
- **Breaking (Rust):** `SolveResult` is `Result<Solution, SolveFailure>` — `Solution` fields are non-`Option`, `SolveStatus::MatchFound` is gone, `pixel_to_world` is infallible; `SolveConfig` derives FOV / image size / pixel scale from `camera_model` (`fov_estimate_rad`, `image_width`, `image_height` fields removed; new `with_camera_model()`); dead `refine_iterations` removed (Rust field + Python kwarg) ([#40](https://github.com/ssmichael1/tetra3rs/pull/40))
- **Breaking (Python):** `solve_from_centroids` returns a falsy `SolveFailure` (with `status`, `solve_time_ms`) instead of `None`; `SolveResult` attributes are no longer `Optional`; when `camera_model=` is passed it is authoritative over `fov_estimate_*` ([bc4f4bb](https://github.com/ssmichael1/tetra3rs/commit/bc4f4bb)) ([#40](https://github.com/ssmichael1/tetra3rs/pull/40))
- Radial calibration rewritten as an OpenCV-style intrinsics fit: free optical center `(cx, cy)`, focal-scale `γ` folded into `focal_length_px`, Brown-Conrady `(k1, k2, k3, p1, p2)`; new `RadialDistortion::center` field + `with_center()` (breaking wire format); TESS pooled fit 6.3 → 1.8 px ([943994a](https://github.com/ssmichael1/tetra3rs/commit/943994a))
- Calibrated `focal_length_px` is tan-consistent with `CameraModel::from_fov`; multi-image calibration excludes parity-outlier solves ([943994a](https://github.com/ssmichael1/tetra3rs/commit/943994a))
- One verification and one refinement pipeline shared by lost-in-space and tracking; final attitude derived directly from `(θ, CRVAL)`; deduplicated solver helpers ([#40](https://github.com/ssmichael1/tetra3rs/pull/40))
- CI: wheel builds parallelized across OS × Python ([#39](https://github.com/ssmichael1/tetra3rs/pull/39))

### Fixed

- Parity-flipped solves returned a reflection (det −1) as the attitude — `qicrs2cam` non-unit, residual stats garbage, `cd_matrix` sign convention wrong; `rotation_from_theta_crval` no longer takes `parity_flip` ([a504aaf](https://github.com/ssmichael1/tetra3rs/commit/a504aaf))
- No panics on degenerate input: failed Wahba SVD skips the candidate, NaN residuals don't panic MAD statistics, empty pattern catalog returns `NoMatch`; FOV sweep continues past cluster-buster `TooFew`; verification cone sized by the true image diagonal (portrait images); tracking solves are aberration-consistent ([#40](https://github.com/ssmichael1/tetra3rs/pull/40))
