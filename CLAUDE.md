# CLAUDE.md

Guidance for Claude Code when working in this repository. Complements the workspace-level `~/CLAUDE.md`.

## What this project is

**tetra3rs** is a lost-in-space star plate solver. Given star centroids (pixel coords, origin at image center), it identifies them against a catalog and returns camera attitude as a quaternion — no prior estimate required.

- Rust crate published as `tetra3` on crates.io
- Python wheels published as `tetra3rs` on PyPI
- Current version: 0.4.1 (alpha)
- Based on the tetra3 / cedar-solve algorithms (ESA / Steven Rosenthal)

## Build & test

```sh
# Rust
cargo build --release
cargo test                                   # default features
cargo test --features image                  # integration tests (download test data on first run)
cargo test --test skyview_solve_test --features image -- --nocapture
cargo test --test tess_solve_test --features image -- --nocapture

# Multi-threaded centroid extraction (rayon). Parallelizes the full-image
# passes, block statistics and per-region measurement; also turns on
# numeris's rayon imageproc (the detection convolution). Bit-identical
# results; ~2.7x on 8 cores at 2048². Combine with `image`.
cargo build --release --features image,parallel

# Centroid ground-truth benchmark: completeness, position error vs the
# Cramér–Rao bound, false detections, timing (env knobs in the file header).
cargo run --release --features image,parallel --example centroid_bench

# no_std: the lib must keep building without `std` (bare-metal star trackers).
# Lint on a bare-metal target — on the host, std leaks in transitively through
# dev-deps and makes `f32::sin` etc. resolve anyway, hiding mistakes.
rustup target add thumbv7em-none-eabi   # once
cargo clippy --lib --no-default-features --features libm --target thumbv7em-none-eabi -- -D warnings
# Integration tests with the lib's `std` feature off: covers the no_std code
# paths (clock stub, byte loaders, B-tree collections) but NOT libm numerics
# (see above — float calls still hit std on the host).
cargo test --no-default-features --features libm --test integration_test

# Python (maturin via setuptools-rust)
pip install -e .

# Solver profiling (feature-gated leaf timers; zero-cost when off)
cargo run --release --features profile --example profile_solve            # 2000 solves
cargo run --release --features profile --example profile_solve -- 5000    # n trials
# Scenario knobs (env): T3_SPURIOUS=K appends K false centroids per field;
# T3_RANDOM=1 makes each field fully random (forces no-match enumeration).
# T3_DB=path loads a saved database instead of generating one (large tables).
```

`[profile.test]` uses `opt-level = 3`.

### Pre-push gate (fmt + clippy)

A committed hook (`.githooks/pre-push`) blocks pushes **to `main`** unless
`cargo fmt --all --check` and `cargo clippy --all-targets --all-features -D
warnings` both pass (other branches are not gated). Enable it once per clone:

```sh
git config core.hooksPath .githooks
```

Keep `main` fmt- and clippy-clean (`--all-features`, so `image`/`hipparcos`/
`profile`-gated code is linted too). `git push --no-verify` bypasses it for a
one-off.

The `profile` feature wires thread-local leaf timers into the lost-in-space
solve path (`solver::profiling`, bucket names in `profiling::buckets`). It is a
no-op without the feature. Scope: the pattern search + `wcs_refine` only (not
tracking or DB generation). Profiling shows `wcs_refine` dominates easy solves
(~90%), with its Phase-D re-association (catalog query + project + match) the
largest internal cost.

## Module layout (`src/`)

| Module | Responsibility |
|---|---|
| `solver/` | Staged solve pipeline: `preprocess.rs` (CRPIX/undistort/brightness order) → hypothesis source (`pattern_search.rs`: 4-star geometric hash + FOV sweep + Wahba SVD; or `track.rs`: attitude hint) → `verify.rs` (inverse penalized likelihood ratio against the measured catalog density, used as a score) → `solve.rs` (driver, LIS acceptance stage, refinement + `Solution` assembly) |
| `solver/clock.rs` | Cfg-switched `Instant`: `std` everywhere except `wasm32-unknown-unknown`, where it is `web_time::Instant` (`performance.now()`). All solver timing (`solve_timeout_ms`, `solve_time_ms`, `timed!`) goes through it |
| `solver/wcs_refine.rs` | Constrained 3-DOF refinement: rotation angle θ + CRVAL offset (dξ₀, dη₀). Pixel scale locked. Sigma-clipped |
| `camera_model/` | `CameraModel` struct: `focal_length_px`, `image_width`, `image_height`, `crpix`, `parity_flip`, `distortion`. Methods `fov_deg()` / `fov_rad()`, `pixel_to_tanplane` / `tanplane_to_pixel` |
| `distortion/` | SIP polynomial + radial distortion; `calibrate_camera` for multi-image fits |
| `distortion/calibrate.rs` | Branches on `n_valid` solves: 1 image → pooled fit with the solve's own attitude; 2+ → alternating per-image WCS refine + global fit (3 outer iterations). Both call `fit::fit_pooled` |
| `distortion/fit.rs` | `fit_pooled` (polynomial / radial dispatch, before/after RMSE); `fit_polynomial_sigma_clip`, `fit_radial_centered_sigma_clip` loops |
| `distortion/polynomial.rs` | `term_pairs(order)`, `coeff_index(p, q)`, `num_coeffs(order)` — SIP term ordering; Newton `undistort` (NaN when it does not converge) |
| `centroid_extraction/` (feature `image`) | One pipeline, "detect on the smoothed image, measure on the raw one": `detect.rs` (binned + Gaussian-smoothed detection image via numeris `convolve2d_separable_into`, threshold mask, regions, peaks), `background.rs` (block level + per-block noise σ measured on the detection image), `runs.rs` (run-length regions), `measure.rs` (iterative Gaussian-windowed centroid → position, flux, position covariance, shape) |
| `centroid/`, `star/` | Data types |
| `starcatalog/` | Catalog management, proper-motion propagation |
| `catalogs/` | Gaia DR3 (+ optional Hipparcos). Merged catalog: Gaia primary, Hipparcos for G<4 |
| `aberration/` | First-order stellar aberration (~20″); `earth_barycentric_velocity` convenience |

Public re-exports in `src/lib.rs` — `CameraModel`, `SolveConfig`, `SolveResult`, `SolverDatabase`, `calibrate_camera`, `earth_barycentric_velocity`, etc.

## Conventions

- **`no_std`**: `std` is a default feature. Write `core::` / `alloc::` paths, not `std::`; `use crate::prelude::*;` supplies `Vec` / `String` / `format!` / `vec!` and (no_std only) `num_traits::Float` for `sin` / `sqrt` / …; `crate::collections::{HashMap, HashSet}` are B-trees without `std`; `Instant` comes from `solver::clock`; anything touching files, paths or `std::io` goes behind `#[cfg(feature = "std")]`, and a feature that needs it lists `"std"`
- **Camera frame**: +X right, +Y down, +Z boresight (right-handed)
- **Centroids**: pixel coordinates, **origin at image center** (not top-left)
- **Float precision**: f32 throughout; f64 only in final SVD step (insufficient accuracy at f32)
- **Quaternions**: `numeris::Quaternion<f32>` (re-exported as `Quaternion`)
- **Pipeline**: pixel → subtract CRPIX → undistort → parity flip → divide by f → tangent plane → hash → SVD → verify → refine → WCS fit
- **Parity**: detected via determinant of initial rotation; when negative, negates centroid x before re-solving. `SolveResult.parity_flip` records this
- **Aberration**: optional, via `SolveConfig::observer_velocity_km_s`. Shifts solved pointing by up to 20″ — a bias correction, not a residual reduction

## Python bindings (`python/`)

- PyO3 0.30, setuptools-rust build backend
- `crate-type = cdylib`, depends on root crate with the `image` and `parallel` features
- Extraction functions take keyword-only `threads` (None = all cores) and run on pools owned by `python/src/threads.rs` — never rayon's global pool, whose workers do not survive `fork()`. Route any new rayon-parallel call reachable from Python through `threads::run` (the fork tests in `python/tests/test_threads.py` hang-check this)
- All public types pickle via postcard: `SolverDatabase`, `CameraModel`, `SolveResult`, `CalibrateResult`, `ExtractionResult`, `Centroid`, `RadialDistortion`, `PolynomialDistortion` (`CentroidExtractor` pickles as a fresh instance — its buffers are scratch)
- Gaia catalog bundled via the `gaia-catalog` PyPI package — no manual download needed
- Wheels: cibuildwheel 4, cp311–cp315 (3.10 dropped at its Oct 2026 EOL), skips i686/musllinux
- Rust `log` records reach Python `logging` through the in-tree bridge `python/src/logging.rs` (per-target logger + level cache; `reset_log_cache()` clears it). `pyo3-log` was dropped because it lagged pyo3 releases

## Releasing (version bump — read before tagging)

A release version lives in **three** files that must be bumped in lockstep, or
publishing breaks in confusing ways:

| File | Field | Drives |
|---|---|---|
| `Cargo.toml` | `[package] version` | the `tetra3` **crates.io** crate |
| **`pyproject.toml`** (repo root) | `[project] version` | the `tetra3rs` **PyPI** wheel name (setuptools-rust reads this, **not** Cargo.toml) |
| `python/Cargo.toml` | `[package] version` | the PyO3 extension crate (`publish = false`); keep in sync |

⚠️ The easy trap (hit in 0.7.2): bumping `Cargo.toml` but **not** root
`pyproject.toml`. The crates.io publish succeeds while wheels build under the
*old* version and the PyPI upload fails with "file already exists." Always grep
`grep -rn '<old-version>' Cargo.toml pyproject.toml python/Cargo.toml` and
update `CHANGELOG.md` before tagging.

### Changelog convention

`CHANGELOG.md` is kept concise (same style as `../satkit`): only recent
releases, `### Added` / `### Changed` / `### Fixed` subsections, **one line
per item** ending in a PR link (`([#N](https://github.com/ssmichael1/tetra3rs/pull/N))`),
`**Breaking:**` prefix where applicable, no paragraphs. The full detail — root
cause, failure scenario, before/after metrics, tests — goes in the **PR
description**, not the changelog. Older releases live in git history
(`git show vX.Y.Z:CHANGELOG.md`).

Publishing:
- **crates.io (Rust):** manual — `cargo publish -p tetra3` (no CI automation).
- **PyPI (Python):** automated by `.github/workflows/publish.yml` on a `v*` tag
  push (`git tag vX.Y.Z && git push origin vX.Y.Z`). The tagged commit must
  already carry all three version bumps.

## Tests

| Test | FOV | Status |
|---|---|---|
| Unit (`cargo test`) | — | 40/40 passing (1 ignored) |
| `tests/integration_test.rs` | — | 4/4 (1000 noiseless + 1000 noisy + basic + save/load) |
| `tests/spatial_index_test.rs` | — | catalog cone query vs brute force over the whole sphere (polar caps, radii to 80°, nside 4/16/64) |
| `tests/catalog_proper_motion_test.rs` | — | `gaia_merged.bin` carries real proper motions: Barnard's star + Arcturus land on their J2025.0 positions (issue #80) |
| `tests/golden_dump.rs` (ignored) | 10° | 1500-field solution dump for before/after diffing of refactors (`TETRA3_GOLDEN_OUT=…`; see CONTRIBUTING.md) |
| `tests/skyview_solve_test.rs` | 10° | 10/10 — synthetic NASA SkyView FITS, simple CDELT WCS |
| `tests/tess_solve_test.rs` | ~12° | 3-image basic (<30′), 3-image distortion fit (<1′), 10-image multi-sector calibration (RMSE <9″, FITS WCS agreement <3″) |

TESS images have significant optical distortion and SIP WCS. Science region trimmed from 2136×2078 → 2048×2048.

## Serialization & trust boundaries

All persistence is **postcard + serde** (no rkyv anywhere, despite older notes
elsewhere): `SolverDatabase` and `CameraModel` files, and every Python pickle.
Postcard parses untrusted bytes safely, but structure ≠ semantics — cross-field
invariants are enforced by `validate()` methods (`SolverDatabase`,
`StarCatalog`, `CameraModel`, `Distortion`/`RadialDistortion`/
`PolynomialDistortion`), called at every load/pickle boundary. When adding a
field whose value other code indexes by or divides by, extend the owning
`validate()`.

`SolverDatabase` bytes (files and pickles) carry a `T3DB` header + format
version (`DB_FORMAT_VERSION` in `src/solver/database.rs`, currently 2). The
pattern table's wire form is an occupancy bitmap + packed entries
(`src/solver/pattern_wire.rs`), which is also the in-memory layout of the
succinct `PatternCatalog` (`src/solver/pattern_catalog.rs`: rank-directory
blocks + packed entries; `load_from_file`/`from_vec` keep the file buffer as
its storage, `from_bytes` copies the packed section); version 1 (0.13 and
earlier, plus pre-header files) loads through the frozen `SolverDatabaseV1`
mirror. Bump the version when the payload layout changes, and if a field of
the mirror's *current* types changes, drop v1 support rather than adapt it.

## Data assets (`data/`)

Downloaded on first test run from GCS (`tetra3rs-testvecs` bucket; `tests/test_data.rs`, `python/tests/conftest.py`). Not in git.

- In the bucket: `gaia_merged.bin` (17M, binary Gaia+Hipparcos catalog; also `.zip`), `hip2.dat` (Hipparcos), and the FITS test images (`skyview_10deg_test_images/`, `tess_test_images/`, `tess_same_ccd/`). Callers must decode image files themselves before `extract_centroids_from_image` — the library ships no file-format decoders.
- **Solver databases are not in the bucket.** Rust tests generate theirs from `gaia_merged.bin` in memory each run; the Python fixtures generate and cache `data/test_skyview_db.bin` and `data/test_tess_db.bin` on first use. After a change that affects database generation (cone query, pattern selection, file format) delete those two cached files so they regenerate.
- `gaia_merged.csv` (81M) — CSV form used by `scripts/`; no in-tree Rust CSV parser.

## Scripts (`scripts/`)

- `download_gaia_catalog.py` — fetch Gaia DR3 with custom magnitude limit
- `download_hip2.sh` — Hipparcos catalog
- `check-notebook-outputs.py` — validate tutorial notebooks

## Docs

`docs/` + `mkdocs.yml`, published at https://tetra3rs.dev/. Material theme, MathJax, mkdocstrings (Python API), mkdocs-jupyter (executes tutorial notebooks). Structure: getting-started, concepts (algorithm, coordinates, camera model, WCS, aberration), tutorials, API reference.

Rust API docs at https://docs.rs/tetra3.

## When adding features

- Exposing a new Rust type to Python: update `python/src/*.rs` wrapper, implement pickle (`__getstate__`/`__setstate__`) serializing **all** fields, re-export from `python/src/lib.rs`
- New `SolveConfig` / `SolveResult` field: update the Python wrapper struct, pickle impl, and type stubs
- Avoid `_ =>` catch-alls in matches on public enums — let the compiler flag new variants
