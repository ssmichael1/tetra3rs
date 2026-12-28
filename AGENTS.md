# Working on tetra3rs

This repository contains the Rust plate solver `tetra3` and its Python package
`tetra3rs`. Keep both APIs, their tests, and the documentation in sync.
Use the manifests below for current versions.

## Updating CHANGELOG.md

- Record user-visible changes under `## Unreleased` at the top. Use
  `### Added`, `### Changed`, and `### Fixed` as applicable.
- Write one line per item. Start incompatible changes with `**Breaking:**`.
  End each item with its PR link. Once the PR number is known, add the link
  before merging. For example, the calibration fix in PR #88 would read

  ```markdown
  - Multi-image calibration now rejects parity ties and reports an error when no fit completes. ([#88](https://github.com/ssmichael1/tetra3rs/pull/88))
  ```

- Put root causes, reproductions, before-and-after metrics, and test details
  in the PR description. Keep the changelog concise. Retrieve older entries
  with `git show vX.Y.Z:CHANGELOG.md`.
- At release time, turn the unreleased section into `## X.Y.Z - YYYY-MM-DD`.
  Check merged PRs since the last tag for missing entries and links. For a
  breaking release, include a short upgrade note following the 0.15.0 example.

## Preparing a release

1. Prepare a release branch from current `main`. Update the changelog and
   bump **all three versions in the same release PR**.

   | File | Field | Purpose |
   |---|---|---|
   | `Cargo.toml` | `[package].version` | Rust crate published as `tetra3` |
   | `pyproject.toml` at repository root | `[project].version` | PyPI distribution and wheel filenames for `tetra3rs` |
   | `python/Cargo.toml` | `[package].version` | Private PyO3 extension crate `tetra3-python` |

   Missing the root `pyproject.toml` bump can cause PyPI to reject duplicate
   filenames after the Rust release has already shipped. Even when using
   `release.toml` automation, verify all three files.

2. Run `cargo check --workspace` to refresh `Cargo.lock`. Review and include
   the workspace package version changes. Run the checks below and rebuild
   the Python extension before testing it.
3. Merge the release PR after CI passes. From a clean checkout of the
   intended release commit on `main`, set `VERSION` to the numeric version
   without the leading `v`. Run this preflight from the repository root.

   ```sh
   git status --short --branch
   git log -1 --oneline
   git tag --list "v${VERSION:?Set VERSION first}"
   python3 - "$VERSION" <<'PY'
   import pathlib, re, sys, tomllib
   version = sys.argv[1]
   for file, section in (("Cargo.toml", "package"), ("pyproject.toml", "project"),
                         ("python/Cargo.toml", "package")):
       actual = tomllib.loads(pathlib.Path(file).read_text())[section]["version"]
       if actual != version:
           sys.exit(f"{file} has {actual}, expected {version}")
   log = pathlib.Path("CHANGELOG.md").read_text()
   heading = re.search(r"^## (.+)$", log, re.M)
   if not heading or not re.fullmatch(re.escape(version) + r" - \d{4}-\d{2}-\d{2}", heading[1]):
       sys.exit("Check the latest CHANGELOG.md heading and release date")
   PY
   cargo publish --dry-run --locked -p tetra3
   ```

   Stop if the checkout is dirty, the tag already exists, the commit is
   wrong, or any check fails. Confirm the version is unused on both registries.

## Publishing a release

Only publish when the user requests a release. Preparing a PR alone does
not require publishing. Use the same verified commit for both packages.

1. **crates.io is manual.** Run `cargo publish -p tetra3` from the root.
   Confirm the new version on [crates.io](https://crates.io/crates/tetra3).
2. **PyPI is automated.** Push only the release tag.

   ```sh
   git tag "v${VERSION:?Set VERSION first}" && git push origin "v$VERSION"
   ```

   [Publish to PyPI](.github/workflows/publish.yml) runs Python tests,
   builds the wheels and source distribution, then uploads them. The upload
   job requires a `v*` tag. A manual run on a branch only tests and builds.
3. Check the [workflow run](https://github.com/ssmichael1/tetra3rs/actions/workflows/publish.yml)
   and confirm the version and artifacts on [PyPI](https://pypi.org/project/tetra3rs/).
   If one registry succeeds and the other fails, record which artifacts
   shipped before retrying. Avoid republishing existing versions or moving a tag.

## Build and test

Run the checks relevant to the change. The pre-push hook checks formatting
and Clippy for pushes to `main`. Enable it once per clone with
`git config core.hooksPath .githooks`.

```sh
cargo fmt --all --check
cargo clippy --all-targets --all-features -- -D warnings
cargo test
cargo test --features image,parallel
cargo test --no-default-features --features libm --test integration_test
rustup target add thumbv7em-none-eabi  # once
cargo clippy --lib --no-default-features --features libm --target thumbv7em-none-eabi -- -D warnings
python3 -m pip install -e '.[test]'
python3 -m pytest python/tests
```

- The bare-metal lint catches accidental `std` dependencies that host tests
  can hide. Test image processing with and without `parallel` for identical results.
- SkyView and TESS FITS integration tests require `image`. Fixtures download
  missing data into `data/`. After catalog, pattern-generation, or format changes,
  regenerate the Python caches `data/test_skyview_db.bin` and `data/test_tess_db.bin`.
  Keep generated data out of Git.
- If Python reports unexpected API differences, check `tetra3rs.__file__`
  and `tetra3rs.__git_hash__` for a stale extension.
- For behavior-preserving refactors, compare golden dumps as described in
  [CONTRIBUTING.md](CONTRIBUTING.md). Benchmark with
  `cargo run --release --features image,parallel --example centroid_bench`.
  Profile blind solving with `cargo run --release --features profile --example profile_solve`.

## Solver conventions

- Keep public exports in `src/lib.rs`. Use `core`, `alloc`, `crate::prelude`,
  `crate::collections`, and `solver::clock` for portable code. Gate file I/O
  on `std`. Features requiring the standard library must enable it.
- Use a right-handed camera frame with +X right, +Y down, and +Z along the
  boresight. Center pixels at `((W-1)/2, (H-1)/2)`. The attitude quaternion
  maps ICRS to camera coordinates.
- In `src/camera_model.rs`, subtract the projection offset `crpix`, undistort,
  apply X parity, then divide by focal length. Keep the radial distortion
  center separate. Preserve existing precision in fitting and verification.
- In `src/solver/`, blind search uses four-star hashes and Wahba SVD.
  Tracking starts from an attitude hint. Both use `verify.rs` and constrained
  three-DOF WCS refinement with locked pixel scale. Lower verification scores
  indicate stronger evidence. The score has no calibrated probability interpretation.
- In `src/distortion/calibrate.rs`, one successful solve uses its own attitude.
  Multiple solves alternate per-image refinement and a pooled distortion fit.
  Require a strict parity majority and at least one successful global fit.
- In `src/centroid_extraction/`, detect on smoothed images and measure on raw
  pixels. Keep position covariance separate from shape moments.

## Python, persistence, and documentation

- Update PyO3 wrappers, exports, `python/tetra3rs/__init__.pyi`, tests, and
  relevant `docs/` pages together. Rebuild with setuptools-rust. Route parallel
  work from Python through `threads::run` so it remains safe across forks.
- Serialize persistent fields with serde and postcard. Update pickle round trips
  and validate cross-field invariants at every load boundary. Treat extractor
  scratch buffers as transient.
- For database layout changes, review `DB_FORMAT_VERSION` in
  `src/solver/database.rs` and the packed format in `src/solver/pattern_wire.rs`.
  Bump the format version when the payload changes. Keep the legacy
  `SolverDatabaseV1` mirror frozen. Drop v1 support if its shared types become
  incompatible.
- Prefer exhaustive matches on project enums inside the crate. Check the
  [Python docs](https://tetra3rs.dev/) and [Rust docs](https://docs.rs/tetra3)
  for public API conventions.
