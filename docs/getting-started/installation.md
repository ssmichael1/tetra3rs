# Installation

## Python

Binary wheels are available on [PyPI](https://pypi.org/project/tetra3rs/) for Linux (x86_64, ARM64), macOS (ARM64), and Windows (x86_64):

```sh
pip install tetra3rs
```

Wheels cover CPython 3.11–3.15. Free-threaded builds (3.14t, 3.15t) have no
wheels: `pip install tetra3rs` builds from the source distribution there
(see below), and importing the module re-enables the GIL, since tetra3rs is
not yet tested without it.

### Build from source

Building from source requires a [Rust toolchain](https://rustup.rs/):

```sh
git clone https://github.com/ssmichael1/tetra3rs.git
cd tetra3rs
pip install .
```

## Rust

The crate is published on [crates.io](https://crates.io/crates/tetra3) as `tetra3`:

```sh
cargo add tetra3
```

To enable centroid extraction from images, add the `image` feature:

```sh
cargo add tetra3 --features image
```

### Cargo features

| Feature | Default | Adds |
|---|---|---|
| `std` | on | File I/O (`load_from_file`, `save_to_file`, `generate_from_gaia`) and the clock behind `solve_timeout_ms` / `solve_time_ms` |
| `image` | off | Centroid extraction (see [Centroid Extraction](../concepts/centroid-extraction.md)) |
| `parallel` | off | Multi-threaded centroid extraction and database decoding, via rayon; results are bit-identical |
| `hipparcos` | off | Reading the Hipparcos text catalog |
| `libm` | off | Software float math, required when `std` is off |

`image`, `parallel` and `hipparcos` turn `std` on.

### `no_std`

The solver, tracking, calibration and database (de)serialization build without the standard library, for bare-metal star trackers. Disable the default features and take float math from `libm` (an allocator is still required):

```toml
tetra3 = { version = "0.15", default-features = false, features = ["libm"] }
```

Without `std` there is no file I/O: load databases and camera models with `from_bytes` / `to_bytes`, and build a database from in-memory catalog bytes with `SolverDatabase::generate_from_gaia_bytes`. There is also no clock, so `solve_timeout_ms` is ignored and `solve_time_ms` reads 0 — bound the search with `max_patterns_checked` instead. Centroid extraction is not available.

## Star Catalog

tetra3rs solves against a merged Gaia DR3 + Hipparcos catalog. Python users get this bundled automatically via the [`gaia-catalog`](https://pypi.org/project/gaia-catalog/) PyPI package — no setup needed. Rust users (and Python users who want a deeper magnitude limit) can download a pre-built binary or generate their own.

See [Star Catalog](catalog.md) for the pre-built download, custom-mag-limit scripts (ESA TAP up to G ≲ 10, Flatiron flathub for fainter), and the Hipparcos bright-star merge.

!!! note
    The catalog is also downloaded automatically when running the Rust integration tests (`cargo test --features image`).
