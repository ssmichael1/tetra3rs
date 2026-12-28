# tetra3rs

Identify stars and recover a camera’s inertial pointing from a single exposure.
{ .home-lead }

[![Crates.io](https://img.shields.io/crates/v/tetra3)](https://crates.io/crates/tetra3)
[![PyPI](https://img.shields.io/pypi/v/tetra3rs)](https://pypi.org/project/tetra3rs/)
[![docs.rs](https://img.shields.io/docsrs/tetra3)](https://docs.rs/tetra3)
[![License](https://img.shields.io/crates/l/tetra3)](https://github.com/ssmichael1/tetra3rs/blob/main/LICENSE)

Start with pixels or measured star positions and an approximate horizontal
field of view. The Rust solver and Python bindings return the attitude,
catalog matches and a mapping between pixels and sky coordinates.

[**Solve a TESS image**](getting-started/quickstart.md){ .md-button .md-button--primary }
[Python API](api/index.md){ .md-button }
[Rust API](https://docs.rs/tetra3/){ .md-button }

![Sector 1 star positions and matched catalog stars, with a detail around the image center](assets/tess-solve.png)

## Choose a workflow

| Goal | Start here |
|---|---|
| Process camera pixels | [Measure centroids](concepts/centroid-extraction.md) and [solve a field](guide/blind.md) |
| Use existing star positions | [Check pixel coordinates](concepts/coordinates.md) and [choose a database](getting-started/catalog.md) |
| Follow a sequence of frames | [Track from an attitude hint](concepts/tracking.md) |
| Improve accuracy | [Calibrate distortion](guide/calibration.md) and [interpret uncertainty](concepts/uncertainty.md) |
| Compare results with FITS | [Convert between pixels and sky](concepts/wcs.md) and [check validation results](validation.md) |
| Deploy on a microcontroller | [Build without the standard library](getting-started/installation.md#no_std) |

!!! warning "Alpha releases"
    The API may change between releases. Check the
    [changelog](https://github.com/ssmichael1/tetra3rs/blob/main/CHANGELOG.md)
    for breaking changes. Features marked **Unreleased** require a source build
    containing the change.

## Credits


This project is based upon the **tetra3** / **cedar-solve** algorithms:

- **[cedar-solve](https://github.com/smroid/cedar-solve)** — Steven Rosenthal's Python plate solver
- **[tetra3](https://github.com/esa/tetra3)** — the original Python implementation by Gustav Pettersson at ESA
- **Paper**: G. Pettersson, "Tetra3: a fast and robust star identification algorithm," ESA GNC Conference, 2023

## License

MIT License. See [LICENSE](https://github.com/ssmichael1/tetra3rs/blob/main/LICENSE) for details.
