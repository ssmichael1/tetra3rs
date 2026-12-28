# tetra3rs

Identify stars and recover a camera’s inertial pointing from a single exposure.
{ .home-lead }

[![Crates.io](https://img.shields.io/crates/v/tetra3)](https://crates.io/crates/tetra3)
[![PyPI](https://img.shields.io/pypi/v/tetra3rs)](https://pypi.org/project/tetra3rs/)
[![docs.rs](https://img.shields.io/docsrs/tetra3)](https://docs.rs/tetra3)
[![License](https://img.shields.io/crates/l/tetra3)](https://github.com/ssmichael1/tetra3rs/blob/main/LICENSE)

tetra3rs is an astrometric plate solver written in Rust with Python bindings.
It matches star positions in an image to a reference catalog to determine
the camera’s orientation and the sky coordinates of each pixel.
The solver requires an approximate horizontal field of view but no prior
estimate of the pointing direction.

[**Plate solving example**](getting-started/quickstart.md){ .md-button .md-button--primary }
[Python API](api/index.md){ .md-button }
[Rust API](https://docs.rs/tetra3/){ .md-button }

## Identifying stars in a satellite exposure

NASA’s Transiting Exoplanet Survey Satellite (TESS) monitors stellar brightness
to detect planets passing in front of their host stars. Figure 1 shows how
tetra3rs identifies stars in a single exposure from Sector 1 (Camera 1, CCD 1).
The matched stars establish the sky coordinates of the image center
independently of the pointing recorded in the image header.

![Full detector field and enlarged central region showing catalog matches around the image center](assets/tess-solve.png)

**Figure 1. Star identification in a TESS exposure.** The left panel plots
9,936 measured source positions (gray points). Turquoise circles identify the
317 sources matched to catalog stars. The right panel enlarges the region
outlined in gold. The solution places the image center (gold cross) at
**right ascension 319.529° and declination −41.107°**.

## Applications

| Objective | Method |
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
    for breaking changes and upgrade instructions.

## Credits

The solver builds on the **tetra3** and **cedar-solve** algorithms.

- **[cedar-solve](https://github.com/smroid/cedar-solve)** — Steven Rosenthal's Python plate solver
- **[tetra3](https://github.com/esa/tetra3)** — the original Python implementation by Gustav Pettersson at ESA
- **Paper**: G. Pettersson, "Tetra3: a fast and robust star identification algorithm," ESA GNC Conference, 2023

## License

MIT License. See [LICENSE](https://github.com/ssmichael1/tetra3rs/blob/main/LICENSE) for details.
