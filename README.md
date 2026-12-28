# tetra3rs

## Identify stars and recover a camera’s inertial pointing from a single exposure.

[![Crates.io](https://img.shields.io/crates/v/tetra3)](https://crates.io/crates/tetra3)
[![PyPI](https://img.shields.io/pypi/v/tetra3rs)](https://pypi.org/project/tetra3rs/)
[![docs.rs](https://img.shields.io/docsrs/tetra3)](https://docs.rs/tetra3)
[![Docs](https://img.shields.io/badge/docs-guide-blue)](https://tetra3rs.dev/)
[![License](https://img.shields.io/crates/l/tetra3)](https://github.com/ssmichael1/tetra3rs/blob/main/LICENSE)

tetra3rs is an astrometric plate solver written in Rust with Python bindings.
It matches star positions in an image to a reference catalog to determine
the camera’s orientation and the sky coordinates of each pixel.
The solver requires an approximate horizontal field of view but no prior
estimate of the pointing direction. The result includes an attitude quaternion,
catalog identifications, and a world coordinate system (WCS).

[Quick Start](https://tetra3rs.dev/getting-started/quickstart/) ·
[Python API](https://tetra3rs.dev/api/) · [Rust API](https://docs.rs/tetra3) ·
[Tutorials](https://tetra3rs.dev/tutorials/)

## Identifying stars in a satellite exposure

NASA’s Transiting Exoplanet Survey Satellite (TESS) monitors stellar brightness
to detect planets passing in front of their host stars. Figure 1 shows how
tetra3rs identifies stars in a single exposure from Sector 1 (Camera 1, CCD 1).
The matched stars establish the sky coordinates of the image center
independently of the pointing recorded in the image header.

![Full detector field and enlarged central region showing catalog matches around the image center](https://raw.githubusercontent.com/ssmichael1/tetra3rs/main/docs/assets/tess-solve.png)

**Figure 1. Star identification in a TESS exposure.** The left panel plots
9,936 measured source positions (gray points). Turquoise circles identify the
317 sources matched to catalog stars. The right panel enlarges the region
outlined in gold. The solution places the image center (gold cross) at
**right ascension 319.529° and declination −41.107°**.

> [!IMPORTANT]
> **Alpha** — The API may change between releases. Check the
> [changelog](https://github.com/ssmichael1/tetra3rs/blob/main/CHANGELOG.md) before upgrading.

## Install

### Python

```sh
python -m pip install tetra3rs astropy
```

The Python package includes the Gaia DR3 and Hipparcos catalog through
`gaia-catalog`. The example uses Astropy to read FITS files.

### Rust

```sh
cargo add tetra3 --features image
```

The `image` feature is optional for precomputed centroids. For bare-metal targets, see
[building without the standard library](https://tetra3rs.dev/getting-started/installation/#no_std).

## Reproducing the TESS solution

Download the exposure shown in Figure 1 and run the Python example from
the same directory.

```sh
mkdir -p data/tess_same_ccd
curl -fL https://storage.googleapis.com/tetra3rs-testvecs/tess_same_ccd/sector01_cam1_ccd1.fits -o data/tess_same_ccd/sector01_cam1_ccd1.fits
```

```python
from astropy.io import fits
import tetra3rs

image = fits.getdata("data/tess_same_ccd/sector01_cam1_ccd1.fits", ext=1)
image = image[:2048, 44:2092].astype("float32")
stars = tetra3rs.extract_centroids(
    image, psf_sigma=0.8, sigma_threshold=50, bg_block_size=128, max_elongation=6
)
db = tetra3rs.SolverDatabase.generate_from_gaia(
    max_fov_deg=15, pattern_max_error=0.005, patterns_per_lattice_field=100,
    verification_stars_per_fov=1000, epoch_proper_motion_year=2018,
)
result = db.solve_from_centroids(
    stars.centroids, image_shape=image.shape, fov_estimate_deg=12, fov_max_error_deg=0.5
)
if not result:
    raise RuntimeError(result.status)
print(f"RA {result.ra_deg:.3f}°, Dec {result.dec_deg:.3f}°, {result.num_matches} matches")
```

The 44-column offset excludes detector readout columns. The detection
threshold selects bright sources in this crowded field. The solver uses
the measured positions and an approximate 12° field of view to estimate
the pointing independently of the sky coordinates in the FITS header.

The [Rust example](https://tetra3rs.dev/getting-started/quickstart/#rust)
processes the same exposure. For a sequence of exposures, the database
can be reused and each attitude estimate can initialize the next solution.

## Capabilities

- **Blind solving** builds four-star patterns and checks candidate attitudes
  against additional stars. Supply at least five usable centroids.
- **Tracking** starts with as few as three matches and can fall back to blind
  solving if the initial estimate is inaccurate.
- **Centroid extraction** detects stars on a smoothed frame and measures
  subpixel positions, covariance, and shape on the original pixels.
- **Calibration** fits a shared camera model to one or more exposures using
  a polynomial or Brown–Conrady distortion model.
- **Astrometry** includes pixel-to-sky conversion, attitude uncertainty,
  proper motion, and optional stellar aberration correction.
- **Deployment** supports reusable multiscale databases and `no_std` targets
  with an allocator.

## Performance and validation

The integration tests compare solved coordinates with FITS headers from
SkyView and TESS. See [measured results and reproduction steps](https://tetra3rs.dev/validation/)
for solve times, image dimensions, and calibration accuracy.
The [contributor guide](https://github.com/ssmichael1/tetra3rs/blob/main/CONTRIBUTING.md)
covers development and tests.

## Guides

- [Choose a catalog and save a database](https://tetra3rs.dev/getting-started/catalog/)
- [Tune centroid extraction](https://tetra3rs.dev/concepts/centroid-extraction/)
- [Track a sequence](https://tetra3rs.dev/concepts/tracking/)
- [Calibrate a camera](https://tetra3rs.dev/guide/calibration/)
- [Diagnose a failed solve](https://tetra3rs.dev/getting-started/troubleshooting/)
- [Interpret the verification score](https://tetra3rs.dev/concepts/algorithm/#interpreting-the-verification-score)

## Credits

This project is based upon the **tetra3** / **cedar-solve** algorithms.

- **[cedar-solve](https://github.com/smroid/cedar-solve)** — Steven Rosenthal's Python plate solver, which this implementation closely follows for the star quad generation and matching.
- **[tetra3](https://github.com/esa/tetra3)** — the original Python implementation by Gustav Pettersson at ESA
- **Paper**: G. Pettersson, "Tetra3: a fast and robust star identification algorithm," ESA GNC Conference, 2023

## License

MIT License. See [LICENSE](https://github.com/ssmichael1/tetra3rs/blob/main/LICENSE) for details.

This project is a derivative of [tetra3](https://github.com/esa/tetra3) and [cedar-solve](https://github.com/smroid/cedar-solve), both licensed under Apache 2.0 (which in turn derive from [Tetra](https://github.com/brownj4/Tetra) by brownj4, MIT licensed). The upstream license notices are included in the LICENSE file.
