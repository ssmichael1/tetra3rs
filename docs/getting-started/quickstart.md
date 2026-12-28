# Single-exposure plate solving

The Python and Rust examples determine the sky coordinates of the center
of an image from NASA’s Transiting Exoplanet Survey Satellite (TESS).
The satellite monitors stellar brightness to detect transiting exoplanets.
Both examples use the same exposure from Sector 1, Camera 1, CCD 1.
Only the pixel data and an approximate field of view are needed from the
observation. The solver receives no pointing estimate from the FITS header.

Download the exposure in the working directory. The Rust example assumes
the repository root as its working directory.

```sh
mkdir -p data/tess_same_ccd
curl -fL https://storage.googleapis.com/tetra3rs-testvecs/tess_same_ccd/sector01_cam1_ccd1.fits -o data/tess_same_ccd/sector01_cam1_ccd1.fits
```

## Python

Install `tetra3rs` and the optional FITS reader with
`python -m pip install tetra3rs astropy`. The catalog comes with the package.

### Extract stars and solve

The first FITS extension contains the detector data. The slice selects the
2048 × 2048 science pixels, excluding the readout columns. A Gaussian
width of 0.8 pixels approximates the stellar profiles in this exposure.
The high detection threshold selects bright sources in a crowded field.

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

The reference solution gives the following output. Match counts may vary by version.

```text
RA 319.529°, Dec -41.107°, 317 matches
```

![Full detector field and enlarged central region showing catalog matches around the image center](../assets/tess-solve.png)

**Figure 1. Star identification in a TESS exposure.** The left panel plots
9,936 measured source positions (gray points). Turquoise circles identify the
317 sources matched to catalog stars. The right panel enlarges the region
outlined in gold. The solution places the image center (gold cross) at
**right ascension 319.529° and declination −41.107°**.

The catalog contains a subset of the stars visible in the exposure. The
solver uses the matched positions to estimate the orientation of a pinhole
camera. The match count alone does not quantify pointing accuracy.
The [calibration tutorial](../tutorials/basic-solve.py) compares the solution
with the FITS header before and after fitting optical distortion.

### Conversion between pixel and sky coordinates

Coordinates are offsets from the [geometric center](../concepts/coordinates.md).
A scalar sky position behind the camera returns `None`.

```python
ra, dec = result.pixel_to_world(100.0, 200.0)
pixel = result.world_to_pixel(ra, dec)
if pixel is not None:
    x, y = pixel
    print(f"Recovered pixel ({x:.2f}, {y:.2f})")
```

### Reuse the database

```python
db.save_to_file("my_database.bin")
db = tetra3rs.SolverDatabase.load_from_file("my_database.bin")
```

## Rust

From a checkout, download the [catalog](catalog.md#pre-built-download) in
addition to the TESS image, then run the included example.

```sh
curl -fL https://storage.googleapis.com/tetra3rs-testvecs/gaia_merged.bin -o data/gaia_merged.bin
cargo run --release --features image --example first_solve
```

The example uses `fitskit` 0.3 for this exposure's float pixels. It prints
the center coordinates and match count. Rust takes the solve FOV in radians.

```rust
--8<-- "examples/first_solve.rs"
```

## Application to other cameras

The detector crop, approximate horizontal field of view, and observation
epoch must correspond to the exposure. The [extraction defaults](../concepts/centroid-extraction.md)
provide initial settings. [Database scales](catalog.md#choose-a-database-scale)
depend on the angular extent of the field.

If the solve fails, check the [status guide](troubleshooting.md).
