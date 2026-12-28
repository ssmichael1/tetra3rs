# Your first plate solve

Find the pointing of TESS camera 1, CCD 1 in Sector 1. Both examples use the
same exposure. Download it once from the directory where you will run the
example. For Rust, use the root of a tetra3rs checkout.

```sh
mkdir -p data/tess_same_ccd
curl -fL https://storage.googleapis.com/tetra3rs-testvecs/tess_same_ccd/sector01_cam1_ccd1.fits -o data/tess_same_ccd/sector01_cam1_ccd1.fits
```

## Python

Install `tetra3rs` and the optional FITS reader with
`python -m pip install tetra3rs astropy`. The catalog comes with the package.

### Extract stars and solve

TESS stores the science pixels in extension 1. The slice removes readout
columns and unused rows. The stars are narrow and the field is crowded, so
we use a Gaussian width of 0.8 pixels and a high detection threshold.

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

Expect output close to this, with some variation in the match count across versions.

```text
RA 319.529°, Dec -41.107°, 317 matches
```

![TESS detections, matched stars and a magnified view of the central region](../assets/tess-solve.png)

The circles mark matches among the measured centroids. This first pass uses a
pinhole model. The [calibration tutorial](../tutorials/basic-solve.py)
shows how fitting distortion improves the result.

### Convert a pixel to the sky and back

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

## Try your own camera

Use your detector's science region, approximate horizontal field of view and
observation epoch. Start with the [extractor defaults](../concepts/centroid-extraction.md)
and [choose database scales](catalog.md#choose-a-database-scale) for your field.
If the solve fails, check the [status guide](troubleshooting.md).
