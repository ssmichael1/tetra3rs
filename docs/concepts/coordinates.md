# Coordinate Conventions

## Camera Frame

tetra3rs uses a right-handed camera frame:

- **+X** — right
- **+Y** — down
- **+Z** — boresight (into the scene)

## Pixel Coordinates

All pixel coordinates use the **geometric image center as the origin**.

Pixel *centers* sit at integer indices (a single bright pixel at column `c`,
row `r` produces a centroid at `x_px = c`, `y_px = r` before centering), so for
an image `W` pixels wide and `H` pixels tall the geometric center is at

$$
(c_x,\;c_y) = \left(\frac{W-1}{2},\;\frac{H-1}{2}\right),
$$

and the centered coordinates handed to / returned by the solver are
`x = c − (W−1)/2`, `y = r − (H−1)/2`:

- `x = 0, y = 0` is the geometric center of the image.
- For **even** dimensions this is the intersection of the four central pixels
  (e.g. for `W = 3840`, `c_x = 1919.5`, between columns 1919 and 1920).
- For **odd** dimensions it is the center of the single middle pixel.
- `+X` is to the right, `+Y` is downward.

FITS stores absolute, one-based reference pixels. Convert them to centered
offsets before setting `CameraModel.crpix`. For a crop with unchanged axis
directions, let `left` and `top` count the removed columns and rows.

```python
from astropy.io import fits

header = fits.getheader("data/tess_same_ccd/sector01_cam1_ccd1.fits", ext=1)
height, width = image.shape
left, top = 44, 0  # Crop used in the plate solving example. Use 0, 0 for an uncropped image.
crpix = [
    header["CRPIX1"] - left - (width + 1) / 2,
    header["CRPIX2"] - top - (height + 1) / 2,
]
```

For zero-based positions such as an OpenCV principal point, subtract the
crop origin and `((width - 1) / 2, (height - 1) / 2)` instead. Account for any
flips or resampling separately. Converting the reference point alone does
not import the full WCS.

These APIs use centered coordinates:

- Input centroids (both `Centroid` objects and numpy arrays)
- `SolveResult.pixel_to_world()` / `world_to_pixel()` inputs and outputs
- `ExtractionResult.centroids` returned by `extract_centroids()`

The extractor already centers its results. Only apply the conversion once.

!!! warning "Changed in 0.8.0"
    Earlier versions placed the origin at `(W/2, H/2)` — a half-pixel right of
    and below the geometric center. 0.8.0 moved it to `((W−1)/2, (H−1)/2)` to
    match the FITS / astropy / OpenCV convention. This removes a ~½-pixel bias
    when comparing tetra3rs solutions against those tools (it was internally
    consistent, so it never biased tetra3rs-only solves). See issue #28.

## CRPIX — projection reference offset

`crpix` in `CameraModel` shifts the **projection origin** away from the
geometric image center:

- `crpix = [0, 0]` (default) puts the projection origin at the geometric
  center. In a pinhole model, this is where the boresight projects.
- `crpix = [dx, dy]` moves the projection origin by `(dx, dy)` pixels; the
  solver subtracts `crpix` from each pixel coordinate before projecting.

!!! note "`crpix` is not the distortion center"
    `crpix` is the tangent-plane projection origin. The **optical axis** —
    where lens (radial/tangential) distortion is physically centered — is a
    separate quantity, carried by `RadialDistortion::center`. On mosaic
    cameras the optical axis may lie near a detector corner or outside
    the detector entirely, while `crpix` stays near the image center so the
    solver's FOV-radius queries and pattern geometry remain valid. See the
    [camera model](camera-model.md) page.

## Sky Coordinates (ICRS)

Solved attitudes are in the International Celestial Reference System (ICRS):

- **RA** (Right Ascension) — in degrees, range [0°, 360°)
- **Dec** (Declination) — in degrees, range [−90°, +90°]
- **Roll** — position angle of camera +Y measured East of North, in degrees

## Rotation Representation

The solved attitude is available as:

- A **3×3 rotation matrix** (`rotation_matrix_icrs_to_camera`) mapping ICRS
  unit vectors to camera-frame unit vectors.
- Decomposed **RA, Dec, Roll** angles.
- In Python, a scalar-first Hamilton quaternion (`result.quaternion`).
- In the Rust API, a `UnitQuaternion` (`qicrs2cam`).

### What the attitude points at

The quaternion maps ICRS to camera coordinates. Camera +Z gives the
boresight. To find the direction of a particular detector location,
use the full camera model, including any projection offset and distortion.
For the geometric center, call `result.pixel_to_world(0.0, 0.0)`.
