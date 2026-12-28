# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Basic plate solving
#
# This example estimates the camera orientation from an exposure acquired by
# NASA’s Transiting Exoplanet Survey Satellite (TESS) in Sector 1, Camera 1,
# CCD 1. The solver uses the measured star positions without a pointing
# estimate. The sky coordinates in the FITS header provide a reference for
# evaluating the solution before and after distortion calibration.
#
# Download the Sector 1 exposure using the tutorial setup. Run the cells in order from
# the repository root or the tutorials directory.

# %%
from pathlib import Path

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import tetra3rs
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from IPython import get_ipython

path = Path("data/tess_same_ccd/sector01_cam1_ccd1.fits")
if not path.is_file():
    path = Path("../..") / path
if not path.is_file():
    raise FileNotFoundError("Download sector 01 from the tutorial setup first.")

# %% [markdown]
# ## Find the stars
#
# TESS stores the image in the first extension. Remove the readout columns
# and rows before measuring stars. Keep the crop origin for the FITS check.
# Casting to native float32 also makes the pixel array ready for Rust.

# %%
left = 44
with fits.open(path, memmap=False) as hdus:
    image = hdus[1].data[:2048, left : left + 2048].astype("float32")
    header = hdus[1].header.copy()

height, width = image.shape
center = np.array([(width - 1) / 2, (height - 1) / 2])
print(f"Science region: {width} × {height} pixels, center {center}")

# %% [markdown]
# The typical Gaussian width of a TESS star is about 0.8 pixels. The high
# detection threshold helps isolate the brightest stars in this crowded
# field. For another camera, start with the defaults and compare your
# assumed width against the estimate below. A missing estimate means
# there were too few suitable stars to measure it reliably.

# %%
stars = tetra3rs.extract_centroids(
    image, psf_sigma=0.8, sigma_threshold=50, bg_block_size=128, max_elongation=6
)
centroids = stars.centroids
print(f"{len(centroids):,} detections from {stars.num_blobs_raw:,} regions")
if stars.psf_sigma_estimate is not None:
    print(f"Estimated PSF sigma: {stars.psf_sigma_estimate:.2f} pixels")

# %% [markdown]
# ## Make a first blind solve
#
# Build the pattern database once from the bundled Gaia and Hipparcos
# catalog. Use the observation year for proper motion. A 15° pattern scale
# works for this roughly 12° field. The solve uses the actual field estimate,
# with half a degree of tolerance. The extractor already centered the stars.

# %%
db = tetra3rs.SolverDatabase.generate_from_gaia(
    max_fov_deg=15,
    pattern_max_error=0.005,
    patterns_per_lattice_field=100,
    verification_stars_per_fov=1000,
    epoch_proper_motion_year=2018,
)


# %%
def solve(radius, model=None):
    geometry = (
        {"image_shape": image.shape, "fov_estimate_deg": 12}
        if model is None
        else {"camera_model": model}
    )
    result = db.solve_from_centroids(
        centroids, **geometry, fov_max_error_deg=0.5, match_radius=radius
    )
    if not result:
        raise RuntimeError(f"Solve failed at radius {radius}: {result.status}")
    return result


initial = solve(0.01)
print(
    f"RA {initial.ra_deg:.3f}°, Dec {initial.dec_deg:.3f}°, roll {initial.roll_deg:.3f}°"
)
print(f"{initial.num_matches} matches, RMSE {initial.rmse_arcsec:.2f}″")

# %% [markdown]
# ## Compare the same pixel in both coordinate systems
#
# The solver uses the geometric center as (0, 0). Astropy takes zero-based
# column and row indices in the full frame, so add the 44 columns back.
# FITS stores its reference pixel in one-based coordinates. Subtract one
# before using it with Astropy. Use spherical separation to compare positions.

# %%
wcs = WCS(header, fix=False)
origin = center + [left, 0]
reference_pixel = wcs.wcs.crpix - 1 - origin


def separation(result, xy):
    sky = SkyCoord(*result.pixel_to_world(*xy), unit="deg")
    reference = wcs.pixel_to_world(*(origin + xy))
    return sky.separation(reference).arcsec


print(f"Initial center error: {separation(initial, [0, 0]):.2f}″")

# %% [markdown]
# ## Correct distortion and re-solve
#
# A pinhole model gets us close enough to identify stars. Use their offsets
# to fit a polynomial, then solve again with that model. The radius is a
# fraction of field width. Tightening it helps reject unrelated detections.
# Each row below reports the **new solve after fitting** the indicated order.
#
# Compare scatter across matched stars (RMSE) with agreement at the center.
# Changes in match count matter too. Higher order can fit noise, so test
# a model on another exposure before adopting it for a sequence.


# %%
def summary(label, result):
    return (
        label,
        result.num_matches,
        f"{result.rmse_arcsec:.2f}",
        f"{separation(result, [0, 0]):.2f}",
        f"{separation(result, reference_pixel):.2f}",
    )


rows = [summary("Pinhole", initial)]
result = initial
for order, radius in [(3, 0.005), (4, 0.003), (5, 0.002), (6, 0.002)]:
    fit = db.calibrate_camera(result, centroids, image_shape=image.shape, order=order)
    result = solve(radius, fit.camera_model)
    rows.append(summary(f"Order {order}", result))

print(
    Table(
        rows=rows,
        names=["Camera", "Matches", "RMSE (″)", "Center error (″)", "CRPIX error (″)"],
    )
)

# %% [markdown]
# ## Read the attitude and its uncertainty
#
# The camera boresight and geometric center can differ. Use the pixel
# conversion for a particular detector location. The fitted uncertainties
# describe the scatter implied by the matches and can miss systematic errors.

# %%
ra, dec = result.pixel_to_world(0, 0)
roll, east, north = np.degrees(result.attitude_sigma_rad) * 3600
print(f"Image center: RA {ra:.5f}°, Dec {dec:.5f}°")
print(f"Horizontal field: {result.fov_deg:.4f}°")
print(
    f"Roll uncertainty: {roll:.2f}″, pointing uncertainty: {np.hypot(east, north):.2f}″"
)

# %% [markdown]
# ## Explore the matches
#
# Zoom into the science image. Teal rings mark matches. Hover over a ring
# for the catalog ID and offset from the FITS prediction. Gold lines show
# those offsets magnified 20 times so subpixel differences are visible.
# The faint dots mark detections without an accepted match. Toggle layers
# in the legend to see the pixels underneath.

# %%
positions = np.array([(c.x, c.y) for c in centroids]) + center
matched = positions[result.matched_centroids]
unmatched = np.delete(positions, result.matched_centroids, axis=0)
catalog = [db.get_star_by_id(int(cid)) for cid in result.matched_catalog_ids]
sky = SkyCoord([s.ra_deg for s in catalog], [s.dec_deg for s in catalog], unit="deg")
expected = np.column_stack(wcs.world_to_pixel(sky)) - [left, 0]
offset = expected - matched
distance = np.linalg.norm(offset, axis=1)
print(f"Median FITS offset: {np.nanmedian(distance):.3f} pixels")

# %%
low, high = np.nanpercentile(image, [1, 99.8])
fig = px.imshow(image, zmin=low, zmax=high, binary_string=True)
fig.add_trace(
    go.Scattergl(
        x=unmatched[:, 0],
        y=unmatched[:, 1],
        name="Other detections",
        mode="markers",
        marker={"size": 2, "color": "#a2c4ff", "opacity": 0.5},
        hoverinfo="skip",
    )
)

# A NaN between segments keeps all residuals in one trace.
segments = np.stack(
    [matched, matched + 20 * offset, np.full_like(matched, np.nan)], axis=1
)
x, y = segments.reshape(-1, 2).T
fig.add_trace(
    go.Scatter(
        x=x,
        y=y,
        mode="lines",
        name="Offset ×20",
        line={"color": "#ffca75", "width": 1.5},
        hoverinfo="skip",
    )
)
fig.add_trace(
    go.Scatter(
        x=matched[:, 0],
        y=matched[:, 1],
        mode="markers",
        name="Matched stars",
        marker={"symbol": "circle-open", "size": 11, "color": "#53e3d1"},
        text=[str(cid) for cid in result.matched_catalog_ids],
        customdata=distance,
        hovertemplate="ID %{text}<br>FITS offset %{customdata:.3f} px<extra></extra>",
    )
)
fig.update_xaxes(title="Science column", range=[-0.5, width - 0.5], constrain="domain")
fig.update_yaxes(title="Science row", range=[height - 0.5, -0.5], scaleanchor="x")
fig.update_layout(
    template="plotly_dark",
    paper_bgcolor="#091325",
    plot_bgcolor="#091325",
    height=760,
    legend={"orientation": "h", "y": 1.08},
    margin={"t": 65, "b": 50},
)
fig.show(renderer="notebook" if get_ipython() else "browser")
