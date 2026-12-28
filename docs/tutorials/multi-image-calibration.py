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
# # Multi-image camera calibration
#
# This example evaluates a camera model on an independent star field.
# Nine exposures from NASA’s Transiting Exoplanet Survey Satellite (TESS)
# constrain a shared distortion model for Camera 1, CCD 1. Each exposure
# has a separate attitude. Sector 17 is reserved for validation and excluded
# from every fit.
#
# Run the cells in order using the ten FITS files from the tutorial setup.
# The FITS sky coordinates serve only as a reference for evaluation.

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
from plotly.subplots import make_subplots

training = [1, 2, 3, 4, 5, 6, 13, 14, 15]
held_out = 17
sectors = training + [held_out]
data = Path("data/tess_same_ccd")
if not data.is_dir():
    data = Path("../..") / data
paths = {s: data / f"sector{s:02d}_cam1_ccd1.fits" for s in sectors}
missing = [p.name for p in paths.values() if not p.is_file()]
if missing:
    raise FileNotFoundError(f"Follow the tutorial download instructions for {missing}")

# %% [markdown]
# ## Measure stars once per exposure
#
# All frames use the same 2048 × 2048 crop. Reuse the extractor's scratch
# buffers and retain only centroids, small preview images and WCS headers.
# A narrow PSF approximates the undersampled stellar profiles. A high
# detection threshold selects bright sources. The elongation limit admits short column bleeds.
# Check the estimated Gaussian widths before assuming the focus is stable.

# %%
shape = (2048, 2048)
left = 44
center = (np.array(shape[::-1]) - 1) / 2
stride = 4
extractor = tetra3rs.CentroidExtractor()
centroids, headers, previews = {}, {}, {}
counts = []
for sector, path in paths.items():
    with fits.open(path, memmap=False) as hdus:
        headers[sector] = hdus[1].header.copy()
        image = hdus[1].data[:2048, left : left + 2048].astype("float32")
    stars = extractor.extract(
        image, psf_sigma=0.8, sigma_threshold=50, bg_block_size=128, max_elongation=6
    )
    centroids[sector] = stars.centroids
    previews[sector] = image[::stride, ::stride].copy()
    sigma = stars.psf_sigma_estimate
    counts.append((sector, len(stars.centroids), f"{sigma:.2f}" if sigma else "—"))

print(Table(rows=counts, names=["Sector", "Detections", "PSF sigma (px)"]))

# %% [markdown]
# ## Solve the training fields
#
# A dense pattern database costs more to build but supplies many matches
# across the detector. The initial 11.8° estimate describes the horizontal
# field of the cropped CCD. On subsequent passes the model supplies the scale.
#
# The observer velocity remains unset for comparison with the apparent
# pointing in the FITS header. For an aberration-corrected attitude, pass each
# exposure's own barycentric velocity to every solve. Calibration reuses it.

# %%
db = tetra3rs.SolverDatabase.generate_from_gaia(
    max_fov_deg=14,
    pattern_max_error=0.005,
    patterns_per_lattice_field=500,
    verification_stars_per_fov=3000,
    epoch_proper_motion_year=2018,
    catalog_nside=8,
)


def solve(sector, model, radius, *, require_success=True):
    geometry = (
        {"image_shape": shape, "fov_estimate_deg": 11.8}
        if model is None
        else {"camera_model": model}
    )
    result = db.solve_from_centroids(
        centroids[sector], **geometry, fov_max_error_deg=0.5, match_radius=radius
    )
    if not result and require_success:
        raise RuntimeError(f"Sector {sector}, radius {radius}: {result.status}")
    return result


# %% [markdown]
# ## Fit one set of intrinsics
#
# Pass the original centroid lists in exactly the same order as the solves.
# A distorted field may fail in an early round. Calibration skips those
# failures. Each subsequent pass repeats the search on all training fields.
# The final evaluation requires a solution for every field.
# Each round fits a shared polynomial and refines the individual pointings.
# The match radius is a fraction of field width. Tighten it as predictions
# improve. Inspect inlier counts alongside the residuals because rejecting
# difficult matches can also lower the reported error.

# %%
schedule = [(3, 0.005), (4, 0.005), (5, 0.003), (6, 0.002)]
model = None
history = []
for order, radius in schedule:
    solves = [solve(s, model, radius, require_success=False) for s in training]
    for sector, attempt in zip(training, solves):
        if not attempt:
            print(f"Order {order}: skipping sector {sector} ({attempt.status})")
    fit = db.calibrate_camera(
        solves, [centroids[s] for s in training], image_shape=shape, order=order
    )
    model = fit.camera_model
    history.append(
        (
            order,
            radius,
            fit.n_inliers,
            fit.n_outliers,
            f"{fit.rmse_before_px:.3f}",
            f"{fit.rmse_after_px:.3f}",
        )
    )

print(
    Table(
        rows=history,
        names=["Order", "Radius", "Inliers", "Outliers", "Before (px)", "After (px)"],
    )
)

# %% [markdown]
# ## Test the final model on all ten fields
#
# Solve again so the last fitted polynomial actually contributes to the
# results. At the science center, the solver uses (0, 0) and Astropy uses
# (1067.5, 1023.5) in the original zero-based array. Compare the same point
# with both models. Angular separation handles wraparound in right ascension.
#
# **RMSE** measures scatter across matched stars. **Center error** measures
# agreement with the FITS header at one position. A field can have a small
# center error and still show substantial residuals at the edges.

# %%
results = {s: solve(s, model, schedule[-1][1]) for s in sectors}


def center_error(sector, result):
    reference = WCS(headers[sector], fix=False).pixel_to_world(
        center[0] + left, center[1]
    )
    measured = SkyCoord(*result.pixel_to_world(0, 0), unit="deg")
    return measured.separation(reference).arcsec


rows = []
for sector, result in results.items():
    rows.append(
        (
            sector,
            "held out" if sector == held_out else "fit",
            result.num_matches,
            f"{result.rmse_arcsec:.2f}",
            f"{center_error(sector, result):.2f}",
            f"{result.solve_time_ms:.1f}",
        )
    )
print(
    Table(
        rows=rows,
        names=[
            "Sector",
            "Role",
            "Matches",
            "RMSE (arcsec)",
            "Center error (arcsec)",
            "Time (ms)",
        ],
    )
)

# %% [markdown]
# Compare the held-out exposure with its own uncalibrated solve. The two
# searches use different match radii and may select different stars. For a
# deployment decision, repeat the experiment across more unseen fields.

# %%
baseline = solve(held_out, None, schedule[0][1])
for label, result in [("Pinhole", baseline), ("Shared model", results[held_out])]:
    print(
        f"{label}: {result.num_matches} matches, RMSE {result.rmse_arcsec:.2f}″, "
        f"center error {center_error(held_out, result):.2f}″"
    )

# %% [markdown]
# ## Inspect coverage across the detector
#
# The blue-green rings mark measured matches and the gold crosses show
# catalog positions projected through the fitted model. Zoom into an edge
# to check alignment. Each preview samples every fourth pixel, so divide
# both sets of positions by four after converting to array coordinates.

# %%
fig = make_subplots(
    rows=5,
    cols=2,
    vertical_spacing=0.045,
    horizontal_spacing=0.035,
    subplot_titles=[
        f"Sector {s}" + (" · held out" if s == held_out else "") for s in sectors
    ],
)
for i, sector in enumerate(sectors):
    row, col = i // 2 + 1, i % 2 + 1
    preview = previews[sector]
    low, high = np.nanpercentile(preview, [1, 99.5])
    background = px.imshow(preview, zmin=low, zmax=high, binary_string=True)
    fig.add_trace(background.data[0], row=row, col=col)

    result = results[sector]
    matched = [centroids[sector][int(j)] for j in result.matched_centroids]
    measured = np.array([(c.x, c.y) for c in matched])
    catalog = [db.get_star_by_id(int(j)) for j in result.matched_catalog_ids]
    ra, dec = np.array([(star.ra_deg, star.dec_deg) for star in catalog]).T
    predicted = np.column_stack(result.world_to_pixel(ra, dec))

    for name, points, symbol, color, size in [
        ("Measured", measured, "circle-open", "#53e3d1", 7),
        ("Projected", predicted, "cross", "#ffca75", 3),
    ]:
        x, y = ((points + center) / stride).T
        fig.add_trace(
            go.Scattergl(
                x=x,
                y=y,
                mode="markers",
                name=name,
                legendgroup=name,
                showlegend=i == 0,
                marker={"symbol": symbol, "color": color, "size": size},
                hovertemplate=f"Sector {sector} · {name}<extra></extra>",
            ),
            row=row,
            col=col,
        )

    axis = "x" if i == 0 else f"x{i + 1}"
    fig.update_yaxes(scaleanchor=axis, autorange="reversed", row=row, col=col)

fig.update_xaxes(visible=False, constrain="domain")
fig.update_yaxes(visible=False, constrain="domain")
fig.update_layout(
    template="plotly_dark",
    paper_bgcolor="#091325",
    plot_bgcolor="#091325",
    height=1940,
    legend={"orientation": "h", "y": 1.04},
    margin={"l": 8, "r": 8, "b": 12},
)
fig.show(renderer="notebook" if get_ipython() else "browser")
