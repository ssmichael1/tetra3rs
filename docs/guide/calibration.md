# Distortion calibration

Systematic residuals near the edges of the field can indicate optical
distortion even when the image center agrees with a reference solution.
A shared calibration requires consistent detector geometry, crop, focus,
binning, and image orientation. Matches near the corners constrain the
distortion at large radii. Independent exposures provide a test of the fit.

## Choose a model

| Python option | Use when | Parameters |
|---|---|---|
| `model="polynomial"` | Distortion varies across an off-axis detector | SIP-like terms of order 2–6. Start at 3 and increase only if held-out results improve. |
| `model="radial"` | A lens is well described by Brown–Conrady intrinsics | Radial coefficients k1–k3, tangential coefficients p1 and p2, optical center and focal scale |

The projection offset and radial distortion center are separate. See
[Camera Model](../concepts/camera-model.md) for the transformation order.

## Fit one exposure

Continue from the [first solve](../getting-started/quickstart.md). Keep
centroids in their original order because match indices refer to that list.

```python
fit = db.calibrate_camera(
    result, stars.centroids, image_shape=image.shape, model="polynomial", order=3
)
print(f"Residuals in pixels: {fit.rmse_before_px:.2f} → {fit.rmse_after_px:.2f}")
refined = db.solve_from_centroids(
    stars.centroids, camera_model=fit.camera_model, match_radius=0.005
)
if not refined:
    raise RuntimeError(refined.status)
print(f"Matched {refined.num_matches} stars, RMSE {refined.rmse_arcsec:.2f} arcsec")
```

On the example frame, this fit reduced the residual from 7.78 to 0.07 pixels.
The second solve matched 317 stars with an RMSE of 1.92 arcseconds.
These are measurements on the fitting frame.

One successful solve supplies its own attitude. A smaller match radius helps
once the model predicts star locations well. If it discards too many stars,
return to the previous radius.

## Pool several exposures

Build parallel lists of solve results and the centroid sets used for each.
Keep a centroid set in the list even for a failed solve.

```python
fit = db.calibrate_camera(results, centroid_sets, image_shape=image.shape,
                          model="polynomial", order=4)
fit.camera_model.save_to_file("camera.bin")
```

The solver skips failed frames. With several successes, it alternates
per-frame attitude refinement with a shared, sigma-clipped distortion fit.

!!! warning "Calibration errors in 0.16"
    Successful solves must agree on a strict majority parity. The fit excludes
    the minority. A tie or a run with no completed distortion fit raises
    `ValueError`. Check image orientation and detector coverage before retrying.

## Validate and reuse

Load the model with `tetra3rs.CameraModel.load_from_file("camera.bin")` and
pass it as `camera_model` on a held-out frame. Compare residuals, match counts
and pixel-to-sky errors at the center and edges. A lower training RMSE can
come from dropping difficult stars. Check `fit.n_inliers` and `fit.n_outliers`
as well. The [multi-image tutorial](../tutorials/multi-image-calibration.py)
shows the full procedure across ten sectors.
