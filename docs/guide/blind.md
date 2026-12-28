# Blind solving

Blind plate solving determines the camera attitude without an initial
pointing estimate. It requires the image dimensions, an approximate
horizontal field of view (FOV), and a [pattern database](../getting-started/catalog.md).
Typical applications include the first exposure of a sequence and
reacquisition after a tracking failure.

## Prepare the input

1. Use the dimensions of the **cropped** image. For a pinhole camera with
   focal length $f$ in pixels and width $W$, the horizontal FOV is
   $2\arctan(W/(2f))$. Recalculate it after cropping.
2. Supply [centered coordinates](../concepts/coordinates.md), with X increasing
   rightward and Y downward. The extractor already uses this convention.
3. Include brightness or put the brightest detections first. At least five
   usable centroids are required. Four define a candidate and the remaining
   detections provide evidence for it. Five alone do not guarantee success.

## Choose a search range

For a 12° field known within half a degree, use the following settings with
the database and extracted stars from [Single-exposure plate solving](../getting-started/quickstart.md).

=== "Python"

    ```python
    result = db.solve_from_centroids(
        stars.centroids, image_shape=image.shape,
        fov_estimate_deg=12, fov_max_error_deg=0.5,
    )
    if not result:
        raise RuntimeError(result.status)
    ```

=== "Rust"

    ```rust
    let config = SolveConfig {
        fov_max_error_rad: Some(0.5_f32.to_radians()),
        ..SolveConfig::new(12_f32.to_radians(), 2048, 2048)
    };
    let result = db.solve_from_centroids(&stars.centroids, &config);
    ```

A narrower search range reduces computation but may exclude the true scale.
A calibrated [camera model](../concepts/camera-model.md) can supply the scale. Use `max_patterns_checked` to bound work and
`solve_timeout_ms` to bound elapsed time where a clock is available.

## Check the result

Inspect the match count, residuals and distribution of matches across the
detector. A low [verification score](../concepts/algorithm.md#interpreting-the-verification-score)
provides stronger evidence. It does not give a false-positive probability.
Use a successful solution to [track](../concepts/tracking.md) the next frame.
