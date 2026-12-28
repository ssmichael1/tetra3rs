# Uncertainty and covariance

Three quantities answer different questions about a measurement.

| Quantity | Interpretation |
|---|---|
| Centroid `cov` | Estimated 2×2 position covariance in pixels². The separate `shape` matrix describes the spread of light. |
| Match RMSE | Scatter of matched detections around their predicted positions. Python reports arcseconds and Rust reports radians. |
| `attitude_cov_rad2` | Estimated 3×3 covariance of roll and two pointing offsets in radians² from the final WCS fit. |

## Read the pointing uncertainty

The components are roll about the boresight, eastward offset and northward
offset at the tangent point. Combine the two offsets for the root mean
square angular displacement implied by the fit.

=== "Python"

    ```python
    import numpy as np

    roll, east, north = result.attitude_sigma_rad
    print(np.degrees(np.hypot(east, north)) * 3600, "arcsec")
    ```

=== "Rust"

    ```rust
    let [roll, east, north] = solution.attitude_sigma_rad();
    println!("{} arcsec", east.hypot(north).to_degrees() * 3600.0);
    ```

The fit estimates residual variance using $2n - 3$ degrees of freedom for
$n$ matches. An unconstrained fit can return infinite uncertainty. A small
value can still accompany a systematic error from unmodeled distortion or
[aberration](aberration.md). Compare against independent reference positions
to assess absolute accuracy. The [verification score](algorithm.md#interpreting-the-verification-score)
measures evidence for a candidate, separately from this uncertainty.
