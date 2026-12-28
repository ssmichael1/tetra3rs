# Troubleshooting

In Python, test `if not result` before reading the attitude. A
[SolveFailure](../api/solve-result.md#tetra3rs.SolveFailure) has a
`status` and `solve_time_ms`. In Rust, inspect the error returned by
`solve_from_centroids`.

| Symptom | First checks |
|---|---|
| `too_few` | Count usable detections after filtering. Blind solving needs five, tracking needs three. Check the [PSF width and threshold](../concepts/centroid-extraction.md) before lowering the detection threshold. |
| `no_match` | Verify the horizontal FOV after cropping, database scale, observation epoch, and [centered pixel origin](../concepts/coordinates.md). Provide brightness or sort brightest first. |
| `timeout` | Check both the time and pattern budgets. Narrow the FOV range if justified. For crowded frames, see [adaptive search](../concepts/algorithm.md#adaptive-search-for-crowded-fields) (0.16 and later). |
| `invalid_config` | Check finite, positive dimensions and angles, the units of the FOV and a pattern checking count of at least four. Enable [logging](logging.md) for details. |
| Large edge residuals | Check the crop and reference pixel, then [calibrate distortion](../guide/calibration.md). |
| Tracking fails while blind solving works | Check quaternion direction and scalar order, parity, elapsed motion and hint uncertainty. Set `strict_hint=True` to isolate [tracking](../concepts/tracking.md) from fallback. |

## Isolate the problem

The [single-exposure example](quickstart.md) provides a reference test.
If it succeeds, overlay the measured positions on the original image
to check for half-pixel offsets, reversed axes, saturation, or uneven
spatial coverage. Python expects `image_shape` in (height, width) order.

Avoid increasing `match_threshold` as a first step. A larger value admits
weaker candidates and can raise the false match rate. See
[verification](../concepts/algorithm.md#interpreting-the-verification-score).
