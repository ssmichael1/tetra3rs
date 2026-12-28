# Tracking Mode

[Lost-in-space (LIS) solving](algorithm.md) determines the attitude of each
exposure independently. In an image sequence, the preceding attitude often
provides a sufficiently accurate estimate of the next pointing direction.

**Tracking mode** uses this estimate to predict the locations of catalog
stars in the field. It establishes correspondences directly between
predicted and measured positions, bypassing the four-star pattern search.
An inertial measurement unit or a coarse attitude sensor can also supply
the initial estimate.

## Comparison with blind solving

| Step | Lost-in-space | Tracking |
|---|---|---|
| 1. Pattern matching | 4-star geometric hash lookup | Skipped |
| 2. Correspondence | Hash-derived candidates | Catalog stars near hinted boresight, nearest-neighbor to centroids |
| 3. Rotation estimate | SVD on 4-star quad | SVD on all initial correspondences |
| 4. Verification | Coarse score excluding the four pattern stars | Score all tested centroids after SVD |
| 5. WCS refinement | Refine, then score again with a candidate-index penalty | Refine after acceptance |

Tracking requires at least three matches. LIS requires at least five
centroids because the four stars that define the pattern are excluded from
verification. Tracking can therefore succeed in sparse fields where blind
identification is underconstrained.

The computational benefit depends on the number of candidate patterns a
blind search would evaluate. Tracking replaces this search with a catalog
query and a correspondence calculation.

## API

### Python

```python
# Frame 1: lost-in-space
result1 = db.solve_from_centroids(
    centroids1, fov_estimate_deg=15, image_shape=(1024, 1024), camera_model=cam
)

# Frame 2: seed tracking with frame 1's attitude
result2 = db.solve_from_centroids(
    centroids2,
    fov_estimate_deg=15,
    image_shape=(1024, 1024),
    camera_model=result1.camera_model,   # reuse refined focal length
    attitude_hint=result1.quaternion,    # or result1.rotation_matrix_icrs_to_camera
    hint_uncertainty_deg=1.0,            # how off the hint might be
)
```

`attitude_hint` accepts either a 4-element `[w, x, y, z]` quaternion
(`result.quaternion` or a plain list/ndarray) or a 3×3 rotation matrix
(`result.rotation_matrix_icrs_to_camera` or any 3×3 ndarray).

### Quaternion convention

tetra3rs uses the **Hamilton convention** with the real part first:

```
q = [w, x, y, z]    with    q = w + x·i + y·j + z·k
```

- **Element order.** `w` is the scalar (real) component; `(x, y, z)` is the
  vector (imaginary) component. This matches `numpy.quaternion`, `scipy`'s
  quaternion conventions for `Rotation.as_quat(scalar_first=True)`, and most
  aerospace / attitude-estimation literature. It does **not** match scipy's
  default `Rotation.as_quat()` (which is `[x, y, z, w]` — scalar last) —
  when in doubt, check the element magnitudes: for small rotations `w ≈ 1`
  and the vector components are small.
- **Unit.** `w² + x² + y² + z² = 1`. `SolveResult.quaternion` is always
  normalized. Input quaternions must also have unit length.
- **Sense.** The quaternion rotates a vector **from the ICRS frame into the
  camera frame**: `camera_vec = q ⊗ icrs_vec ⊗ q*` (where `⊗` is quaternion
  multiplication and `q*` is the conjugate). Equivalently,
  `R · icrs_vec = camera_vec` where `R` is
  `SolveResult.rotation_matrix_icrs_to_camera`. To invert the sense (e.g.
  to get a rotation from camera to ICRS), negate the vector part:
  `q_inv = [w, -x, -y, -z]`.
- **Composition.** To combine hints (e.g. apply a small delta rotation to a
  prior result), use Hamilton-order quaternion multiplication
  `q_new = q_delta ⊗ q_prior`, where applying `q_new` first rotates by
  `q_prior` then by `q_delta`. Neither NumPy nor scipy ship a Hamilton
  quaternion multiply in the standard API — the
  [integration test][test-source] has a worked example.

[test-source]: https://github.com/ssmichael1/tetra3rs/blob/main/python/tests/test_solve.py

### Rust

```rust
use tetra3::{SolveConfig, SolverDatabase};

let config = SolveConfig {
    attitude_hint: Some(prev_solution.qicrs2cam),
    hint_uncertainty_rad: 1.0_f32.to_radians(),
    ..SolveConfig::with_camera_model(prev_solution.camera_model.clone())
};
let result = db.solve_from_centroids(&centroids, &config);
```

## Fallback behavior

If tracking yields too few matches or fails verification, the solver
attempts a blind solution on the same frame by default.

Set `strict_hint=True` in Python or `strict_hint: true` in Rust to disable
fallback. This isolates tracking performance when assessing the quality
of an attitude estimate, for example after a camera slew.

## Hint uncertainty

The `hint_uncertainty_rad` / `hint_uncertainty_deg` parameter controls how wide the catalog cone search and initial pixel match radius are. Larger values tolerate staler or less accurate hints, at the cost of pulling in more candidate stars and widening the correspondence search.

- **Default: 1°.** Good for short-propagation hints (e.g. the previous frame at 30 fps).
- **Tighter (e.g. 0.1°):** Faster matching, but requires the hint to be that accurate. Typical after a few frames of lock-in.
- **Looser (e.g. 5°):** Tolerates long propagation gaps or coarse attitude sensors. Still much faster than LIS on most frames.

If the hint falls outside this cone (e.g. after an uncommanded slew), the hinted solve fails and the solver falls back to LIS.

## Limitations

- **Initial attitude.** Errors larger than `hint_uncertainty_rad` can place true correspondences outside the search region. A failed tracking attempt adds to the total processing time when fallback is enabled.
- **Focal length.** Tracking fixes the scale to the supplied camera model. An inaccurate focal length can prevent a match that a blind search over multiple scales would recover.
- **Same threshold, different scoring stage.** Tracking compares a single [verification score](algorithm.md#interpreting-the-verification-score) with `match_threshold` before WCS refinement. There are no pattern stars to exclude. Even with an independent hint, the initial SVD uses observed matches, so the score has no guaranteed false-positive rate. Raising the threshold makes sparse fields easier to accept and increases the risk of false matches.
