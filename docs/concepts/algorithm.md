# Algorithm Overview

tetra3rs implements a geometric hashing algorithm for lost-in-space star identification. The solver works in two phases: an offline **database generation** step that precomputes patterns from the star catalog, and an online **solve** step that matches observed star centroids against the database.

## Pipeline

### 1. Pattern Generation (offline)

Select combinations of 4 bright catalog stars and compute 6 pairwise angular separations. These are normalized into 5 edge ratios — a geometric invariant that is independent of the camera's pointing direction and rotation. The edge ratios are quantized into a hash key and stored in a precomputed hash table.

### 2. Hash Lookup

For each candidate 4-star pattern in the image, compute the same edge ratios and probe the hash table. Matching catalog patterns are returned as candidates.

### 3. Attitude Estimation

For each candidate match, solve Wahba's problem via SVD to find the optimal rotation from catalog coordinates (ICRS) to the camera frame. This gives a 3×3 rotation matrix (or equivalently a quaternion) that maps star unit vectors in the ICRS frame to unit vectors in the camera frame.

### 4. Verification

Project nearby catalog stars into the camera frame and match them one-to-one to observed centroids. Exclude the four pattern stars from the score because they generated the candidate. For a match at distance `r`, the approximate likelihood ratio is

`q · A/(n·2πσ²) · exp(−r²/2σ²) + (1 − q)`.

Here `n/A` is the measured density of projected catalog stars in the frame plus a match-radius margin. The uncertainty σ combines the expected residual for this stage with the centroid's position uncertainty. An unmatched centroid contributes `1 − q`. The solver estimates the catalog fraction `q` separately for the brightest `n` detections and the remaining detections. This makes a miss more costly in a group where most stars match.

The solver sums the log factors and subtracts a BIC penalty of half the natural log of the number of scored centroids for each nonempty group. Call the exponential of this penalized sum Λ. The candidate score is `min(1, 1/Λ)`. Smaller values indicate stronger evidence.

Each matched pattern also yields a *measured* FOV (from the ratio of catalog to image pattern scale), and the candidate's centroid vectors are rebuilt at that scale before verification — so a wrong FOV estimate (up to `fov_max_error_rad`) solves at essentially full speed, without a fine FOV sweep.

### 5. Refinement and WCS Fit

A four-star pattern can give a noisy scale, especially when the stars are close together. If the camera model includes distortion and its pixel scale agrees with the pattern scale to within `match_radius / 4` in relative terms, blind refinement keeps the camera scale. Otherwise it uses the pattern scale. Tracking always uses the camera scale.

Refine the solution using *all* matched star pairs (not just the initial 4) via a constrained 3-DOF tangent-plane fit (rotation angle θ + CRVAL offset, pixel scale locked). The fit iterates internally: each pass re-fits the parameters, sigma-clips outliers, re-projects catalog stars, and re-matches centroids using the improved solution, stopping once the match set is stable. The solver then scores the refined attitude again using the measured RMSE with a floor of half a pixel. Tight clusters of matches generally stand out more clearly at this scale.

The result is FITS-standard WCS output — a CD matrix and CRVAL reference point — allowing direct pixel↔sky coordinate conversions. The same normal equations give the solution's **attitude covariance**: `attitude_cov_rad2` is the 3×3 covariance of `[θ, ξ₀, η₀]` (roll, boresight tangent-plane offsets), `σ²·(JᵀJ)⁻¹` with `σ²` the residual variance over `2n − 3` degrees of freedom, and [Rust `solution.attitude_sigma_rad()` and Python `result.attitude_sigma_rad`](uncertainty.md) return the three 1σ values. When the solve was given an observer velocity, `observer_velocity_km_s` records it so `calibrate_camera` can apply the same aberration correction per image.

## Parity Flip Detection

Some imaging systems produce mirror-reflected images (e.g., FITS files with `CDELT1 < 0`, or optics with an odd number of reflections). In these cases the initial rotation estimate yields a reflection (determinant < 0) rather than a proper rotation.

The solver detects this by checking the determinant of the rotation matrix. When negative, it negates the x-coordinates of all centroid vectors and recomputes the rotation.

The `SolveResult` includes a `parity_flip` flag indicating whether this correction was applied. This is critical for pixel↔sky coordinate conversions: when `parity_flip` is `True`, the mapping between pixel x-coordinates and camera-frame x must include a sign flip.

## Search Strategy

The solver uses a breadth-first (brightest-first) search strategy. Brighter stars are more likely to be real detections (not noise), so trying patterns from the brightest centroids first maximizes the chance of an early match. Only the brightest `pattern_checking_stars` well-separated centroids (default 24) form patterns at all — the database stores patterns among each field's brightest stars, so those are the quads that can hit — which bounds a fruitless search at `C(24, 4) = 10,626` patterns per FOV value; fainter centroids still take part in verification.

The search can be bounded by:

- **Timeout** (`solve_timeout_ms`) — stop after a wall-clock limit
- **Pattern budget** (`max_patterns_checked`) — stop after testing a fixed
  number of image patterns, whichever of the two limits trips first. This
  bounds the search by work rather than time, so the outcome is reproducible
  across machines and the search stays finite on targets with no clock
- **Match threshold** (`match_threshold`) — multiply the refined score by the index of the candidate tested, starting at one. Accept if this adjusted score is below the threshold (default `1e-5`). Raising it can help sparse fields solve at the cost of more false matches.
- **FOV error** (`fov_max_error_rad`) — restrict the search to patterns consistent with the estimated field of view

### Adaptive search for crowded fields

**New in 0.16.** Set `initial_centroid_limit=500` in Python or call
`db.solve_from_centroids_adaptive(&centroids, &config, 500)` in Rust to try
the brightest 500 usable detections first. The limit must be at least five.
Ties preserve input order. Without brightness information the first usable
detections are tried in input order.

The limit applies to pattern selection, verification and refinement.
A successful first attempt returns immediately, so it may have fewer matches
and different residuals. Match indices always refer to the original input.
For maximum precision, compare against the default full-set solve.

On `NoMatch` or `TooFew`, the solver retries with the full list if there
are more detections. Both attempts share the timeout, pattern budget and
candidate count. A failed first search can add latency or consume the entire
budget. Hinted tracking is attempted once on the full list. The limit only
affects a permitted fallback to blind solving. Omit it for the default
single search.

## Interpreting the verification score

Rust `Solution.prob` and Python `SolveResult.probability` report the score compared with `match_threshold`. Despite their names, neither provides a calibrated false-positive probability.

For fixed normalized models, a likelihood ratio has expectation one under the null model, which gives a tail bound by Markov's inequality. Here the solver approximates the mixture with greedy matches and uses the same detections to estimate the fractions, refine the attitude, estimate scatter, and score the candidate. The penalty and candidate index discourage overfitting and late chance matches, but they do not establish that bound.

To measure false accepts for a camera, run the full search on many unrelated fields with representative star counts, spatial structure, noise, catalog density, and search settings. Count accepted solutions per field, including all candidates tried. Test [tracking](tracking.md) separately using the expected hint uncertainty and fallback policy.
