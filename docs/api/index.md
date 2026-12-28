# API Reference

Python API documentation for tetra3rs, auto-generated from type stubs.

## Core Classes

| Class | Description |
|-------|-------------|
| [`SolverDatabase`](solver-database.md) | Star pattern database — generate, save/load, and solve |
| [`CatalogStar`](solver-database.md#tetra3rs.CatalogStar) | Catalog identifiers, positions and magnitudes |
| [`CameraModel`](camera-model.md) | Camera intrinsics — focal length, projection offset, parity, distortion |
| [`SolveResult`](solve-result.md) | Plate-solve result — attitude, WCS, matched stars, pixel↔sky conversions |
| [`SolveFailure`](solve-result.md#tetra3rs.SolveFailure) | Failure status and elapsed solve time |
| [`CalibrateResult`](calibrate-result.md) | Camera calibration result — fitted camera model and statistics |

## Centroid Extraction

| Symbol | Description |
|--------|-------------|
| [`extract_centroids()`](extraction.md) | Extract star centroids from an image array |
| [`CentroidExtractor`](extraction.md#tetra3rs.CentroidExtractor) | `extract_centroids()` with its working buffers kept between frames |
| [`ExtractionResult`](extraction.md#tetra3rs.ExtractionResult) | Extraction result with centroids and image statistics |
| [`Centroid`](extraction.md#tetra3rs.Centroid) | A single star centroid with position, brightness, position covariance, and shape |

## Distortion Models

| Class | Description |
|-------|-------------|
| [`RadialDistortion`](distortion.md#tetra3rs.RadialDistortion) | Brown-Conrady distortion model — radial `(k1, k2, k3)` + optional tangential `(p1, p2)` |
| [`PolynomialDistortion`](distortion.md#tetra3rs.PolynomialDistortion) | SIP-like polynomial distortion model |

## Module-Level Functions

| Function | Description |
|----------|-------------|
| [`earth_barycentric_velocity()`](functions.md#tetra3rs.earth_barycentric_velocity) | Approximate Earth barycentric velocity for aberration correction |
| [`reset_log_cache()`](functions.md#tetra3rs.reset_log_cache) | Refresh the cached logging level |
