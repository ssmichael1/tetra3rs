"""Time the Python camera loop, including the NumPy snapshot.

Run with python examples/centroid_bench.py after rebuilding the extension.
For accuracy against known star positions, use centroid_bench.rs.
"""

from statistics import median
from time import perf_counter_ns

import numpy as np
import tetra3rs


def camera_frame():
    rng = np.random.default_rng(13)
    frame = rng.normal(80, 4, (2048, 2048))
    y, x = np.mgrid[-6:7, -6:7]
    profile = 115 * np.exp(-(x * x + y * y) / 4.5)
    for row, col in rng.integers(7, 2040, size=(1000, 2)):
        frame[row - 6 : row + 7, col - 6 : col + 7] += profile
    # Use identical counts across all dtypes so only storage changes.
    return frame.round().clip(0, 255)


def benchmark(image):
    extractor = tetra3rs.CentroidExtractor()
    for _ in range(5):
        extractor.extract(image, threads=8)
    elapsed = []
    for _ in range(100):
        start = perf_counter_ns()
        result = extractor.extract(image, threads=8)
        elapsed.append((perf_counter_ns() - start) / 1e6)
    print(
        f"{image.dtype.name:7}  {len(result.centroids)} stars  "
        f"median {median(elapsed):.3f} ms  p95 {sorted(elapsed)[94]:.3f} ms"
    )


if __name__ == "__main__":
    print(f"tetra3rs {tetra3rs.__git_hash__}, 2048 x 2048, 8 threads")
    frame = camera_frame()
    for dtype in (np.uint16, np.uint8, np.float32):
        benchmark(frame.astype(dtype))
