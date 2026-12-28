"""Position uncertainty and subpixel bias on isolated, pixel-integrated stars."""

import math

import numpy as np
import pytest
import tetra3rs


def scene(sigma, flux, *, poisson=False, side=12, seed=605):
    rng = np.random.default_rng(seed)
    size = side * 24
    image = rng.normal(100, 3, (size, size))
    truth = {}
    edges = np.arange(-9.5, 10.5)

    def profile(offset):
        return 0.5 * np.diff([math.erf(z) for z in (edges - offset) / (sigma * np.sqrt(2))])

    for y in range(12, size, 24):
        for x in range(12, size, 24):
            dx, dy = rng.uniform(-0.5, 0.5, 2)
            signal = flux * np.outer(profile(dy), profile(dx))
            image[y-9:y+10, x-9:x+10] += rng.poisson(signal) if poisson else signal
            truth[x, y] = np.array([x + dx, y + dy])
    return image.astype(np.float32), truth


def residuals(image, truth, **kwargs):
    cs = tetra3rs.extract_centroids(image, sigma_threshold=20, **kwargs).centroids
    assert len(cs) == len(truth)
    xy = np.array([(c.x, c.y) for c in cs]) + (len(image) - 1) / 2
    delta = np.array([p - truth[tuple(np.rint(p / 24 - 0.5) * 24 + 12)] for p in xy])
    sd = np.sqrt([np.diag(c.cov) for c in cs])
    return np.sqrt(np.mean(delta**2)), np.sqrt(np.mean((delta / sd)**2))


@pytest.mark.parametrize("gain", [0, -1, np.nan, np.inf])
def test_invalid_gain(gain):
    with pytest.raises(ValueError, match="gain_e_per_adu"):
        tetra3rs.extract_centroids(np.zeros((64, 64), dtype=np.float32), gain_e_per_adu=gain)


@pytest.mark.parametrize("saturation", [None, 500])
def test_gain_adds_only_source_variance(saturation):
    image, _ = scene(1.5, 30000, side=3)
    extractor = tetra3rs.CentroidExtractor()
    a, b, c = [
        extractor.extract(image, gain_e_per_adu=g, saturation_level=saturation).centroids[0]
        for g in (None, 1, 2)
    ]
    assert (a.x, a.y, a.brightness) == (b.x, b.y, b.brightness)
    assert np.array_equal(a.shape, b.shape)
    assert np.all(np.diag(b.cov) > np.diag(c.cov))
    np.testing.assert_allclose(b.cov - a.cov, 2 * (c.cov - a.cov), rtol=1e-5)


@pytest.mark.parametrize("fit", [False, True])
def test_photon_noise_covariance(fit):
    image, truth = scene(1.5, 30000, poisson=True, side=20)
    _, normalized = residuals(image, truth, gain_e_per_adu=1, fit_psf=fit)
    assert 0.8 < normalized < 1.2


def test_psf_reduces_pixel_phase_bias():
    image, truth = scene(0.65, 100000)
    window, _ = residuals(image, truth, psf_sigma=0.65)
    fitted, _ = residuals(image, truth, psf_sigma=0.65, fit_psf=True)
    assert fitted < 0.001
    assert fitted < window / 5


def test_fit_preserves_saturated_centers_and_thread_order():
    image, _ = scene(1.5, 30000)
    extractor = tetra3rs.CentroidExtractor()

    def values(threads, fit, saturation):
        stars = extractor.extract(
            image, fit_psf=fit, gain_e_per_adu=1, threads=threads,
            saturation_level=saturation,
        ).centroids
        assert stars
        return [(c.x, c.y, c.brightness, c.cov.tobytes()) for c in stars]

    assert values(1, False, 500) == values(4, True, 500)
    assert values(1, True, None) == values(4, True, None)


@pytest.mark.parametrize("sigma", [0.65, 1.5])
def test_fast_fit_retains_precision_and_noise_scale(sigma):
    # A single Poisson realization can fall either side of the expected RMS.
    # Pool equally sized scenes and compare both methods on identical pixels.
    flux = 30000
    samples = []
    for seed in range(605, 613):
        image, truth = scene(sigma, flux, poisson=True, side=20, seed=seed)
        options = {"psf_sigma": sigma, "gain_e_per_adu": 1}
        window, _ = residuals(image, truth, **options)
        fitted, normalized = residuals(image, truth, fit_psf=True, **options)
        samples.append((window, fitted, normalized))

    window, fitted, normalized = np.sqrt(np.mean(np.square(samples), axis=0))
    # Approximate per-axis photon noise including unit-pixel binning.
    # Allow 5% for read noise and estimator loss, plus four standard errors
    # of the RMS over 2 coordinates per star.
    photon_rms = math.sqrt((sigma**2 + 1 / 12) / flux)
    n_coords = 2 * len(truth) * len(samples)
    assert fitted < photon_rms * (1.05 + 4 / math.sqrt(2 * n_coords))
    assert fitted < 0.85 * window
    assert 0.88 < normalized < 1.08


@pytest.mark.parametrize("binning", [1, 2])
@pytest.mark.parametrize("fit", [False, True])
def test_native_sensor_counts_on_tilted_sky(binning, fit):
    y, x = np.mgrid[:321, :319]
    star = 240 * np.exp(-((x - 146.3) ** 2 + (y - 174.7) ** 2) / 4.5)
    image = np.rint(40000 + 2 * x - y + star).astype(np.uint16)
    extractor = tetra3rs.CentroidExtractor()
    opts = {"detection_binning": binning, "fit_psf": fit}
    ref = extractor.extract(image.astype(np.float32), **opts).centroids[0]
    for frame in (image, image.astype(">u2"), np.asfortranarray(image)):
        c = extractor.extract(frame, **opts).centroids[0]
        assert (c.x, c.y, c.brightness) == (ref.x, ref.y, ref.brightness)
        np.testing.assert_array_equal(c.cov, ref.cov)
        np.testing.assert_array_equal(c.shape, ref.shape)
        assert math.hypot(c.x + 159 - 146.3, c.y + 160 - 174.7) < 0.01
