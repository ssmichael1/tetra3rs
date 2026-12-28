"""Position uncertainty and subpixel bias on isolated, pixel-integrated stars."""

import math

import numpy as np
import pytest

import tetra3rs


def scene(sigma, flux, *, poisson=False, side=12):
    rng = np.random.default_rng(605)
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


@pytest.mark.parametrize("sigma, limit", [(0.65, 0.0041), (1.5, 0.0095)])
def test_fast_fit_retains_precision_and_noise_scale(sigma, limit):
    image, truth = scene(sigma, 30000, poisson=True, side=20)
    rms, normalized = residuals(
        image, truth, psf_sigma=sigma, gain_e_per_adu=1, fit_psf=True
    )
    # The narrow PSF uses a wider measurement window. Treating its
    # windowed flux as a matched estimate overstates the shot noise.
    assert rms < limit
    assert 0.88 < normalized < 1.08
