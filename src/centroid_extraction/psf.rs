//! Optional fixed-width, pixel-integrated Gaussian fit to one isolated star.
//! Coordinates are in raw pixels with integer pixel centers.

use numeris::{special::erf, Matrix4, Vector4};

pub(super) struct Fit {
    pub(super) x: f64,
    pub(super) y: f64,
    pub(super) flux: f64,
    pub(super) cov: [[f64; 2]; 2],
}

// Three sigma on each side at the maximum supported width of 10 px.
const MAX_SIDE: usize = 61;

/// Unit-flux integral and its derivative with respect to the center. Adjacent
/// pixels share a boundary. The 2-D model is the product of two such integrals.
fn axis(start: usize, center: f64, sigma: f64, out: &mut [(f64, f64)]) {
    let edge = |i: usize| {
        let z = (i as f64 - 0.5 - center) / sigma;
        let integral = 0.5 * erf(z * std::f64::consts::FRAC_1_SQRT_2);
        let density = (-0.5 * z * z).exp() / (std::f64::consts::TAU.sqrt() * sigma);
        (integral, density)
    };
    let mut left = edge(start);
    for (i, tap) in out.iter_mut().enumerate() {
        let right = edge(start + i + 1);
        *tap = (right.0 - left.0, left.1 - right.1);
        left = right;
    }
}

/// Fit (flux, constant background, flux·δx, flux·δy) by linearizing the
/// integrated PSF around the current position. Freeze the noise model at the
/// windowed position and flux. The source variance in each pixel is
/// (windowed flux / gain) times its initial integrated PSF fraction.
/// Return None on inadequate support, degeneracy or loss of convergence.
pub(super) fn fit<T: super::Pixel>(
    raw: &[T],
    dims: (usize, usize),
    initial: (f64, f64, f64),
    sigma: f64,
    (noise, slope): (f64, [f32; 2]),
    gain: Option<f64>,
    weights: &mut Vec<f64>,
) -> Option<Fit> {
    let (w, h) = dims;
    let (mut x, mut y, initial_flux) = initial;
    if w.checked_mul(h)? != raw.len()
        || !(0.0..w as f64).contains(&x)
        || !(0.0..h as f64).contains(&y)
        || !(sigma > 0.0 && sigma <= 10.0)
        || !(noise.is_finite() && noise > 0.0)
        || !(initial_flux.is_finite() && initial_flux > 0.)
        || gain.is_some_and(|g| !g.is_finite() || g <= 0.0)
    {
        return None;
    }
    // Keep the support fixed through the iterations. The caller requires
    // a complete measurement window, so reject truncated windows here too.
    let radius = (3.0 * sigma).ceil().max(2.0) as usize;
    let n = 2 * radius + 1;
    let x0 = (x.round() as usize).checked_sub(radius)?;
    let y0 = (y.round() as usize).checked_sub(radius)?;
    if x0.checked_add(n)? > w || y0.checked_add(n)? > h {
        return None;
    }
    let mut xs = [(0.0, 0.0); MAX_SIDE];
    let mut ys = [(0.0, 0.0); MAX_SIDE];
    let variance = noise * noise;
    let uniform = variance.recip();
    weights.clear();
    // Normally one or two corrections. If the initial model is unreliable,
    // restart the original iterative fit with uniform first-pass weights.
    let mut retry = false;
    let mut previous_flux = 0.0;
    let mut step = 0;
    while step < 12 {
        step += 1;
        axis(x0, x, sigma, &mut xs[..n]);
        axis(y0, y, sigma, &mut ys[..n]);
        let mut normal = Matrix4::<f64>::zeros();
        let mut rhs = Vector4::<f64>::zeros();
        let mut count = 0;
        // Shift the fitted pedestal so a constant patch has exactly zero
        // right-hand side even when the detector offset is very large.
        let mut offset = None;
        if !retry && step == 1 {
            if let Some(g) = gain {
                let shot = initial_flux / g;
                weights.reserve(n * n);
                for &(py, _) in &ys[..n] {
                    for &(px, _) in &xs[..n] {
                        weights.push((variance + shot * px * py).recip());
                    }
                }
            }
        }
        let shot = gain.map_or(0.0, |g| previous_flux / g);
        let mut weight_iter = weights.iter();
        for (j, &(py, dy)) in ys[..n].iter().enumerate() {
            let start = (y0 + j) * w + x0;
            for (i, (&pixel, &(px, dx))) in raw[start..start + n].iter().zip(&xs[..n]).enumerate() {
                // Advance even for masked pixels to keep the support aligned.
                let weight = weight_iter.next().copied().unwrap_or(uniform);
                let pixel = pixel.into();
                if !pixel.is_finite() {
                    continue;
                }
                // The fitted pedestal absorbs the constant at the window origin.
                let corrected =
                    pixel as f64 - slope[0] as f64 * i as f64 - slope[1] as f64 * j as f64;
                let value = corrected - *offset.get_or_insert(corrected);
                let psf = px * py;
                let weight = if retry {
                    (variance + shot * psf).recip()
                } else {
                    weight
                };
                let basis = [psf, 1.0, dx * py, px * dy];
                for a in 0..4 {
                    let wa = weight * basis[a];
                    rhs[a] += wa * value;
                    for b in 0..=a {
                        normal[(a, b)] += wa * basis[b];
                    }
                }
                count += 1;
            }
        }
        if count <= 4 {
            return None;
        }
        for a in 0..4 {
            for b in 0..a {
                normal[(b, a)] = normal[(a, b)];
            }
        }
        let chol = normal.cholesky().ok()?;
        // Reject effectively unobserved directions, e.g. stars concentrated
        // inside one pixel or masks leaving a single row of measurements.
        let min_pivot = chol.l()[(1, 1)] * 1e-8;
        if (0..4).any(|i| chol.l()[(i, i)] <= min_pivot) {
            return None;
        }
        let beta = chol.solve(&rhs);
        let flux = beta[0];
        if !(flux > 0.0 && flux.is_finite()) {
            return None;
        }
        let (dx, dy) = (beta[2] / flux, beta[3] / flux);
        x += dx;
        y += dy;
        // This is a local refinement. Do not follow a nearby peak.
        if !x.is_finite() || !y.is_finite() || (x - initial.0).hypot(y - initial.1) > 1.5 {
            return None;
        }
        let shift2 = dx * dx + dy * dy;
        if retry {
            let converged =
                dx.abs() + dy.abs() < 1e-6 && (previous_flux - flux).abs() < 1e-6 * flux;
            previous_flux = flux;
            if !converged {
                continue;
            }
        } else if count < n * n
            || shift2 > (0.1 * sigma).powi(2)
            || (step == 2 && shift2 > (0.01 * sigma).powi(2))
        {
            // Gaps, blends and poor starting positions can invalidate
            // frozen weights. Restart from the windowed position.
            x = initial.0;
            y = initial.1;
            step = 0;
            retry = true;
            continue;
        } else if step == 1 && (sigma < 1.0 || shift2 > (0.01 * sigma).powi(2)) {
            // Relinearize narrow profiles to remove pixel-phase bias.
            continue;
        }
        // Invert the full matrix to marginalize flux and pedestal.
        let inv = chol.inverse();
        let variance = |i, j| inv[(i, j)] / (flux * flux);
        let (xx, xy, yy) = (variance(2, 2), variance(2, 3), variance(3, 3));
        if !(xx > 0.0 && yy > 0.0 && xx * yy > xy * xy && (xx + yy).is_finite()) {
            return None;
        }
        return Some(Fit {
            x,
            y,
            flux,
            cov: [[xx, xy], [xy, yy]],
        });
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    // Independent numerical quadrature for synthetic pixel values.
    fn frame(x: f64, y: f64, sigma: f64) -> Vec<f32> {
        let frac = |i: usize, center: f64| {
            (0..256)
                .map(|k| {
                    let z = (i as f64 - center - 0.5 + (k as f64 + 0.5) / 256.) / sigma;
                    (-0.5 * z * z).exp()
                })
                .sum::<f64>()
                / (256. * std::f64::consts::TAU.sqrt() * sigma)
        };
        (0..17 * 17)
            .map(|i| (125. + 30000. * frac(i % 17, x) * frac(i / 17, y)) as f32)
            .collect()
    }

    #[test]
    fn recovers_undersampled_star_through_missing_pixels() {
        let mut raw = frame(8.23, 7.64, 0.7);
        raw[8 * 17 + 9] = f32::NAN;
        raw[7 * 17 + 7] = f32::INFINITY;
        let f = fit(
            &raw,
            (17, 17),
            (8., 8., 30000.),
            0.7,
            (5., [0.; 2]),
            None,
            &mut vec![],
        )
        .unwrap();
        assert!((f.x - 8.23).hypot(f.y - 7.64) < 1e-5);
        assert!((f.flux - 30000.).abs() < 0.1);
        assert_eq!(f.cov[0][1], f.cov[1][0]);
        assert!(f.cov[0][1].abs() > 1e-10);
    }

    #[test]
    fn covariance_tracks_read_and_source_noise() {
        let raw = frame(8., 8., 1.5);
        let run = |noise, gain| {
            fit(
                &raw,
                (17, 17),
                (8., 8., 30000.),
                1.5,
                (noise, [0.; 2]),
                gain,
                &mut vec![],
            )
            .unwrap()
        };
        let read = run(5., None);
        let shot = run(5., Some(1.));
        for i in 0..2 {
            assert!((run(10., None).cov[i][i] / read.cov[i][i] - 4.).abs() < 1e-8);
            assert!(shot.cov[i][i] > read.cov[i][i]);
        }
    }

    #[test]
    fn frozen_weights_follow_the_seed_and_do_not_leak_between_stars() {
        let raw = frame(8.23, 7.64, 0.7);
        let mut weights = Vec::new();
        let seed = (8.20, 7.66, 30000.);
        let f = fit(
            &raw,
            (17, 17),
            seed,
            0.7,
            (5., [0.; 2]),
            Some(2.),
            &mut weights,
        )
        .unwrap();
        assert!((f.x - 8.23).hypot(f.y - 7.64) < 1e-5);
        // Independent quadrature at the initial position, before either update.
        let model = frame(seed.0, seed.1, 0.7);
        let center = (model[8 * 17 + 8] as f64 - 125.) / 2.;
        assert_eq!(weights.len(), 49);
        assert!((weights[24] * (25. + center) - 1.).abs() < 1e-5);
        let unweighted = fit(&raw, (17, 17), seed, 0.7, (5., [0.; 2]), None, &mut weights).unwrap();
        assert!(weights.is_empty());
        assert!(unweighted.cov[0][0] < f.cov[0][0]);
    }

    #[test]
    fn large_correction_restarts_with_uniform_weights() {
        let raw = frame(8.34, 7.64, 0.7);
        let run = |flux| {
            fit(
                &raw,
                (17, 17),
                (8., 8., flux),
                0.7,
                (5., [0.; 2]),
                Some(1.),
                &mut vec![],
            )
            .unwrap()
        };
        let a = run(30000.);
        let b = run(15000.);
        assert!((a.x - 8.34).hypot(a.y - 7.64) < 1e-5);
        assert_eq!((a.x, a.y, a.flux, a.cov), (b.x, b.y, b.flux, b.cov));
    }

    #[test]
    fn rejects_bad_support_and_distant_peaks() {
        let raw = frame(10.5, 8., 1.5);
        let run = |p: &[f32], (x, y)| {
            fit(
                p,
                (17, 17),
                (x, y, 30000.),
                1.5,
                (5., [0.; 2]),
                None,
                &mut vec![],
            )
        };
        assert!(run(&raw, (1., 8.)).is_none());
        assert!(run(&raw, (8., 8.)).is_none());
        assert!(run(&raw[..20], (8., 8.)).is_none());
        assert!(run(&[f32::NAN; 289], (8., 8.)).is_none());
        assert!(run(&[100.; 289], (8., 8.)).is_none());
        let mut row = vec![f32::NAN; 289];
        row[136..153].copy_from_slice(&raw[136..153]);
        assert!(run(&row, (8., 8.)).is_none());
    }
}
