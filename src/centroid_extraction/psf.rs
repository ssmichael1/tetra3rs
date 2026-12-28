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
/// integrated PSF around the current position. Use the preceding flux for
/// shot-noise weights, avoiding a bias toward pixels fluctuating downward.
/// Return None on inadequate support, degeneracy or loss of convergence.
pub(super) fn fit(
    raw: &[f32],
    dims: (usize, usize),
    initial: (f64, f64),
    sigma: f64,
    noise: f64,
    gain: Option<f64>,
) -> Option<Fit> {
    let (w, h) = dims;
    let (mut x, mut y) = initial;
    if w.checked_mul(h)? != raw.len()
        || !(0.0..w as f64).contains(&x)
        || !(0.0..h as f64).contains(&y)
        || !(sigma > 0.0 && sigma <= 10.0)
        || !(noise.is_finite() && noise > 0.0)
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
    let mut flux = 0.0_f64;
    for _ in 0..12 {
        axis(x0, x, sigma, &mut xs[..n]);
        axis(y0, y, sigma, &mut ys[..n]);
        let mut normal = Matrix4::<f64>::zeros();
        let mut rhs = Vector4::<f64>::zeros();
        let mut count = 0;
        // Shift the fitted pedestal so a constant patch has exactly zero
        // right-hand side even when the detector offset is very large.
        let mut offset = None;
        let shot = gain.map_or(0.0, |g| flux / g);
        for (j, &(py, dy)) in ys[..n].iter().enumerate() {
            let start = (y0 + j) * w + x0;
            for (&pixel, &(px, dx)) in raw[start..start + n].iter().zip(&xs[..n]) {
                if !pixel.is_finite() {
                    continue;
                }
                let value = pixel as f64 - *offset.get_or_insert(pixel as f64);
                let psf = px * py;
                let basis = [psf, 1.0, dx * py, px * dy];
                let weight = 1.0 / (noise * noise + shot * psf);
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
        let old_flux = flux;
        flux = beta[0];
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
        if dx.abs() + dy.abs() < 1e-6 && (old_flux - flux).abs() < 1e-6 * flux {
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
        let f = fit(&raw, (17, 17), (8., 8.), 0.7, 5., None).unwrap();
        assert!((f.x - 8.23).hypot(f.y - 7.64) < 1e-5);
        assert!((f.flux - 30000.).abs() < 0.1);
        assert_eq!(f.cov[0][1], f.cov[1][0]);
        assert!(f.cov[0][1].abs() > 1e-10);
    }

    #[test]
    fn covariance_tracks_read_and_source_noise() {
        let raw = frame(8., 8., 1.5);
        let run = |noise, gain| fit(&raw, (17, 17), (8., 8.), 1.5, noise, gain).unwrap();
        let read = run(5., None);
        let shot = run(5., Some(1.));
        for i in 0..2 {
            assert!((run(10., None).cov[i][i] / read.cov[i][i] - 4.).abs() < 1e-8);
            assert!(shot.cov[i][i] > read.cov[i][i]);
        }
    }

    #[test]
    fn rejects_bad_support_and_distant_peaks() {
        let raw = frame(10.5, 8., 1.5);
        let run = |p: &[f32], xy| fit(p, (17, 17), xy, 1.5, 5., None);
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
