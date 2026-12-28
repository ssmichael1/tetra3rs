//! Gaussian-windowed centroid: the position, flux and shape of one star,
//! measured on the raw pixels.
//!
//! The estimate is the fixed point of
//!
//! ```text
//! x ← x + g · Σ wᵢ dᵢ (xᵢ − x) / Σ wᵢ dᵢ ,   wᵢ = exp(−|rᵢ − r|² / 2σw²)
//! ```
//!
//! over the background-subtracted pixels `dᵢ` — the position where the
//! image's correlation with a Gaussian of width `σw` is stationary, i.e.
//! the maximum of the matched filter evaluated in the continuum rather than
//! on the pixel grid. For a Gaussian PSF of that width under uniform
//! (background-limited) noise this is the maximum-likelihood position, and
//! unlike a center of mass over a thresholded footprint it has no footprint:
//! the window is the same for a faint star and a bright one, and a constant
//! background error cancels by symmetry.

/// Variance of a unit pixel's box profile along one axis.
const PIXEL_VARIANCE: f64 = 1.0 / 12.0;

/// Largest window side in pixels (`psf_sigma ≤ 10` → radius ≤ 31).
const WIN_MAX: usize = 64;

/// Gaussian measurement window: its radius and the integer-offset weight
/// table `exp(−j²/2σ²)`, `j = −r..=r`.
#[derive(Clone)]
pub(super) struct Window {
    /// σw².
    pub sigma2: f64,
    /// Radius in pixels; the window is `(2r + 1)²`.
    pub r: isize,
    table: [f32; WIN_MAX],
}

impl Window {
    /// A window of width `sigma` pixels (floored at 0.5 — below that the
    /// weights fall off faster than the pixel grid can sample), truncated
    /// at 3σ.
    pub(super) fn new(sigma: f32) -> Self {
        let sigma = (sigma as f64).max(0.5);
        let r = ((3.0 * sigma).ceil() as isize).clamp(2, WIN_MAX as isize / 2 - 1);
        let mut table = [0.0_f32; WIN_MAX];
        for j in -r..=r {
            table[(j + r) as usize] = (-((j * j) as f64) / (2.0 * sigma * sigma)).exp() as f32;
        }
        Self {
            sigma2: sigma * sigma,
            r,
            table,
        }
    }

    /// Effective additional per-pixel variance for each axis. With source
    /// signal A*w, the centroid noise sum Σ w² dx² picks up a term
    /// A/gain * Σ w³ dx². Both sums separate into two short 1-D sums.
    pub(super) fn shot_noise(&self, m: &Measurement, gain: f64) -> (f64, f64) {
        let sums = |center: f64| {
            let shift = center - center.round();
            let mut weights = [0.0; WIN_MAX];
            self.weights(shift, &mut weights);
            let (mut s, mut s2, mut s3, mut d2, mut d3) = (0., 0., 0., 0., 0.);
            for j in -self.r..=self.r {
                let w = weights[(j + self.r) as usize] as f64;
                let d = j as f64 - shift;
                s += w;
                s2 += w * w;
                s3 += w * w * w;
                d2 += w * w * d * d;
                d3 += w * w * w * d * d;
            }
            (s, s3 / s2, d3 / d2)
        };
        let (sx, rx, dx) = sums(m.x);
        let (sy, ry, dy) = sums(m.y);
        let peak_variance = m.flux / (sx * sy * gain);
        (peak_variance * dx * ry, peak_variance * dy * rx)
    }

    /// Weights `exp(−(j − f)²/2σ²)` for the integer offsets `j = −r..=r`
    /// from the window's center pixel and a sub-pixel shift `f`, into
    /// `out[..2r + 1]`. `(j − f)² = j² − 2jf + f²`, so each weight is the
    /// table entry times `qʲ·exp(−f²/2σ²)` with `q = exp(f/σ²)`: two `exp`
    /// calls and a running product instead of one `exp` per tap.
    #[inline]
    fn weights(&self, f: f64, out: &mut [f32; WIN_MAX]) {
        let r = self.r as usize;
        let c = (-f * f / (2.0 * self.sigma2)).exp();
        let q = (f / self.sigma2).exp();
        let qi = 1.0 / q;
        let (mut up, mut down) = (c, c);
        out[r] = c as f32 * self.table[r];
        for j in 1..=r {
            up *= q;
            down *= qi;
            out[r + j] = up as f32 * self.table[r + j];
            out[r - j] = down as f32 * self.table[r - j];
        }
    }
}

/// One windowed measurement.
#[derive(Clone, Copy, Debug)]
pub(super) struct Measurement {
    /// Position in raw pixel coordinates (pixel centers at integers).
    pub x: f64,
    pub y: f64,
    /// PSF-weighted flux: the total flux of a Gaussian of the window's
    /// width fitted to the pixels.
    pub flux: f64,
    /// Variance of `flux`, and of the position along x and y, **per unit
    /// of raw-pixel noise variance** (multiply by σ² of the pixel noise).
    pub flux_var: f64,
    pub var_x: f64,
    pub var_y: f64,
    /// Windowed central second moments `[xx, yy, xy]`, px².
    pub moments: [f64; 3],
    /// Gaussian amplitude and constant pedestal of a two-parameter fit over
    /// the window (the zero-sum matched filter), and the amplitude's
    /// variance per unit pixel-noise variance.
    pub amp: f64,
    pub pedestal: f64,
    pub amp_var: f64,
    /// Whether the iteration settled (step below 2·10⁻³ px).
    pub converged: bool,
    /// Whether a hot pixel inside the window was replaced (see
    /// [`HotPixelTest`]).
    pub repaired: bool,
}

impl Measurement {
    /// Mean windowed variance per axis — `σw²/2` for a PSF matching the
    /// window, near zero for a single hot pixel, approaching `σw²` for an
    /// object much broader than the window.
    #[inline]
    pub(super) fn mean_var(&self) -> f64 {
        0.5 * (self.moments[0] + self.moments[1])
    }
}

/// Test for a single hot pixel among the pixels of a measurement window.
///
/// A star cannot put much more light in one pixel than in the pixels
/// beside it: for a Gaussian PSF of width σ centered on a pixel — the
/// sharpest case — the ratio to each of the four edge neighbours is
/// `exp(1 / 2(σ² + 1/12))`, the 1/12 being the pixel's own width. A pixel
/// above the mean of its four neighbours by more than that ratio, plus a
/// noise allowance, is not starlight. Left in, it would drag the centroid
/// of a star a few pixels away toward itself, or capture the window
/// outright; so the measurement reads it as the mean of its neighbours
/// instead.
///
/// The ratio is taken for a PSF a quarter as wide as the window — well
/// under the 0.4 of the width gate on whole detections, because the cores
/// of real PSFs are much sharper than a Gaussian of the same overall
/// width: stars of σ ≈ 1 px on a real sensor show ratios of 2–5 where the
/// Gaussian gives 1.7, and a test at the Gaussian value would cut the
/// peaks off real stars.
#[derive(Clone, Copy)]
pub(super) struct HotPixelTest {
    /// Largest star-like ratio of a pixel to the mean of its neighbours.
    ratio: f32,
    /// Noise allowance, per unit of raw-pixel noise σ.
    noise: f32,
}

impl HotPixelTest {
    /// The test for a measurement window of variance `sigma2`.
    pub(super) fn new(sigma2: f64) -> Self {
        let sharpest2 = sigma2 / 16.0 + PIXEL_VARIANCE;
        let ratio = (0.5 / sharpest2).exp() as f32;
        // Noise σ of `pixel − ratio · mean(4 neighbours)`, times 3.
        let noise = 3.0 * (1.0 + ratio * ratio / 4.0).sqrt();
        Self { ratio, noise }
    }

    /// True when the background-subtracted peak is too sharp for a star.
    pub(super) fn is_hot(self, peak: f32, around: f32, sigma: f32) -> bool {
        peak > self.ratio * around.max(0.0) + self.noise * sigma
    }
}

/// Iterative Gaussian-windowed centroid of `raw − bg` (a `w × h` row-major
/// image), started at `(x0, y0)`.
///
/// Returns `None` when the window does not fit inside the frame (a
/// truncated window biases the estimate toward the interior), the weighted
/// flux is not positive, or the estimate drifts more than `max_drift`
/// pixels from its start along either axis (the start was not a peak of its
/// own). Non-finite pixels invalidate the core (2.75 window σ) and count as
/// background in the wings. With `hot` — the test and
/// the raw-pixel noise σ — hot pixels in the window are replaced by the
/// mean of their neighbours.
pub(super) fn measure<T: super::Pixel>(
    raw: &[T],
    (w, h): (usize, usize),
    sky: impl Into<super::background::Sky>,
    (x0, y0): (f64, f64),
    win: &Window,
    max_drift: f64,
    hot: Option<(HotPixelTest, f32)>,
) -> Option<Measurement> {
    let sky = sky.into();
    let bg = sky.level;
    let [dx, dy] = sky.slope;
    const MAX_ITER: usize = 10;
    let (mut x, mut y) = (x0, y0);
    let r = win.r;
    let n1 = (2 * r + 1) as usize;
    let mut wx = [0.0_f32; WIN_MAX];
    let mut wy = [0.0_f32; WIN_MAX];
    // The hot-pixel test depends on raw pixels and fixed local statistics,
    // never on the subpixel weights. Remember one clean window by its origin.
    // Rare contaminated windows repeat the original row-ordered repairs.
    let mut clean_origin = None;
    for iter in 0..MAX_ITER {
        let (xc, yc) = (x.round(), y.round());
        let (c0, r0) = (xc as isize - r, yc as isize - r);
        if c0 < 0 || r0 < 0 || c0 + n1 as isize > w as isize || r0 + n1 as isize > h as isize {
            return None;
        }
        let (c0, r0) = (c0 as usize, r0 as usize);
        let check_hot = if clean_origin == Some((c0, r0)) {
            None
        } else {
            hot
        };
        let (fx, fy) = (x - xc, y - yc);
        win.weights(fx, &mut wx);
        win.weights(fy, &mut wy);

        // Accumulate down the columns first: every row updates four
        // per-column sums element-wise (no reduction inside the loop, so it
        // vectorizes), and the x weights are applied once at the end.
        // `i`/`j` are offsets from the window's first row/column, so the
        // moments are about that corner.
        let mut c0s = [0.0_f32; WIN_MAX]; // Σ wy·d
        let mut c1s = [0.0_f32; WIN_MAX]; // Σ wy·i·d
        let mut c2s = [0.0_f32; WIN_MAX]; // Σ wy·i²·d
        let mut cds = [0.0_f32; WIN_MAX]; // Σ d
        let mut repaired = false;
        let mut all_finite = true;
        for i in 0..n1 {
            let row = &raw[(r0 + i) * w + c0..(r0 + i) * w + c0 + n1];
            let (wy0, yi) = (wy[i], i as f32);
            let (wy1, wy2) = (wy0 * yi, wy0 * yi * yi);
            // Keep the plane anchored to the original peak as the window
            // moves. Evaluate the sky in the same precision as the pixels
            // so sub-ulp variations on a flat frame do not shift stars.
            let base = bg + dy * ((r0 + i) as f64 - y0) as f32 + dx * (c0 as f64 - x0) as f32;
            let sky_at = |j: usize| base + dx * j as f32;
            for (j, &p) in row.iter().enumerate() {
                let p = p.into();
                all_finite &= p.is_finite();
                let d = if p.is_finite() { p - sky_at(j) } else { 0.0 };
                cds[j] += d;
                c0s[j] += wy0 * d;
                c1s[j] += wy1 * d;
                c2s[j] += wy2 * d;
            }
            // Hot pixels (rare): swap each one's contribution for that of
            // its neighbours' mean.
            let Some((test, sigma)) = check_hot else {
                continue;
            };
            let allowance = test.noise * sigma;
            // (`f32::max` skips NaN.)
            if row
                .iter()
                .copied()
                .map(Into::into)
                .fold(f32::NEG_INFINITY, f32::max)
                - base.min(sky_at(n1 - 1))
                <= allowance
            {
                continue;
            }
            for (j, &p) in row.iter().enumerate() {
                let p = p.into();
                let d = p - sky_at(j);
                if d.is_finite() && d > allowance {
                    let around = neighbour_mean(raw, (w, h), c0 + j, r0 + i) - sky_at(j);
                    if test.is_hot(d, around, sigma) {
                        let delta = around - d;
                        cds[j] += delta;
                        c0s[j] += wy0 * delta;
                        c1s[j] += wy1 * delta;
                        c2s[j] += wy2 * delta;
                        repaired = true;
                    }
                }
            }
        }
        if !repaired {
            clean_origin = Some((c0, r0));
        }
        let (mut s0, mut sx, mut sy, mut sxx, mut syy, mut sxy, mut sd) = (
            0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64,
        );
        for j in 0..n1 {
            let (wj, xj) = (wx[j] as f64, j as f64);
            let (a0, a1, a2) = (wj * c0s[j] as f64, wj * c1s[j] as f64, wj * c2s[j] as f64);
            sd += cds[j] as f64;
            s0 += a0;
            sx += a0 * xj;
            sxx += a0 * xj * xj;
            sy += a1;
            sxy += a1 * xj;
            syy += a2;
        }
        if s0 <= 0.0 || !s0.is_finite() {
            return None;
        }
        // Windowed mean relative to the current estimate, which sits at
        // offset (r + f) from the window corner.
        let (ox, oy) = (r as f64 + fx, r as f64 + fy);
        let (ax, ay) = (sx / s0, sy / s0);
        let (mx, my) = (ax - ox, ay - oy);
        let moments = [sxx / s0 - ax * ax, syy / s0 - ay * ay, sxy / s0 - ax * ay];
        // For a Gaussian object of variance σo² under a window σw², the
        // windowed mean offset is (true offset)·σw²/(σw² + σo²) and the
        // windowed variance is m = σo²σw²/(σo² + σw²), so the exact step is
        // the mean offset times 1/(1 − m/σw²): 2 for a matched PSF, 1 for a
        // hot pixel. Clamped to [1, 3].
        let m = (0.5 * (moments[0] + moments[1])).clamp(0.0, 2.0 / 3.0 * win.sigma2);
        let gain = 1.0 / (1.0 - m / win.sigma2);
        let (stx, sty) = (gain * mx, gain * my);
        let converged = stx * stx + sty * sty < 4e-6;
        if converged || iter + 1 == MAX_ITER {
            // Missing core flux biases the centroid. Check around the fitted
            // position, since the starting peak can be a full pixel away.
            // For a matched Gaussian the weighted signal at 2.75σ is
            // exp(-2.75²) ≈ 0.00052 of peak, so tolerate gaps farther out.
            if !all_finite {
                for i in r0..r0 + n1 {
                    for j in c0..c0 + n1 {
                        if !raw[i * w + j].into().is_finite() {
                            let dx = j as f64 - (x + stx);
                            let dy = i as f64 - (y + sty);
                            if dx * dx + dy * dy <= 2.75 * 2.75 * win.sigma2 {
                                return None;
                            }
                        }
                    }
                }
            }
            // Sums of the (separable) weights and of the noise terms.
            let sums = |v: &[f32; WIN_MAX], o: f64| {
                let (mut s1, mut s2, mut s2d) = (0.0_f64, 0.0_f64, 0.0_f64);
                for (j, &a) in v[..n1].iter().enumerate() {
                    let a = a as f64;
                    let d = j as f64 - o;
                    s1 += a;
                    s2 += a * a;
                    s2d += a * a * d * d;
                }
                (s1, s2, s2d)
            };
            let (swx, swx2, swx2d) = sums(&wx, ox);
            let (swy, swy2, swy2d) = sums(&wy, oy);
            let (sw, sw2) = (swx * swy, swx2 * swy2);
            let n = (n1 * n1) as f64;
            let wbar = sw / n;
            let denom = (sw2 - n * wbar * wbar).max(1e-12);
            let amp = (s0 - wbar * sd) / denom;
            let g2 = gain * gain / (s0 * s0);
            return Some(Measurement {
                x: x + stx,
                y: y + sty,
                flux: s0 * sw / sw2,
                flux_var: sw * sw / sw2,
                var_x: g2 * swx2d * swy2,
                var_y: g2 * swy2d * swx2,
                moments,
                amp,
                pedestal: (sd - amp * sw) / n,
                amp_var: 1.0 / denom,
                converged,
                repaired,
            });
        }
        x += stx;
        y += sty;
        if (x - x0).abs() > max_drift || (y - y0).abs() > max_drift {
            return None;
        }
    }
    None
}

/// Mean of the finite pixels edge-adjacent to `(x, y)`; NaN (never above
/// any threshold) when there is none.
pub(super) fn neighbour_mean<T: super::Pixel>(
    raw: &[T],
    (w, h): (usize, usize),
    x: usize,
    y: usize,
) -> f32 {
    let (mut sum, mut n) = (0.0_f32, 0u32);
    let mut add = |p: T| {
        let p = p.into();
        if p.is_finite() {
            sum += p;
            n += 1;
        }
    };
    if x > 0 {
        add(raw[y * w + x - 1]);
    }
    if x + 1 < w {
        add(raw[y * w + x + 1]);
    }
    if y > 0 {
        add(raw[(y - 1) * w + x]);
    }
    if y + 1 < h {
        add(raw[(y + 1) * w + x]);
    }
    sum / n as f32
}

/// Undo the window's rounding of a measured shape.
///
/// A Gaussian object with covariance `C` seen through a Gaussian window of
/// variance `σw²` measures `(C⁻¹ + I/σw²)⁻¹`, so each eigenvalue `λ` of the
/// windowed moments maps back to `λ / (1 − λ/σw²)`. Returns the unwindowed
/// moments `[xx, yy, xy]` and the elongation `√(λ_max/λ_min)`.
///
/// The result is clamped on both sides. Nothing imaged through square
/// pixels is narrower than a pixel's own variance, 1/12 px², so each
/// eigenvalue is floored there: a hot pixel comes out round rather than
/// with an elongation made of noise, while a one-pixel-wide streak is still
/// long. And `1 − λ/σw² ≥ 0.05`, so an over-broad measurement gives a large
/// finite shape rather than a negative one.
pub(super) fn unwindowed_shape(moments: [f64; 3], sigma2: f64) -> ([f64; 3], f64) {
    let [vxx, vyy, vxy] = moments;
    let tr = vxx + vyy;
    let det = vxx * vyy - vxy * vxy;
    let disc = (tr * tr - 4.0 * det).max(0.0).sqrt();
    let unwin = |l: f64| {
        let l = l.max(0.0);
        (l / (1.0 - l / sigma2).max(0.05)).max(PIXEL_VARIANCE)
    };
    let (l1, l2) = (unwin(0.5 * (tr + disc)), unwin(0.5 * (tr - disc)));
    // Principal axis of the windowed moments (unchanged by the mapping).
    let theta = 0.5 * (2.0 * vxy).atan2(vxx - vyy);
    let (sn, cs) = theta.sin_cos();
    let shape = [
        l1 * cs * cs + l2 * sn * sn,
        l1 * sn * sn + l2 * cs * cs,
        (l1 - l2) * sn * cs,
    ];
    (shape, (l1 / l2).sqrt())
}

/// Elongation `√(λ_max/λ_min)` of plain second moments `[xx, yy, xy]`;
/// `λ_min` is floored so a degenerate (one-pixel-wide) streak comes out
/// very elongated rather than dividing by zero.
pub(super) fn elongation(moments: [f64; 3]) -> f64 {
    let [cxx, cyy, cxy] = moments;
    let tr = cxx + cyy;
    let det = cxx * cyy - cxy * cxy;
    let disc = (tr * tr - 4.0 * det).max(0.0).sqrt();
    ((tr + disc) / (tr - disc).max(1e-12)).sqrt()
}

#[test]
fn hot_pixel_check_follows_integer_window_moves() {
    let win = Window::new(1.5);
    let hot = Some((HotPixelTest::new(win.sigma2), 1.0));
    let star: Vec<f32> = (0..32 * 32)
        .map(|i| {
            let dx = (i % 32) as f64 - 16.2;
            let dy = (i / 32) as f64 - 16.2;
            (1000.0 * (-(dx * dx + dy * dy) / (2.0 * win.sigma2)).exp()) as f32
        })
        .collect();
    for (stride, start) in [(1, (15.0, 16.0)), (32, (16.0, 15.0))] {
        for (offset, expected) in [(5, true), (-6, false)] {
            // Moving from 15 to 16 adds row or column 21 and drops 10.
            let mut pixels = star.clone();
            pixels[(16 * 32 + 16 + offset * stride) as usize] = 65535.0;
            let m = measure(&pixels, (32, 32), 0.0, start, &win, 3.0, hot).unwrap();
            assert!(m.converged);
            assert_eq!(m.repaired, expected);
            assert!((m.x - 16.2).hypot(m.y - 16.2) < 0.01);
        }
    }
}
