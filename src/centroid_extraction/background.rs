//! Coarse block statistics of the detection image: a block-median level
//! grid, bilinearly interpolated, and a per-block noise σ.

use super::{median_f32, midpoint_f32, par};
use crate::prelude::*;

/// Tangent plane of the interpolated sky at the detection peak.
/// Slopes are in counts per raw pixel, including for binned detection.
#[derive(Clone, Copy)]
pub(super) struct Sky {
    pub level: f32,
    pub slope: [f32; 2],
}

#[cfg(test)]
impl From<f32> for Sky {
    fn from(level: f32) -> Self {
        Self {
            level,
            slope: [0.; 2],
        }
    }
}

/// A coarse grid of per-block values with bilinear interpolation between
/// block centers.
///
/// The image is divided into `block × block` tiles. Interpolation
/// **linearly extrapolates** beyond the outermost centers — clamping would
/// leave any gradient un-modeled across the outer `block/2` border band,
/// which lights up as border false positives at tight thresholds.
pub(super) struct BlockGrid {
    pub grid: Vec<f32>,
    pub nx: usize,
    pub ny: usize,
    pub block: usize,
    /// Row-independent half of the interpolation for every image column.
    cols: ColPlan,
}

/// Per-column interpolation parameters of a [`BlockGrid`] for a `w`-wide
/// image — the row-independent half of the bilinear blend, computed once
/// and grouped into segments of constant `(bx0, bx1)`, so blending a whole
/// row is a straight multiply-add loop with no per-pixel divide / floor /
/// clamp. The single-pixel accessors read the same per-column entries, so
/// every way of evaluating the surface shares one set of weights.
struct ColPlan {
    /// Column blend weight `fx` and its complement `1 - fx`.
    fx: Vec<f32>,
    omfx: Vec<f32>,
    /// The two grid columns each image column blends.
    bx0: Vec<u32>,
    bx1: Vec<u32>,
    /// `(c_start, c_end_exclusive, bx0, bx1)` — maximal column ranges that
    /// share the same pair of grid columns.
    segs: Vec<(usize, usize, usize, usize)>,
}

impl ColPlan {
    fn new(nx: usize, block: usize, w: usize) -> Self {
        let mut plan = Self {
            fx: Vec::with_capacity(w),
            omfx: Vec::with_capacity(w),
            bx0: Vec::with_capacity(w),
            bx1: Vec::with_capacity(w),
            segs: Vec::new(),
        };
        for c in 0..w {
            let (bx0, bx1, f) = axis_params(nx, block, c);
            plan.fx.push(f);
            plan.omfx.push(1.0 - f);
            plan.bx0.push(bx0 as u32);
            plan.bx1.push(bx1 as u32);
            match plan.segs.last_mut() {
                Some(seg) if seg.2 == bx0 && seg.3 == bx1 => seg.1 = c + 1,
                _ => plan.segs.push((c, c + 1, bx0, bx1)),
            }
        }
        plan
    }
}

/// Interpolation parameters along one axis for pixel index `i`: the two
/// grid cells to blend and the (unclamped — extrapolating) blend weight.
#[inline]
fn axis_params(n: usize, block: usize, i: usize) -> (usize, usize, f32) {
    if n == 1 {
        return (0, 0, 0.0);
    }
    let bf = (i as f32 - block as f32 / 2.0) / block as f32;
    let b0 = (bf.floor() as isize).clamp(0, n as isize - 2) as usize;
    (b0, b0 + 1, bf - b0 as f32)
}

/// Give every block without data the mean of its already-filled
/// 8-neighbours, growing outward from the blocks that have data until the
/// grid is full (each pass reads only the previous pass's state, so the
/// result does not depend on visiting order). A grid with no data at all is
/// left as it is.
fn fill_empty_blocks(grid: &mut [f32], mut has_data: Vec<bool>, nx: usize, ny: usize) {
    if has_data.iter().all(|&d| d) || !has_data.iter().any(|&d| d) {
        return;
    }
    loop {
        let mut filled: Vec<(usize, f32)> = Vec::new();
        for by in 0..ny {
            for bx in 0..nx {
                if has_data[by * nx + bx] {
                    continue;
                }
                let (mut sum, mut n) = (0.0_f64, 0u32);
                for y in by.saturating_sub(1)..(by + 2).min(ny) {
                    for x in bx.saturating_sub(1)..(bx + 2).min(nx) {
                        if has_data[y * nx + x] {
                            sum += grid[y * nx + x] as f64;
                            n += 1;
                        }
                    }
                }
                if n > 0 {
                    filled.push((by * nx + bx, (sum / n as f64) as f32));
                }
            }
        }
        if filled.is_empty() {
            return;
        }
        for (i, v) in filled {
            grid[i] = v;
            has_data[i] = true;
        }
    }
}

/// Visit the block subsample lattice of block row `by`: `f(bx, y, x)` for
/// every sampled pixel, rows top to bottom, columns left to right.
///
/// The lattice is phase-staggered (row `k` of a block starts at column
/// offset `k mod stride`): every column-residue class is sampled equally,
/// so column-periodic structure — CMOS fixed-pattern noise, Bayer residue —
/// does not alias.
#[inline]
fn for_each_sample(
    (w, h): (usize, usize),
    block: usize,
    stride: usize,
    by: usize,
    mut f: impl FnMut(usize, usize, usize),
) {
    let (y0, y1) = (by * block, ((by + 1) * block).min(h));
    let mut phase = 0usize;
    let mut y = y0;
    while y < y1 {
        let mut x = phase;
        while x < w {
            f(x / block, y, x);
            x += stride;
        }
        phase = (phase + 1) % stride;
        y += stride;
    }
}

/// The raw frame behind a detection image: `pixels` is `width` wide and
/// detection pixel `(x, y)` covers the `bin × bin` raw pixels at
/// `(x·bin, y·bin)`.
#[derive(Clone, Copy)]
pub(super) struct RawFrame<'a, T> {
    pub pixels: &'a [T],
    pub width: usize,
    pub bin: usize,
    /// White-noise σ of the detection image per unit raw-pixel σ.
    pub noise_gain: f32,
    /// The level the frame may be clipped at (see [`black_level`]).
    pub black_level: f32,
}

/// A block is black-clipped when at least one in this many of its raw
/// samples sits on the frame's black level: a clip about 1.5σ below the
/// block's background, where the effect on the threshold starts.
const CLIP_TIE_DIVISOR: usize = 16;

/// Inverse of the standard normal CDF (Acklam's rational approximation,
/// relative error below 1.2e-9) for `0 < p < 1`.
fn inv_norm_cdf(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.38357751867269e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];
    let tail = |q: f64| {
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };
    if p < 0.02425 {
        tail((-2.0 * p.ln()).sqrt())
    } else if p > 1.0 - 0.02425 {
        -tail((-2.0 * (1.0 - p).ln()).sqrt())
    } else {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    }
}

/// Noise σ of the pixels behind a black clip, from `offsets`: raw samples
/// of the clipped blocks minus the black level (so `0` is "at the clip").
///
/// What is left above the clip is the upper part of the noise
/// distribution, and two points of its CDF give the width: the fractions
/// of all samples at or below the lower quartile and the median of the
/// samples above the clip. When those are one value (noise of a count or
/// two), the second point is the next value up, provided it is part of the
/// noise and not of the star tail — it must hold more samples than lie
/// above it. Only failing that is the pile at the clip itself used as a
/// point: on real sensors it holds more than the Gaussian tail it
/// replaces. Counting "at or below" a sample value makes
/// the points exact for integer data as well (each is the CDF at that
/// value's upper bin edge, and the half-count cancels in the difference).
/// Stars only add samples at the top, which widens the estimate — the
/// safe direction.
///
/// `None` when the samples above the clip sit on a single value: the
/// noise is then under a count and the quantization floor covers it.
pub(super) fn clipped_noise_sigma(offsets: &mut [f32]) -> Option<f32> {
    let n = offsets.len();
    let at_clip = offsets.iter().filter(|&&d| d <= 0.0).count();
    let above = n - at_clip;
    if at_clip == 0 || above == 0 {
        return None;
    }
    let (_, &mut v0, _) = offsets.select_nth_unstable_by(at_clip + above / 4, f32::total_cmp);
    let (_, &mut median, _) = offsets.select_nth_unstable_by(at_clip + above / 2, f32::total_cmp);
    let at_or_below = |v: f32| offsets.iter().filter(|&&d| d <= v).count();
    let next_up = || {
        let v = offsets
            .iter()
            .copied()
            .filter(|&d| d > v0)
            .reduce(f32::min)?;
        let (below, upto) = (at_or_below(v0), at_or_below(v));
        (upto - below > n - upto).then_some(v)
    };
    let ((v0, c0), v1) = match if median > v0 { Some(median) } else { next_up() } {
        Some(v1) => ((v0, at_or_below(v0)), v1),
        None => ((0.0, at_clip), v0),
    };
    let c1 = at_or_below(v1);
    if c1 == n {
        return None;
    }
    let z = |count: usize| inv_norm_cdf(count as f64 / n as f64);
    Some(((v1 - v0) as f64 / (z(c1) - z(c0))) as f32)
}

/// Background level and noise of an image, on a block grid.
pub(super) struct BlockStats {
    /// Block-median background level.
    pub level: BlockGrid,
    /// Per-block noise σ (median-smoothed over 3×3 blocks, floored).
    pub sigma: Vec<f32>,
    /// Median of the per-block σ.
    pub sigma_global: f32,
}

impl BlockStats {
    /// Measure `s` (a `w × h` row-major image) on `block × block` tiles.
    ///
    /// Two passes over a subsample lattice (about 64 samples per block):
    ///
    /// 1. Block medians of the sampled values give a first level grid.
    /// 2. Residuals against that grid's bilinear surface give, per block,
    ///    a level correction (their median) and the noise σ.
    ///
    /// The second pass is what makes the level accurate. A median taken
    /// over raw values is only as good as the spread of those values, and
    /// on a background gradient that spread is the gradient across the
    /// block, not the noise — far too coarse for a threshold on a smoothed
    /// image, whose σ is several times smaller than the raw frame's.
    /// Residuals against the (correctly sloped) first-pass surface have the
    /// gradient removed, so their median pins the level to ~1.25σ/√n.
    ///
    /// σ is the RMS of the residuals at or below that median: stars only
    /// push residuals up, so the lower half is the uncontaminated noise
    /// (`E[(v − m)² | v ≤ m] = σ²` for a Gaussian). It is median-smoothed
    /// over 3×3 blocks, then floored at half the global value and at
    /// `sigma_floor` (see [`quantization_step`]).
    ///
    /// **Black clipping.** Where the sensor's black level cuts the noise
    /// off from below, the background is a pile of pixels at the clip
    /// level plus the upper tail of the noise. No spread measured from
    /// that says what a threshold needs: the smoothed background has a
    /// long upper tail (noise peaks survive, the troughs that would cancel
    /// them do not), and a star lifts its pixels clear of the clip, where
    /// they carry the full noise. So with `raw` given, blocks whose raw
    /// samples pile up on the frame's black level are floored at the σ of the
    /// distribution behind the clip (see [`clipped_noise_sigma`]), scaled
    /// to the detection image.
    ///
    /// Non-finite samples are skipped; a block with none takes its
    /// neighbours' level. A `block` larger than the image is one block the
    /// size of the image (the subsample spacing follows the block size, so
    /// an oversized block would otherwise be sampled at a single pixel).
    pub(super) fn measure<T: super::Pixel>(
        s: &[f32],
        w: usize,
        h: usize,
        block: usize,
        sigma_floor: f32,
        raw: Option<RawFrame<'_, T>>,
    ) -> Self {
        let block = block.clamp(1, w.max(h));
        let nx = w.div_ceil(block);
        let ny = h.div_ceil(block);
        let stride = (block / 8).max(1);
        let cap = (block / stride + 1).pow(2);

        // ── Pass 1: block medians ──
        let rows: Vec<Vec<(f32, bool)>> = par::map_indices(ny, |by| {
            let mut vals: Vec<Vec<f32>> = (0..nx).map(|_| Vec::with_capacity(cap)).collect();
            for_each_sample((w, h), block, stride, by, |bx, y, x| {
                let v = s[y * w + x];
                if v.is_finite() {
                    vals[bx].push(v);
                }
            });
            vals.iter_mut()
                .map(|v| (midpoint_f32(v), !v.is_empty()))
                .collect()
        });
        let flat = rows.iter().flatten();
        let mut grid: Vec<f32> = flat.clone().map(|&(m, _)| m).collect();
        let has_data: Vec<bool> = flat.map(|&(_, d)| d).collect();
        fill_empty_blocks(&mut grid, has_data, nx, ny);
        let mut level = BlockGrid::new(grid, nx, ny, block, w);

        // ── Pass 2: residual median and lower-half RMS ──
        // Per block: level correction, σ, and — for a black-clipped block —
        // its raw samples as offsets from the black level.
        let rows: Vec<Vec<(f32, f32, Vec<f32>)>> = par::map_indices(ny, |by| {
            let mut vals: Vec<Vec<f32>> = (0..nx).map(|_| Vec::with_capacity(cap)).collect();
            let raw_cap = if raw.is_some() { cap } else { 0 };
            let mut raw_vals: Vec<Vec<f32>> =
                (0..nx).map(|_| Vec::with_capacity(raw_cap)).collect();
            let mut row_blend = vec![0.0_f32; nx];
            let mut y_cur = usize::MAX;
            for_each_sample((w, h), block, stride, by, |bx, y, x| {
                if y != y_cur {
                    level.blend_row(level.row_params(y), &mut row_blend);
                    y_cur = y;
                }
                let r = s[y * w + x] - level.value_in_row(&row_blend, x);
                if r.is_finite() {
                    vals[bx].push(r);
                }
                if let Some(raw) = raw {
                    let p = raw.pixels[y * raw.bin * raw.width + x * raw.bin].into();
                    if p.is_finite() {
                        raw_vals[bx].push(p);
                    }
                }
            });
            vals.iter_mut()
                .zip(raw_vals)
                .map(|(v, mut offsets)| {
                    let black = raw.map_or(0.0, |raw| raw.black_level);
                    let ties = offsets.iter().filter(|&&p| p <= black).count();
                    if ties > 0 && ties * CLIP_TIE_DIVISOR >= offsets.len() {
                        offsets.iter_mut().for_each(|p| *p = (*p - black).max(0.0));
                    } else {
                        offsets = Vec::new();
                    }
                    if v.is_empty() {
                        return (0.0, f32::NAN, offsets);
                    }
                    let med = median_f32(v);
                    let (mut sq, mut n) = (0.0_f64, 0u32);
                    for &r in v.iter() {
                        if r <= med {
                            sq += ((r - med) as f64).powi(2);
                            n += 1;
                        }
                    }
                    (med, (sq / n.max(1) as f64).sqrt() as f32, offsets)
                })
                .collect()
        });
        let flat: Vec<(f32, f32, Vec<f32>)> = rows.into_iter().flatten().collect();
        for (g, (delta, ..)) in level.grid.iter_mut().zip(&flat) {
            *g += delta;
        }

        let mut raw_sigma: Vec<f32> = flat.iter().map(|&(_, sg, _)| sg).collect();
        let mut pooled: Vec<f32> = flat.iter().flat_map(|(.., o)| o).copied().collect();
        if let (Some(raw), Some(sg)) = (raw, clipped_noise_sigma(&mut pooled)) {
            let floor = sg * raw.noise_gain;
            for (v, (.., offsets)) in raw_sigma.iter_mut().zip(&flat) {
                if !offsets.is_empty() && v.is_finite() {
                    *v = v.max(floor);
                }
            }
        }
        let raw = raw_sigma;
        let mut finite: Vec<f32> = raw.iter().copied().filter(|v| v.is_finite()).collect();
        let sigma_global = median_f32(&mut finite).max(sigma_floor);
        let mut sigma = vec![sigma_global; nx * ny];
        let mut nb = [0.0_f32; 9];
        for by in 0..ny {
            for bx in 0..nx {
                let mut m = 0;
                for yy in by.saturating_sub(1)..(by + 2).min(ny) {
                    for xx in bx.saturating_sub(1)..(bx + 2).min(nx) {
                        let v = raw[yy * nx + xx];
                        if v.is_finite() {
                            nb[m] = v;
                            m += 1;
                        }
                    }
                }
                if m > 0 {
                    sigma[by * nx + bx] = median_f32(&mut nb[..m])
                        .max(0.5 * sigma_global)
                        .max(sigma_floor);
                }
            }
        }
        Self {
            level,
            sigma,
            sigma_global,
        }
    }
}

impl BlockGrid {
    /// A grid of `nx × ny` block values for a `w`-wide image.
    pub(super) fn new(grid: Vec<f32>, nx: usize, ny: usize, block: usize, w: usize) -> Self {
        debug_assert_eq!(grid.len(), nx * ny);
        Self {
            grid,
            nx,
            ny,
            block,
            cols: ColPlan::new(nx, block, w),
        }
    }

    /// The same geometry with different block values.
    pub(super) fn with_values(&self, grid: Vec<f32>) -> Self {
        Self::new(grid, self.nx, self.ny, self.block, self.cols.fx.len())
    }

    /// Bound on the rounding error of an interpolated surface value: a few
    /// ulps of the largest block value.
    pub(super) fn rounding_margin(&self) -> f32 {
        let max_abs = self.grid.iter().fold(0.0_f32, |m, g| m.max(g.abs()));
        8.0 * f32::EPSILON * max_abs
    }

    /// Representative value: the midpoint of the block values.
    pub(super) fn midpoint(&self) -> f32 {
        midpoint_f32(&mut self.grid.clone())
    }

    /// Index of the block containing pixel `(x, y)`.
    #[inline]
    pub(super) fn block_index(&self, x: usize, y: usize) -> usize {
        (y / self.block).min(self.ny - 1) * self.nx + (x / self.block).min(self.nx - 1)
    }

    /// Row-constant part of the interpolation for image row `y`.
    #[inline]
    pub(super) fn row_params(&self, y: usize) -> (usize, usize, f32) {
        axis_params(self.ny, self.block, y)
    }

    /// Interpolated value at `(x, row)` given `row_params(row)`. `x` must
    /// be a column of the image the grid was built for.
    #[inline]
    pub(super) fn value_at(&self, x: usize, row: (usize, usize, f32)) -> f32 {
        self.sky_at(x, row, 1).level
    }

    pub(super) fn sky_at(&self, x: usize, (by0, by1, fy): (usize, usize, f32), bin: usize) -> Sky {
        let (bx0, bx1) = (self.cols.bx0[x] as usize, self.cols.bx1[x] as usize);
        let g0 = self.grid[by0 * self.nx + bx0] * (1.0 - fy) + self.grid[by1 * self.nx + bx0] * fy;
        let g1 = self.grid[by0 * self.nx + bx1] * (1.0 - fy) + self.grid[by1 * self.nx + bx1] * fy;
        let dy0 = self.grid[by1 * self.nx + bx0] - self.grid[by0 * self.nx + bx0];
        let dy1 = self.grid[by1 * self.nx + bx1] - self.grid[by0 * self.nx + bx1];
        let scale = 1.0 / (self.block * bin) as f32;
        Sky {
            level: g0 * self.cols.omfx[x] + g1 * self.cols.fx[x],
            slope: [
                (g1 - g0) * scale,
                (dy0 * self.cols.omfx[x] + dy1 * self.cols.fx[x]) * scale,
            ],
        }
    }

    /// Value at column `x` of the row blended into `row_blend` by
    /// [`Self::blend_row`] — [`Self::value_at`] with the row half hoisted.
    #[inline]
    pub(super) fn value_in_row(&self, row_blend: &[f32], x: usize) -> f32 {
        let (bx0, bx1) = (self.cols.bx0[x] as usize, self.cols.bx1[x] as usize);
        row_blend[bx0] * self.cols.omfx[x] + row_blend[bx1] * self.cols.fx[x]
    }

    /// Blend one grid row for `row_params(row)` into `out` (length `nx`).
    #[inline]
    pub(super) fn blend_row(&self, (by0, by1, fy): (usize, usize, f32), out: &mut [f32]) {
        for (bx, g) in out.iter_mut().enumerate() {
            *g = self.grid[by0 * self.nx + bx] * (1.0 - fy) + self.grid[by1 * self.nx + bx] * fy;
        }
    }

    /// Column half of the interpolation for a whole row: with `row_blend`
    /// from [`Self::blend_row`], `out[c] = value_at(c, row)` for every image
    /// column. `out.len()` must equal the image width.
    #[inline]
    pub(super) fn blend_columns(&self, row_blend: &[f32], out: &mut [f32]) {
        debug_assert_eq!(out.len(), self.cols.fx.len());
        for &(c0, c1, bx0, bx1) in &self.cols.segs {
            let (g0, g1) = (row_blend[bx0], row_blend[bx1]);
            let fx = &self.cols.fx[c0..c1];
            let omfx = &self.cols.omfx[c0..c1];
            for ((o, &f), &omf) in out[c0..c1].iter_mut().zip(fx).zip(omfx) {
                *o = g0 * omf + g1 * f;
            }
        }
    }
}

/// The black level of a frame that may be clipped at it: the lowest pixel
/// value, if a hundredth or more of the frame sits there. "Lowest" is the
/// 0.1% quantile of a sparse sample, so that a few dead pixels below the
/// clip level do not hide it. `None` for an ordinary frame, whose lowest
/// value is the thin end of the noise distribution.
fn black_level(vals: &mut [f32]) -> Option<f32> {
    if vals.is_empty() {
        return None;
    }
    let k = vals.len() / 1000;
    let level = *vals.select_nth_unstable_by(k, f32::total_cmp).1;
    let at_level = vals.iter().filter(|&&v| v <= level).count();
    (at_level * 100 >= vals.len()).then_some(level)
}

/// Estimate the quantization step and black level from the same finite pixels.
/// A fixed stride can follow a single diagonal (4097 on a 4096² frame).
/// Sample one jittered pixel per tile instead. A local, fixed xorshift32
/// sequence keeps the positions independent of frame content and threading.
pub(super) fn frame_levels<T: super::Pixel>(
    pixels: &[T],
    w: usize,
    h: usize,
) -> (f32, Option<f32>) {
    const SIDE: usize = 64;
    const BUDGET: usize = SIDE * SIDE;
    let mut vals = Vec::with_capacity(pixels.len().min(BUDGET));
    if pixels.len() <= BUDGET {
        vals.extend(
            pixels
                .iter()
                .copied()
                .map(Into::into)
                .filter(|v| v.is_finite()),
        );
    } else {
        // On narrow frames spend the unused sample budget along the long axis.
        let nx = w.min(BUDGET / h.min(SIDE));
        let ny = h.min(BUDGET / nx);
        let mut seed = 0x9e37_79b9_u32;
        let mut pick = |tile: usize, count: usize, size: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            // Width and height are u32. Widen before scaling on 32-bit hosts.
            let edge = |i: usize| i as u64 * size as u64 / count as u64;
            let lo = edge(tile);
            (lo + ((seed as u64 * (edge(tile + 1) - lo)) >> 32)) as usize
        };
        for row in 0..ny {
            for col in 0..nx {
                let x = pick(col, nx, w);
                let y = pick(row, ny, h);
                let v = pixels[y * w + x].into();
                if v.is_finite() {
                    vals.push(v);
                }
            }
        }
    }
    (quantization_step(&mut vals), black_level(&mut vals))
}

/// The quantization step of the pixel values near the background level:
/// the gap between the median of a sparse sample and the nearest distinct
/// sample value on either side (`0.0` when every sample is equal).
///
/// A signal quantized in steps of `q` carries at least `q/√12` of noise.
/// On continuous data the gap is a tiny fraction of σ and the bound it
/// gives is inert; it only matters when the samples tie heavily at the
/// median (integer frames whose noise is well under one count), where a
/// measured σ collapses to zero and the detection threshold would
/// otherwise sit on the background itself.
fn quantization_step(vals: &mut [f32]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    let median = midpoint_f32(vals);
    let gap = vals
        .iter()
        .map(|&v| (v - median).abs())
        .filter(|&d| d > 0.0)
        .fold(f32::INFINITY, f32::min);
    if gap.is_finite() {
        gap
    } else {
        0.0
    }
}
