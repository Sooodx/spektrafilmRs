//! Optical diffusion filters (Glimmerglass, Black Pro-Mist, Pro-Mist, CineBloom),
//! following Python spektrafilm 3bb2c2d's exact multi-scale radial exponential PSF
//! convolved via 2D real-to-complex FFT.

use rayon::prelude::*;
use std::{array, f64::consts::PI, sync::atomic::AtomicBool};

use super::{Channels, DiffusionFilterFamily, DiffusionFilterSettings, check_cancelled};

const LOG2_STRENGTH_BREAKS: [f64; 5] = [-3.0, -2.0, -1.0, 0.0, 1.0];
const STRENGTH_FRACTIONS: [f64; 5] = [0.10, 0.20, 0.35, 0.55, 0.75];
const HALO_WARMTH_AXIS: Channels = [1.30, 0.15, -1.45];

struct FamilyShape {
    core_lambda_um: f64,
    core_spread: f64,
    halo_lambda_um: f64,
    halo_spread: f64,
    bloom_lambda_um: f64,
    bloom_spread: f64,
    bloom_alpha: f64,
    w_core: f64,
    w_halo: f64,
    w_bloom: f64,
    halo_warmth_base: f64,
    total_gain: f64,
}

const fn family_shape(family: DiffusionFilterFamily) -> FamilyShape {
    match family {
        DiffusionFilterFamily::Glimmerglass => FamilyShape {
            core_lambda_um: 10.0,
            core_spread: 1.5,
            halo_lambda_um: 50.0,
            halo_spread: 2.0,
            bloom_lambda_um: 260.0,
            bloom_spread: 2.5,
            bloom_alpha: 3.2,
            w_core: 0.60,
            w_halo: 0.30,
            w_bloom: 0.10,
            halo_warmth_base: 0.0,
            total_gain: 0.65,
        },
        DiffusionFilterFamily::BlackProMist => FamilyShape {
            core_lambda_um: 16.0,
            core_spread: 1.5,
            halo_lambda_um: 95.0,
            halo_spread: 2.0,
            bloom_lambda_um: 380.0,
            bloom_spread: 2.5,
            bloom_alpha: 3.5,
            w_core: 0.40,
            w_halo: 0.47,
            w_bloom: 0.13,
            halo_warmth_base: 0.65,
            total_gain: 0.75,
        },
        DiffusionFilterFamily::ProMist => FamilyShape {
            core_lambda_um: 14.0,
            core_spread: 1.5,
            halo_lambda_um: 150.0,
            halo_spread: 2.0,
            bloom_lambda_um: 650.0,
            bloom_spread: 2.5,
            bloom_alpha: 2.9,
            w_core: 0.28,
            w_halo: 0.42,
            w_bloom: 0.30,
            halo_warmth_base: 0.40,
            total_gain: 1.05,
        },
        DiffusionFilterFamily::CineBloom => FamilyShape {
            core_lambda_um: 20.0,
            core_spread: 1.5,
            halo_lambda_um: 200.0,
            halo_spread: 2.0,
            bloom_lambda_um: 1000.0,
            bloom_spread: 2.5,
            bloom_alpha: 2.5,
            w_core: 0.22,
            w_halo: 0.30,
            w_bloom: 0.48,
            halo_warmth_base: 0.85,
            total_gain: 1.00,
        },
    }
}

pub(super) fn strength_to_scatter(strength: f64, family: DiffusionFilterFamily) -> f64 {
    if strength <= 0.0 {
        return 0.0;
    }
    let log_s = strength.max(1e-6).log2();
    let base = if log_s <= LOG2_STRENGTH_BREAKS[0] {
        STRENGTH_FRACTIONS[0]
    } else if log_s >= LOG2_STRENGTH_BREAKS[4] {
        STRENGTH_FRACTIONS[4]
    } else {
        let mut out = STRENGTH_FRACTIONS[4];
        for i in 0..4 {
            let x0 = LOG2_STRENGTH_BREAKS[i];
            let x1 = LOG2_STRENGTH_BREAKS[i + 1];
            if log_s <= x1 {
                let t = (log_s - x0) / (x1 - x0);
                out =
                    STRENGTH_FRACTIONS[i] + t * (STRENGTH_FRACTIONS[i + 1] - STRENGTH_FRACTIONS[i]);
                break;
            }
        }
        out
    };
    (base * family_shape(family).total_gain).clamp(0.0, 0.99)
}

fn expand_group<const N: usize>(
    lambda_center: f64,
    spread: f64,
    bloom_alpha: Option<f64>,
) -> ([f64; N], [f64; N]) {
    let log_lo = (lambda_center / spread).ln();
    let log_hi = (lambda_center * spread).ln();
    let lambdas: [f64; N] = array::from_fn(|i| {
        let t = if N > 1 {
            i as f64 / (N - 1) as f64
        } else {
            0.5
        };
        (log_lo + t * (log_hi - log_lo)).exp()
    });
    let mut weights: [f64; N] = match bloom_alpha {
        Some(alpha) => lambdas.map(|l| l.powf(2.0 - alpha)),
        None => [1.0; N],
    };
    let sum: f64 = weights.iter().sum();
    for w in &mut weights {
        *w /= sum;
    }
    (lambdas, weights)
}

fn halo_channel_weights<const N: usize>(weights: [f64; N], warmth: f64) -> [[f64; N]; 3] {
    let warmth = warmth.clamp(-1.5, 1.5);
    let mut g: [f64; N] = array::from_fn(|i| {
        if N > 1 {
            -1.0 + 2.0 * (i as f64 / (N - 1) as f64)
        } else {
            0.0
        }
    });
    let total: f64 = weights.iter().sum();
    let avg_g: f64 = g.iter().zip(weights).map(|(&gi, w)| gi * w).sum::<f64>() / total;
    for gi in &mut g {
        *gi -= avg_g;
    }
    array::from_fn(|c| {
        let mut raw: [f64; N] =
            array::from_fn(|i| (weights[i] * (1.0 + warmth * HALO_WARMTH_AXIS[c] * g[i])).max(0.0));
        let s: f64 = raw.iter().sum();
        if s > 0.0 {
            let scale = total / s;
            for v in &mut raw {
                *v *= scale;
            }
            raw
        } else {
            weights
        }
    })
}

/// Which sides of a tile coincide with the outer boundary of the full image
/// and therefore require NumPy-style `reflect` padding by `radius`.
#[derive(Clone, Copy, Debug)]
pub(super) struct BoundaryReflect {
    pub left: bool,
    pub right: bool,
    pub top: bool,
    pub bottom: bool,
}

impl BoundaryReflect {
    pub const ALL: Self = Self {
        left: true,
        right: true,
        top: true,
        bottom: true,
    };

    pub const fn for_tile(rect: [u32; 4], full_dims: [u32; 2]) -> Self {
        let [rx, ry, rw, rh] = rect;
        let [fw, fh] = full_dims;
        Self {
            left: rx == 0,
            right: rx + rw >= fw,
            top: ry == 0,
            bottom: ry + rh >= fh,
        }
    }
}

struct DiffusionKernel {
    p_s: f64,
    radius: usize,
    shared_channels: bool,
    /// Per-channel list of `(weight_over_2pi_l2, inv_lambda_px)` radial exponential terms.
    terms: [[(f64, f64); 9]; 3],
}

impl DiffusionKernel {
    fn new(settings: DiffusionFilterSettings, pixel_um: f64, full_dims: [u32; 2]) -> Option<Self> {
        let radius = radius_px(settings, pixel_um, full_dims) as usize;
        if radius == 0 {
            return None;
        }
        let p_s = strength_to_scatter(settings.strength, settings.family);
        if p_s <= 0.0 {
            return None;
        }
        let shape = family_shape(settings.family);
        let scale = settings.spatial_scale.max(1e-6) / pixel_um;
        let (core_l, core_w) = expand_group::<2>(shape.core_lambda_um, shape.core_spread, None);
        let (halo_l, halo_w) = expand_group::<3>(shape.halo_lambda_um, shape.halo_spread, None);
        let (bloom_l, bloom_w) = expand_group::<4>(
            shape.bloom_lambda_um,
            shape.bloom_spread,
            Some(shape.bloom_alpha),
        );
        let eff_warmth = (shape.halo_warmth_base + settings.halo_warmth).clamp(-1.5, 1.5);
        let halo_ch = halo_channel_weights(halo_w, eff_warmth);
        let shared_channels = eff_warmth == 0.0;

        let make_term = |w: f64, lambda_um: f64| {
            let l_px = (lambda_um * scale).max(1e-6);
            (w / (2.0 * PI * l_px * l_px), 1.0 / l_px)
        };
        let terms = array::from_fn(|c| {
            [
                make_term(shape.w_core * core_w[0], core_l[0]),
                make_term(shape.w_core * core_w[1], core_l[1]),
                make_term(shape.w_halo * halo_ch[c][0], halo_l[0]),
                make_term(shape.w_halo * halo_ch[c][1], halo_l[1]),
                make_term(shape.w_halo * halo_ch[c][2], halo_l[2]),
                make_term(shape.w_bloom * bloom_w[0], bloom_l[0]),
                make_term(shape.w_bloom * bloom_w[1], bloom_l[1]),
                make_term(shape.w_bloom * bloom_w[2], bloom_l[2]),
                make_term(shape.w_bloom * bloom_w[3], bloom_l[3]),
            ]
        });
        Some(Self {
            p_s,
            radius,
            shared_channels,
            terms,
        })
    }

    /// Evaluate the sum-normalized 2D PSF quadrant `[0..=radius] × [0..=radius]`
    /// for channel `c` (exploiting 4-fold symmetry `r(dx, dy) = r(|dx|, |dy|)`).
    fn psf_quadrant(&self, c: usize, cancelled: &AtomicBool) -> Option<Vec<f64>> {
        let r = self.radius;
        let side = r + 1;
        let terms = self.terms[c];
        let mut quad = vec![0.0_f64; side * side];
        let row_sums: Vec<f64> = quad
            .par_chunks_exact_mut(side)
            .enumerate()
            .map(|(dy, row)| {
                check_cancelled(cancelled).ok()?;
                let dy2 = (dy * dy) as f64;
                let mut sum = 0.0;
                for (dx, slot) in row.iter_mut().enumerate() {
                    let dist = (dy2 + (dx * dx) as f64).sqrt();
                    let mut val = 0.0;
                    for &(amp, inv_l) in &terms {
                        val += amp * (-dist * inv_l).exp();
                    }
                    *slot = val;
                    let mult = match (dx > 0, dy > 0) {
                        (false, false) => 1.0,
                        (true, true) => 4.0,
                        _ => 2.0,
                    };
                    sum += val * mult;
                }
                Some(sum)
            })
            .collect::<Option<Vec<_>>>()?;
        let total: f64 = row_sums.into_iter().sum();
        if total > 0.0 {
            let inv = 1.0 / total;
            for v in &mut quad {
                *v *= inv;
            }
        }
        Some(quad)
    }
}

/// Exact Python `apply_diffusion_filter_um` truncation radius for a full image of size `full_dims`.
pub(super) fn radius_px(
    settings: DiffusionFilterSettings,
    pixel_um: f64,
    full_dims: [u32; 2],
) -> u32 {
    if !settings.is_active() || full_dims[0] == 0 || full_dims[1] == 0 {
        return 0;
    }
    if strength_to_scatter(settings.strength, settings.family) <= 0.0 {
        return 0;
    }
    let shape = family_shape(settings.family);
    let bloom_max_lambda_px =
        shape.bloom_lambda_um * shape.bloom_spread * settings.spatial_scale / pixel_um;
    let raw = (8.0 * bloom_max_lambda_px).max(5.0).ceil() as u32;
    let max_r = (full_dims[0].min(full_dims[1]) / 2)
        .saturating_sub(1)
        .max(1);
    raw.min(max_r)
}

/// NumPy `np.pad(..., mode='reflect')` index mapping (edge-exclusive mirror: `c b | a b c d | c b`).
#[inline]
fn reflect_index(i: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let period = 2 * (len as isize - 1);
    let mut r = i.rem_euclid(period);
    if r >= len as isize {
        r = period - r;
    }
    r as usize
}

/// Smallest even 5-smooth number (`2^a * 3^b * 5^c`) >= `min_n` (at least 2).
fn next_smooth_even(min_n: usize) -> usize {
    let target = min_n.max(2);
    let mut best = target.next_power_of_two().max(2);
    let mut p5 = 1_usize;
    while p5 < best {
        let mut p3 = p5;
        while p3 < best {
            let mut p2 = p3 * 2; // enforce even
            while p2 < target {
                p2 *= 2;
            }
            if p2 < best {
                best = p2;
            }
            match p3.checked_mul(3) {
                Some(next) => p3 = next,
                None => break,
            }
        }
        match p5.checked_mul(5) {
            Some(next) => p5 = next,
            None => break,
        }
    }
    best
}

/// Smallest 5-smooth number (`2^a * 3^b * 5^c`) >= `min_n` (at least 1).
fn next_smooth_235(min_n: usize) -> usize {
    let target = min_n.max(1);
    let mut best = target.next_power_of_two();
    let mut p5 = 1_usize;
    while p5 < best {
        let mut p3 = p5;
        while p3 < best {
            let mut p2 = p3;
            while p2 < target {
                p2 *= 2;
            }
            if p2 < best {
                best = p2;
            }
            match p3.checked_mul(3) {
                Some(next) => p3 = next,
                None => break,
            }
        }
        match p5.checked_mul(5) {
            Some(next) => p5 = next,
            None => break,
        }
    }
    best
}

#[derive(Clone, Copy, Debug, Default)]
struct Complex {
    re: f64,
    im: f64,
}

impl Complex {
    #[inline]
    const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }

    #[inline]
    fn sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }

    #[inline]
    fn mul(self, o: Self) -> Self {
        Self::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }

    #[inline]
    fn scale(self, s: f64) -> Self {
        Self::new(self.re * s, self.im * s)
    }
}

struct FftStage {
    radix: usize,
    s: usize,
    m_next: usize,
    twiddles: Vec<Complex>, // length (radix - 1) * s, indexed as p * (radix - 1) + (b - 1)
}

struct FftPlan1d {
    len: usize,
    inverse: bool,
    stages: Vec<FftStage>,
}

impl FftPlan1d {
    fn new(len: usize, inverse: bool) -> Self {
        let mut factors = Vec::new();
        let mut rem = len;
        while rem.is_multiple_of(2) {
            factors.push(2);
            rem /= 2;
        }
        while rem.is_multiple_of(3) {
            factors.push(3);
            rem /= 3;
        }
        while rem.is_multiple_of(5) {
            factors.push(5);
            rem /= 5;
        }
        debug_assert_eq!(rem, 1, "FFT length {len} must be 5-smooth");

        let sign = if inverse { 1.0 } else { -1.0 };
        let mut stages = Vec::with_capacity(factors.len());
        let mut s = 1_usize;
        let mut m = len;
        for radix in factors {
            let m_next = m / radix;
            let s_next = s * radix;
            let mut twiddles = Vec::with_capacity((radix - 1) * s);
            let base_angle = sign * 2.0 * PI / s_next as f64;
            for p in 0..s {
                for b in 1..radix {
                    let angle = base_angle * (b * p) as f64;
                    let (sin, cos) = angle.sin_cos();
                    twiddles.push(Complex::new(cos, sin));
                }
            }
            stages.push(FftStage {
                radix,
                s,
                m_next,
                twiddles,
            });
            s = s_next;
            m = m_next;
        }
        Self {
            len,
            inverse,
            stages,
        }
    }

    /// Stockham auto-sorting 1D FFT. Result is left in `buf` (uses `scratch` of equal length).
    fn execute(&self, buf: &mut [Complex], scratch: &mut [Complex]) {
        debug_assert_eq!(buf.len(), self.len);
        debug_assert_eq!(scratch.len(), self.len);
        if self.len <= 1 {
            return;
        }
        let sign = if self.inverse { 1.0 } else { -1.0 };
        let s3 = sign * 0.866_025_403_784_438_6; // sin(sign * 2*pi/3)
        const A1: f64 = 0.309_016_994_374_947_45; // cos(2*pi/5)
        const A2: f64 = -0.809_016_994_374_947_5; // cos(4*pi/5)
        let b1 = sign * 0.951_056_516_295_153_5; // sin(sign * 2*pi/5)
        let b2 = sign * 0.587_785_252_292_473_1; // sin(sign * 4*pi/5)

        let mut in_buf = true;
        for stage in &self.stages {
            let (src, dst): (&[Complex], &mut [Complex]) = if in_buf {
                (buf, scratch)
            } else {
                (scratch, buf)
            };
            let s = stage.s;
            let m_next = stage.m_next;
            let s_next = s * stage.radix;
            match stage.radix {
                2 => {
                    for q in 0..m_next {
                        let out_base = q * s_next;
                        let in0 = q * s;
                        let in1 = (q + m_next) * s;
                        for p in 0..s {
                            let v0 = src[in0 + p];
                            let v1 = src[in1 + p].mul(stage.twiddles[p]);
                            dst[out_base + p] = v0.add(v1);
                            dst[out_base + p + s] = v0.sub(v1);
                        }
                    }
                }
                3 => {
                    for q in 0..m_next {
                        let out_base = q * s_next;
                        let in0 = q * s;
                        let in1 = (q + m_next) * s;
                        let in2 = (q + 2 * m_next) * s;
                        for p in 0..s {
                            let tw = 2 * p;
                            let v0 = src[in0 + p];
                            let v1 = src[in1 + p].mul(stage.twiddles[tw]);
                            let v2 = src[in2 + p].mul(stage.twiddles[tw + 1]);
                            let t1 = v1.add(v2);
                            let t2 = v1.sub(v2);
                            let m1 = v0.add(t1.scale(-0.5));
                            let m2 = Complex::new(-s3 * t2.im, s3 * t2.re);
                            dst[out_base + p] = v0.add(t1);
                            dst[out_base + p + s] = m1.add(m2);
                            dst[out_base + p + 2 * s] = m1.sub(m2);
                        }
                    }
                }
                5 => {
                    for q in 0..m_next {
                        let out_base = q * s_next;
                        let in0 = q * s;
                        let in1 = (q + m_next) * s;
                        let in2 = (q + 2 * m_next) * s;
                        let in3 = (q + 3 * m_next) * s;
                        let in4 = (q + 4 * m_next) * s;
                        for p in 0..s {
                            let tw = 4 * p;
                            let v0 = src[in0 + p];
                            let v1 = src[in1 + p].mul(stage.twiddles[tw]);
                            let v2 = src[in2 + p].mul(stage.twiddles[tw + 1]);
                            let v3 = src[in3 + p].mul(stage.twiddles[tw + 2]);
                            let v4 = src[in4 + p].mul(stage.twiddles[tw + 3]);
                            let t1 = v1.add(v4);
                            let t2 = v2.add(v3);
                            let t3 = v1.sub(v4);
                            let t4 = v2.sub(v3);
                            let r1 = v0.add(t1.scale(A1)).add(t2.scale(A2));
                            let r2 = v0.add(t1.scale(A2)).add(t2.scale(A1));
                            let i1 =
                                Complex::new(-(b1 * t3.im + b2 * t4.im), b1 * t3.re + b2 * t4.re);
                            let i2 =
                                Complex::new(-(b2 * t3.im - b1 * t4.im), b2 * t3.re - b1 * t4.re);
                            dst[out_base + p] = v0.add(t1).add(t2);
                            dst[out_base + p + s] = r1.add(i1);
                            dst[out_base + p + 2 * s] = r2.add(i2);
                            dst[out_base + p + 3 * s] = r2.sub(i2);
                            dst[out_base + p + 4 * s] = r1.sub(i1);
                        }
                    }
                }
                _ => unreachable!("only radices 2, 3, 5 are supported"),
            }
            in_buf = !in_buf;
        }
        if !in_buf {
            buf.copy_from_slice(scratch);
        }
        if self.inverse {
            let inv = 1.0 / self.len as f64;
            for v in buf.iter_mut() {
                *v = v.scale(inv);
            }
        }
    }
}

struct FftPlan2d {
    nx: usize,
    ny: usize,
    half_w: usize,
    row_fwd: FftPlan1d,
    row_inv: FftPlan1d,
    col_fwd: FftPlan1d,
    col_inv: FftPlan1d,
}

impl FftPlan2d {
    fn new(min_nx: usize, min_ny: usize) -> Self {
        let nx = next_smooth_even(min_nx);
        let ny = next_smooth_235(min_ny);
        Self {
            nx,
            ny,
            half_w: nx / 2 + 1,
            row_fwd: FftPlan1d::new(nx, false),
            row_inv: FftPlan1d::new(nx, true),
            col_fwd: FftPlan1d::new(ny, false),
            col_inv: FftPlan1d::new(ny, true),
        }
    }

    /// Forward 2D real-to-complex FFT using 2-rows-at-a-time complex packing.
    /// `fill_row(y, out)` writes `nx` real samples for row `y` into `out`.
    fn rfft2_cancellable(
        &self,
        spec: &mut [Complex],
        cancelled: &AtomicBool,
        fill_row: impl Fn(usize, &mut [f64]) + Sync,
    ) -> Option<()> {
        debug_assert_eq!(spec.len(), self.ny * self.half_w);
        let nx = self.nx;
        let half_w = self.half_w;
        // Row pass: process 2 rows per chunk so two real FFTs share one complex FFT.
        spec.par_chunks_mut(2 * half_w)
            .enumerate()
            .try_for_each_init(
                || {
                    (
                        vec![0.0_f64; nx],
                        vec![0.0_f64; nx],
                        vec![Complex::default(); nx],
                        vec![Complex::default(); nx],
                    )
                },
                |(row0, row1, buf, scratch), (pair, out_pair)| {
                    check_cancelled(cancelled)?;
                    let y0 = 2 * pair;
                    let has_y1 = y0 + 1 < self.ny;
                    fill_row(y0, row0);
                    if has_y1 {
                        fill_row(y0 + 1, row1);
                    } else {
                        row1.fill(0.0);
                    }
                    for x in 0..nx {
                        buf[x] = Complex::new(row0[x], row1[x]);
                    }
                    self.row_fwd.execute(buf, scratch);
                    let (out0, mut out1) = if has_y1 {
                        let (a, b) = out_pair.split_at_mut(half_w);
                        (a, Some(b))
                    } else {
                        (out_pair, None)
                    };
                    for k in 0..half_w {
                        let zk = buf[k];
                        let znk = if k == 0 { buf[0] } else { buf[nx - k] };
                        out0[k] = Complex::new(0.5 * (zk.re + znk.re), 0.5 * (zk.im - znk.im));
                        if let Some(ref mut o1) = out1 {
                            o1[k] = Complex::new(0.5 * (zk.im + znk.im), -0.5 * (zk.re - znk.re));
                        }
                    }
                    Ok::<_, ()>(())
                },
            )
            .ok()?;

        self.column_pass_cancellable(spec, &self.col_fwd, cancelled)
    }

    fn column_pass_cancellable(
        &self,
        spec: &mut [Complex],
        plan: &FftPlan1d,
        cancelled: &AtomicBool,
    ) -> Option<()> {
        const COL_CHUNK: usize = 16;
        let ny = self.ny;
        let half_w = self.half_w;
        // Transpose into column-major chunks in parallel to avoid strided writes across shared rows.
        let n_chunks = half_w.div_ceil(COL_CHUNK);
        let transformed: Vec<Vec<Complex>> = (0..n_chunks)
            .into_par_iter()
            .map_init(
                || (vec![Complex::default(); ny], vec![Complex::default(); ny]),
                |(col, scratch), chunk_idx| {
                    check_cancelled(cancelled).ok()?;
                    let k0 = chunk_idx * COL_CHUNK;
                    let k1 = (k0 + COL_CHUNK).min(half_w);
                    let width = k1 - k0;
                    let mut out = vec![Complex::default(); width * ny];
                    for (local_k, k) in (k0..k1).enumerate() {
                        for y in 0..ny {
                            col[y] = spec[y * half_w + k];
                        }
                        plan.execute(col, scratch);
                        out[local_k * ny..(local_k + 1) * ny].copy_from_slice(col);
                    }
                    Some(out)
                },
            )
            .collect::<Option<Vec<_>>>()?;

        spec.par_chunks_exact_mut(half_w)
            .enumerate()
            .try_for_each(|(y, row)| {
                check_cancelled(cancelled)?;
                for (chunk_idx, block) in transformed.iter().enumerate() {
                    let k0 = chunk_idx * COL_CHUNK;
                    let k1 = (k0 + COL_CHUNK).min(half_w);
                    for (local_k, dst) in row[k0..k1].iter_mut().enumerate() {
                        *dst = block[local_k * ny + y];
                    }
                }
                Ok::<_, ()>(())
            })
            .ok()?;
        Some(())
    }
}

/// Apply the diffusion filter in-place on `pixels` (`width × height`) using exact 2D FFT
/// convolution of Python `3bb2c2d`'s radial exponential PSF.
///
/// `full_dims` is the full crop grid size (used for exact radius clamping).
/// `reflect` specifies which sides of this tile coincide with the outer boundary of the full
/// crop and require edge-exclusive `reflect` padding of width `radius`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_cancellable(
    pixels: &mut [Channels],
    width: usize,
    height: usize,
    settings: DiffusionFilterSettings,
    pixel_um: f64,
    full_dims: [u32; 2],
    reflect: BoundaryReflect,
    cancelled: &AtomicBool,
) -> Option<()> {
    check_cancelled(cancelled).ok()?;
    assert_eq!(width.checked_mul(height), Some(pixels.len()));
    let Some(kernel) = DiffusionKernel::new(settings, pixel_um, full_dims) else {
        return Some(());
    };
    if pixels.is_empty() {
        return Some(());
    }

    let r = kernel.radius;
    let pad_left = if reflect.left { r } else { 0 };
    let pad_right = if reflect.right { r } else { 0 };
    let pad_top = if reflect.top { r } else { 0 };
    let pad_bottom = if reflect.bottom { r } else { 0 };
    let buf_w = width + pad_left + pad_right;
    let buf_h = height + pad_top + pad_bottom;

    let plan = FftPlan2d::new(buf_w, buf_h);
    let spec_len = plan.ny * plan.half_w;
    let mut img_spec = vec![Complex::default(); spec_len];
    let mut psf_spec = vec![Complex::default(); spec_len];
    let mut blurred_channel = vec![0.0_f64; width * height];

    // Precompute PSF spectrum once if all 3 channels share the same kernel.
    let fill_psf_spec = |c: usize, out_spec: &mut [Complex]| -> Option<()> {
        let quad = kernel.psf_quadrant(c, cancelled)?;
        let side = r + 1;
        let nx = plan.nx;
        let ny = plan.ny;
        plan.rfft2_cancellable(out_spec, cancelled, |y, row| {
            row.fill(0.0);
            let dy = if y <= r {
                Some(y)
            } else if ny - y <= r {
                Some(ny - y)
            } else {
                None
            };
            if let Some(dy) = dy {
                let qrow = &quad[dy * side..(dy + 1) * side];
                row[0] = qrow[0];
                for dx in 1..=r {
                    let v = qrow[dx];
                    row[dx] = v;
                    row[nx - dx] = v;
                }
            }
        })
    };

    if kernel.shared_channels {
        fill_psf_spec(0, &mut psf_spec)?;
    }

    for c in 0..3 {
        check_cancelled(cancelled).ok()?;
        if !kernel.shared_channels {
            fill_psf_spec(c, &mut psf_spec)?;
        }

        plan.rfft2_cancellable(&mut img_spec, cancelled, |y, row| {
            if y >= buf_h {
                row.fill(0.0);
                return;
            }
            let sy = reflect_index(y as isize - pad_top as isize, height);
            let src_row = &pixels[sy * width..(sy + 1) * width];
            for (x, slot) in row[..buf_w].iter_mut().enumerate() {
                let sx = reflect_index(x as isize - pad_left as isize, width);
                *slot = src_row[sx][c];
            }
            row[buf_w..].fill(0.0);
        })?;

        img_spec
            .par_chunks_mut(4096)
            .zip(psf_spec.par_chunks(4096))
            .try_for_each(|(a, b)| {
                check_cancelled(cancelled)?;
                for (dst, &k) in a.iter_mut().zip(b) {
                    *dst = dst.mul(k);
                }
                Ok::<_, ()>(())
            })
            .ok()?;

        // Inverse column pass + parallel row pass writing directly into `blurred_channel`.
        plan.column_pass_cancellable(&mut img_spec, &plan.col_inv, cancelled)?;
        let nx = plan.nx;
        let half_w = plan.half_w;
        blurred_channel
            .par_chunks_exact_mut(width)
            .enumerate()
            .try_for_each_init(
                || (vec![Complex::default(); nx], vec![Complex::default(); nx]),
                |(buf, scratch), (y, dst_row)| {
                    check_cancelled(cancelled)?;
                    let src_y = y + pad_top;
                    let row_spec = &img_spec[src_y * half_w..(src_y + 1) * half_w];
                    buf[0] = row_spec[0];
                    for k in 1..half_w {
                        let ak = row_spec[k];
                        buf[k] = ak;
                        let nk = nx - k;
                        if nk != k {
                            buf[nk] = Complex::new(ak.re, -ak.im);
                        }
                    }
                    plan.row_inv.execute(buf, scratch);
                    for (x, dst) in dst_row.iter_mut().enumerate() {
                        *dst = buf[x + pad_left].re;
                    }
                    Ok::<_, ()>(())
                },
            )
            .ok()?;

        let keep = 1.0 - kernel.p_s;
        let p_s = kernel.p_s;
        pixels
            .par_chunks_mut(4096)
            .zip(blurred_channel.par_chunks(4096))
            .try_for_each(|(chunk, blurred)| {
                check_cancelled(cancelled)?;
                for (pixel, &b) in chunk.iter_mut().zip(blurred) {
                    pixel[c] = keep * pixel[c] + p_s * b;
                }
                Ok::<_, ()>(())
            })
            .ok()?;
    }

    check_cancelled(cancelled).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strength_to_scatter_matches_python_breakpoints_and_gains() {
        let cases = [
            (DiffusionFilterFamily::Glimmerglass, 0.0, 0.0),
            (DiffusionFilterFamily::Glimmerglass, 0.125, 0.10 * 0.65),
            (DiffusionFilterFamily::BlackProMist, 0.25, 0.20 * 0.75),
            (DiffusionFilterFamily::BlackProMist, 0.5, 0.35 * 0.75),
            (DiffusionFilterFamily::ProMist, 1.0, 0.55 * 1.05),
            (DiffusionFilterFamily::CineBloom, 2.0, 0.75 * 1.00),
            (
                DiffusionFilterFamily::BlackProMist,
                2.0_f64.powf(-1.5),
                0.275 * 0.75,
            ),
        ];
        for (family, strength, expected) in cases {
            let actual = strength_to_scatter(strength, family);
            assert!(
                (actual - expected).abs() < 1e-12,
                "{family:?} {strength}: {actual} vs {expected}"
            );
        }
    }

    #[test]
    fn fft_1d_matches_direct_dft_for_mixed_radix_lengths() {
        for &n in &[2, 3, 4, 5, 6, 10, 12, 15, 18, 24, 30, 45, 60] {
            let input: Vec<Complex> = (0..n)
                .map(|i| {
                    Complex::new(
                        ((i * 7 + 3) % 13) as f64 * 0.17 - 0.5,
                        ((i * 5 + 1) % 11) as f64 * 0.13 - 0.4,
                    )
                })
                .collect();
            let mut actual = input.clone();
            let mut scratch = vec![Complex::default(); n];
            let fwd = FftPlan1d::new(n, false);
            fwd.execute(&mut actual, &mut scratch);

            for (k, &got) in actual.iter().enumerate() {
                let mut expected = Complex::default();
                for (t, &x) in input.iter().enumerate() {
                    let angle = -2.0 * PI * (k * t) as f64 / n as f64;
                    let (s, c) = angle.sin_cos();
                    expected = expected.add(x.mul(Complex::new(c, s)));
                }
                assert!(
                    (got.re - expected.re).abs() < 1e-11 && (got.im - expected.im).abs() < 1e-11,
                    "n={n} k={k}: got {got:?} vs {expected:?}"
                );
            }

            let inv = FftPlan1d::new(n, true);
            inv.execute(&mut actual, &mut scratch);
            for (i, (&got, &orig)) in actual.iter().zip(&input).enumerate() {
                assert!(
                    (got.re - orig.re).abs() < 1e-11 && (got.im - orig.im).abs() < 1e-11,
                    "inverse n={n} i={i}: got {got:?} vs {orig:?}"
                );
            }
        }
    }

    #[test]
    fn diffusion_conserves_energy_and_matches_direct_spatial_convolution() {
        let width = 23;
        let height = 19;
        let pixel_um = 40.0;
        let cancelled = AtomicBool::new(false);
        let full_dims = [width as u32, height as u32];

        for family in DiffusionFilterFamily::ALL {
            let settings = DiffusionFilterSettings {
                enabled: true,
                family,
                strength: 0.75,
                spatial_scale: 1.0,
                halo_warmth: 0.4,
            };
            let uniform_color = [0.42, 0.27, 0.81];
            let mut pixels = vec![uniform_color; width * height];
            apply_cancellable(
                &mut pixels,
                width,
                height,
                settings,
                pixel_um,
                full_dims,
                BoundaryReflect::ALL,
                &cancelled,
            )
            .unwrap();
            let max_err = pixels
                .iter()
                .flat_map(|p| p.iter().zip(uniform_color).map(|(a, b)| (a - b).abs()))
                .fold(0.0_f64, f64::max);
            assert!(max_err < 1e-12, "{family:?} uniform drift: {max_err:e}");
        }

        // Direct spatial convolution comparison on a non-uniform image with a bright highlight.
        let settings = DiffusionFilterSettings {
            enabled: true,
            family: DiffusionFilterFamily::BlackProMist,
            strength: 0.75,
            spatial_scale: 1.1,
            halo_warmth: 0.35,
        };
        let mut src = vec![[0.12, 0.18, 0.25]; width * height];
        for y in 0..height {
            for x in 0..width {
                src[y * width + x] = [
                    0.05 + 0.02 * x as f64,
                    0.08 + 0.03 * y as f64,
                    0.10 + 0.01 * (x + y) as f64,
                ];
            }
        }
        src[9 * width + 11] = [8.0, 6.0, 5.0];

        let mut fft_out = src.clone();
        apply_cancellable(
            &mut fft_out,
            width,
            height,
            settings,
            pixel_um,
            full_dims,
            BoundaryReflect::ALL,
            &cancelled,
        )
        .unwrap();

        let kernel = DiffusionKernel::new(settings, pixel_um, full_dims).unwrap();
        let r = kernel.radius as isize;
        let side = kernel.radius + 1;
        let mut max_err = 0.0_f64;
        for c in 0..3 {
            let quad = kernel.psf_quadrant(c, &cancelled).unwrap();
            for y in 0..height {
                for x in 0..width {
                    let mut conv = 0.0;
                    for dy in -r..=r {
                        let sy = reflect_index(y as isize + dy, height);
                        let qy = dy.unsigned_abs();
                        for dx in -r..=r {
                            let sx = reflect_index(x as isize + dx, width);
                            let qx = dx.unsigned_abs();
                            conv += src[sy * width + sx][c] * quad[qy * side + qx];
                        }
                    }
                    let expected = (1.0 - kernel.p_s) * src[y * width + x][c] + kernel.p_s * conv;
                    max_err = max_err.max((fft_out[y * width + x][c] - expected).abs());
                }
            }
        }
        assert!(
            max_err < 1e-12,
            "FFT vs direct spatial convolution max_err={max_err:e}"
        );
    }

    #[test]
    fn diffusion_tile_matches_full_image_without_seams() {
        let width = 64_u32;
        let height = 48_u32;
        let pixel_um = 40.0;
        let cancelled = AtomicBool::new(false);
        let full_dims = [width, height];
        let settings = DiffusionFilterSettings {
            enabled: true,
            family: DiffusionFilterFamily::BlackProMist,
            strength: 0.75,
            spatial_scale: 1.0,
            halo_warmth: 0.4,
        };
        let mut src = vec![[0.0; 3]; (width * height) as usize];
        for y in 0..height {
            for x in 0..width {
                src[(y * width + x) as usize] = [
                    0.1 + 0.01 * x as f64,
                    0.15 + 0.015 * y as f64,
                    0.2 + 0.005 * (x ^ y) as f64,
                ];
            }
        }
        src[(20 * width + 30) as usize] = [10.0, 9.0, 8.0];
        src[(2 * width + 3) as usize] = [7.0, 5.0, 4.0];

        let mut full = src.clone();
        apply_cancellable(
            &mut full,
            width as usize,
            height as usize,
            settings,
            pixel_um,
            full_dims,
            BoundaryReflect::ALL,
            &cancelled,
        )
        .unwrap();

        let r = radius_px(settings, pixel_um, full_dims);
        // Check interior tile, corner tile, and edge tile.
        for [ix, iy, iw, ih] in [[0_u32, 0, 20, 18], [20, 14, 24, 20], [44, 28, 20, 20]] {
            let rx = ix.saturating_sub(r);
            let ry = iy.saturating_sub(r);
            let rright = (ix + iw).saturating_add(r).min(width);
            let rbottom = (iy + ih).saturating_add(r).min(height);
            let rw = rright - rx;
            let rh = rbottom - ry;
            let mut tile = Vec::with_capacity((rw * rh) as usize);
            for y in ry..rbottom {
                for x in rx..rright {
                    tile.push(src[(y * width + x) as usize]);
                }
            }
            apply_cancellable(
                &mut tile,
                rw as usize,
                rh as usize,
                settings,
                pixel_um,
                full_dims,
                BoundaryReflect::for_tile([rx, ry, rw, rh], full_dims),
                &cancelled,
            )
            .unwrap();
            let mut max_err = 0.0_f64;
            for y in iy..iy + ih {
                for x in ix..ix + iw {
                    let got = tile[((y - ry) * rw + (x - rx)) as usize];
                    let expected = full[(y * width + x) as usize];
                    for c in 0..3 {
                        max_err = max_err.max((got[c] - expected[c]).abs());
                    }
                }
            }
            assert!(
                max_err < 1e-12,
                "tile [{ix},{iy},{iw},{ih}] max_err={max_err:e}"
            );
        }
    }
}
