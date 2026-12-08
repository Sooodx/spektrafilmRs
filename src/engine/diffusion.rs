//! Optical diffusion filters (Glimmerglass, Black Pro-Mist, Pro-Mist, CineBloom),
//! following Python spektrafilm 3bb2c2d's exact multi-scale radial exponential PSF
//! convolved via 2D real-to-complex FFT.

mod ols;

use rayon::prelude::*;
use std::{
    array,
    f64::consts::PI,
    sync::{Arc, Condvar, Mutex, atomic::AtomicBool},
    time::Duration,
};

use super::{Channels, DiffusionFilterFamily, DiffusionFilterSettings, check_cancelled};

pub(super) const STRIP_ROWS: usize = 128;
const DIRECT_FFT_BUDGET_BYTES: u64 = 160 * 1024 * 1024;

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

fn effective_warmth(settings: DiffusionFilterSettings) -> f64 {
    (family_shape(settings.family).halo_warmth_base + settings.halo_warmth).clamp(-1.5, 1.5)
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

    fn padded_dims(self, [width, height]: [usize; 2], radius: usize) -> [usize; 2] {
        [
            width + radius * (usize::from(self.left) + usize::from(self.right)),
            height + radius * (usize::from(self.top) + usize::from(self.bottom)),
        ]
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
        let eff_warmth = effective_warmth(settings);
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

    #[inline]
    fn eval_unnormalized(&self, dx: usize, dy: usize, c: usize) -> f64 {
        let dist = ((dx * dx + dy * dy) as f64).sqrt();
        let mut value = 0.0;
        for &(weight, inv_l) in &self.terms[c] {
            value += weight * (-dist * inv_l).exp();
        }
        value
    }

    #[inline]
    pub(super) fn eval_channel(&self, dx: usize, dy: usize, c: usize, inv_norm: f64) -> f64 {
        self.eval_unnormalized(dx, dy, c) * inv_norm
    }

    /// Compute reciprocal 2D sum-normalization factors using 8-fold octant symmetry
    /// (`0 <= dx <= dy <= radius`) without allocating the `(r+1)²` quadrant.
    fn normalization<const N: usize>(&self, cancelled: &AtomicBool) -> Option<[f64; N]> {
        let r = self.radius;
        let pairs = (r + 2) / 2;
        let pair_sums: Vec<[f64; N]> = (0..pairs)
            .into_par_iter()
            .map(|idx| {
                check_cancelled(cancelled).ok()?;
                let mut sum = [0.0; N];
                let mirror = r - idx;
                for dy in [idx, mirror] {
                    let dy2 = (dy * dy) as f64;
                    for dx in 0..=dy {
                        let dist = (dy2 + (dx * dx) as f64).sqrt();
                        let mut point = [0.0; N];
                        for (term, &(_, inv_l)) in self.terms[0].iter().enumerate() {
                            let basis = (-dist * inv_l).exp();
                            for (c, val) in point.iter_mut().enumerate() {
                                *val += self.terms[c][term].0 * basis;
                            }
                        }
                        let mult = if dy == 0 {
                            1.0
                        } else if dx == 0 || dx == dy {
                            4.0
                        } else {
                            8.0
                        };
                        for (s, val) in sum.iter_mut().zip(point) {
                            *s += val * mult;
                        }
                    }
                    if idx == mirror {
                        break;
                    }
                }
                Some(sum)
            })
            .collect::<Option<_>>()?;
        let mut total = [0.0; N];
        for row in pair_sums {
            for (t, s) in total.iter_mut().zip(row) {
                *t += s;
            }
        }
        Some(total.map(|sum| if sum > 0.0 { 1.0 / sum } else { 1.0 }))
    }

    pub(super) const MAX_OCTANT_ENTRIES: usize = 4_500_000;

    pub(super) fn octant_bytes(radius: usize) -> u64 {
        let entries = (radius + 1).saturating_mul(radius + 2) / 2;
        if entries <= Self::MAX_OCTANT_ENTRIES {
            (entries * size_of::<f64>()) as u64
        } else {
            0
        }
    }

    /// Precompute normalized PSF values on the `0 <= u <= v <= radius` octant so
    /// partitioned OLS never repeats `sqrt` + 9 `exp` evaluations across blocks.
    pub(super) fn octant_channel(
        &self,
        c: usize,
        inv_norm: f64,
        cancelled: &AtomicBool,
    ) -> Option<Option<Vec<f64>>> {
        let r = self.radius;
        let entries = (r + 1).checked_mul(r + 2)? / 2;
        if entries > Self::MAX_OCTANT_ENTRIES {
            return Some(None);
        }
        let mut octant = vec![0.0_f64; entries];
        // Chunk by ~8192 entries (~2 rows near the r=2998 cap, many rows near r=0) for balanced Rayon work.
        let mut slices = Vec::new();
        {
            let mut rest = octant.as_mut_slice();
            let mut v0 = 0_usize;
            while v0 <= r {
                let mut len = 0_usize;
                let mut v_end = v0;
                while v_end <= r && (len == 0 || len + (v_end + 1) <= 8192) {
                    len += v_end + 1;
                    v_end += 1;
                }
                let (head, tail) = rest.split_at_mut(len);
                slices.push((v0, v_end, head));
                rest = tail;
                v0 = v_end;
            }
        }
        slices
            .into_par_iter()
            .try_for_each(|(v0, v_end, dst)| {
                check_cancelled(cancelled)?;
                let mut offset = 0_usize;
                for v in v0..v_end {
                    let row = &mut dst[offset..offset + v + 1];
                    for (u, slot) in row.iter_mut().enumerate() {
                        *slot = self.eval_channel(u, v, c, inv_norm);
                    }
                    offset += v + 1;
                }
                Ok::<_, ()>(())
            })
            .ok()?;
        Some(Some(octant))
    }

    /// Evaluate the normalized PSF quadrant for direct spatial-convolution reference tests.
    #[cfg(test)]
    fn psf_quadrants<const N: usize>(&self, cancelled: &AtomicBool) -> Option<Vec<[f64; N]>> {
        let side = self.radius + 1;
        let mut quad = vec![[0.0; N]; side * side];
        let row_sums: Vec<[f64; N]> = quad
            .par_chunks_exact_mut(side)
            .enumerate()
            .map(|(dy, row)| {
                check_cancelled(cancelled).ok()?;
                let dy2 = (dy * dy) as f64;
                let mut sum = [0.0; N];
                for (dx, slot) in row.iter_mut().enumerate() {
                    let dist = (dy2 + (dx * dx) as f64).sqrt();
                    for (term, &(_, inv_l)) in self.terms[0].iter().enumerate() {
                        let basis = (-dist * inv_l).exp();
                        for (c, value) in slot.iter_mut().enumerate() {
                            *value += self.terms[c][term].0 * basis;
                        }
                    }
                    let mult = match (dx > 0, dy > 0) {
                        (false, false) => 1.0,
                        (true, true) => 4.0,
                        _ => 2.0,
                    };
                    for (sum, value) in sum.iter_mut().zip(*slot) {
                        *sum += value * mult;
                    }
                }
                Some(sum)
            })
            .collect::<Option<_>>()?;
        let mut total = [0.0; N];
        for row in row_sums {
            for (total, sum) in total.iter_mut().zip(row) {
                *total += sum;
            }
        }
        let inv = total.map(|sum| if sum > 0.0 { 1.0 / sum } else { 1.0 });
        quad.par_chunks_mut(4096)
            .try_for_each(|chunk| {
                check_cancelled(cancelled)?;
                for slot in chunk {
                    for (value, inv) in slot.iter_mut().zip(inv) {
                        *value *= inv;
                    }
                }
                Ok::<_, ()>(())
            })
            .ok()?;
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
    fn scratch_bytes(nx: u64, ny: u64) -> u64 {
        // Forward and inverse plans each hold one twiddle per mixed-radix
        // butterfly offset. The stage counts are bounded by the all-radix-2 case.
        2 * ((nx + ny - 2) * size_of::<Complex>() as u64
            + u64::from(nx.ilog2() + ny.ilog2()) * size_of::<FftStage>() as u64)
    }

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

    fn transform_psf_rows(
        &self,
        kernel: &DiffusionKernel,
        c: usize,
        inv_norm: f64,
        row_spectra: &mut [f64],
        cancelled: &AtomicBool,
    ) -> Option<()> {
        let side = kernel.radius + 1;
        let Self { nx, half_w, .. } = *self;
        // Each input row is even, so the two packed row transforms are real.
        row_spectra
            .par_chunks_mut(2 * half_w)
            .enumerate()
            .try_for_each_init(
                || (vec![Complex::default(); nx], vec![Complex::default(); nx]),
                |(buf, scratch), (pair, rows)| {
                    check_cancelled(cancelled)?;
                    let (row0, row1) = rows.split_at_mut(half_w);
                    let y = 2 * pair;
                    buf.fill(Complex::default());
                    for x in 0..side {
                        let re = kernel.eval_channel(x, y, c, inv_norm);
                        let im = if row1.is_empty() {
                            0.0
                        } else {
                            kernel.eval_channel(x, y + 1, c, inv_norm)
                        };
                        buf[x] = Complex::new(re, im);
                        if x > 0 {
                            buf[nx - x] = buf[x];
                        }
                    }
                    self.row_fwd.execute(buf, scratch);
                    for (value, freq) in row0.iter_mut().zip(buf.iter()) {
                        *value = freq.re;
                    }
                    for (value, freq) in row1.iter_mut().zip(buf.iter()) {
                        *value = freq.im;
                    }
                    Ok::<_, ()>(())
                },
            )
            .ok()
    }

    fn transform_psf_channel(
        &self,
        kernel: &DiffusionKernel,
        c: usize,
        inv_norm: f64,
        row_spectra: &mut [f64],
        columns: &mut [f64],
        cancelled: &AtomicBool,
    ) -> Option<()> {
        self.transform_psf_rows(kernel, c, inv_norm, row_spectra, cancelled)?;
        let Self { ny, half_w, .. } = *self;
        columns
            .par_chunks_mut(2 * ny)
            .enumerate()
            .try_for_each_init(
                || (vec![Complex::default(); ny], vec![Complex::default(); ny]),
                |(buf, scratch), (pair, cols)| {
                    check_cancelled(cancelled)?;
                    let (col0, col1) = cols.split_at_mut(ny);
                    let k = 2 * pair;
                    buf.fill(Complex::default());
                    for (y, row) in row_spectra.chunks_exact(half_w).enumerate() {
                        let im = if col1.is_empty() { 0.0 } else { row[k + 1] };
                        buf[y] = Complex::new(row[k], im);
                        if y > 0 {
                            buf[ny - y] = buf[y];
                        }
                    }
                    self.col_fwd.execute(buf, scratch);
                    for (value, freq) in col0.iter_mut().zip(buf.iter()) {
                        *value = freq.re;
                    }
                    for (value, freq) in col1.iter_mut().zip(buf.iter()) {
                        *value = freq.im;
                    }
                    Ok::<_, ()>(())
                },
            )
            .ok()
    }

    fn real_rows_forward(
        &self,
        spec: &mut [Complex],
        cancelled: &AtomicBool,
        fill_pair: impl Fn(usize, bool, &mut [Complex]) + Sync,
    ) -> Option<()> {
        let nx = self.nx;
        let half_w = self.half_w;
        spec.par_chunks_mut(2 * half_w)
            .enumerate()
            .try_for_each_init(
                || (vec![Complex::default(); nx], vec![Complex::default(); nx]),
                |(buf, scratch), (pair, out)| {
                    check_cancelled(cancelled)?;
                    let (row0, row1) = out.split_at_mut(half_w);
                    fill_pair(2 * pair, !row1.is_empty(), buf);
                    self.row_fwd.execute(buf, scratch);
                    let unpack = |(zk, znk): (&Complex, &Complex)| {
                        [
                            Complex::new(0.5 * (zk.re + znk.re), 0.5 * (zk.im - znk.im)),
                            Complex::new(0.5 * (zk.im + znk.im), 0.5 * (znk.re - zk.re)),
                        ]
                    };
                    let bins = || buf[1..half_w].iter().zip(buf[nx / 2..].iter().rev());
                    row0[0] = Complex::new(buf[0].re, 0.0);
                    if row1.is_empty() {
                        for (a, bin) in row0[1..].iter_mut().zip(bins()) {
                            *a = unpack(bin)[0];
                        }
                    } else {
                        row1[0] = Complex::new(buf[0].im, 0.0);
                        for ((a, b), bin) in row0[1..].iter_mut().zip(&mut row1[1..]).zip(bins()) {
                            [*a, *b] = unpack(bin);
                        }
                    }
                    Ok::<_, ()>(())
                },
            )
            .ok()
    }

    fn convolve_columns(
        &self,
        columns: &mut [Complex],
        psf: &[f64],
        cancelled: &AtomicBool,
    ) -> Option<()> {
        columns
            .par_chunks_exact_mut(self.ny)
            .zip(psf.par_chunks_exact(self.ny))
            .try_for_each_init(
                || vec![Complex::default(); self.ny],
                |scratch, (col, psf)| {
                    check_cancelled(cancelled)?;
                    self.col_fwd.execute(col, scratch);
                    for (value, &weight) in col.iter_mut().zip(psf) {
                        *value = value.scale(weight);
                    }
                    self.col_inv.execute(col, scratch);
                    Ok::<_, ()>(())
                },
            )
            .ok()
    }

    /// Convolve `columns` against an uncached channel's even `row_spectra` on the fly,
    /// avoiding the `half_w * ny * 8` full-column PSF buffer allocation.
    fn convolve_columns_from_rows(
        &self,
        columns: &mut [Complex],
        row_spectra: &[f64],
        cancelled: &AtomicBool,
    ) -> Option<()> {
        let Self { ny, half_w, .. } = *self;
        columns
            .par_chunks_mut(2 * ny)
            .enumerate()
            .try_for_each_init(
                || (vec![Complex::default(); ny], vec![Complex::default(); ny]),
                |(psf_buf, scratch), (pair, cols)| {
                    check_cancelled(cancelled)?;
                    let (col0, col1) = cols.split_at_mut(ny);
                    let k = 2 * pair;
                    psf_buf.fill(Complex::default());
                    for (y, row) in row_spectra.chunks_exact(half_w).enumerate() {
                        let im = if col1.is_empty() { 0.0 } else { row[k + 1] };
                        psf_buf[y] = Complex::new(row[k], im);
                        if y > 0 {
                            psf_buf[ny - y] = psf_buf[y];
                        }
                    }
                    self.col_fwd.execute(psf_buf, scratch);

                    self.col_fwd.execute(col0, scratch);
                    for (value, freq) in col0.iter_mut().zip(psf_buf.iter()) {
                        *value = value.scale(freq.re);
                    }
                    self.col_inv.execute(col0, scratch);

                    if !col1.is_empty() {
                        self.col_fwd.execute(col1, scratch);
                        for (value, freq) in col1.iter_mut().zip(psf_buf.iter()) {
                            *value = value.scale(freq.im);
                        }
                        self.col_inv.execute(col1, scratch);
                    }
                    Ok::<_, ()>(())
                },
            )
            .ok()
    }

    #[allow(clippy::too_many_arguments)]
    fn real_rows_inverse_blend(
        &self,
        spec: &[Complex],
        dst_rows: &mut [Channels],
        width: usize,
        pad_left: usize,
        channel: usize,
        keep: f64,
        p_s: f64,
        cancelled: &AtomicBool,
    ) -> Option<()> {
        let nx = self.nx;
        let half_w = self.half_w;
        dst_rows
            .par_chunks_mut(2 * width)
            .zip(spec.par_chunks(2 * half_w))
            .try_for_each_init(
                || (vec![Complex::default(); nx], vec![Complex::default(); nx]),
                |(buf, scratch), (out, rows)| {
                    check_cancelled(cancelled)?;
                    let (row0, row1) = rows.split_at(half_w);
                    // DC and Nyquist bins of each real row have no imaginary component.
                    for k in [0, nx / 2] {
                        buf[k] = Complex::new(row0[k].re, row1.get(k).map_or(0.0, |v| v.re));
                    }
                    for (k, &a) in row0.iter().enumerate().take(nx / 2).skip(1) {
                        let b = row1.get(k).copied().unwrap_or_default();
                        buf[k] = Complex::new(a.re - b.im, a.im + b.re);
                        buf[nx - k] = Complex::new(a.re + b.im, -a.im + b.re);
                    }
                    self.row_inv.execute(buf, scratch);
                    let (out0, out1) = out.split_at_mut(width);
                    let cropped = &buf[pad_left..pad_left + width];
                    for (dst, value) in out0.iter_mut().zip(cropped) {
                        dst[channel] = keep * dst[channel] + p_s * value.re;
                    }
                    for (dst, value) in out1.iter_mut().zip(cropped) {
                        dst[channel] = keep * dst[channel] + p_s * value.im;
                    }
                    Ok::<_, ()>(())
                },
            )
            .ok()
    }
}

/// Scatter a horizontal strip `y0 .. y0 + strip_h` of row spectra (`strip_h × half_w`)
/// into column-major `col_major` (`half_w × ny`). Zeroes `active_rows..ny` on the first strip.
#[allow(clippy::too_many_arguments)]
fn transpose_strip_to_cols(
    row_strip: &[Complex],
    half_w: usize,
    col_major: &mut [Complex],
    ny: usize,
    y0: usize,
    strip_h: usize,
    active_rows: usize,
    cancelled: &AtomicBool,
) -> Option<()> {
    const BLOCK: usize = 32;
    col_major
        .par_chunks_mut(BLOCK * ny)
        .enumerate()
        .try_for_each(|(band, cols)| {
            check_cancelled(cancelled)?;
            if y0 == 0 {
                for col in cols.chunks_exact_mut(ny) {
                    col[active_rows..].fill(Complex::default());
                }
            }
            let k_start = band * BLOCK;
            let band_width = cols.len() / ny;
            for block_dy in (0..strip_h).step_by(BLOCK) {
                for dy in block_dy..(block_dy + BLOCK).min(strip_h) {
                    let offset = dy * half_w + k_start;
                    let dst_y = y0 + dy;
                    for (col, &value) in cols
                        .chunks_exact_mut(ny)
                        .zip(&row_strip[offset..offset + band_width])
                    {
                        col[dst_y] = value;
                    }
                }
            }
            Ok::<_, ()>(())
        })
        .ok()
}

/// Gather rows `src_y0 .. src_y0 + strip_h` from column-major `col_major` (`half_w × ny`)
/// into row-major `row_strip` (`strip_h × half_w`).
fn transpose_cols_to_strip(
    col_major: &[Complex],
    ny: usize,
    row_strip: &mut [Complex],
    half_w: usize,
    src_y0: usize,
    strip_h: usize,
    cancelled: &AtomicBool,
) -> Option<()> {
    const ROW_GROUP: usize = 8;
    const COL_BLOCK: usize = 32;
    row_strip[..strip_h * half_w]
        .par_chunks_mut(ROW_GROUP * half_w)
        .enumerate()
        .try_for_each(|(group, rows)| {
            check_cancelled(cancelled)?;
            let dy_base = group * ROW_GROUP;
            let count = rows.len() / half_w;
            let y_start = src_y0 + dy_base;
            for k_block in (0..half_w).step_by(COL_BLOCK) {
                let k_end = (k_block + COL_BLOCK).min(half_w);
                for k in k_block..k_end {
                    let col = &col_major[k * ny + y_start..][..count];
                    for (dy, &value) in col.iter().enumerate() {
                        rows[dy * half_w + k] = value;
                    }
                }
            }
            Ok::<_, ()>(())
        })
        .ok()
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct PsfCacheKey {
    family: DiffusionFilterFamily,
    spatial_scale: u64,
    halo_warmth: u64,
    pixel_um: u64,
    full_dims: [u32; 2],
    nx: usize,
    ny: usize,
}

impl PsfCacheKey {
    fn new(
        settings: DiffusionFilterSettings,
        pixel_um: f64,
        full_dims: [u32; 2],
        plan: &FftPlan2d,
    ) -> Self {
        Self {
            family: settings.family,
            spatial_scale: settings.spatial_scale.to_bits(),
            halo_warmth: settings.halo_warmth.to_bits(),
            pixel_um: pixel_um.to_bits(),
            full_dims,
            nx: plan.nx,
            ny: plan.ny,
        }
    }
}

struct PsfSpectrum {
    shared_channels: bool,
    columns: Vec<Vec<f64>>,
}

impl PsfSpectrum {
    fn new(kernel: &DiffusionKernel, plan: &FftPlan2d, cancelled: &AtomicBool) -> Option<Self> {
        let columns = if kernel.shared_channels {
            Self::transform_channels::<1>(kernel, plan, cancelled)?
        } else {
            Self::transform_channels::<3>(kernel, plan, cancelled)?
        };
        Some(Self {
            shared_channels: kernel.shared_channels,
            columns,
        })
    }

    fn transform_channels<const N: usize>(
        kernel: &DiffusionKernel,
        plan: &FftPlan2d,
        cancelled: &AtomicBool,
    ) -> Option<Vec<Vec<f64>>> {
        let inv = kernel.normalization::<N>(cancelled)?;
        let mut row_spectra = vec![0.0; (kernel.radius + 1) * plan.half_w];
        (0..N)
            .map(|c| {
                let mut columns = vec![0.0; plan.ny * plan.half_w];
                plan.transform_psf_channel(
                    kernel,
                    c,
                    inv[c],
                    &mut row_spectra,
                    &mut columns,
                    cancelled,
                )?;
                Some(columns)
            })
            .collect()
    }

    fn channel(&self, c: usize) -> &[f64] {
        &self.columns[if self.shared_channels { 0 } else { c }]
    }

    fn bytes(&self) -> usize {
        self.columns
            .iter()
            .map(|col| col.len() * size_of::<f64>())
            .sum()
    }
}

#[derive(Default)]
struct PsfCacheState {
    // Most recently used entry first.
    slots: [Option<(PsfCacheKey, Arc<PsfSpectrum>)>; 2],
    in_flight: Vec<PsfCacheKey>,
}

impl PsfCacheState {
    fn lookup(&mut self, key: PsfCacheKey) -> Option<Arc<PsfSpectrum>> {
        let index = self.slots.iter().position(|slot| {
            slot.as_ref()
                .is_some_and(|(cached_key, _)| *cached_key == key)
        })?;
        self.slots.swap(0, index);
        self.slots[0]
            .as_ref()
            .map(|(_, spectrum)| Arc::clone(spectrum))
    }

    fn remove_in_flight(&mut self, key: PsfCacheKey) {
        if let Some(pos) = self.in_flight.iter().position(|&k| k == key) {
            self.in_flight.swap_remove(pos);
        }
    }
}

struct PsfCache {
    state: Mutex<PsfCacheState>,
    ready: Condvar,
}

impl Default for PsfCache {
    fn default() -> Self {
        Self::new()
    }
}

struct InFlightGuard<'a> {
    cache: &'a PsfCache,
    key: PsfCacheKey,
    active: bool,
}

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            if let Ok(mut state) = self.cache.state.lock() {
                state.remove_in_flight(self.key);
            }
            self.cache.ready.notify_all();
        }
    }
}

impl PsfCache {
    const MAX_ENTRY_BYTES: usize = 64 * 1024 * 1024;

    const fn new() -> Self {
        Self {
            state: Mutex::new(PsfCacheState {
                slots: [None, None],
                in_flight: Vec::new(),
            }),
            ready: Condvar::new(),
        }
    }

    fn fits(spec_len: usize, channels: usize) -> bool {
        spec_len <= Self::MAX_ENTRY_BYTES / (channels * size_of::<f64>())
    }

    #[cfg(test)]
    fn lookup(&self, key: PsfCacheKey) -> Option<Arc<PsfSpectrum>> {
        self.state.lock().unwrap().lookup(key)
    }

    fn get_or_compute(
        &self,
        key: PsfCacheKey,
        cancelled: &AtomicBool,
        mut compute: impl FnMut() -> Option<PsfSpectrum>,
    ) -> Option<Arc<PsfSpectrum>> {
        loop {
            check_cancelled(cancelled).ok()?;
            let mut state = self.state.lock().unwrap();
            if let Some(spectrum) = state.lookup(key) {
                return Some(spectrum);
            }
            if state.in_flight.contains(&key) {
                // A Rayon leader can run another tile while joining its FFT tasks.
                // Blocking that tile on the leader would deadlock the same worker.
                if rayon::current_thread_index().is_some() {
                    drop(state);
                    return compute().map(Arc::new);
                }
                while state.in_flight.contains(&key) {
                    if cancelled.load(std::sync::atomic::Ordering::Relaxed) {
                        return None;
                    }
                    let (next_state, _) = self
                        .ready
                        .wait_timeout(state, Duration::from_millis(20))
                        .unwrap();
                    state = next_state;
                    if let Some(spectrum) = state.lookup(key) {
                        return Some(spectrum);
                    }
                }
                // The leader finished without publishing (e.g. cancelled); retry as leader.
                continue;
            }
            state.in_flight.push(key);
            drop(state);

            let mut guard = InFlightGuard {
                cache: self,
                key,
                active: true,
            };
            let computed = compute()?;
            check_cancelled(cancelled).ok()?;
            let spectrum = Arc::new(computed);
            let mut state = self.state.lock().unwrap();
            state.remove_in_flight(key);
            guard.active = false;
            if cancelled.load(std::sync::atomic::Ordering::Relaxed) {
                self.ready.notify_all();
                return None;
            }
            if let Some(existing) = state.lookup(key) {
                self.ready.notify_all();
                return Some(existing);
            }
            if spectrum.bytes() <= Self::MAX_ENTRY_BYTES {
                state.slots[1] = state.slots[0].take();
                state.slots[0] = Some((key, Arc::clone(&spectrum)));
            }
            self.ready.notify_all();
            return Some(spectrum);
        }
    }
}

static PSF_CACHE: PsfCache = PsfCache::new();

enum PsfSource {
    Spectrum(Arc<PsfSpectrum>),
    // Large kernels evaluate row spectra per channel and convolve columns on the fly.
    Uncached {
        inv_norm: [f64; 3],
        row_spectra: Vec<f64>,
        rows_ready: bool,
    },
}

impl PsfSource {
    fn new(
        kernel: &DiffusionKernel,
        plan: &FftPlan2d,
        key: PsfCacheKey,
        cancelled: &AtomicBool,
    ) -> Option<Self> {
        let len = plan.ny * plan.half_w;
        let channels = if kernel.shared_channels { 1 } else { 3 };
        if !PsfCache::fits(len, channels) {
            return Self::uncached(kernel, plan, cancelled);
        }
        PSF_CACHE
            .get_or_compute(key, cancelled, || PsfSpectrum::new(kernel, plan, cancelled))
            .map(Self::Spectrum)
    }

    fn uncached(
        kernel: &DiffusionKernel,
        plan: &FftPlan2d,
        cancelled: &AtomicBool,
    ) -> Option<Self> {
        Some(Self::Uncached {
            inv_norm: if kernel.shared_channels {
                [kernel.normalization::<1>(cancelled)?[0]; 3]
            } else {
                kernel.normalization::<3>(cancelled)?
            },
            row_spectra: vec![0.0; (kernel.radius + 1) * plan.half_w],
            rows_ready: false,
        })
    }

    fn convolve(
        &mut self,
        c: usize,
        kernel: &DiffusionKernel,
        plan: &FftPlan2d,
        col_major: &mut [Complex],
        cancelled: &AtomicBool,
    ) -> Option<()> {
        match self {
            Self::Spectrum(psf) => plan.convolve_columns(col_major, psf.channel(c), cancelled),
            Self::Uncached {
                inv_norm,
                row_spectra,
                rows_ready,
            } => {
                if !*rows_ready {
                    plan.transform_psf_rows(kernel, c, inv_norm[c], row_spectra, cancelled)?;
                    *rows_ready = kernel.shared_channels;
                }
                plan.convolve_columns_from_rows(col_major, row_spectra, cancelled)
            }
        }
    }
}

fn direct_fft_working_bytes(
    buf_w: usize,
    buf_h: usize,
    radius: usize,
    shared_channels: bool,
) -> u64 {
    let nx = next_smooth_even(buf_w) as u64;
    let ny = next_smooth_235(buf_h) as u64;
    let half_w = nx / 2 + 1;
    let spec_len = half_w * ny;
    let channels: u64 = if shared_channels { 1 } else { 3 };
    let real_bytes = size_of::<f64>() as u64;
    let complex_bytes = size_of::<Complex>() as u64;

    let col_major = spec_len * complex_bytes;
    let row_strip = (STRIP_ROWS as u64).min(ny) * half_w * complex_bytes;
    let even_rows = (radius as u64 + 1) * half_w * real_bytes;
    let spectrum = spec_len * real_bytes;
    let cache_limit = PsfCache::MAX_ENTRY_BYTES as u64;

    let psf_bytes = if channels * spectrum <= cache_limit {
        channels * spectrum + even_rows.max(row_strip)
    } else {
        even_rows + row_strip
    };
    let thread_scratch = rayon::current_num_threads() as u64 * 2 * nx.max(ny) * complex_bytes;
    let source_indices = (buf_w as u64 + buf_h as u64) * size_of::<usize>() as u64;
    col_major + psf_bytes + thread_scratch + FftPlan2d::scratch_bytes(nx, ny) + source_indices
}

pub(super) const SAMPLE_BLOCK_SIDE: u32 = ols::DEFAULT_OLS_BLOCK as u32;
pub(super) const MAX_CACHED_SAMPLE_BLOCKS: usize = 9;
pub(super) const OLS_TILE_SIDE: u32 = (ols::MAX_ACC_W * ols::DEFAULT_OLS_BLOCK) as u32;
pub(super) const OLS_TILE_HEIGHT: u32 = (ols::MAX_ACC_H * ols::DEFAULT_OLS_BLOCK) as u32;

pub(super) fn fits_direct_fft(
    dims: [u32; 2],
    settings: DiffusionFilterSettings,
    pixel_um: f64,
    full_dims: [u32; 2],
) -> bool {
    direct_fft_scratch_bytes(dims, settings, pixel_um, full_dims) <= DIRECT_FFT_BUDGET_BYTES
}

pub(super) fn direct_fft_scratch_bytes(
    [width, height]: [u32; 2],
    settings: DiffusionFilterSettings,
    pixel_um: f64,
    full_dims: [u32; 2],
) -> u64 {
    let radius = radius_px(settings, pixel_um, full_dims) as usize;
    if radius == 0 || width == 0 || height == 0 {
        return 0;
    }
    let buf_w = width as usize + 2 * radius;
    let buf_h = height as usize + 2 * radius;
    direct_fft_working_bytes(buf_w, buf_h, radius, effective_warmth(settings) == 0.0)
}

fn direct_fft_progress_steps(buf_h: usize, out_h: usize) -> u64 {
    let strip_cap = STRIP_ROWS.min(buf_h);
    // PSF preparation, then forward strips, columns and inverse strips per channel.
    1 + 3 * (buf_h.div_ceil(strip_cap) + 1 + out_h.div_ceil(strip_cap)) as u64
}

pub(super) fn full_frame_progress_steps(
    dims: [u32; 2],
    settings: DiffusionFilterSettings,
    pixel_um: f64,
) -> u64 {
    let radius = radius_px(settings, pixel_um, dims) as usize;
    if radius == 0 {
        return 0;
    }
    let height = dims[1] as usize;
    direct_fft_progress_steps(height + 2 * radius, height)
}

/// Estimate peak FFT scratch for a materialized region, including the one
/// original channel retained while the in-place OLS path writes its results.
pub(super) fn scratch_bytes(
    [width, height]: [u32; 2],
    settings: DiffusionFilterSettings,
    pixel_um: f64,
    full_dims: [u32; 2],
    reflect: BoundaryReflect,
) -> u64 {
    let radius = radius_px(settings, pixel_um, full_dims) as usize;
    if radius == 0 || width == 0 || height == 0 {
        return 0;
    }
    let [buf_w, buf_h] = reflect.padded_dims([width as usize, height as usize], radius);
    let shared_channels = effective_warmth(settings) == 0.0;
    let direct = direct_fft_working_bytes(buf_w, buf_h, radius, shared_channels);
    if direct <= DIRECT_FFT_BUDGET_BYTES {
        direct
    } else {
        ols::working_bytes(width, height, radius)
            + u64::from(width) * u64::from(height) * size_of::<f64>() as u64
    }
}

pub(super) fn windowed_scratch_bytes(
    [width, height]: [u32; 2],
    settings: DiffusionFilterSettings,
    pixel_um: f64,
    full_dims: [u32; 2],
    window_fill_bytes: u64,
) -> u64 {
    let radius = radius_px(settings, pixel_um, full_dims);
    if radius == 0 || width == 0 || height == 0 {
        return 0;
    }
    let halo = [
        width.saturating_add(2 * radius),
        height.saturating_add(2 * radius),
    ];
    let direct = direct_fft_scratch_bytes([width, height], settings, pixel_um, full_dims);
    let (working, window) = if direct <= DIRECT_FFT_BUDGET_BYTES {
        // The direct path fills its window before allocating FFT buffers.
        (direct.max(window_fill_bytes), halo)
    } else {
        (
            ols::working_bytes(width, height, radius as usize) + window_fill_bytes,
            [2 * SAMPLE_BLOCK_SIDE - 1; 2],
        )
    };
    let max_blocks = |len: u32, full: u32| {
        len.min(full)
            .saturating_add(SAMPLE_BLOCK_SIDE - 1)
            .div_ceil(SAMPLE_BLOCK_SIDE)
            .min(full.div_ceil(SAMPLE_BLOCK_SIDE))
    };
    let blocks = u64::from(max_blocks(window[0], full_dims[0]))
        * u64::from(max_blocks(window[1], full_dims[1]));
    working + sample_cache_bytes(full_dims, blocks.max(MAX_CACHED_SAMPLE_BLOCKS as u64))
}

pub(super) fn sample_cache_bytes(full_dims: [u32; 2], blocks: u64) -> u64 {
    let frame_blocks = full_dims.map(|dim| u64::from(dim.div_ceil(SAMPLE_BLOCK_SIDE)));
    blocks.min(frame_blocks[0] * frame_blocks[1])
        * full_dims
            .map(|dim| u64::from(dim.min(SAMPLE_BLOCK_SIDE)))
            .into_iter()
            .product::<u64>()
        * size_of::<Channels>() as u64
}

#[derive(Clone, Copy)]
pub(super) struct WindowConvolution {
    out_rect: [u32; 4],
    settings: DiffusionFilterSettings,
    pixel_um: f64,
    full_dims: [u32; 2],
    use_ols: bool,
}

impl WindowConvolution {
    pub(super) fn new(
        out_rect: [u32; 4],
        settings: DiffusionFilterSettings,
        pixel_um: f64,
        full_dims: [u32; 2],
    ) -> Self {
        let dims = [out_rect[2], out_rect[3]];
        let use_ols = !fits_direct_fft(dims, settings, pixel_um, full_dims);
        Self {
            out_rect,
            settings,
            pixel_um,
            full_dims,
            use_ols,
        }
    }

    #[cfg(test)]
    pub(super) fn use_ols_for_test(&mut self) {
        self.use_ols = true;
    }

    pub(super) fn steps(self) -> u64 {
        let [_, _, width, height] = self.out_rect;
        if width == 0 || height == 0 {
            return 0;
        }
        let radius = radius_px(self.settings, self.pixel_um, self.full_dims) as usize;
        if radius == 0 {
            return 1;
        }
        if self.use_ols {
            1 + ols::progress_steps(
                width,
                height,
                radius,
                ols::DEFAULT_OLS_BLOCK,
                effective_warmth(self.settings) == 0.0,
            )
        } else {
            1 + direct_fft_progress_steps(height as usize + 2 * radius, height as usize)
        }
    }
}

/// Apply the diffusion filter in-place on `pixels` (`width × height`) using exact 2D FFT
/// convolution of Python `3bb2c2d`'s radial exponential PSF, automatically switching to
/// exact 2D partitioned Overlap-Save when direct FFT would exceed `DIRECT_FFT_BUDGET_BYTES`.
#[allow(clippy::too_many_arguments)]
pub(super) fn apply_cancellable(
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
    let [buf_w, buf_h] = reflect.padded_dims([width, height], r);

    if direct_fft_working_bytes(buf_w, buf_h, r, kernel.shared_channels) > DIRECT_FFT_BUDGET_BYTES {
        let inv_norm = kernel.normalization::<3>(cancelled)?;
        return ols::apply_in_place_ols(
            pixels,
            width,
            height,
            &kernel,
            inv_norm,
            reflect,
            ols::DEFAULT_OLS_BLOCK,
            cancelled,
        );
    }

    apply_direct(
        pixels,
        [width, height],
        &kernel,
        settings,
        pixel_um,
        full_dims,
        reflect,
        cancelled,
        &mut || {},
    )
}

pub(super) fn apply_full_frame_with_progress(
    pixels: &mut [Channels],
    dims: [u32; 2],
    settings: DiffusionFilterSettings,
    pixel_um: f64,
    cancelled: &AtomicBool,
    on_step: &mut dyn FnMut(),
) -> Option<()> {
    check_cancelled(cancelled).ok()?;
    let Some(kernel) = DiffusionKernel::new(settings, pixel_um, dims) else {
        return Some(());
    };
    apply_direct(
        pixels,
        dims.map(|v| v as usize),
        &kernel,
        settings,
        pixel_um,
        dims,
        BoundaryReflect::ALL,
        cancelled,
        on_step,
    )
}

#[allow(clippy::too_many_arguments)]
fn apply_direct(
    pixels: &mut [Channels],
    [width, height]: [usize; 2],
    kernel: &DiffusionKernel,
    settings: DiffusionFilterSettings,
    pixel_um: f64,
    full_dims: [u32; 2],
    reflect: BoundaryReflect,
    cancelled: &AtomicBool,
    on_step: &mut dyn FnMut(),
) -> Option<()> {
    let r = kernel.radius;
    let pad_left = if reflect.left { r } else { 0 };
    let pad_top = if reflect.top { r } else { 0 };
    let [buf_w, buf_h] = reflect.padded_dims([width, height], r);
    let plan = FftPlan2d::new(buf_w, buf_h);
    let key = PsfCacheKey::new(settings, pixel_um, full_dims, &plan);
    let mut psf = PsfSource::new(kernel, &plan, key, cancelled)?;
    on_step();
    let half_w = plan.half_w;
    let strip_cap = STRIP_ROWS.min(buf_h.max(height));
    let mut row_strip = vec![Complex::default(); strip_cap * half_w];
    let mut col_major = vec![Complex::default(); half_w * plan.ny];
    let source_x: Vec<_> = (0..buf_w)
        .map(|x| reflect_index(x as isize - pad_left as isize, width))
        .collect();
    let source_y = |y: usize| reflect_index(y as isize - pad_top as isize, height);
    let keep = 1.0 - kernel.p_s;
    let p_s = kernel.p_s;

    for c in 0..3 {
        check_cancelled(cancelled).ok()?;
        for y0 in (0..buf_h).step_by(strip_cap) {
            let strip_h = (buf_h - y0).min(strip_cap);
            let strip = &mut row_strip[..strip_h * half_w];
            plan.real_rows_forward(strip, cancelled, |dy, has_next, row| {
                let y = y0 + dy;
                let row0 = &pixels[source_y(y) * width..][..width];
                let row1 = &pixels[source_y(y + usize::from(has_next)) * width..][..width];
                if has_next {
                    for (slot, &x) in row.iter_mut().zip(&source_x) {
                        *slot = Complex::new(row0[x][c], row1[x][c]);
                    }
                } else {
                    for (slot, &x) in row.iter_mut().zip(&source_x) {
                        *slot = Complex::new(row0[x][c], 0.0);
                    }
                }
                row[buf_w..].fill(Complex::default());
            })?;
            transpose_strip_to_cols(
                strip,
                half_w,
                &mut col_major,
                plan.ny,
                y0,
                strip_h,
                buf_h,
                cancelled,
            )?;
            on_step();
        }

        psf.convolve(c, kernel, &plan, &mut col_major, cancelled)?;
        on_step();

        for y0 in (0..height).step_by(strip_cap) {
            let strip_h = (height - y0).min(strip_cap);
            transpose_cols_to_strip(
                &col_major,
                plan.ny,
                &mut row_strip,
                half_w,
                pad_top + y0,
                strip_h,
                cancelled,
            )?;
            let spec = &row_strip[..strip_h * half_w];
            let dst_rows = &mut pixels[y0 * width..(y0 + strip_h) * width];
            plan.real_rows_inverse_blend(spec, dst_rows, width, pad_left, c, keep, p_s, cancelled)?;
            on_step();
        }
    }

    check_cancelled(cancelled).ok()
}

/// Compute exact optical diffusion over `out_rect = [ox, oy, ow, oh]` inside `full_dims`,
/// pulling input samples on demand via `prepare_window` + `sample` without materializing
/// a full-halo input buffer. Automatically uses Slim Direct 2D FFT below
/// `DIRECT_FFT_BUDGET_BYTES` and 2D Partitioned Overlap-Save above it.
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
fn convolve_windowed_cancellable<S: Sync>(
    out_rect: [u32; 4],
    settings: DiffusionFilterSettings,
    pixel_um: f64,
    full_dims: [u32; 2],
    cancelled: &AtomicBool,
    prepare_window: impl FnMut([u32; 4], &AtomicBool) -> Option<S>,
    sample: impl Fn(&S, u32, u32) -> Channels + Sync,
) -> Option<Vec<Channels>> {
    WindowConvolution::new(out_rect, settings, pixel_um, full_dims).run(
        cancelled,
        prepare_window,
        sample,
        &mut || {},
    )
}

impl WindowConvolution {
    pub(super) fn run<S: Sync>(
        self,
        cancelled: &AtomicBool,
        mut prepare_window: impl FnMut([u32; 4], &AtomicBool) -> Option<S>,
        sample: impl Fn(&S, u32, u32) -> Channels + Sync,
        on_step: &mut dyn FnMut(),
    ) -> Option<Vec<Channels>> {
        check_cancelled(cancelled).ok()?;
        let Self {
            out_rect,
            settings,
            pixel_um,
            full_dims,
            use_ols,
        } = self;
        let [ox, oy, ow, oh] = out_rect;
        let len = (ow as usize).checked_mul(oh as usize)?;
        if len == 0 {
            return Some(Vec::new());
        }
        let Some(kernel) = DiffusionKernel::new(settings, pixel_um, full_dims) else {
            let state = prepare_window(out_rect, cancelled)?;
            let mut out = vec![[0.0; 3]; len];
            out.par_chunks_exact_mut(ow as usize)
                .enumerate()
                .try_for_each(|(dy, row)| {
                    check_cancelled(cancelled)?;
                    let gy = oy + dy as u32;
                    for (dx, dst) in row.iter_mut().enumerate() {
                        *dst = sample(&state, ox + dx as u32, gy);
                    }
                    Ok::<_, ()>(())
                })
                .ok()?;
            on_step();
            return Some(out);
        };

        let r = kernel.radius;
        let ow_u = ow as usize;
        let oh_u = oh as usize;
        let buf_w = ow_u + 2 * r;
        let buf_h = oh_u + 2 * r;

        let mut out = vec![[0.0; 3]; len];
        if use_ols {
            let inv_norm = kernel.normalization::<3>(cancelled)?;
            on_step();
            ols::convolve_windowed_ols(
                &mut out,
                out_rect,
                &kernel,
                inv_norm,
                full_dims,
                ols::DEFAULT_OLS_BLOCK,
                cancelled,
                &mut prepare_window,
                &sample,
                on_step,
            )?;
            return Some(out);
        }

        let [fw, fh] = full_dims;
        let source_x: Vec<u32> = (0..buf_w)
            .map(|u| reflect_index(ox as isize + u as isize - r as isize, fw as usize) as u32)
            .collect();
        let source_y: Vec<u32> = (0..buf_h)
            .map(|v| reflect_index(oy as isize + v as isize - r as isize, fh as usize) as u32)
            .collect();
        let min_x = *source_x.iter().min().unwrap();
        let max_x = *source_x.iter().max().unwrap();
        let min_y = *source_y.iter().min().unwrap();
        let max_y = *source_y.iter().max().unwrap();
        let state = prepare_window(
            [min_x, min_y, max_x - min_x + 1, max_y - min_y + 1],
            cancelled,
        )?;

        // Initialize `out` with the unblurred interior pixels so `real_rows_inverse_blend`
        // blends `(1 - p_s) * orig + p_s * blurred` directly in place.
        out.par_chunks_exact_mut(ow_u)
            .enumerate()
            .try_for_each(|(dy, row)| {
                check_cancelled(cancelled)?;
                let gy = oy + dy as u32;
                for (dx, dst) in row.iter_mut().enumerate() {
                    *dst = sample(&state, ox + dx as u32, gy);
                }
                Ok::<_, ()>(())
            })
            .ok()?;

        on_step();
        let plan = FftPlan2d::new(buf_w, buf_h);
        let key = PsfCacheKey::new(settings, pixel_um, full_dims, &plan);
        let mut psf = PsfSource::new(&kernel, &plan, key, cancelled)?;
        on_step();
        let half_w = plan.half_w;
        let strip_cap = STRIP_ROWS.min(buf_h);
        let mut row_strip = vec![Complex::default(); strip_cap * half_w];
        let mut col_major = vec![Complex::default(); half_w * plan.ny];
        let keep = 1.0 - kernel.p_s;
        let p_s = kernel.p_s;

        for c in 0..3 {
            check_cancelled(cancelled).ok()?;
            for y0 in (0..buf_h).step_by(strip_cap) {
                let strip_h = (buf_h - y0).min(strip_cap);
                let strip = &mut row_strip[..strip_h * half_w];
                plan.real_rows_forward(strip, cancelled, |dy, has_next, row| {
                    let sy0 = source_y[y0 + dy];
                    let sy1 = source_y[(y0 + dy + usize::from(has_next)).min(buf_h - 1)];
                    if has_next {
                        for (slot, &sx) in row.iter_mut().zip(&source_x) {
                            *slot = Complex::new(
                                sample(&state, sx, sy0)[c],
                                sample(&state, sx, sy1)[c],
                            );
                        }
                    } else {
                        for (slot, &sx) in row.iter_mut().zip(&source_x) {
                            *slot = Complex::new(sample(&state, sx, sy0)[c], 0.0);
                        }
                    }
                    row[buf_w..].fill(Complex::default());
                })?;
                transpose_strip_to_cols(
                    strip,
                    half_w,
                    &mut col_major,
                    plan.ny,
                    y0,
                    strip_h,
                    buf_h,
                    cancelled,
                )?;
                on_step();
            }

            psf.convolve(c, &kernel, &plan, &mut col_major, cancelled)?;
            on_step();

            for y0 in (0..oh_u).step_by(strip_cap) {
                let strip_h = (oh_u - y0).min(strip_cap);
                transpose_cols_to_strip(
                    &col_major,
                    plan.ny,
                    &mut row_strip,
                    half_w,
                    r + y0,
                    strip_h,
                    cancelled,
                )?;
                let spec = &row_strip[..strip_h * half_w];
                let dst_rows = &mut out[y0 * ow_u..(y0 + strip_h) * ow_u];
                plan.real_rows_inverse_blend(spec, dst_rows, ow_u, r, c, keep, p_s, cancelled)?;
                on_step();
            }
        }

        check_cancelled(cancelled).ok()?;
        Some(out)
    }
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
    fn diffusion_conserves_energy() {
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
    }

    #[test]
    fn packed_ffts_match_direct_convolution_for_odd_and_even_shapes() {
        let pixel_um = 40.0;
        let cancelled = AtomicBool::new(false);
        for (width, height, radius) in [(23, 19, 8), (22, 20, 9), (13, 12, 5), (1, 2, 1), (1, 1, 1)]
        {
            let full_dims = [width as u32, height as u32];
            for (family, shared) in [
                (DiffusionFilterFamily::Glimmerglass, true),
                (DiffusionFilterFamily::BlackProMist, false),
            ] {
                let settings = DiffusionFilterSettings {
                    enabled: true,
                    family,
                    strength: 0.75,
                    spatial_scale: 1.1,
                    halo_warmth: 0.0,
                };
                let mut src = vec![[0.0; 3]; width * height];
                for y in 0..height {
                    for x in 0..width {
                        src[y * width + x] = [
                            0.05 + 0.02 * x as f64,
                            0.08 + 0.03 * y as f64,
                            0.10 + 0.01 * (x + y) as f64,
                        ];
                    }
                }
                src[(height / 2) * width + width / 2] = [8.0, 6.0, 5.0];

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
                assert_eq!(kernel.shared_channels, shared);
                assert_eq!(kernel.radius, radius);
                let r = radius as isize;
                let side = radius + 1;
                let quad = kernel.psf_quadrants::<3>(&cancelled).unwrap();
                let mut max_err = 0.0_f64;
                for c in 0..3 {
                    for y in 0..height {
                        for x in 0..width {
                            let mut conv = 0.0;
                            for dy in -r..=r {
                                let sy = reflect_index(y as isize + dy, height);
                                let qy = dy.unsigned_abs();
                                for dx in -r..=r {
                                    let sx = reflect_index(x as isize + dx, width);
                                    let qx = dx.unsigned_abs();
                                    conv += src[sy * width + sx][c] * quad[qy * side + qx][c];
                                }
                            }
                            let expected =
                                (1.0 - kernel.p_s) * src[y * width + x][c] + kernel.p_s * conv;
                            max_err = max_err.max((fft_out[y * width + x][c] - expected).abs());
                        }
                    }
                }
                assert!(
                    max_err < 1e-12,
                    "{family:?} {width}x{height}, radius {radius}: FFT vs direct convolution max error {max_err:e}"
                );
            }
        }
    }

    #[test]
    fn psf_cache_reuses_strength_and_keeps_two_recent_spectra() {
        let cache = PsfCache::default();
        let cancelled = AtomicBool::new(false);
        let plan = FftPlan2d::new(32, 30);
        let dims = [24, 20];
        let pixel_um = 40.0;
        let base = DiffusionFilterSettings {
            enabled: true,
            ..DiffusionFilterSettings::default()
        };
        let compute = |settings| {
            let key = PsfCacheKey::new(settings, pixel_um, dims, &plan);
            cache
                .get_or_compute(key, &cancelled, || {
                    let kernel = DiffusionKernel::new(settings, pixel_um, dims).unwrap();
                    PsfSpectrum::new(&kernel, &plan, &cancelled)
                })
                .unwrap()
        };
        let initial = compute(base);
        let enlarger = DiffusionFilterSettings {
            family: DiffusionFilterFamily::CineBloom,
            ..base
        };
        let second = compute(enlarger);
        assert!(!Arc::ptr_eq(&initial, &second));
        assert!(Arc::ptr_eq(
            &initial,
            &compute(DiffusionFilterSettings {
                strength: 1.0,
                ..base
            })
        ));
        assert!(Arc::ptr_eq(&second, &compute(enlarger)));
        let third = compute(DiffusionFilterSettings {
            halo_warmth: 0.25,
            ..base
        });
        assert!(!Arc::ptr_eq(&initial, &third));
        assert!(Arc::ptr_eq(&second, &compute(enlarger)));
        assert!(!Arc::ptr_eq(&initial, &compute(base)));
    }

    #[test]
    fn rayon_worker_computes_an_in_flight_spectrum_without_blocking_the_leader() {
        use std::sync::{atomic::Ordering, mpsc};

        let cache = PsfCache::default();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let leader_cancelled = AtomicBool::new(false);
        let waiter_cancelled = AtomicBool::new(false);
        let dims = [24, 20];
        let pixel_um = 40.0;
        let plan = FftPlan2d::new(32, 30);
        let settings = DiffusionFilterSettings {
            enabled: true,
            ..DiffusionFilterSettings::default()
        };
        let kernel = DiffusionKernel::new(settings, pixel_um, dims).unwrap();
        let key = PsfCacheKey::new(settings, pixel_um, dims, &plan);

        std::thread::scope(|scope| {
            let (in_flight, ready) = mpsc::channel();
            let (finish, may_finish) = mpsc::channel();
            let (done, waiter_done) = mpsc::channel();
            let leader = scope.spawn({
                let pool = &pool;
                let cache = &cache;
                let plan = &plan;
                let kernel = &kernel;
                let leader_cancelled = &leader_cancelled;
                move || {
                    cache.get_or_compute(key, leader_cancelled, || {
                        in_flight.send(()).unwrap();
                        may_finish.recv().unwrap();
                        pool.install(|| PsfSpectrum::new(kernel, plan, leader_cancelled))
                    })
                }
            });
            ready.recv().unwrap();
            let waiter = scope.spawn({
                let pool = &pool;
                let cache = &cache;
                let plan = &plan;
                let kernel = &kernel;
                let waiter_cancelled = &waiter_cancelled;
                move || {
                    let computed = pool.install(|| {
                        cache.get_or_compute(key, waiter_cancelled, || {
                            PsfSpectrum::new(kernel, plan, waiter_cancelled)
                        })
                    });
                    done.send(computed).unwrap();
                }
            });

            // In the deadlocking implementation the only worker parks on
            // this key. Cancel it on timeout so the regression can fail cleanly.
            let result = waiter_done.recv_timeout(Duration::from_secs(3));
            waiter_cancelled.store(true, Ordering::Relaxed);
            finish.send(()).unwrap();
            let published = leader.join().unwrap().unwrap();
            waiter.join().unwrap();
            let computed = result
                .expect("Rayon worker waited on an in-flight PSF")
                .unwrap();
            assert_eq!(computed.channel(0), published.channel(0));
            assert!(Arc::ptr_eq(&published, &cache.lookup(key).unwrap()));
        });
    }

    #[test]
    fn concurrent_cache_misses_deduplicate_work_and_recover_from_cancelled_leader() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let cache = PsfCache::default();
        let cancelled = AtomicBool::new(false);
        let plan = FftPlan2d::new(32, 30);
        let dims = [24, 20];
        let pixel_um = 40.0;
        let settings = DiffusionFilterSettings {
            enabled: true,
            ..DiffusionFilterSettings::default()
        };
        let key = PsfCacheKey::new(settings, pixel_um, dims, &plan);
        let kernel = DiffusionKernel::new(settings, pixel_um, dims).unwrap();

        let cancelled_entry = cache.get_or_compute(key, &cancelled, || {
            let spectrum = PsfSpectrum::new(&kernel, &plan, &cancelled);
            cancelled.store(true, Ordering::Relaxed);
            spectrum
        });
        assert!(cancelled_entry.is_none());
        assert!(cache.lookup(key).is_none());
        cancelled.store(false, Ordering::Relaxed);

        // Leader cancellation recovery: thread 1 starts computing and cancels, while thread 2
        // waits on the in-flight key, takes over after thread 1 aborts, and publishes once.
        let leader_started = AtomicBool::new(false);
        let cancel_leader = AtomicBool::new(false);
        let cancel_waiter = AtomicBool::new(false);
        let recovery_key = PsfCacheKey::new(
            DiffusionFilterSettings {
                family: DiffusionFilterFamily::CineBloom,
                ..settings
            },
            pixel_um,
            dims,
            &plan,
        );
        std::thread::scope(|scope| {
            let leader = scope.spawn(|| {
                cache.get_or_compute(recovery_key, &cancel_leader, || {
                    leader_started.store(true, Ordering::Release);
                    // Give the waiter time to observe `in_flight` and park on `ready`.
                    std::thread::sleep(Duration::from_millis(15));
                    cancel_leader.store(true, Ordering::Relaxed);
                    None
                })
            });
            while !leader_started.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
            let waiter = scope.spawn(|| {
                cache
                    .get_or_compute(recovery_key, &cancel_waiter, || {
                        PsfSpectrum::new(&kernel, &plan, &cancel_waiter)
                    })
                    .unwrap()
            });
            assert!(leader.join().unwrap().is_none());
            let published = waiter.join().unwrap();
            assert!(Arc::ptr_eq(
                &published,
                &cache.lookup(recovery_key).unwrap()
            ));
        });

        // Cold concurrent miss across 4 threads must invoke `compute` exactly once.
        let calls = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..4)
                .map(|_| {
                    scope.spawn(|| {
                        cache
                            .get_or_compute(key, &cancelled, || {
                                calls.fetch_add(1, Ordering::SeqCst);
                                std::thread::sleep(Duration::from_millis(15));
                                PsfSpectrum::new(&kernel, &plan, &cancelled)
                            })
                            .unwrap()
                    })
                })
                .collect();
            let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
            assert_eq!(calls.load(Ordering::SeqCst), 1);
            for other in &results[1..] {
                assert!(Arc::ptr_eq(&results[0], other));
            }
        });
    }

    #[test]
    fn cancellation_interrupts_an_in_flight_fft_pass() {
        use std::sync::atomic::Ordering;

        let plan = FftPlan2d::new(64, 64);
        let cancelled = AtomicBool::new(false);
        let mut rows = vec![Complex::default(); plan.half_w * 64];
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| {
                let result = plan.real_rows_forward(&mut rows, &cancelled, |y, _, buf| {
                    assert_eq!(y, 0, "cancelled rows must not start another FFT");
                    buf[0] = Complex::new(1.0, 0.0);
                    cancelled.store(true, Ordering::Relaxed);
                });
                assert!(result.is_none());
            });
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
        // Check interior tile, corner tile, and edge tile via both padded `apply_cancellable`
        // and direct `convolve_windowed_cancellable`.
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

            let windowed = convolve_windowed_cancellable(
                [ix, iy, iw, ih],
                settings,
                pixel_um,
                full_dims,
                &cancelled,
                |_, _| Some(()),
                |(), x, y| src[(y * width + x) as usize],
            )
            .unwrap();

            let mut max_err = 0.0_f64;
            let mut max_win_err = 0.0_f64;
            for y in iy..iy + ih {
                for x in ix..ix + iw {
                    let got = tile[((y - ry) * rw + (x - rx)) as usize];
                    let win_got = windowed[((y - iy) * iw + (x - ix)) as usize];
                    let expected = full[(y * width + x) as usize];
                    for c in 0..3 {
                        max_err = max_err.max((got[c] - expected[c]).abs());
                        max_win_err = max_win_err.max((win_got[c] - expected[c]).abs());
                    }
                }
            }
            assert!(
                max_err < 1e-12,
                "tile [{ix},{iy},{iw},{ih}] max_err={max_err:e}"
            );
            assert!(
                max_win_err < 1e-12,
                "windowed [{ix},{iy},{iw},{ih}] max_err={max_win_err:e}"
            );
        }
    }

    #[test]
    fn partitioned_ols_matches_direct_fft_across_multi_chunk_blocks_and_boundaries() {
        // Use `block_side = 16` (`32x32` FFT) with `width = 105, height = 74` and a PSF radius
        // of `36` (`k_side = 73`, five partitions, seven horizontal and five vertical output blocks)
        // so both PSF chunking and output-accumulator chunking are exercised simultaneously.
        let width = 105_u32;
        let height = 74_u32;
        let pixel_um = 20.0;
        let cancelled = AtomicBool::new(false);
        let full_dims = [width, height];
        let mut src = vec![[0.0; 3]; (width * height) as usize];
        for y in 0..height {
            for x in 0..width {
                src[(y * width + x) as usize] = [
                    0.04 + ((x * 13 + y * 7) % 29) as f64 * 0.02,
                    0.06 + ((x * 5 + y * 17) % 31) as f64 * 0.015,
                    0.08 + ((x ^ (y * 3)) % 23) as f64 * 0.025,
                ];
            }
        }
        src[0] = [12.0, 4.0, 2.0];
        src[(37 * width + 52) as usize] = [15.0, 11.0, 9.0];
        src[((height - 1) * width + (width - 1)) as usize] = [6.0, 8.0, 10.0];

        for settings in [
            DiffusionFilterSettings {
                enabled: true,
                family: DiffusionFilterFamily::CineBloom,
                strength: 1.0,
                spatial_scale: 0.36,
                halo_warmth: 0.45,
            },
            DiffusionFilterSettings {
                enabled: true,
                family: DiffusionFilterFamily::Glimmerglass,
                strength: 0.75,
                spatial_scale: 0.45,
                halo_warmth: 0.0,
            },
        ] {
            let kernel = DiffusionKernel::new(settings, pixel_um, full_dims).unwrap();
            assert!(
                (2 * kernel.radius + 1).div_ceil(16) > 4,
                "expected multi-chunk PSF partitions, got radius={}",
                kernel.radius
            );
            let inv_norm = kernel.normalization::<3>(&cancelled).unwrap();

            let mut direct = src.clone();
            apply_cancellable(
                &mut direct,
                width as usize,
                height as usize,
                settings,
                pixel_um,
                full_dims,
                BoundaryReflect::ALL,
                &cancelled,
            )
            .unwrap();

            let mut in_place_ols = src.clone();
            ols::apply_in_place_ols(
                &mut in_place_ols,
                width as usize,
                height as usize,
                &kernel,
                inv_norm,
                BoundaryReflect::ALL,
                16,
                &cancelled,
            )
            .unwrap();

            let mut max_full_err = 0.0_f64;
            for (got, exp) in in_place_ols.iter().zip(&direct) {
                for c in 0..3 {
                    max_full_err = max_full_err.max((got[c] - exp[c]).abs());
                }
            }
            assert!(
                max_full_err < 1e-12,
                "{:?} in-place OLS max_err={max_full_err:e}",
                settings.family
            );

            for rect in [[0, 0, 35, 29], [19, 13, 67, 41], [70, 45, 35, 29]] {
                let [ox, oy, ow, oh] = rect;
                let mut ols_win = vec![[0.0; 3]; (ow * oh) as usize];
                let mut steps = 0;
                ols::convolve_windowed_ols(
                    &mut ols_win,
                    rect,
                    &kernel,
                    inv_norm,
                    full_dims,
                    16,
                    &cancelled,
                    &mut |win, _| {
                        assert!(win[2] <= 31 && win[3] <= 31);
                        Some(())
                    },
                    &|(), x, y| src[(y * width + x) as usize],
                    &mut || steps += 1,
                )
                .unwrap();
                assert_eq!(
                    steps,
                    ols::progress_steps(ow, oh, kernel.radius, 16, kernel.shared_channels)
                );

                let mut max_win_err = 0.0_f64;
                for dy in 0..oh {
                    for dx in 0..ow {
                        let got = ols_win[(dy * ow + dx) as usize];
                        let exp = direct[((oy + dy) * width + (ox + dx)) as usize];
                        for c in 0..3 {
                            max_win_err = max_win_err.max((got[c] - exp[c]).abs());
                        }
                    }
                }
                assert!(
                    max_win_err < 1e-12,
                    "{:?} windowed OLS rect {rect:?} max_err={max_win_err:e}",
                    settings.family
                );
            }
        }
    }

    #[test]
    fn uncached_psf_source_matches_cached_spectrum_for_shared_and_tinted_kernels() {
        let dims = [24_u32, 20];
        let pixel_um = 40.0;
        let cancelled = AtomicBool::new(false);
        let plan = FftPlan2d::new(40, 36);
        let base_cols: Vec<Complex> = (0..plan.half_w * plan.ny)
            .map(|i| {
                let re = ((i * 17 + 3) % 29) as f64 * 0.05 - 0.7;
                let im = ((i * 13 + 7) % 31) as f64 * 0.04 - 0.6;
                Complex::new(re, im)
            })
            .collect();

        for (family, halo_warmth, expect_shared) in [
            (DiffusionFilterFamily::Glimmerglass, 0.0, true),
            (DiffusionFilterFamily::BlackProMist, 0.35, false),
        ] {
            let settings = DiffusionFilterSettings {
                enabled: true,
                family,
                strength: 0.75,
                spatial_scale: 1.0,
                halo_warmth,
            };
            let kernel = DiffusionKernel::new(settings, pixel_um, dims).unwrap();
            assert_eq!(kernel.shared_channels, expect_shared);

            let mut cached = PsfSource::Spectrum(Arc::new(
                PsfSpectrum::new(&kernel, &plan, &cancelled).unwrap(),
            ));
            let mut uncached = PsfSource::uncached(&kernel, &plan, &cancelled).unwrap();
            let mut channel_outputs = Vec::new();

            for c in 0..3 {
                let mut cached_cols = base_cols.clone();
                let mut uncached_cols = base_cols.clone();
                cached
                    .convolve(c, &kernel, &plan, &mut cached_cols, &cancelled)
                    .unwrap();
                uncached
                    .convolve(c, &kernel, &plan, &mut uncached_cols, &cancelled)
                    .unwrap();

                let PsfSource::Uncached { rows_ready, .. } = &uncached else {
                    unreachable!("expected uncached PSF source");
                };
                assert_eq!(*rows_ready, expect_shared);

                let max_err = cached_cols
                    .iter()
                    .zip(&uncached_cols)
                    .map(|(a, b)| (a.re - b.re).abs().max((a.im - b.im).abs()))
                    .fold(0.0_f64, f64::max);
                assert!(
                    max_err < 1e-12,
                    "{family:?} channel {c}: uncached vs cached max_err={max_err:e}"
                );
                channel_outputs.push(uncached_cols);
            }

            let red_blue_diff = channel_outputs[0]
                .iter()
                .zip(&channel_outputs[2])
                .map(|(r, b)| (r.re - b.re).abs().max((r.im - b.im).abs()))
                .fold(0.0_f64, f64::max);
            if expect_shared {
                assert!(red_blue_diff == 0.0, "shared channels should match exactly");
            } else {
                assert!(
                    red_blue_diff > 1e-5,
                    "warmth-tinted kernel should produce distinct channel spectra"
                );
            }
        }
    }

    #[test]
    fn scratch_bytes_stays_bounded_for_24mp_and_60mp_cinebloom() {
        let settings = DiffusionFilterSettings {
            enabled: true,
            family: DiffusionFilterFamily::CineBloom,
            strength: 1.0,
            spatial_scale: 1.0,
            halo_warmth: 0.35,
        };
        for ([w, h], pixel_um) in [
            ([6000, 4000], 6.0),
            ([8988, 5992], 4.0),
            ([9504, 6336], 3.79),
        ] {
            let r = radius_px(settings, pixel_um, [w, h]);
            assert!(r >= 1999, "expected large radius, got {r}");
            for tile_w in [512, 1536, 3072, w] {
                let bytes = ols::working_bytes(tile_w, h.min(1024), r as usize);
                assert!(
                    bytes <= DIRECT_FFT_BUDGET_BYTES,
                    "{w}x{h} tile_w={tile_w}: scratch_bytes={bytes} exceeds {DIRECT_FFT_BUDGET_BYTES}"
                );
                for threads in [1, 16, 64, 256] {
                    let bytes =
                        ols::working_bytes_with_threads(tile_w, h.min(1024), r as usize, threads);
                    assert!(
                        bytes <= DIRECT_FFT_BUDGET_BYTES,
                        "{w}x{h} tile_w={tile_w} threads={threads}: scratch_bytes={bytes} exceeds {DIRECT_FFT_BUDGET_BYTES}"
                    );
                }
            }
        }
    }
}
