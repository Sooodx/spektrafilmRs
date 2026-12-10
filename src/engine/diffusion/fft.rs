//! SIMD-accelerated 2D real-to-complex FFT backend parameterized over `f32` / `f64`
//! via `realfft` + `rustfft`.

use super::{Channels, DiffusionError, DiffusionKernel, check_cancelled};
use rayon::prelude::*;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use rustfft::{Fft, FftPlanner};
use std::sync::{Arc, OnceLock, atomic::AtomicBool};

pub(super) type Complex<T> = rustfft::num_complex::Complex<T>;

pub(super) trait FftScalar:
    realfft::FftNum + Copy + Default + Send + Sync + 'static
{
    const IS_F32: bool;

    fn cast_f64(value: f64) -> Self;
    fn into_f64(self) -> f64;
    fn zero_val() -> Self;
    fn ols_plan() -> &'static FftPlan2d<Self>;
}

impl FftScalar for f32 {
    const IS_F32: bool = true;

    #[inline]
    fn cast_f64(value: f64) -> Self {
        value as f32
    }

    #[inline]
    fn into_f64(self) -> f64 {
        f64::from(self)
    }

    #[inline]
    fn zero_val() -> Self {
        0.0
    }

    fn ols_plan() -> &'static FftPlan2d<Self> {
        static PLAN: OnceLock<FftPlan2d<f32>> = OnceLock::new();
        PLAN.get_or_init(|| FftPlan2d::build(OLS_FFT_SIDE, OLS_FFT_SIDE))
    }
}

impl FftScalar for f64 {
    const IS_F32: bool = false;

    #[inline]
    fn cast_f64(value: f64) -> Self {
        value
    }

    #[inline]
    fn into_f64(self) -> f64 {
        self
    }

    #[inline]
    fn zero_val() -> Self {
        0.0
    }

    fn ols_plan() -> &'static FftPlan2d<Self> {
        static PLAN: OnceLock<FftPlan2d<f64>> = OnceLock::new();
        PLAN.get_or_init(|| FftPlan2d::build(OLS_FFT_SIDE, OLS_FFT_SIDE))
    }
}

const OLS_FFT_SIDE: usize = 2 * super::ols::DEFAULT_OLS_BLOCK;

/// Smallest even 7-smooth number (`2^a * 3^b * 5^c * 7^d`) >= `min_n` (at least 2).
pub(super) fn next_smooth_even(min_n: usize) -> usize {
    let target = min_n.max(2);
    let mut best = target.next_power_of_two().max(2);
    let mut p7 = 1_usize;
    while p7 < best {
        let mut p5 = p7;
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
        match p7.checked_mul(7) {
            Some(next) => p7 = next,
            None => break,
        }
    }
    best
}

/// Smallest 7-smooth number (`2^a * 3^b * 5^c * 7^d`) >= `min_n` (at least 1).
pub(super) fn next_smooth_2357(min_n: usize) -> usize {
    let target = min_n.max(1);
    let mut best = target.next_power_of_two();
    let mut p7 = 1_usize;
    while p7 < best {
        let mut p5 = p7;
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
        match p7.checked_mul(7) {
            Some(next) => p7 = next,
            None => break,
        }
    }
    best
}

/// Compute a safe power-of-two per-channel scaling factor for `f32` FFTs so
/// extreme HDR values (up to `1e80`) or tiny subnormal values neither overflow nor underflow,
/// and `1.0 / scale` is always strictly finite.
/// Returns `1.0` for zero or normal values in `[1e-10, 1e10]`.
#[inline]
pub(super) fn f32_safe_scale(max_abs: f64) -> f64 {
    if !max_abs.is_finite() || max_abs <= 0.0 || (1e-10..=1e10).contains(&max_abs) {
        1.0
    } else if max_abs < f64::MIN_POSITIVE {
        f64::MIN_POSITIVE
    } else {
        let exp = (max_abs.log2().floor() as i32).clamp(-1022, 1022);
        2.0_f64.powi(exp)
    }
}

/// Compute per-channel safe `f32` power-of-two scaling factors over a `Channels` buffer.
pub(super) fn f32_channel_scales(
    pixels: &[Channels],
    cancelled: &AtomicBool,
) -> Result<[f64; 3], DiffusionError> {
    let max_abs = pixels
        .par_chunks(4096)
        .try_fold(
            || [0.0_f64; 3],
            |mut acc, chunk| {
                check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
                for p in chunk {
                    for c in 0..3 {
                        acc[c] = acc[c].max(p[c].abs());
                    }
                }
                Ok::<_, DiffusionError>(acc)
            },
        )
        .try_reduce(
            || [0.0_f64; 3],
            |a, b| Ok([a[0].max(b[0]), a[1].max(b[1]), a[2].max(b[2])]),
        )?;
    Ok(max_abs.map(f32_safe_scale))
}

/// Shared by the strip driver and its progress estimator.
fn strip_capacity(buf_h: usize, out_h: usize, strip_rows: usize) -> usize {
    strip_rows.min(buf_h.max(out_h)).max(1)
}

pub(super) struct StripGeometry {
    pub buf_w: usize,
    pub buf_h: usize,
    pub out_w: usize,
    pub out_h: usize,
    pub pad_left: usize,
    pub pad_top: usize,
    pub strip_rows: usize,
}

#[derive(Clone, Copy)]
pub(super) enum StripWriteback {
    Blend { keep: f64, scale: [f64; 3] },
    Store { scale: [f64; 3] },
}

#[derive(Clone)]
pub(super) struct FftPlan2d<T: FftScalar> {
    pub nx: usize,
    pub ny: usize,
    pub half_w: usize,
    pub row_fwd: Arc<dyn RealToComplex<T>>,
    pub row_inv: Arc<dyn ComplexToReal<T>>,
    pub col_fwd: Arc<dyn Fft<T>>,
    pub col_inv: Arc<dyn Fft<T>>,
    pub inv_scale: f64,
}

impl<T: FftScalar> FftPlan2d<T> {
    pub(super) fn scratch_bytes(nx: u64, ny: u64) -> u64 {
        // Allow for forward/inverse planner tables and their shared subplans.
        8 * (nx + ny) * size_of::<Complex<T>>() as u64
    }

    pub(super) fn new(min_nx: usize, min_ny: usize) -> Self {
        let nx = next_smooth_even(min_nx);
        let ny = next_smooth_2357(min_ny);
        if nx == OLS_FFT_SIDE && ny == OLS_FFT_SIDE {
            return T::ols_plan().clone();
        }
        Self::build(nx, ny)
    }

    fn build(nx: usize, ny: usize) -> Self {
        // Variable viewport sizes must not accumulate global rustfft/realfft plans.
        let mut real = RealFftPlanner::<T>::new();
        let mut complex = FftPlanner::<T>::new();
        Self {
            nx,
            ny,
            half_w: nx / 2 + 1,
            row_fwd: real.plan_fft_forward(nx),
            row_inv: real.plan_fft_inverse(nx),
            col_fwd: complex.plan_fft_forward(ny),
            col_inv: complex.plan_fft_inverse(ny),
            inv_scale: 1.0 / (nx as f64 * ny as f64),
        }
    }

    /// Transform even symmetric PSF rows (`0..=radius`) into real row spectra (`(radius + 1) × half_w`).
    pub(super) fn transform_psf_rows(
        &self,
        kernel: &DiffusionKernel,
        c: usize,
        inv_norm: f64,
        row_spectra: &mut [T],
        cancelled: &AtomicBool,
    ) -> Option<()> {
        let side = kernel.radius + 1;
        let nx = self.nx;
        let half_w = self.half_w;
        let scratch_len = self.row_fwd.get_scratch_len();
        row_spectra
            .par_chunks_exact_mut(half_w)
            .enumerate()
            .try_for_each_init(
                || {
                    (
                        vec![T::zero_val(); nx],
                        vec![Complex::default(); half_w],
                        vec![Complex::default(); scratch_len],
                    )
                },
                |(real_buf, out_buf, scratch), (y, dst_row)| {
                    check_cancelled(cancelled)?;
                    real_buf.fill(T::zero_val());
                    for x in 0..side {
                        let v = T::cast_f64(kernel.eval_channel(x, y, c, inv_norm));
                        real_buf[x] = v;
                        if x > 0 {
                            real_buf[nx - x] = v;
                        }
                    }
                    self.row_fwd
                        .process_with_scratch(real_buf, out_buf, scratch)
                        .expect("valid R2C PSF row dimensions");
                    for (dst, freq) in dst_row.iter_mut().zip(out_buf.iter()) {
                        *dst = freq.re;
                    }
                    Ok::<_, ()>(())
                },
            )
            .ok()
    }

    /// Transform a PSF channel into a column-major real spectrum (`half_w × ny`).
    pub(super) fn transform_psf_channel(
        &self,
        kernel: &DiffusionKernel,
        c: usize,
        inv_norm: f64,
        row_spectra: &mut [T],
        columns: &mut [T],
        cancelled: &AtomicBool,
    ) -> Option<()> {
        self.transform_psf_rows(kernel, c, inv_norm, row_spectra, cancelled)?;
        let ny = self.ny;
        let half_w = self.half_w;
        let scratch_len = self.col_fwd.get_inplace_scratch_len();
        // Two even columns packed into re + i*im stay purely real after forward FFT.
        columns
            .par_chunks_mut(2 * ny)
            .enumerate()
            .try_for_each_init(
                || {
                    (
                        vec![Complex::default(); ny],
                        vec![Complex::default(); scratch_len],
                    )
                },
                |(buf, scratch), (pair, cols)| {
                    check_cancelled(cancelled)?;
                    let (col0, col1) = cols.split_at_mut(ny);
                    let k = 2 * pair;
                    buf.fill(Complex::default());
                    for (y, row) in row_spectra.chunks_exact(half_w).enumerate() {
                        let im = if col1.is_empty() {
                            T::zero_val()
                        } else {
                            row[k + 1]
                        };
                        buf[y] = Complex::new(row[k], im);
                        if y > 0 {
                            buf[ny - y] = buf[y];
                        }
                    }
                    self.col_fwd.process_with_scratch(buf, scratch);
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

    pub(super) fn real_rows_forward(
        &self,
        spec: &mut [Complex<T>],
        cancelled: &AtomicBool,
        fill_row: impl Fn(usize, &mut [T]) + Sync,
    ) -> Option<()> {
        let nx = self.nx;
        let half_w = self.half_w;
        let scratch_len = self.row_fwd.get_scratch_len();
        spec.par_chunks_exact_mut(half_w)
            .enumerate()
            .try_for_each_init(
                || {
                    (
                        vec![T::zero_val(); nx],
                        vec![Complex::default(); scratch_len],
                    )
                },
                |(real_buf, scratch), (y, out)| {
                    check_cancelled(cancelled)?;
                    fill_row(y, real_buf);
                    self.row_fwd
                        .process_with_scratch(real_buf, out, scratch)
                        .expect("valid R2C row dimensions");
                    Ok::<_, ()>(())
                },
            )
            .ok()
    }

    pub(super) fn convolve_columns(
        &self,
        columns: &mut [Complex<T>],
        psf: &[T],
        cancelled: &AtomicBool,
    ) -> Option<()> {
        let scratch_len = self
            .col_fwd
            .get_inplace_scratch_len()
            .max(self.col_inv.get_inplace_scratch_len());
        columns
            .par_chunks_exact_mut(self.ny)
            .zip(psf.par_chunks_exact(self.ny))
            .try_for_each_init(
                || vec![Complex::default(); scratch_len],
                |scratch, (col, psf)| {
                    check_cancelled(cancelled)?;
                    self.col_fwd.process_with_scratch(col, scratch);
                    for (value, &weight) in col.iter_mut().zip(psf) {
                        *value = Complex::new(value.re * weight, value.im * weight);
                    }
                    self.col_inv.process_with_scratch(col, scratch);
                    Ok::<_, ()>(())
                },
            )
            .ok()
    }

    /// Convolve `columns` against an uncached channel's even `row_spectra` on the fly,
    /// avoiding the `half_w * ny * size_of::<T>()` full-column PSF buffer allocation.
    pub(super) fn convolve_columns_from_rows(
        &self,
        columns: &mut [Complex<T>],
        row_spectra: &[T],
        cancelled: &AtomicBool,
    ) -> Option<()> {
        let ny = self.ny;
        let half_w = self.half_w;
        let scratch_len = self
            .col_fwd
            .get_inplace_scratch_len()
            .max(self.col_inv.get_inplace_scratch_len());
        columns
            .par_chunks_mut(2 * ny)
            .enumerate()
            .try_for_each_init(
                || {
                    (
                        vec![Complex::default(); ny],
                        vec![Complex::default(); scratch_len],
                    )
                },
                |(psf_buf, scratch), (pair, cols)| {
                    check_cancelled(cancelled)?;
                    let (col0, col1) = cols.split_at_mut(ny);
                    let k = 2 * pair;
                    psf_buf.fill(Complex::default());
                    for (y, row) in row_spectra.chunks_exact(half_w).enumerate() {
                        let im = if col1.is_empty() {
                            T::zero_val()
                        } else {
                            row[k + 1]
                        };
                        psf_buf[y] = Complex::new(row[k], im);
                        if y > 0 {
                            psf_buf[ny - y] = psf_buf[y];
                        }
                    }
                    self.col_fwd.process_with_scratch(psf_buf, scratch);

                    self.col_fwd.process_with_scratch(col0, scratch);
                    for (value, freq) in col0.iter_mut().zip(psf_buf.iter()) {
                        *value = Complex::new(value.re * freq.re, value.im * freq.re);
                    }
                    self.col_inv.process_with_scratch(col0, scratch);

                    if !col1.is_empty() {
                        self.col_fwd.process_with_scratch(col1, scratch);
                        for (value, freq) in col1.iter_mut().zip(psf_buf.iter()) {
                            *value = Complex::new(value.re * freq.im, value.im * freq.im);
                        }
                        self.col_inv.process_with_scratch(col1, scratch);
                    }
                    Ok::<_, ()>(())
                },
            )
            .ok()
    }

    /// Process one channel at a time, reading `out` during the forward pass before
    /// any writeback to that channel. The caller fills each full FFT row, including padding.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn convolve_strips(
        &self,
        geom: StripGeometry,
        out: &mut [Channels],
        writeback: StripWriteback,
        cancelled: &AtomicBool,
        fill_row: impl Fn(usize, usize, &[Channels], &mut [T]) + Sync,
        mut convolve_channel: impl FnMut(usize, &mut [Complex<T>]) -> Option<()>,
        report: &mut dyn FnMut(f64),
    ) -> Option<()> {
        debug_assert!(geom.buf_w <= self.nx && geom.buf_h <= self.ny);
        debug_assert!(geom.pad_left + geom.out_w <= geom.buf_w);
        debug_assert!(geom.pad_top + geom.out_h <= geom.buf_h);
        debug_assert_eq!(out.len(), geom.out_w * geom.out_h);
        let strip_cap = strip_capacity(geom.buf_h, geom.out_h, geom.strip_rows);
        let half_w = self.half_w;
        let mut row_strip = vec![Complex::default(); strip_cap * half_w];
        let mut col_major = vec![Complex::default(); half_w * self.ny];

        for c in 0..3 {
            check_cancelled(cancelled).ok()?;
            for y0 in (0..geom.buf_h).step_by(strip_cap) {
                let strip_h = (geom.buf_h - y0).min(strip_cap);
                let strip = &mut row_strip[..strip_h * half_w];
                self.real_rows_forward(strip, cancelled, |dy, row| {
                    fill_row(c, y0 + dy, &*out, row);
                })?;
                transpose_strip_to_cols(
                    strip,
                    half_w,
                    &mut col_major,
                    self.ny,
                    y0,
                    strip_h,
                    geom.buf_h,
                    cancelled,
                )?;
                report((c as f64 + 0.35 * (y0 + strip_h) as f64 / geom.buf_h as f64) / 3.0);
            }

            convolve_channel(c, &mut col_major)?;
            report((c as f64 + 0.75) / 3.0);

            for y0 in (0..geom.out_h).step_by(strip_cap) {
                let strip_h = (geom.out_h - y0).min(strip_cap);
                let strip = &mut row_strip[..strip_h * half_w];
                transpose_cols_to_strip(
                    &col_major,
                    self.ny,
                    strip,
                    half_w,
                    geom.pad_top + y0,
                    strip_h,
                    cancelled,
                )?;
                let dst_rows = &mut out[y0 * geom.out_w..(y0 + strip_h) * geom.out_w];
                self.real_rows_inverse(strip, dst_rows, &geom, c, writeback, cancelled)?;
                report((c as f64 + 0.75 + 0.25 * (y0 + strip_h) as f64 / geom.out_h as f64) / 3.0);
            }
        }

        check_cancelled(cancelled).ok()
    }

    fn real_rows_inverse(
        &self,
        spec: &mut [Complex<T>],
        dst_rows: &mut [Channels],
        geom: &StripGeometry,
        channel: usize,
        writeback: StripWriteback,
        cancelled: &AtomicBool,
    ) -> Option<()> {
        let nx = self.nx;
        let half_w = self.half_w;
        let scratch_len = self.row_inv.get_scratch_len();
        let last = half_w - 1;
        dst_rows
            .par_chunks_exact_mut(geom.out_w)
            .zip(spec.par_chunks_exact_mut(half_w))
            .try_for_each_init(
                || {
                    (
                        vec![T::zero_val(); nx],
                        vec![Complex::default(); scratch_len],
                    )
                },
                |(real_out, scratch), (out_row, spec_row)| {
                    check_cancelled(cancelled)?;
                    // Enforce real-valued DC and Nyquist bins required by `realfft`.
                    spec_row[0].im = T::zero_val();
                    spec_row[last].im = T::zero_val();
                    self.row_inv
                        .process_with_scratch(spec_row, real_out, scratch)
                        .expect("valid C2R row dimensions");
                    let cropped = &real_out[geom.pad_left..][..geom.out_w];
                    match writeback {
                        StripWriteback::Blend { keep, scale } => {
                            let scale = scale[channel];
                            for (dst, &value) in out_row.iter_mut().zip(cropped) {
                                dst[channel] = keep * dst[channel] + scale * value.into_f64();
                            }
                        }
                        StripWriteback::Store { scale } => {
                            let scale = scale[channel];
                            for (dst, &value) in out_row.iter_mut().zip(cropped) {
                                dst[channel] = scale * value.into_f64();
                            }
                        }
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
pub(super) fn transpose_strip_to_cols<T: FftScalar>(
    row_strip: &[Complex<T>],
    half_w: usize,
    col_major: &mut [Complex<T>],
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
fn transpose_cols_to_strip<T: FftScalar>(
    col_major: &[Complex<T>],
    ny: usize,
    row_strip: &mut [Complex<T>],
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::Ordering::Relaxed;

    #[test]
    fn strips_store_and_blend_in_place_with_partial_strips() {
        let geometry = || StripGeometry {
            buf_w: 7,
            buf_h: 11,
            out_w: 5,
            out_h: 9,
            pad_left: 1,
            pad_top: 1,
            strip_rows: 4,
        };
        let g = geometry();
        let plan = FftPlan2d::<f64>::new(g.buf_w, g.buf_h);
        let src: Vec<Channels> = (0..g.out_w * g.out_h)
            .map(|i| [i as f64 / 8.0, -(i as f64) / 4.0, (i % 3) as f64 + 1.0])
            .collect();
        let mut stored = vec![[f64::NAN; 3]; src.len()];
        let mut blended = src.clone();
        let gains = [0.5, 1.0, 2.0];
        let scale = gains.map(|gain| gain * plan.inv_scale);
        let keep = 0.25;
        let fill = |c: usize, y: usize, src: &[Channels], row: &mut [f64]| {
            row.fill(0.0);
            if (g.pad_top..g.pad_top + g.out_h).contains(&y) {
                let offset = (y - g.pad_top) * g.out_w;
                for (dst, pixel) in row[g.pad_left..][..g.out_w]
                    .iter_mut()
                    .zip(&src[offset..][..g.out_w])
                {
                    *dst = pixel[c];
                }
            }
        };
        let cancelled = AtomicBool::new(false);
        let mut progress = Vec::new();
        let psf = vec![1.0; plan.ny * plan.half_w];
        let convolve = |_, cols: &mut [Complex<f64>]| plan.convolve_columns(cols, &psf, &cancelled);
        plan.convolve_strips(
            geometry(),
            &mut stored,
            StripWriteback::Store { scale },
            &cancelled,
            |c, y, _, row| fill(c, y, &src, row),
            convolve,
            &mut |fraction| progress.push(fraction),
        )
        .unwrap();
        super::super::assert_normalized_progress(&progress);
        assert_eq!(progress.last(), Some(&1.0));

        progress.clear();
        let result = plan.convolve_strips(
            geometry(),
            &mut blended,
            StripWriteback::Blend { keep, scale },
            &cancelled,
            fill,
            convolve,
            &mut |fraction| {
                progress.push(fraction);
                if fraction == 1.0 {
                    cancelled.store(true, Relaxed);
                }
            },
        );
        assert!(
            result.is_none(),
            "cancellation on the final milestone must propagate"
        );
        assert_eq!(progress.last(), Some(&1.0));
        for ((src, stored), blended) in src.iter().zip(stored).zip(blended) {
            for c in 0..3 {
                assert!((stored[c] - gains[c] * src[c]).abs() < 1e-12);
                assert_eq!(blended[c].to_bits(), (keep * src[c] + stored[c]).to_bits());
            }
        }
    }
}
