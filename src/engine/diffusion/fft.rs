//! SIMD-accelerated 2D real-to-complex FFT backend parameterized over `f32` / `f64`
//! via `realfft` + `rustfft`.

use super::{Channels, DiffusionError, DiffusionKernel, check_cancelled};
use rayon::prelude::*;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use rustfft::{Fft, FftPlanner};
use std::sync::{Arc, Mutex, OnceLock, atomic::AtomicBool};

pub(super) type Complex<T> = rustfft::num_complex::Complex<T>;

pub(super) trait FftScalar:
    realfft::FftNum + Copy + Default + Send + Sync + 'static
{
    const IS_F32: bool;

    fn cast_f64(value: f64) -> Self;
    fn into_f64(self) -> f64;
    fn zero_val() -> Self;
    fn plan_r2c(len: usize) -> Arc<dyn RealToComplex<Self>>;
    fn plan_c2r(len: usize) -> Arc<dyn ComplexToReal<Self>>;
    fn plan_c2c(len: usize, inverse: bool) -> Arc<dyn Fft<Self>>;
}

struct PlannerPool<T: realfft::FftNum> {
    real: RealFftPlanner<T>,
    complex: FftPlanner<T>,
}

impl<T: realfft::FftNum> PlannerPool<T> {
    fn new() -> Self {
        Self {
            real: RealFftPlanner::new(),
            complex: FftPlanner::new(),
        }
    }
}

fn pool_f32() -> &'static Mutex<PlannerPool<f32>> {
    static POOL: OnceLock<Mutex<PlannerPool<f32>>> = OnceLock::new();
    POOL.get_or_init(|| Mutex::new(PlannerPool::new()))
}

fn pool_f64() -> &'static Mutex<PlannerPool<f64>> {
    static POOL: OnceLock<Mutex<PlannerPool<f64>>> = OnceLock::new();
    POOL.get_or_init(|| Mutex::new(PlannerPool::new()))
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

    fn plan_r2c(len: usize) -> Arc<dyn RealToComplex<Self>> {
        pool_f32().lock().unwrap().real.plan_fft_forward(len)
    }

    fn plan_c2r(len: usize) -> Arc<dyn ComplexToReal<Self>> {
        pool_f32().lock().unwrap().real.plan_fft_inverse(len)
    }

    fn plan_c2c(len: usize, inverse: bool) -> Arc<dyn Fft<Self>> {
        let mut guard = pool_f32().lock().unwrap();
        if inverse {
            guard.complex.plan_fft_inverse(len)
        } else {
            guard.complex.plan_fft_forward(len)
        }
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

    fn plan_r2c(len: usize) -> Arc<dyn RealToComplex<Self>> {
        pool_f64().lock().unwrap().real.plan_fft_forward(len)
    }

    fn plan_c2r(len: usize) -> Arc<dyn ComplexToReal<Self>> {
        pool_f64().lock().unwrap().real.plan_fft_inverse(len)
    }

    fn plan_c2c(len: usize, inverse: bool) -> Arc<dyn Fft<Self>> {
        let mut guard = pool_f64().lock().unwrap();
        if inverse {
            guard.complex.plan_fft_inverse(len)
        } else {
            guard.complex.plan_fft_forward(len)
        }
    }
}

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
        // Conservative upper bound for cached planner twiddles and per-plan metadata.
        2 * (nx + ny) * size_of::<Complex<T>>() as u64
    }

    pub(super) fn new(min_nx: usize, min_ny: usize) -> Self {
        let nx = next_smooth_even(min_nx);
        let ny = next_smooth_2357(min_ny);
        Self {
            nx,
            ny,
            half_w: nx / 2 + 1,
            row_fwd: T::plan_r2c(nx),
            row_inv: T::plan_c2r(nx),
            col_fwd: T::plan_c2c(ny, false),
            col_inv: T::plan_c2c(ny, true),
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

    #[allow(clippy::too_many_arguments)]
    pub(super) fn real_rows_inverse_blend(
        &self,
        spec: &mut [Complex<T>],
        dst_rows: &mut [Channels],
        width: usize,
        pad_left: usize,
        channel: usize,
        keep: f64,
        p_s_scaled: f64,
        cancelled: &AtomicBool,
    ) -> Option<()> {
        let nx = self.nx;
        let half_w = self.half_w;
        let scratch_len = self.row_inv.get_scratch_len();
        let last = half_w - 1;
        dst_rows
            .par_chunks_exact_mut(width)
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
                    let cropped = &real_out[pad_left..pad_left + width];
                    for (dst, &value) in out_row.iter_mut().zip(cropped) {
                        dst[channel] = keep * dst[channel] + p_s_scaled * value.into_f64();
                    }
                    Ok::<_, ()>(())
                },
            )
            .ok()
    }

    /// Inverse transform rows and store pure convolved values (without blending original)
    /// into `dst_rows[..][channel]`, scaled by `out_scale`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn real_rows_inverse_store(
        &self,
        spec: &mut [Complex<T>],
        dst_rows: &mut [Channels],
        width: usize,
        pad_left: usize,
        channel: usize,
        out_scale: f64,
        cancelled: &AtomicBool,
    ) -> Option<()> {
        let nx = self.nx;
        let half_w = self.half_w;
        let scratch_len = self.row_inv.get_scratch_len();
        let last = half_w - 1;
        dst_rows
            .par_chunks_exact_mut(width)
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
                    spec_row[0].im = T::zero_val();
                    spec_row[last].im = T::zero_val();
                    self.row_inv
                        .process_with_scratch(spec_row, real_out, scratch)
                        .expect("valid C2R row dimensions");
                    let cropped = &real_out[pad_left..pad_left + width];
                    for (dst, &value) in out_row.iter_mut().zip(cropped) {
                        dst[channel] = out_scale * value.into_f64();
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
pub(super) fn transpose_cols_to_strip<T: FftScalar>(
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
