//! Exact 2D partitioned Overlap-Save (OLS) convolution for large optical diffusion PSFs,
//! parameterized over `f32` / `f64` via the SIMD `realfft` + `rustfft` backend.
//!
//! Splits both the output region and the `(2r + 1) × (2r + 1)` radial PSF into `B × B`
//! spatial blocks convolved via `2B × 2B` real-to-complex 2D FFTs (`B + B - 1 < 2B`).
//! - In `f32` mode (`PreviewF32`), all 3 RGB channels are bundled per input block with
//!   per-input and per-output-block power-of-two scales. Each PSF row `q` is
//!   transformed once per output group. Unrepresentable mixed ranges retry in f64.
//! - In `f64` mode (`ExactF64`), channels run sequentially to limit working memory.

use rayon::prelude::*;
use std::sync::{Arc, atomic::AtomicBool};

use super::{
    BoundaryReflect, Channels, DiffusionError, DiffusionKernel, DiffusionSource,
    InternalBlockCache, check_cancelled,
    fft::{Complex, FftPlan2d, FftScalar, f32_safe_scale, transpose_strip_to_cols},
    reflect_index,
};

pub(super) const DEFAULT_OLS_BLOCK: usize = 512;
pub(super) const MAX_ACC_W: usize = 3;
const MAX_ACC_W_F32: usize = 2;
pub(super) const MAX_ACC_H: usize = 2;
const MAX_PSF_CHUNK_F64: usize = 3;
const MAX_PSF_CHUNK_F32: usize = 2;
const ROWS_PER_TASK: usize = 16;
const COL_BAND: usize = 16;
const RGB_STRIP_H: usize = 128;
// Leave exponent headroom for small PSF weights, normalized pixels and FFT rounding.
const MIN_F32_RATIO: f64 = 1.0 / (1_u128 << 80) as f64;

#[derive(Clone, Copy)]
struct InputRange {
    min: [f64; 3],
    max: [f64; 3],
}

impl InputRange {
    fn new() -> Self {
        Self {
            min: [f64::INFINITY; 3],
            max: [0.0; 3],
        }
    }

    fn include(&mut self, pixel: Channels) {
        for (c, x) in pixel.into_iter().map(f64::abs).enumerate() {
            if x > 0.0 {
                self.min[c] = self.min[c].min(x);
                self.max[c] = self.max[c].max(x);
            }
        }
    }

    fn merge(self, rhs: Self) -> Self {
        Self {
            min: std::array::from_fn(|c| self.min[c].min(rhs.min[c])),
            max: std::array::from_fn(|c| self.max[c].max(rhs.max[c])),
        }
    }

    fn scales(self) -> Result<[f64; 3], DiffusionError> {
        if (0..3).any(|c| self.max[c] > 0.0 && self.min[c] / self.max[c] < MIN_F32_RATIO) {
            return Err(DiffusionError::F32Range);
        }
        Ok(self
            .max
            .map(|m| if m == 0.0 { 0.0 } else { f32_safe_scale(m) }))
    }
}

#[derive(Clone, Copy)]
struct ScaledInput {
    scale: Channels,
    range: InputRange,
}

impl ScaledInput {
    fn empty() -> Self {
        Self {
            scale: [0.0; 3],
            range: InputRange::new(),
        }
    }
}

/// Estimate local milestones for one pass, independent of the render's stage weight.
fn estimated_milestones(
    out_w: u32,
    out_h: u32,
    radius: usize,
    block_side: usize,
    shared_channels: bool,
    bundled: bool,
    windowed: bool,
) -> u64 {
    let b = block_side as u64;
    let bx = u64::from(out_w).div_ceil(b);
    let by = u64::from(out_h).div_ceil(b);
    let p_count = (2 * radius as u64 + 1).div_ceil(b);
    let blocks = bx * by;
    let psf_count = if shared_channels { 1 } else { 3 };
    let init = if windowed { blocks } else { 0 };
    if bundled {
        let groups = bx.div_ceil(MAX_ACC_W_F32 as u64) * by.div_ceil(MAX_ACC_H as u64);
        let p_groups = p_count.div_ceil(MAX_PSF_CHUNK_F32 as u64);
        // Init blocks + PSF octants + bundled partition rows + 3-channel inverse blocks.
        init + psf_count + groups * p_groups * p_count + 3 * blocks
    } else {
        let groups = bx.div_ceil(MAX_ACC_W as u64) * by.div_ceil(MAX_ACC_H as u64);
        let p_groups = p_count.div_ceil(MAX_PSF_CHUNK_F64 as u64);
        // Init blocks + PSF octants + per-channel partition rows and inverse blocks.
        init + psf_count + 3 * (groups * p_groups * p_count + blocks)
    }
}

fn milestone_reporter(
    estimate: u64,
    [start, end]: [f64; 2],
    report: &mut dyn FnMut(f64),
) -> impl FnMut() + '_ {
    let mut done = 0;
    move || {
        done += 1;
        report(start + (end - start) * (done as f64 / estimate.max(1) as f64).min(1.0));
    }
}

/// Peak working bytes allocated inside `convolve_windowed_ols` for `DEFAULT_OLS_BLOCK`.
pub(super) fn working_bytes(
    out_w: u32,
    out_h: u32,
    radius: usize,
    shared_channels: bool,
    is_f32: bool,
) -> u64 {
    working_bytes_with_threads(
        out_w,
        out_h,
        radius,
        rayon::current_num_threads(),
        shared_channels,
        is_f32,
    )
}

pub(super) fn working_bytes_with_threads(
    out_w: u32,
    out_h: u32,
    radius: usize,
    threads: usize,
    shared_channels: bool,
    is_f32: bool,
) -> u64 {
    let bytes = layout_bytes(
        out_w,
        out_h,
        radius,
        threads,
        shared_channels,
        is_f32,
        false,
    );
    if is_f32 {
        // Retry drops all bundled buffers before allocating sequential f64 scratch.
        bytes.max(layout_bytes(
            out_w,
            out_h,
            radius,
            threads,
            shared_channels,
            false,
            false,
        ))
    } else {
        bytes
    }
}

pub(super) fn in_place_working_bytes(
    width: u32,
    height: u32,
    radius: usize,
    shared_channels: bool,
    is_f32: bool,
) -> u64 {
    layout_bytes(
        width,
        height,
        radius,
        rayon::current_num_threads(),
        shared_channels,
        is_f32,
        true,
    ) + u64::from(width) * u64::from(height) * size_of::<f64>() as u64
}

fn layout_bytes(
    out_w: u32,
    out_h: u32,
    radius: usize,
    threads: usize,
    shared_channels: bool,
    is_f32: bool,
    in_place: bool,
) -> u64 {
    let bundled = is_f32 && !in_place;
    let b = DEFAULT_OLS_BLOCK as u64;
    let nx = 2 * b;
    let ny = 2 * b;
    let half_w = nx / 2 + 1;
    let scalar_bytes = if is_f32 { 4_u64 } else { 8_u64 };
    let complex_bytes = 2 * scalar_bytes;
    let spec_bytes = half_w * ny * complex_bytes;

    let max_acc_w = if bundled {
        MAX_ACC_W_F32 as u64
    } else {
        MAX_ACC_W as u64
    };
    let w_blocks = u64::from(out_w).div_ceil(b).clamp(1, max_acc_w);
    let h_blocks = u64::from(out_h).div_ceil(b).clamp(1, MAX_ACC_H as u64);
    let p_count = (2 * radius as u64 + 1).div_ceil(b);
    let max_psf_chunk = if bundled {
        MAX_PSF_CHUNK_F32 as u64
    } else {
        MAX_PSF_CHUNK_F64 as u64
    };
    let hp = p_count.clamp(1, max_psf_chunk);
    let ch_bundle = if bundled { 3_u64 } else { 1_u64 };
    let h_channels = if bundled && !shared_channels {
        3_u64
    } else {
        1_u64
    };

    let acc_bytes = ch_bundle * w_blocks * h_blocks * spec_bytes;
    let x_row_blocks = if h_blocks > 1 { w_blocks + hp - 1 } else { 1 };
    let x_row_bytes = ch_bundle * x_row_blocks * spec_bytes;
    let psf_bytes = h_channels * hp * spec_bytes;
    let row_buf_bytes = ny * half_w * complex_bytes;
    // `forward_real_block_rgb` holds a 128-row 3-channel frequency strip + raw pixel strip.
    let rgb_strip_bytes = if bundled {
        let strip_h = (RGB_STRIP_H as u64).min(2 * b - 1);
        3 * strip_h * half_w * complex_bytes + strip_h * (2 * b - 1) * size_of::<Channels>() as u64
    } else {
        0
    };
    let octant_bytes = if is_f32 {
        DiffusionKernel::octant_bytes_for_channels::<f32>(radius, h_channels as usize)
    } else {
        DiffusionKernel::octant_bytes_for_channels::<f64>(radius, 1)
    };

    let threads = threads as u64;
    let fwd_row_chunks = (2 * b - 1).div_ceil(ROWS_PER_TASK as u64);
    let col_chunks = half_w.div_ceil(COL_BAND as u64);
    let inv_row_chunks = u64::from(out_h)
        .min(b)
        .max(1)
        .div_ceil(ROWS_PER_TASK as u64);
    let source_line = if in_place || bundled {
        0
    } else {
        (2 * b - 1) * size_of::<Channels>() as u64
    };
    let fwd_row_bytes =
        threads.min(fwd_row_chunks) * (nx * scalar_bytes + nx * complex_bytes + source_line);
    let col_bytes = threads.min(col_chunks) * ny * complex_bytes;
    let inv_row_bytes = threads.min(inv_row_chunks)
        * (nx * scalar_bytes + (nx + ROWS_PER_TASK as u64 * half_w) * complex_bytes);
    let thread_bytes = fwd_row_bytes.max(col_bytes).max(inv_row_bytes);

    let plan_bytes = if is_f32 {
        FftPlan2d::<f32>::scratch_bytes(nx, ny)
    } else {
        FftPlan2d::<f64>::scratch_bytes(nx, ny)
    };
    let index_bytes = if in_place {
        size_of::<Option<usize>>()
    } else {
        size_of::<u32>()
    };
    let indices = 2 * (2 * b - 1) * index_bytes as u64;
    let scales = if bundled {
        (x_row_blocks + w_blocks * h_blocks) * size_of::<ScaledInput>() as u64
    } else {
        0
    };
    let working = acc_bytes
        + x_row_bytes
        + psf_bytes
        + row_buf_bytes
        + rgb_strip_bytes
        + octant_bytes
        + thread_bytes
        + plan_bytes
        + indices
        + scales;
    let init_block =
        u64::from(out_w).min(b) * u64::from(out_h).min(b) * size_of::<Channels>() as u64;
    if in_place {
        working
    } else {
        working.max(init_block)
    }
}

/// Dispatch windowed OLS convolution for `PrecisionPolicy` (`f32` bundled vs `f64` exact).
#[allow(clippy::too_many_arguments)]
pub(super) fn convolve_windowed_ols<T: FftScalar, S: DiffusionSource>(
    out: &mut [Channels],
    out_rect: [u32; 4],
    kernel: &DiffusionKernel,
    inv_norm: [f64; 3],
    cached_shared_octant: Option<Arc<Vec<T>>>,
    full_dims: [u32; 2],
    block_side: usize,
    source: &S,
    cache: &mut InternalBlockCache,
    cancelled: &AtomicBool,
    report: &mut dyn FnMut(f64),
) -> Result<(), DiffusionError> {
    check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
    let estimate = |bundled| {
        estimated_milestones(
            out_rect[2],
            out_rect[3],
            kernel.radius,
            block_side,
            kernel.shared_channels,
            bundled,
            true,
        )
    };
    if T::IS_F32 {
        // A range error can occur late in the bundled pass. Leave it room to retry.
        let mut last = 0.0;
        let mut track = |fraction| {
            last = fraction;
            report(fraction);
        };
        let attempt = convolve_windowed_ols_bundled::<T, S>(
            out,
            out_rect,
            kernel,
            inv_norm,
            cached_shared_octant.as_deref().map(Vec::as_slice),
            full_dims,
            block_side,
            source,
            cache,
            cancelled,
            &mut milestone_reporter(estimate(true), [0.0, 0.95], &mut track),
        );
        match attempt {
            Err(DiffusionError::F32Range) => {
                // Release every reference to the cached f32 octant before the f64 retry allocates its own.
                drop(cached_shared_octant);
                cache.clear_ols_kernel();
                convolve_windowed_ols_sequential::<f64, S>(
                    out,
                    out_rect,
                    kernel,
                    inv_norm,
                    None,
                    full_dims,
                    block_side,
                    source,
                    cache,
                    cancelled,
                    &mut milestone_reporter(estimate(false), [last, 1.0], report),
                )
            }
            result => result,
        }
    } else {
        convolve_windowed_ols_sequential::<T, S>(
            out,
            out_rect,
            kernel,
            inv_norm,
            cached_shared_octant.as_deref().map(Vec::as_slice),
            full_dims,
            block_side,
            source,
            cache,
            cancelled,
            &mut milestone_reporter(estimate(false), [0.0, 1.0], report),
        )
    }
}

/// Initialize `out` with unblurred interior pixels in bounded `b × b` blocks.
#[allow(clippy::too_many_arguments)]
fn init_unblurred_out<S: DiffusionSource>(
    out: &mut [Channels],
    out_rect: [u32; 4],
    full_dims: [u32; 2],
    b: usize,
    source: &S,
    cache: &mut InternalBlockCache,
    cancelled: &AtomicBool,
    on_step: &mut dyn FnMut(),
) -> Result<(), DiffusionError> {
    let [ox, oy, ow, oh] = out_rect;
    let ow_usize = ow as usize;
    let mut tmp = Vec::new();
    for by0 in (0..oh).step_by(b) {
        let bh = (oh - by0).min(b as u32);
        for bx0 in (0..ow).step_by(b) {
            check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
            let bw = (ow - bx0).min(b as u32);
            let win = [ox + bx0, oy + by0, bw, bh];
            let bw_u = bw as usize;
            let bx0_u = bx0 as usize;
            let by0_u = by0 as usize;
            if source.is_expensive() {
                let window = cache.prepare_window(win, full_dims, source, cancelled)?;
                out[by0_u * ow_usize..(by0_u + bh as usize) * ow_usize]
                    .par_chunks_exact_mut(ow_usize)
                    .enumerate()
                    .try_for_each(|(dy, row)| {
                        check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
                        let gy = oy + by0 + dy as u32;
                        let dst_slice = &mut row[bx0_u..bx0_u + bw_u];
                        for (dx, dst) in dst_slice.iter_mut().enumerate() {
                            *dst = window.sample(ox + bx0 + dx as u32, gy);
                        }
                        Ok::<_, DiffusionError>(())
                    })?;
            } else {
                let count = bw_u * bh as usize;
                tmp.resize(count, [0.0; 3]);
                source.fill_finite_rect(win, &mut tmp[..count], cancelled)?;
                out[by0_u * ow_usize..(by0_u + bh as usize) * ow_usize]
                    .par_chunks_exact_mut(ow_usize)
                    .zip(tmp[..count].par_chunks_exact(bw_u))
                    .try_for_each(|(dst_row, src_row)| {
                        check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
                        dst_row[bx0_u..bx0_u + bw_u].copy_from_slice(src_row);
                        Ok::<_, DiffusionError>(())
                    })?;
            }
            on_step();
        }
    }
    Ok(())
}

/// Rescale a single target spectrum. A tiny nonzero ratio triggers a retry, not a clear.
fn rescale_spectrum<T: FftScalar>(
    spectrum: &mut [Complex<T>],
    factor: f64,
    cancelled: &AtomicBool,
) -> Result<(), DiffusionError> {
    if factor < MIN_F32_RATIO {
        return Err(DiffusionError::F32Range);
    }
    let scale = T::cast_f64(factor);
    spectrum.par_chunks_mut(8192).try_for_each(|chunk| {
        check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
        for v in chunk {
            *v = Complex::new(v.re * scale, v.im * scale);
        }
        Ok(())
    })
}

/// 3-channel bundled OLS (`f32` preview path):
/// - Each input block is sampled once and scaled independently by its own power-of-two
///   peak magnitude so dark output tiles with bright HDR halos never overflow `f32`.
/// - Each PSF partition row `q` is transformed once per output group and reused across
///   both output rows (`h_blocks == 2`) and all channels (when `shared_channels`).
#[allow(clippy::too_many_arguments)]
fn convolve_windowed_ols_bundled<T: FftScalar, S: DiffusionSource>(
    out: &mut [Channels],
    out_rect: [u32; 4],
    kernel: &DiffusionKernel,
    inv_norm: [f64; 3],
    cached_shared_octant: Option<&[T]>,
    full_dims: [u32; 2],
    block_side: usize,
    source: &S,
    cache: &mut InternalBlockCache,
    cancelled: &AtomicBool,
    on_step: &mut dyn FnMut(),
) -> Result<(), DiffusionError> {
    let [ox, oy, ow, oh] = out_rect;
    let (ow_usize, oh_usize) = (ow as usize, oh as usize);
    assert_eq!(ow_usize.checked_mul(oh_usize), Some(out.len()));
    if out.is_empty() {
        return Ok(());
    }

    let b = block_side;
    let n = 2 * b;
    let plan = FftPlan2d::<T>::new(n, n);
    debug_assert_eq!(plan.nx, n);
    debug_assert_eq!(plan.ny, n);
    let spec_len = plan.half_w * plan.ny;

    init_unblurred_out(
        out, out_rect, full_dims, b, source, cache, cancelled, on_step,
    )?;

    let r = kernel.radius;
    let k_side = 2 * r + 1;
    let p_count = k_side.div_ceil(b);
    let bx_count = ow_usize.div_ceil(b);
    let by_count = oh_usize.div_ceil(b);
    let max_w_blocks = bx_count.min(MAX_ACC_W_F32);
    let max_h_blocks = by_count.min(MAX_ACC_H);
    let max_hp = p_count.min(MAX_PSF_CHUNK_F32);
    let max_x_blocks = if max_h_blocks > 1 {
        max_w_blocks + max_hp - 1
    } else {
        1
    };
    let h_channels = if kernel.shared_channels { 1 } else { 3 };

    let mut acc: [Vec<Vec<Complex<T>>>; 3] = std::array::from_fn(|_| {
        (0..max_w_blocks * max_h_blocks)
            .map(|_| vec![Complex::default(); spec_len])
            .collect()
    });
    let mut x_row: [Vec<Vec<Complex<T>>>; 3] = std::array::from_fn(|_| {
        (0..max_x_blocks)
            .map(|_| vec![Complex::default(); spec_len])
            .collect()
    });
    let mut x_scales = vec![ScaledInput::empty(); max_x_blocks];
    let mut acc_scales = vec![ScaledInput::empty(); max_w_blocks * max_h_blocks];
    let mut h_specs: Vec<Vec<Vec<Complex<T>>>> = (0..h_channels)
        .map(|_| {
            (0..max_hp)
                .map(|_| vec![Complex::default(); spec_len])
                .collect()
        })
        .collect();
    let mut row_buf = vec![Complex::<T>::default(); n * plan.half_w];
    let active_in = 2 * b - 1;
    let mut source_x = vec![0_u32; active_in];
    let mut source_y = vec![0_u32; active_in];

    let keep = 1.0 - kernel.p_s;
    let p_s = kernel.p_s;
    let [fw, fh] = full_dims;

    let octants: [Option<Vec<T>>; 3] = if kernel.shared_channels {
        if cached_shared_octant.is_some() {
            on_step();
            [None, None, None]
        } else {
            let oct = kernel
                .octant_channel_budgeted::<T>(0, inv_norm[0], 1, cancelled)
                .ok_or(DiffusionError::Cancelled)?;
            if oct.is_some() {
                on_step();
            }
            [oct, None, None]
        }
    } else {
        let mut arr = [None, None, None];
        for (c, slot) in arr.iter_mut().enumerate() {
            *slot = kernel
                .octant_channel_budgeted::<T>(c, inv_norm[c], 3, cancelled)
                .ok_or(DiffusionError::Cancelled)?;
            if slot.is_some() {
                on_step();
            }
        }
        arr
    };

    let octant_for = |c: usize| -> Option<&[T]> {
        if kernel.shared_channels {
            cached_shared_octant.or(octants[0].as_deref())
        } else {
            octants[c].as_deref()
        }
    };

    for by0_blk in (0..by_count).step_by(MAX_ACC_H) {
        let h_blocks = (by_count - by0_blk).min(MAX_ACC_H);
        for b0 in (0..bx_count).step_by(MAX_ACC_W_F32) {
            let w_blocks = (bx_count - b0).min(MAX_ACC_W_F32);
            let active_acc = h_blocks * w_blocks;
            acc_scales[..active_acc].fill(ScaledInput::empty());
            for acc_c in &mut acc {
                for slot in &mut acc_c[..active_acc] {
                    slot.fill(Complex::default());
                }
            }

            for p0 in (0..p_count).step_by(MAX_PSF_CHUNK_F32) {
                let hp = (p_count - p0).min(MAX_PSF_CHUNK_F32);
                let ix_min = b0 as isize - (p0 + hp - 1) as isize;
                let x_count = w_blocks + hp - 1;

                let fill_y = |iy_b: isize, source_y: &mut [u32]| -> (u32, u32) {
                    let y_start = oy as isize + (iy_b - 1) * b as isize + r as isize + 1;
                    let mut min_y = u32::MAX;
                    let mut max_y = 0_u32;
                    for (v, slot) in source_y.iter_mut().enumerate() {
                        let sy = reflect_index(y_start + v as isize, fh as usize) as u32;
                        min_y = min_y.min(sy);
                        max_y = max_y.max(sy);
                        *slot = sy;
                    }
                    (min_y, max_y)
                };

                let prepare_psf_row = |q: usize,
                                       h_specs: &mut [Vec<Vec<Complex<T>>>],
                                       row_buf: &mut [Complex<T>]|
                 -> Result<(), DiffusionError> {
                    for (hc, ch_h) in h_specs.iter_mut().enumerate() {
                        for (s, h_spec) in ch_h[..hp].iter_mut().enumerate() {
                            transform_psf_partition(
                                &plan,
                                kernel,
                                octant_for(hc),
                                hc,
                                inv_norm[hc],
                                p0 + s,
                                q,
                                b,
                                h_spec,
                                row_buf,
                                cancelled,
                            )?;
                        }
                    }
                    Ok(())
                };

                let transform_x_all = |ix_b: isize,
                                       (min_y, max_y): (u32, u32),
                                       source_x: &mut [u32],
                                       source_y: &[u32],
                                       dst_specs: [&mut [Complex<T>]; 3],
                                       row_buf: &mut [Complex<T>],
                                       cache: &mut InternalBlockCache|
                 -> Result<ScaledInput, DiffusionError> {
                    let x_start = ox as isize + (ix_b - 1) * b as isize + r as isize + 1;
                    let mut min_x = u32::MAX;
                    let mut max_x = 0_u32;
                    for (u, slot) in source_x.iter_mut().enumerate() {
                        let sx = reflect_index(x_start + u as isize, fw as usize) as u32;
                        min_x = min_x.min(sx);
                        max_x = max_x.max(sx);
                        *slot = sx;
                    }
                    let span_w = max_x - min_x + 1;
                    let sx_ref: &[u32] = source_x;
                    if source.is_expensive() {
                        let window = cache.prepare_window(
                            [min_x, min_y, span_w, max_y - min_y + 1],
                            full_dims,
                            source,
                            cancelled,
                        )?;
                        let range = (min_y..=max_y)
                            .into_par_iter()
                            .try_fold(InputRange::new, |mut range, sy| {
                                check_cancelled(cancelled)
                                    .map_err(|_| DiffusionError::Cancelled)?;
                                for sx in min_x..=max_x {
                                    range.include(window.sample(sx, sy));
                                }
                                Ok::<_, DiffusionError>(range)
                            })
                            .try_reduce(InputRange::new, |a, b| Ok(a.merge(b)))?;
                        let scale = range.scales()?;
                        for (c, dst_spec) in dst_specs.into_iter().enumerate() {
                            if scale[c] == 0.0 {
                                dst_spec.fill(Complex::default());
                                continue;
                            }
                            let inv_s = 1.0 / scale[c];
                            forward_real_block(
                                &plan,
                                active_in,
                                dst_spec,
                                row_buf,
                                cancelled,
                                |y, row| {
                                    let sy = source_y[y];
                                    for (dst, &sx) in row[..active_in].iter_mut().zip(sx_ref) {
                                        *dst = T::cast_f64(window.sample(sx, sy)[c] * inv_s);
                                    }
                                    row[active_in..].fill(T::zero_val());
                                },
                            )?;
                        }
                        Ok(ScaledInput { range, scale })
                    } else {
                        forward_real_block_rgb(
                            &plan, active_in, dst_specs, min_x, span_w, sx_ref, source_y, source,
                            cancelled,
                        )
                    }
                };

                let accumulate_block_into_row = |acc: &mut [Vec<Vec<Complex<T>>>; 3],
                                                 acc_scales: &mut [ScaledInput],
                                                 row_offset: usize,
                                                 x_spec: [&[Complex<T>]; 3],
                                                 x_scale: ScaledInput,
                                                 ix_b: isize,
                                                 h_specs: &[Vec<Vec<Complex<T>>>]|
                 -> Result<(), DiffusionError> {
                    for c in 0..3 {
                        let xs = x_scale.scale[c];
                        if xs == 0.0 {
                            continue;
                        }
                        let hc = if kernel.shared_channels { 0 } else { c };
                        for (slot, acc_slot) in acc[c][row_offset..row_offset + w_blocks]
                            .iter_mut()
                            .enumerate()
                        {
                            let p_signed = (b0 + slot) as isize - ix_b;
                            if p_signed >= p0 as isize && p_signed < (p0 + hp) as isize {
                                let target = &mut acc_scales[row_offset + slot];
                                target.range.min[c] = target.range.min[c].min(x_scale.range.min[c]);
                                target.range.max[c] = target.range.max[c].max(x_scale.range.max[c]);
                                if target.range.min[c] / target.range.max[c] < MIN_F32_RATIO {
                                    return Err(DiffusionError::F32Range);
                                }
                                let scale = &mut target.scale[c];
                                if *scale == 0.0 {
                                    *scale = xs;
                                } else if xs > *scale {
                                    rescale_spectrum(acc_slot, *scale / xs, cancelled)?;
                                    *scale = xs;
                                }
                                let ratio = xs / *scale;
                                if ratio < MIN_F32_RATIO {
                                    return Err(DiffusionError::F32Range);
                                }
                                let h = &h_specs[hc][(p_signed - p0 as isize) as usize];
                                accumulate_spectrum_scaled(
                                    acc_slot,
                                    x_spec[c],
                                    h,
                                    T::cast_f64(ratio),
                                    cancelled,
                                )?;
                            }
                        }
                    }
                    Ok(())
                };

                if h_blocks == 1 {
                    for q in 0..p_count {
                        prepare_psf_row(q, &mut h_specs, &mut row_buf)?;
                        let y_bounds = fill_y(by0_blk as isize - q as isize, &mut source_y);
                        for idx in 0..x_count {
                            let ix_b = ix_min + idx as isize;
                            let [xr, xg, xb] = &mut x_row;
                            let block_scale = transform_x_all(
                                ix_b,
                                y_bounds,
                                &mut source_x,
                                &source_y,
                                [&mut xr[0], &mut xg[0], &mut xb[0]],
                                &mut row_buf,
                                cache,
                            )?;
                            accumulate_block_into_row(
                                &mut acc,
                                &mut acc_scales,
                                0,
                                [&x_row[0][0], &x_row[1][0], &x_row[2][0]],
                                block_scale,
                                ix_b,
                                &h_specs,
                            )?;
                        }
                        on_step();
                    }
                } else {
                    debug_assert_eq!(h_blocks, 2);
                    // q = 0: prepare PSF row 0 once, accumulate `by_rel = 1` using `x_row[0]`,
                    // then populate `x_row[0..x_count]` with `by_rel = 0` for reuse at `q = 1`.
                    prepare_psf_row(0, &mut h_specs, &mut row_buf)?;
                    let y_bounds_1 = fill_y(by0_blk as isize + 1, &mut source_y);
                    for idx in 0..x_count {
                        let ix_b = ix_min + idx as isize;
                        let [xr, xg, xb] = &mut x_row;
                        let block_scale = transform_x_all(
                            ix_b,
                            y_bounds_1,
                            &mut source_x,
                            &source_y,
                            [&mut xr[0], &mut xg[0], &mut xb[0]],
                            &mut row_buf,
                            cache,
                        )?;
                        accumulate_block_into_row(
                            &mut acc,
                            &mut acc_scales,
                            w_blocks,
                            [&x_row[0][0], &x_row[1][0], &x_row[2][0]],
                            block_scale,
                            ix_b,
                            &h_specs,
                        )?;
                    }

                    let y_bounds_0 = fill_y(by0_blk as isize, &mut source_y);
                    for (idx, scale_slot) in x_scales[..x_count].iter_mut().enumerate() {
                        let ix_b = ix_min + idx as isize;
                        let [xr, xg, xb] = &mut x_row;
                        let block_scale = transform_x_all(
                            ix_b,
                            y_bounds_0,
                            &mut source_x,
                            &source_y,
                            [&mut xr[idx], &mut xg[idx], &mut xb[idx]],
                            &mut row_buf,
                            cache,
                        )?;
                        *scale_slot = block_scale;
                        accumulate_block_into_row(
                            &mut acc,
                            &mut acc_scales,
                            0,
                            [&x_row[0][idx], &x_row[1][idx], &x_row[2][idx]],
                            block_scale,
                            ix_b,
                            &h_specs,
                        )?;
                    }
                    on_step();

                    // q >= 1: prepare PSF row `q` once; reuse `x_row[idx]` for `by_rel = 1`,
                    // then overwrite `x_row[idx]` with `by0 - q` for `by_rel = 0`.
                    for q in 1..p_count {
                        prepare_psf_row(q, &mut h_specs, &mut row_buf)?;
                        let y_bounds_new = fill_y(by0_blk as isize - q as isize, &mut source_y);
                        for (idx, scale_slot) in x_scales[..x_count].iter_mut().enumerate() {
                            let ix_b = ix_min + idx as isize;
                            accumulate_block_into_row(
                                &mut acc,
                                &mut acc_scales,
                                w_blocks,
                                [&x_row[0][idx], &x_row[1][idx], &x_row[2][idx]],
                                *scale_slot,
                                ix_b,
                                &h_specs,
                            )?;
                            let [xr, xg, xb] = &mut x_row;
                            let block_scale = transform_x_all(
                                ix_b,
                                y_bounds_new,
                                &mut source_x,
                                &source_y,
                                [&mut xr[idx], &mut xg[idx], &mut xb[idx]],
                                &mut row_buf,
                                cache,
                            )?;
                            *scale_slot = block_scale;
                            accumulate_block_into_row(
                                &mut acc,
                                &mut acc_scales,
                                0,
                                [&x_row[0][idx], &x_row[1][idx], &x_row[2][idx]],
                                block_scale,
                                ix_b,
                                &h_specs,
                            )?;
                        }
                        on_step();
                    }
                }
            }

            for (c, acc_c) in acc.iter_mut().enumerate() {
                for by_rel in 0..h_blocks {
                    let by = by0_blk + by_rel;
                    let out_by0 = by * b;
                    let bh = (oh_usize - out_by0).min(b);
                    for slot in 0..w_blocks {
                        let bx = b0 + slot;
                        let out_bx0 = bx * b;
                        let bw = (ow_usize - out_bx0).min(b);
                        let i = by_rel * w_blocks + slot;
                        let scale_c = acc_scales[i].scale[c];
                        if scale_c == 0.0 {
                            check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
                            for dy in 0..bh {
                                let row =
                                    &mut out[(out_by0 + dy) * ow_usize..][out_bx0..out_bx0 + bw];
                                for dst in row {
                                    dst[c] *= keep;
                                }
                            }
                        } else {
                            inverse_real_block_blend(
                                &plan,
                                &mut acc_c[i],
                                b - 1,
                                b - 1,
                                out,
                                ow_usize,
                                out_bx0,
                                out_by0,
                                bw,
                                bh,
                                c,
                                keep,
                                p_s * scale_c * plan.inv_scale,
                                cancelled,
                            )?;
                        }
                        on_step();
                    }
                }
            }
        }
    }

    check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)
}

/// Sequential per-channel OLS (`f64` export and wide-range preview retry).
#[allow(clippy::too_many_arguments)]
fn convolve_windowed_ols_sequential<T: FftScalar, S: DiffusionSource>(
    out: &mut [Channels],
    out_rect: [u32; 4],
    kernel: &DiffusionKernel,
    inv_norm: [f64; 3],
    cached_shared_octant: Option<&[T]>,
    full_dims: [u32; 2],
    block_side: usize,
    source: &S,
    cache: &mut InternalBlockCache,
    cancelled: &AtomicBool,
    on_step: &mut dyn FnMut(),
) -> Result<(), DiffusionError> {
    let [_, _, ow, oh] = out_rect;
    let dims = [ow as usize, oh as usize];
    assert_eq!(dims[0].checked_mul(dims[1]), Some(out.len()));
    if out.is_empty() {
        return Ok(());
    }

    init_unblurred_out(
        out, out_rect, full_dims, block_side, source, cache, cancelled, on_step,
    )?;
    let active_in = 2 * block_side - 1;
    convolve_ols_sequential::<T, _>(
        out,
        dims,
        kernel,
        inv_norm,
        cached_shared_octant,
        block_side,
        WindowedOlsInput {
            out_rect,
            full_dims,
            source,
            cache,
            source_x: vec![0; active_in],
            source_y: vec![0; active_in],
            y_bounds: (0, 0),
            block_side,
            radius: kernel.radius,
        },
        cancelled,
        on_step,
    )
}

trait SequentialOlsInput<T: FftScalar> {
    fn prepare_channel(
        &mut self,
        c: usize,
        out: &[Channels],
        cancelled: &AtomicBool,
    ) -> Result<f64, DiffusionError>;

    fn prepare_y(&mut self, iy_b: isize);

    fn transform_block(
        &mut self,
        plan: &FftPlan2d<T>,
        c: usize,
        ix_b: isize,
        dst_spec: &mut [Complex<T>],
        row_buf: &mut [Complex<T>],
        cancelled: &AtomicBool,
    ) -> Result<(), DiffusionError>;
}

struct WindowedOlsInput<'a, S> {
    out_rect: [u32; 4],
    full_dims: [u32; 2],
    source: &'a S,
    cache: &'a mut InternalBlockCache,
    source_x: Vec<u32>,
    source_y: Vec<u32>,
    y_bounds: (u32, u32),
    block_side: usize,
    radius: usize,
}

impl<T: FftScalar, S: DiffusionSource> SequentialOlsInput<T> for WindowedOlsInput<'_, S> {
    fn prepare_channel(
        &mut self,
        _c: usize,
        _out: &[Channels],
        _cancelled: &AtomicBool,
    ) -> Result<f64, DiffusionError> {
        Ok(1.0)
    }

    fn prepare_y(&mut self, iy_b: isize) {
        let y_start = self.out_rect[1] as isize + block_start(iy_b, self.block_side, self.radius);
        let mut min_y = u32::MAX;
        let mut max_y = 0_u32;
        for (v, slot) in self.source_y.iter_mut().enumerate() {
            let sy = reflect_index(y_start + v as isize, self.full_dims[1] as usize) as u32;
            min_y = min_y.min(sy);
            max_y = max_y.max(sy);
            *slot = sy;
        }
        self.y_bounds = (min_y, max_y);
    }

    fn transform_block(
        &mut self,
        plan: &FftPlan2d<T>,
        c: usize,
        ix_b: isize,
        dst_spec: &mut [Complex<T>],
        row_buf: &mut [Complex<T>],
        cancelled: &AtomicBool,
    ) -> Result<(), DiffusionError> {
        let x_start = self.out_rect[0] as isize + block_start(ix_b, self.block_side, self.radius);
        let mut min_x = u32::MAX;
        let mut max_x = 0_u32;
        for (u, slot) in self.source_x.iter_mut().enumerate() {
            let sx = reflect_index(x_start + u as isize, self.full_dims[0] as usize) as u32;
            min_x = min_x.min(sx);
            max_x = max_x.max(sx);
            *slot = sx;
        }
        let span_w = max_x - min_x + 1;
        let active_in = self.source_x.len();
        let (min_y, max_y) = self.y_bounds;
        let source_x = &self.source_x;
        let source_y = &self.source_y;
        if self.source.is_expensive() {
            let window = self.cache.prepare_window(
                [min_x, min_y, span_w, max_y - min_y + 1],
                self.full_dims,
                self.source,
                cancelled,
            )?;
            forward_real_block(plan, active_in, dst_spec, row_buf, cancelled, |y, row| {
                let sy = source_y[y];
                for (dst, &sx) in row[..active_in].iter_mut().zip(source_x) {
                    *dst = T::cast_f64(window.sample(sx, sy)[c]);
                }
                row[active_in..].fill(T::zero_val());
            })
        } else {
            forward_real_block_direct_channel(
                plan,
                active_in,
                dst_spec,
                row_buf,
                c,
                min_x,
                span_w,
                source_x,
                source_y,
                self.source,
                cancelled,
            )
        }
    }
}

struct InPlaceOlsInput {
    width: usize,
    height: usize,
    reflect: BoundaryReflect,
    orig_channel: Vec<f64>,
    source_x: Vec<Option<usize>>,
    source_y: Vec<Option<usize>>,
    inv_ch_scale: f64,
    block_side: usize,
    radius: usize,
}

impl<T: FftScalar> SequentialOlsInput<T> for InPlaceOlsInput {
    fn prepare_channel(
        &mut self,
        c: usize,
        out: &[Channels],
        cancelled: &AtomicBool,
    ) -> Result<f64, DiffusionError> {
        let ch_max = self
            .orig_channel
            .par_chunks_mut(4096)
            .zip(out.par_chunks(4096))
            .try_fold(
                || 0.0_f64,
                |mut max_v, (dst, src)| {
                    check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
                    for (d, s) in dst.iter_mut().zip(src) {
                        *d = s[c];
                        max_v = max_v.max(s[c].abs());
                    }
                    Ok::<_, DiffusionError>(max_v)
                },
            )
            .try_reduce(|| 0.0_f64, |a, b| Ok(a.max(b)))?;
        let ch_scale = if T::IS_F32 {
            f32_safe_scale(ch_max)
        } else {
            1.0
        };
        self.inv_ch_scale = 1.0 / ch_scale;
        Ok(ch_scale)
    }

    fn prepare_y(&mut self, iy_b: isize) {
        let y_start = block_start(iy_b, self.block_side, self.radius);
        for (v, slot) in self.source_y.iter_mut().enumerate() {
            *slot = sample_coord(
                y_start + v as isize,
                self.height,
                self.reflect.top,
                self.reflect.bottom,
            );
        }
    }

    fn transform_block(
        &mut self,
        plan: &FftPlan2d<T>,
        _c: usize,
        ix_b: isize,
        dst_spec: &mut [Complex<T>],
        row_buf: &mut [Complex<T>],
        cancelled: &AtomicBool,
    ) -> Result<(), DiffusionError> {
        let x_start = block_start(ix_b, self.block_side, self.radius);
        for (u, slot) in self.source_x.iter_mut().enumerate() {
            *slot = sample_coord(
                x_start + u as isize,
                self.width,
                self.reflect.left,
                self.reflect.right,
            );
        }
        let active_in = self.source_x.len();
        forward_real_block(plan, active_in, dst_spec, row_buf, cancelled, |y, row| {
            let sy = self.source_y[y];
            for (dst, &sx) in row[..active_in].iter_mut().zip(&self.source_x) {
                let v = match (sx, sy) {
                    (Some(x), Some(y)) => self.orig_channel[y * self.width + x] * self.inv_ch_scale,
                    _ => 0.0,
                };
                *dst = T::cast_f64(v);
            }
            row[active_in..].fill(T::zero_val());
        })
    }
}

fn block_start(block: isize, b: usize, r: usize) -> isize {
    (block - 1) * b as isize + r as isize + 1
}

fn sample_coord(coord: isize, len: usize, neg_reflect: bool, pos_reflect: bool) -> Option<usize> {
    if coord < 0 {
        neg_reflect.then(|| reflect_index(coord, len))
    } else if coord >= len as isize {
        pos_reflect.then(|| reflect_index(coord, len))
    } else {
        Some(coord as usize)
    }
}

#[allow(clippy::too_many_arguments)]
fn prepare_psf_row<T: FftScalar>(
    plan: &FftPlan2d<T>,
    kernel: &DiffusionKernel,
    octant: Option<&[T]>,
    c: usize,
    inv_norm: f64,
    p0: usize,
    q: usize,
    b: usize,
    h_specs: &mut [Vec<Complex<T>>],
    row_buf: &mut [Complex<T>],
    cancelled: &AtomicBool,
) -> Result<(), DiffusionError> {
    for (s, h_spec) in h_specs.iter_mut().enumerate() {
        transform_psf_partition(
            plan,
            kernel,
            octant,
            c,
            inv_norm,
            p0 + s,
            q,
            b,
            h_spec,
            row_buf,
            cancelled,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn convolve_ols_sequential<T: FftScalar, I: SequentialOlsInput<T>>(
    out: &mut [Channels],
    [width, height]: [usize; 2],
    kernel: &DiffusionKernel,
    inv_norm: [f64; 3],
    cached_shared_octant: Option<&[T]>,
    b: usize,
    mut input: I,
    cancelled: &AtomicBool,
    on_step: &mut dyn FnMut(),
) -> Result<(), DiffusionError> {
    const _: () = assert!(MAX_ACC_H == 2, "sequential OLS ring requires MAX_ACC_H = 2");

    let n = 2 * b;
    let plan = FftPlan2d::<T>::new(n, n);
    debug_assert_eq!([plan.nx, plan.ny], [n, n]);
    let spec_len = plan.half_w * plan.ny;

    let p_count = (2 * kernel.radius + 1).div_ceil(b);
    let bx_count = width.div_ceil(b);
    let by_count = height.div_ceil(b);
    let max_w_blocks = bx_count.min(MAX_ACC_W);
    let max_h_blocks = by_count.min(MAX_ACC_H);
    let max_hp = p_count.min(MAX_PSF_CHUNK_F64);
    let max_x_blocks = if max_h_blocks > 1 {
        max_w_blocks + max_hp - 1
    } else {
        1
    };

    let spectra = |count| vec![vec![Complex::default(); spec_len]; count];
    let mut acc = spectra(max_w_blocks * max_h_blocks);
    let mut x_row = spectra(max_x_blocks);
    let mut h_specs = spectra(max_hp);
    let mut row_buf = vec![Complex::default(); n * plan.half_w];
    let keep = 1.0 - kernel.p_s;

    let shared_octant = if kernel.shared_channels {
        if cached_shared_octant.is_some() {
            on_step();
            None
        } else {
            let octant = kernel
                .octant_channel_budgeted::<T>(0, inv_norm[0], 1, cancelled)
                .ok_or(DiffusionError::Cancelled)?;
            if octant.is_some() {
                on_step();
            }
            octant
        }
    } else {
        None
    };

    for c in 0..3 {
        check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
        let ch_scale = input.prepare_channel(c, out, cancelled)?;
        let p_s_scaled = kernel.p_s * ch_scale * plan.inv_scale;
        let psf_c = if kernel.shared_channels { 0 } else { c };
        let owned_octant = if kernel.shared_channels {
            None
        } else {
            let octant = kernel
                .octant_channel_budgeted::<T>(psf_c, inv_norm[psf_c], 1, cancelled)
                .ok_or(DiffusionError::Cancelled)?;
            if octant.is_some() {
                on_step();
            }
            octant
        };
        let octant = cached_shared_octant
            .filter(|_| kernel.shared_channels)
            .or(shared_octant.as_deref())
            .or(owned_octant.as_deref());

        for by0_blk in (0..by_count).step_by(MAX_ACC_H) {
            let h_blocks = (by_count - by0_blk).min(MAX_ACC_H);
            for b0 in (0..bx_count).step_by(MAX_ACC_W) {
                let w_blocks = (bx_count - b0).min(MAX_ACC_W);
                let (acc_0, acc_1) = acc[..h_blocks * w_blocks].split_at_mut(w_blocks);
                for slot in acc_0.iter_mut().chain(acc_1.iter_mut()) {
                    slot.fill(Complex::default());
                }

                for p0 in (0..p_count).step_by(MAX_PSF_CHUNK_F64) {
                    let hp = (p_count - p0).min(MAX_PSF_CHUNK_F64);
                    let ix_min = b0 as isize - (p0 + hp - 1) as isize;
                    let x_count = w_blocks + hp - 1;
                    let h_specs = &mut h_specs[..hp];

                    let accumulate_into_row = |acc_row: &mut [Vec<Complex<T>>],
                                               x_spec: &[Complex<T>],
                                               ix_b: isize,
                                               h_specs: &[Vec<Complex<T>>]|
                     -> Result<(), DiffusionError> {
                        for (slot, acc_slot) in acc_row.iter_mut().enumerate() {
                            let p_signed = (b0 + slot) as isize - ix_b;
                            if p_signed >= p0 as isize && p_signed < (p0 + hp) as isize {
                                let h = &h_specs[(p_signed - p0 as isize) as usize];
                                accumulate_spectrum(acc_slot, x_spec, h, cancelled)?;
                            }
                        }
                        Ok(())
                    };

                    for q in 0..p_count {
                        prepare_psf_row(
                            &plan,
                            kernel,
                            octant,
                            psf_c,
                            inv_norm[psf_c],
                            p0,
                            q,
                            b,
                            h_specs,
                            &mut row_buf,
                            cancelled,
                        )?;
                        if h_blocks == 2 && q == 0 {
                            // The lower output row needs one extra input row to start the ring.
                            input.prepare_y(by0_blk as isize + 1);
                            for idx in 0..x_count {
                                let ix_b = ix_min + idx as isize;
                                let x_spec = &mut x_row[0];
                                input.transform_block(
                                    &plan,
                                    c,
                                    ix_b,
                                    x_spec,
                                    &mut row_buf,
                                    cancelled,
                                )?;
                                accumulate_into_row(acc_1, x_spec, ix_b, h_specs)?;
                            }
                        }

                        input.prepare_y(by0_blk as isize - q as isize);
                        for idx in 0..x_count {
                            let ix_b = ix_min + idx as isize;
                            let x_spec = &mut x_row[if h_blocks == 1 { 0 } else { idx }];
                            if h_blocks == 2 && q > 0 {
                                // Use the previous input row for the lower output before replacing it.
                                accumulate_into_row(acc_1, x_spec, ix_b, h_specs)?;
                            }
                            input.transform_block(
                                &plan,
                                c,
                                ix_b,
                                x_spec,
                                &mut row_buf,
                                cancelled,
                            )?;
                            accumulate_into_row(acc_0, x_spec, ix_b, h_specs)?;
                        }
                        on_step();
                    }
                }

                for by_rel in 0..h_blocks {
                    let by = by0_blk + by_rel;
                    let out_by0 = by * b;
                    let bh = (height - out_by0).min(b);
                    for slot in 0..w_blocks {
                        let bx = b0 + slot;
                        let out_bx0 = bx * b;
                        let bw = (width - out_bx0).min(b);
                        inverse_real_block_blend(
                            &plan,
                            &mut acc[by_rel * w_blocks + slot],
                            b - 1,
                            b - 1,
                            out,
                            width,
                            out_bx0,
                            out_by0,
                            bw,
                            bh,
                            c,
                            keep,
                            p_s_scaled,
                            cancelled,
                        )?;
                        on_step();
                    }
                }
            }
        }
    }

    check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)
}

/// In-place partitioned OLS fallback for `apply_cancellable` when a standalone buffer
/// exceeds the direct-FFT memory budget.
#[allow(clippy::too_many_arguments)]
pub(super) fn apply_in_place_ols<T: FftScalar>(
    pixels: &mut [Channels],
    width: usize,
    height: usize,
    kernel: &DiffusionKernel,
    inv_norm: [f64; 3],
    reflect: BoundaryReflect,
    block_side: usize,
    cancelled: &AtomicBool,
    report: &mut dyn FnMut(f64),
) -> Option<()> {
    check_cancelled(cancelled).ok()?;
    let active_in = 2 * block_side - 1;
    let estimate = estimated_milestones(
        width as u32,
        height as u32,
        kernel.radius,
        block_side,
        kernel.shared_channels,
        false,
        false,
    );
    convolve_ols_sequential::<T, _>(
        pixels,
        [width, height],
        kernel,
        inv_norm,
        None,
        block_side,
        InPlaceOlsInput {
            width,
            height,
            reflect,
            orig_channel: vec![0.0; width * height],
            source_x: vec![None; active_in],
            source_y: vec![None; active_in],
            inv_ch_scale: 1.0,
            block_side,
            radius: kernel.radius,
        },
        cancelled,
        &mut milestone_reporter(estimate, [0.0, 1.0], report),
    )
    .ok()
}

#[inline]
fn lookup_psf<T: FftScalar>(
    kernel: &DiffusionKernel,
    octant: Option<&[T]>,
    qx: usize,
    qy: usize,
    c: usize,
    inv_norm: f64,
) -> T {
    if let Some(oct) = octant {
        let (u, v) = if qx <= qy { (qx, qy) } else { (qy, qx) };
        oct[v * (v + 1) / 2 + u]
    } else {
        T::cast_f64(kernel.eval_channel(qx, qy, c, inv_norm))
    }
}

#[allow(clippy::too_many_arguments)]
fn transform_psf_partition<T: FftScalar>(
    plan: &FftPlan2d<T>,
    kernel: &DiffusionKernel,
    octant: Option<&[T]>,
    c: usize,
    inv_norm: f64,
    p: usize,
    q: usize,
    b: usize,
    h_spec: &mut [Complex<T>],
    row_buf: &mut [Complex<T>],
    cancelled: &AtomicBool,
) -> Result<(), DiffusionError> {
    let r = kernel.radius;
    let k_side = 2 * r + 1;
    let dx0 = -(r as isize) + (p * b) as isize;
    let dy0 = -(r as isize) + (q * b) as isize;
    let pw = b.min(k_side - p * b);
    let ph = b.min(k_side - q * b);
    forward_real_block(plan, ph, h_spec, row_buf, cancelled, |y, row| {
        let qy = (dy0 + y as isize).unsigned_abs();
        for (u, dst) in row[..pw].iter_mut().enumerate() {
            let qx = (dx0 + u as isize).unsigned_abs();
            *dst = lookup_psf(kernel, octant, qx, qy, c, inv_norm);
        }
        row[pw..].fill(T::zero_val());
    })
}

fn forward_real_block<T: FftScalar>(
    plan: &FftPlan2d<T>,
    active_rows: usize,
    col_major: &mut [Complex<T>],
    row_buf: &mut [Complex<T>],
    cancelled: &AtomicBool,
    fill_row: impl Fn(usize, &mut [T]) + Sync,
) -> Result<(), DiffusionError> {
    let nx = plan.nx;
    let half_w = plan.half_w;
    let scratch_len = plan.row_fwd.get_scratch_len();

    row_buf[..active_rows * half_w]
        .par_chunks_mut(ROWS_PER_TASK * half_w)
        .enumerate()
        .try_for_each_init(
            || {
                (
                    vec![T::zero_val(); nx],
                    vec![Complex::default(); scratch_len],
                )
            },
            |(real_buf, scratch), (chunk_idx, chunk)| {
                check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
                let y_base = chunk_idx * ROWS_PER_TASK;
                for (dy, out_row) in chunk.chunks_exact_mut(half_w).enumerate() {
                    fill_row(y_base + dy, real_buf);
                    plan.row_fwd
                        .process_with_scratch(real_buf, out_row, scratch)
                        .expect("valid OLS R2C row dimensions");
                }
                Ok::<_, DiffusionError>(())
            },
        )?;

    transpose_and_col_fwd(plan, active_rows, row_buf, col_major, cancelled)
}

/// Zero-cache direct single-channel row fill + forward 2D FFT for inexpensive sources.
#[allow(clippy::too_many_arguments)]
fn forward_real_block_direct_channel<T: FftScalar, S: DiffusionSource>(
    plan: &FftPlan2d<T>,
    active_rows: usize,
    col_major: &mut [Complex<T>],
    row_buf: &mut [Complex<T>],
    c: usize,
    min_x: u32,
    span_w: u32,
    source_x: &[u32],
    source_y: &[u32],
    source: &S,
    cancelled: &AtomicBool,
) -> Result<(), DiffusionError> {
    let nx = plan.nx;
    let half_w = plan.half_w;
    let active_in = source_x.len();
    let scratch_len = plan.row_fwd.get_scratch_len();

    row_buf[..active_rows * half_w]
        .par_chunks_mut(ROWS_PER_TASK * half_w)
        .enumerate()
        .try_for_each_init(
            || {
                (
                    vec![[0.0_f64; 3]; span_w as usize],
                    vec![T::zero_val(); nx],
                    vec![Complex::default(); scratch_len],
                )
            },
            |(src_line, real_buf, scratch), (chunk_idx, chunk)| {
                check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
                let y_base = chunk_idx * ROWS_PER_TASK;
                let mut cached_sy = u32::MAX;
                for (dy, out_row) in chunk.chunks_exact_mut(half_w).enumerate() {
                    let sy = source_y[y_base + dy];
                    if sy != cached_sy {
                        source.fill_finite_rect([min_x, sy, span_w, 1], src_line, cancelled)?;
                        cached_sy = sy;
                    }
                    for (dst, &sx) in real_buf[..active_in].iter_mut().zip(source_x) {
                        *dst = T::cast_f64(src_line[(sx - min_x) as usize][c]);
                    }
                    real_buf[active_in..].fill(T::zero_val());
                    plan.row_fwd
                        .process_with_scratch(real_buf, out_row, scratch)
                        .expect("valid OLS R2C row dimensions");
                }
                Ok::<_, DiffusionError>(())
            },
        )?;

    transpose_and_col_fwd(plan, active_rows, row_buf, col_major, cancelled)
}

/// Zero-cache 3-channel bundled row fill + forward 2D FFT for inexpensive `f32` sources.
/// Streams in `RGB_STRIP_H`-row strips, dynamically promoting each channel's power-of-two
/// block scale whenever a later strip has a larger magnitude so no pixel ever overflows `f32`.
#[allow(clippy::too_many_arguments)]
fn forward_real_block_rgb<T: FftScalar, S: DiffusionSource>(
    plan: &FftPlan2d<T>,
    active_rows: usize,
    dst_specs: [&mut [Complex<T>]; 3],
    min_x: u32,
    span_w: u32,
    source_x: &[u32],
    source_y: &[u32],
    source: &S,
    cancelled: &AtomicBool,
) -> Result<ScaledInput, DiffusionError> {
    let nx = plan.nx;
    let ny = plan.ny;
    let half_w = plan.half_w;
    let active_in = source_x.len();
    let scratch_len = plan.row_fwd.get_scratch_len();
    let strip_cap = RGB_STRIP_H.min(active_rows);
    let span_w_u = span_w as usize;

    let mut strip_rgb = [
        vec![Complex::<T>::default(); strip_cap * half_w],
        vec![Complex::<T>::default(); strip_cap * half_w],
        vec![Complex::<T>::default(); strip_cap * half_w],
    ];
    let mut strip_pixels = vec![[0.0_f64; 3]; strip_cap * span_w_u];
    let [spec_r, spec_g, spec_b] = dst_specs;
    let mut block_scale = [0.0_f64; 3];
    let mut block_range = InputRange::new();

    for y0 in (0..active_rows).step_by(strip_cap) {
        let strip_h = (active_rows - y0).min(strip_cap);
        let strip_slice = &mut strip_pixels[..strip_h * span_w_u];

        // 1. Scan each sampled row once; the full range includes earlier strips.
        let strip_range = strip_slice
            .par_chunks_exact_mut(span_w_u)
            .enumerate()
            .try_fold(InputRange::new, |mut range, (dy, row)| {
                let sy = source_y[y0 + dy];
                source.fill_finite_rect([min_x, sy, span_w, 1], row, cancelled)?;
                for &p in row.iter() {
                    range.include(p);
                }
                Ok::<_, DiffusionError>(range)
            })
            .try_reduce(InputRange::new, |a, b| Ok(a.merge(b)))?;
        block_range = block_range.merge(strip_range);
        let next_scales = block_range.scales()?;

        // 2. Promote block_scale if this strip exceeds previous rows, rescaling prior rows in place.
        let specs: [&mut [Complex<T>]; 3] = [spec_r, spec_g, spec_b];
        for (c, (spec, next_scale)) in specs.into_iter().zip(next_scales).enumerate() {
            if block_scale[c] == 0.0 {
                block_scale[c] = next_scale;
            } else if next_scale > block_scale[c] {
                let ratio = block_scale[c] / next_scale;
                if ratio < MIN_F32_RATIO {
                    return Err(DiffusionError::F32Range);
                }
                let ratio = T::cast_f64(ratio);
                spec.par_chunks_exact_mut(ny).try_for_each(|col| {
                    check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
                    for v in &mut col[..y0] {
                        *v = Complex::new(v.re * ratio, v.im * ratio);
                    }
                    Ok::<_, DiffusionError>(())
                })?;
                block_scale[c] = next_scale;
            }
        }
        let inv_scale = block_scale.map(|s| if s == 0.0 { 0.0 } else { 1.0 / s });

        // 3. Transform all 3 channels of this strip using the safe block_scale.
        let [sr, sg, sb] = &mut strip_rgb;
        let len = strip_h * half_w;
        sr[..len]
            .par_chunks_mut(ROWS_PER_TASK * half_w)
            .zip(sg[..len].par_chunks_mut(ROWS_PER_TASK * half_w))
            .zip(sb[..len].par_chunks_mut(ROWS_PER_TASK * half_w))
            .enumerate()
            .try_for_each_init(
                || {
                    (
                        vec![T::zero_val(); nx],
                        vec![Complex::default(); scratch_len],
                    )
                },
                |(real_buf, scratch), (chunk_idx, ((cr, cg), cb))| {
                    check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
                    let dy_base = chunk_idx * ROWS_PER_TASK;
                    for (local_dy, ((rr, rg), rb)) in cr
                        .chunks_exact_mut(half_w)
                        .zip(cg.chunks_exact_mut(half_w))
                        .zip(cb.chunks_exact_mut(half_w))
                        .enumerate()
                    {
                        let src_line = &strip_slice[(dy_base + local_dy) * span_w_u..][..span_w_u];
                        for (c, out_row) in [(0, rr), (1, rg), (2, rb)] {
                            let inv_s = inv_scale[c];
                            if inv_s == 0.0 {
                                out_row.fill(Complex::default());
                                continue;
                            }
                            for (dst, &sx) in real_buf[..active_in].iter_mut().zip(source_x) {
                                *dst = T::cast_f64(src_line[(sx - min_x) as usize][c] * inv_s);
                            }
                            real_buf[active_in..].fill(T::zero_val());
                            plan.row_fwd
                                .process_with_scratch(real_buf, out_row, scratch)
                                .expect("valid OLS R2C RGB row dimensions");
                        }
                    }
                    Ok::<_, DiffusionError>(())
                },
            )?;

        for (strip, spec) in [
            (&sr[..len], &mut *spec_r),
            (&sg[..len], &mut *spec_g),
            (&sb[..len], &mut *spec_b),
        ] {
            transpose_strip_to_cols(strip, half_w, spec, ny, y0, strip_h, active_rows, cancelled)
                .ok_or(DiffusionError::Cancelled)?;
        }
    }

    let col_scratch = plan.col_fwd.get_inplace_scratch_len();
    for (c, spec) in [spec_r, spec_g, spec_b].into_iter().enumerate() {
        if block_scale[c] == 0.0 {
            continue;
        }
        spec.par_chunks_mut(COL_BAND * ny).try_for_each_init(
            || vec![Complex::default(); col_scratch],
            |scratch, cols| {
                check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
                for col in cols.chunks_exact_mut(ny) {
                    plan.col_fwd.process_with_scratch(col, scratch);
                }
                Ok::<_, DiffusionError>(())
            },
        )?;
    }
    Ok(ScaledInput {
        range: block_range,
        scale: block_scale,
    })
}

fn transpose_and_col_fwd<T: FftScalar>(
    plan: &FftPlan2d<T>,
    active_rows: usize,
    row_buf: &[Complex<T>],
    col_major: &mut [Complex<T>],
    cancelled: &AtomicBool,
) -> Result<(), DiffusionError> {
    let ny = plan.ny;
    let half_w = plan.half_w;
    let col_scratch = plan.col_fwd.get_inplace_scratch_len();
    col_major
        .par_chunks_mut(COL_BAND * ny)
        .enumerate()
        .try_for_each_init(
            || vec![Complex::default(); col_scratch],
            |scratch, (band, cols)| {
                check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
                let k_start = band * COL_BAND;
                let band_cols = cols.len() / ny;
                for y_block in (0..active_rows).step_by(32) {
                    let y_end = (y_block + 32).min(active_rows);
                    for y in y_block..y_end {
                        let src = &row_buf[y * half_w + k_start..y * half_w + k_start + band_cols];
                        for (col, &val) in cols.chunks_exact_mut(ny).zip(src) {
                            col[y] = val;
                        }
                    }
                }
                for col in cols.chunks_exact_mut(ny) {
                    col[active_rows..].fill(Complex::default());
                    plan.col_fwd.process_with_scratch(col, scratch);
                }
                Ok::<_, DiffusionError>(())
            },
        )
}

fn accumulate_spectrum<T: FftScalar>(
    acc: &mut [Complex<T>],
    x_spec: &[Complex<T>],
    h_spec: &[Complex<T>],
    cancelled: &AtomicBool,
) -> Result<(), DiffusionError> {
    acc.par_chunks_mut(8192)
        .zip(x_spec.par_chunks(8192).zip(h_spec.par_chunks(8192)))
        .try_for_each(|(dst, (x, h))| {
            check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
            for (d, (&xv, &hv)) in dst.iter_mut().zip(x.iter().zip(h)) {
                *d = *d + xv * hv;
            }
            Ok::<_, DiffusionError>(())
        })
}

fn accumulate_spectrum_scaled<T: FftScalar>(
    acc: &mut [Complex<T>],
    x_spec: &[Complex<T>],
    h_spec: &[Complex<T>],
    scale: T,
    cancelled: &AtomicBool,
) -> Result<(), DiffusionError> {
    if scale == T::cast_f64(1.0) {
        return accumulate_spectrum(acc, x_spec, h_spec, cancelled);
    }
    acc.par_chunks_mut(8192)
        .zip(x_spec.par_chunks(8192).zip(h_spec.par_chunks(8192)))
        .try_for_each(|(dst, (x, h))| {
            check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
            for (d, (&xv, &hv)) in dst.iter_mut().zip(x.iter().zip(h)) {
                let scaled = Complex::new(xv.re * scale, xv.im * scale);
                *d = *d + scaled * hv;
            }
            Ok::<_, DiffusionError>(())
        })
}

#[allow(clippy::too_many_arguments)]
fn inverse_real_block_blend<T: FftScalar>(
    plan: &FftPlan2d<T>,
    col_major: &mut [Complex<T>],
    pad_top: usize,
    pad_left: usize,
    out: &mut [Channels],
    out_stride: usize,
    out_bx0: usize,
    out_by0: usize,
    bw: usize,
    bh: usize,
    c: usize,
    keep: f64,
    p_s_scaled: f64,
    cancelled: &AtomicBool,
) -> Result<(), DiffusionError> {
    let nx = plan.nx;
    let ny = plan.ny;
    let half_w = plan.half_w;
    let col_scratch = plan.col_inv.get_inplace_scratch_len();
    let row_scratch = plan.row_inv.get_scratch_len();
    let last = half_w - 1;

    col_major.par_chunks_mut(COL_BAND * ny).try_for_each_init(
        || vec![Complex::default(); col_scratch],
        |scratch, cols| {
            check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
            for col in cols.chunks_exact_mut(ny) {
                plan.col_inv.process_with_scratch(col, scratch);
            }
            Ok::<_, DiffusionError>(())
        },
    )?;

    // Fused gather from `col_major` into L2-resident row tiles + row C2R inverse FFT + blend.
    out[out_by0 * out_stride..(out_by0 + bh) * out_stride]
        .par_chunks_mut(ROWS_PER_TASK * out_stride)
        .enumerate()
        .try_for_each_init(
            || {
                (
                    vec![Complex::default(); ROWS_PER_TASK * half_w],
                    vec![T::zero_val(); nx],
                    vec![Complex::default(); row_scratch],
                )
            },
            |(local_rows, real_out, scratch), (group_idx, dst_group)| {
                check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
                let count = dst_group.len() / out_stride;
                let y_start = pad_top + group_idx * ROWS_PER_TASK;
                let row_tile = &mut local_rows[..count * half_w];
                for k_block in (0..half_w).step_by(32) {
                    let k_end = (k_block + 32).min(half_w);
                    for k in k_block..k_end {
                        let col = &col_major[k * ny + y_start..][..count];
                        for (dy, &val) in col.iter().enumerate() {
                            row_tile[dy * half_w + k] = val;
                        }
                    }
                }
                for (dst_row, spec_row) in dst_group
                    .chunks_exact_mut(out_stride)
                    .zip(row_tile.chunks_exact_mut(half_w))
                {
                    spec_row[0].im = T::zero_val();
                    spec_row[last].im = T::zero_val();
                    plan.row_inv
                        .process_with_scratch(spec_row, real_out, scratch)
                        .expect("valid OLS C2R row dimensions");
                    let cropped = &real_out[pad_left..pad_left + bw];
                    for (dst, &val) in dst_row[out_bx0..out_bx0 + bw].iter_mut().zip(cropped) {
                        dst[c] = keep * dst[c] + p_s_scaled * val.into_f64();
                    }
                }
                Ok::<_, DiffusionError>(())
            },
        )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::diffusion::{
        DiffusionFilterFamily, DiffusionFilterSettings, SAMPLE_BLOCK_SIDE,
    };
    use std::{io, sync::atomic::Ordering::Relaxed};

    const BLOCK: usize = 8;
    const RADIUS: usize = 13;
    const DIMS: [u32; 2] = [27, 19];

    struct TestSource<'a> {
        pixels: &'a [Channels],
        width: u32,
        expensive: bool,
        fail: AtomicBool,
    }

    impl DiffusionSource for TestSource<'_> {
        fn fill_rect(
            &self,
            [x, y, w, h]: [u32; 4],
            out: &mut [Channels],
            _: &AtomicBool,
        ) -> Result<(), DiffusionError> {
            if self.fail.load(Relaxed) {
                return Err(DiffusionError::SourceIo(io::Error::from(
                    io::ErrorKind::UnexpectedEof,
                )));
            }
            let stride = w as usize;
            for (row, sy) in out.chunks_exact_mut(stride).zip(y..y + h) {
                let start = (sy * self.width + x) as usize;
                row.copy_from_slice(&self.pixels[start..][..stride]);
            }
            Ok(())
        }

        fn is_expensive(&self) -> bool {
            self.expensive
        }
    }

    fn kernel(warmth: f64) -> DiffusionKernel {
        DiffusionKernel::new_subset(
            DiffusionFilterSettings {
                enabled: true,
                family: DiffusionFilterFamily::Glimmerglass,
                strength: 0.75,
                spatial_scale: 1.0,
                halo_warmth: warmth,
            },
            40.0,
            RADIUS,
            DiffusionKernel::ALL_TERMS_MASK,
        )
        .unwrap()
    }

    fn pixels() -> Vec<Channels> {
        (0..DIMS[0] * DIMS[1])
            .map(|i| {
                let x = i % DIMS[0];
                let y = i / DIMS[0];
                [
                    (f64::from(x) - 13.0) / 16.0,
                    (f64::from(x ^ y) - 10.0) / 8.0,
                    0.25 + f64::from(i % 11) / 16.0,
                ]
            })
            .collect()
    }

    fn assert_same_bits(left: &[Channels], right: &[Channels]) {
        assert_eq!(left.len(), right.len());
        for (a, b) in left.iter().zip(right) {
            assert_eq!(a.map(f64::to_bits), b.map(f64::to_bits));
        }
    }

    #[test]
    fn bundled_ols_range_retry_reports_real_progress_and_can_cancel() {
        // B=16 and r=19 split three PSF columns across two chunks. The output
        // covers a two-row group followed by an odd single-row tail.
        let dims = [64, 40];
        let settings = DiffusionFilterSettings {
            enabled: true,
            family: DiffusionFilterFamily::CineBloom,
            ..DiffusionFilterSettings::default()
        };
        let kernel = DiffusionKernel::new(settings, 6.0, dims).unwrap();
        assert_eq!(kernel.radius, 19);
        let cancelled = AtomicBool::new(false);
        let norm = kernel.normalization::<3>(&cancelled).unwrap();
        let rect = [8, 2, 33, 35];
        let mut pixels = vec![[1e-12, 0.3, -2e-7]; 64 * 40];
        pixels[17 * 64 + 24] = [1e40, 3.0, -1e30];
        for expensive in [false, true] {
            cancelled.store(false, Relaxed);
            let source = TestSource {
                pixels: &pixels,
                width: dims[0],
                expensive,
                fail: AtomicBool::new(false),
            };
            let mut out = vec![[0.0; 3]; 33 * 35];
            let mut exact = out.clone();
            let mut attempt_milestones = 0;
            let attempt = convolve_windowed_ols_bundled::<f32, _>(
                &mut out,
                rect,
                &kernel,
                norm,
                None,
                dims,
                16,
                &source,
                &mut InternalBlockCache::default(),
                &cancelled,
                &mut || attempt_milestones += 1,
            );
            assert!(matches!(attempt, Err(DiffusionError::F32Range)));
            assert!(attempt_milestones > 0);

            let retry = |out: &mut [Channels], report: &mut dyn FnMut(f64)| {
                convolve_windowed_ols::<f32, _>(
                    out,
                    rect,
                    &kernel,
                    norm,
                    None,
                    dims,
                    16,
                    &source,
                    &mut InternalBlockCache::default(),
                    &cancelled,
                    report,
                )
            };
            let mut progress = Vec::new();
            retry(&mut out, &mut |fraction| progress.push(fraction)).unwrap();
            super::super::assert_normalized_progress(&progress);
            assert!(progress[attempt_milestones] > progress[attempt_milestones - 1]);
            assert_eq!(progress.last(), Some(&1.0));
            convolve_windowed_ols::<f64, _>(
                &mut exact,
                rect,
                &kernel,
                norm,
                None,
                dims,
                16,
                &source,
                &mut InternalBlockCache::default(),
                &cancelled,
                &mut |_| {},
            )
            .unwrap();
            assert_same_bits(&out, &exact);

            let mut stopped = Vec::new();
            out.fill([0.0; 3]);
            let result = retry(&mut out, &mut |fraction| {
                stopped.push(fraction);
                if stopped.len() > attempt_milestones {
                    cancelled.store(true, Relaxed);
                }
            });
            assert!(matches!(result, Err(DiffusionError::Cancelled)));
            assert_eq!(stopped, progress[..=attempt_milestones]);
            assert_ne!(
                out, exact,
                "cancellation must interrupt the f64 pass, not its reporting after completion"
            );
        }
    }

    #[test]
    fn sequential_ols_matches_spatial_and_both_window_sources_bitwise() {
        let [w, h] = DIMS;
        // 4×3 output blocks (including both row-group heights and two odd tails),
        // and a 4×4 PSF grid split across two p-chunks.
        let src = pixels();
        let cancelled = AtomicBool::new(false);
        for warmth in [0.0, 0.6] {
            let kernel = kernel(warmth);
            assert_eq!(kernel.shared_channels, warmth == 0.0);
            let inv_norm = kernel.normalization::<3>(&cancelled).unwrap();
            let mut in_place = src.clone();
            apply_in_place_ols::<f64>(
                &mut in_place,
                w as usize,
                h as usize,
                &kernel,
                inv_norm,
                BoundaryReflect::ALL,
                BLOCK,
                &cancelled,
                &mut |_| {},
            )
            .unwrap();

            for expensive in [false, true] {
                let source = TestSource {
                    pixels: &src,
                    width: w,
                    expensive,
                    fail: AtomicBool::new(false),
                };
                let mut out = vec![[0.0; 3]; src.len()];
                let mut progress = Vec::new();
                convolve_windowed_ols::<f64, _>(
                    &mut out,
                    [0, 0, w, h],
                    &kernel,
                    inv_norm,
                    None,
                    DIMS,
                    BLOCK,
                    &source,
                    &mut InternalBlockCache::default(),
                    &cancelled,
                    &mut |fraction| progress.push(fraction),
                )
                .unwrap();
                super::super::assert_normalized_progress(&progress);
                assert_same_bits(&out, &in_place);
            }

            let r = RADIUS as isize;
            let weights: Vec<_> = (-r..=r)
                .flat_map(|dy| (-r..=r).map(move |dx| (dx, dy)))
                .map(|(dx, dy)| {
                    let weight = std::array::from_fn::<_, 3, _>(|c| {
                        kernel.eval_channel(dx.unsigned_abs(), dy.unsigned_abs(), c, inv_norm[c])
                    });
                    (dx, dy, weight)
                })
                .collect();
            for (i, (orig, got)) in src.iter().zip(in_place).enumerate() {
                let (x, y) = (i % w as usize, i / w as usize);
                let mut sum = [0.0; 3];
                for &(dx, dy, weight) in &weights {
                    let sx = reflect_index(x as isize + dx, w as usize);
                    let sy = reflect_index(y as isize + dy, h as usize);
                    for c in 0..3 {
                        sum[c] += weight[c] * src[sy * w as usize + sx][c];
                    }
                }
                for c in 0..3 {
                    let expected = (1.0 - kernel.p_s) * orig[c] + kernel.p_s * sum[c];
                    assert!((got[c] - expected).abs() < 1e-12, "pixel {i}, channel {c}");
                }
            }
        }
    }

    #[test]
    fn in_place_f32_ols_keeps_whole_channel_scaling() {
        let [w, h] = DIMS;
        let mut hdr = pixels();
        let scales = [2.0_f64.powi(200), 2.0_f64.powi(-200), 1.0];
        for rgb in &mut hdr {
            rgb[0] *= 0.5;
            rgb[1] *= 0.5 * scales[1];
        }
        hdr[0][0] = scales[0];
        let scaled: Vec<Channels> = hdr
            .iter()
            .map(|p| std::array::from_fn(|c| p[c] / scales[c]))
            .collect();
        let kernel = kernel(0.6);
        let cancelled = AtomicBool::new(false);
        let inv_norm = kernel.normalization::<3>(&cancelled).unwrap();
        let source = TestSource {
            pixels: &scaled,
            width: w,
            expensive: false,
            fail: AtomicBool::new(false),
        };
        let mut expected = vec![[0.0; 3]; scaled.len()];
        // Use the serial window adapter, not the bundled path, to supply exactly
        // the input that whole-channel scaling would send to the f32 FFT.
        convolve_windowed_ols_sequential::<f32, _>(
            &mut expected,
            [0, 0, w, h],
            &kernel,
            inv_norm,
            None,
            DIMS,
            BLOCK,
            &source,
            &mut InternalBlockCache::default(),
            &cancelled,
            &mut || {},
        )
        .unwrap();
        for rgb in &mut expected {
            for c in 0..3 {
                rgb[c] *= scales[c];
            }
        }
        apply_in_place_ols::<f32>(
            &mut hdr,
            w as usize,
            h as usize,
            &kernel,
            inv_norm,
            BoundaryReflect::ALL,
            BLOCK,
            &cancelled,
            &mut |_| {},
        )
        .unwrap();
        assert_same_bits(&hdr, &expected);
    }

    #[test]
    fn sequential_ols_propagates_source_io_and_cancellation() {
        let full_dims = [SAMPLE_BLOCK_SIDE + 8, 8];
        let rect = [SAMPLE_BLOCK_SIDE, 0, 5, 5];
        let src = vec![[1.0; 3]; (full_dims[0] * full_dims[1]) as usize];
        let kernel = kernel(0.0);
        let cancelled = AtomicBool::new(false);
        let inv_norm = kernel.normalization::<3>(&cancelled).unwrap();
        for expensive in [false, true] {
            let source = TestSource {
                pixels: &src,
                width: full_dims[0],
                expensive,
                fail: AtomicBool::new(false),
            };
            let mut progress = Vec::new();
            let result = convolve_windowed_ols::<f64, _>(
                &mut [[0.0; 3]; 25],
                rect,
                &kernel,
                inv_norm,
                None,
                full_dims,
                BLOCK,
                &source,
                &mut InternalBlockCache::default(),
                &cancelled,
                &mut |fraction| {
                    progress.push(fraction);
                    // After init, loading the adjacent block must fail even with caching.
                    source.fail.store(true, Relaxed);
                },
            );
            assert!(
                matches!(result, Err(DiffusionError::SourceIo(err)) if err.kind() == io::ErrorKind::UnexpectedEof)
            );
            super::super::assert_normalized_progress(&progress);
            assert!(*progress.last().unwrap() < 1.0);
        }

        let source = TestSource {
            pixels: &src,
            width: full_dims[0],
            expensive: false,
            fail: AtomicBool::new(false),
        };
        for stop in [0.15, 1.0] {
            cancelled.store(false, Relaxed);
            let mut progress = Vec::new();
            let result = convolve_windowed_ols::<f64, _>(
                &mut [[0.0; 3]; 25],
                rect,
                &kernel,
                inv_norm,
                None,
                full_dims,
                BLOCK,
                &source,
                &mut InternalBlockCache::default(),
                &cancelled,
                &mut |fraction| {
                    progress.push(fraction);
                    if fraction >= stop {
                        cancelled.store(true, Relaxed);
                    }
                },
            );
            assert!(matches!(result, Err(DiffusionError::Cancelled)));
            super::super::assert_normalized_progress(&progress);
            assert!(*progress.last().unwrap() >= stop);
        }

        let mut in_place = pixels();
        let [w, h] = DIMS;
        assert!(
            apply_in_place_ols::<f64>(
                &mut in_place,
                w as usize,
                h as usize,
                &kernel,
                inv_norm,
                BoundaryReflect::ALL,
                BLOCK,
                &cancelled,
                &mut |_| {},
            )
            .is_none()
        );
        assert_same_bits(&in_place, &pixels());
    }
}
