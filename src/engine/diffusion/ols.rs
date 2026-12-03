//! Exact 2D partitioned Overlap-Save (OLS) convolution for large optical diffusion PSFs.
//!
//! Splits both the output region and the `(2r + 1) × (2r + 1)` radial PSF into `B × B`
//! spatial blocks convolved via `2B × 2B` real-to-complex 2D FFTs (`B + B - 1 < 2B`).
//! Because `B == P`, input block coordinates `(bx - p, by - q)` depend only on the
//! diagonal differences in BOTH X and Y, allowing each forward input FFT to be reused
//! across multiple horizontal and vertical output blocks while keeping working memory
//! strictly bounded regardless of image resolution or PSF radius.

use rayon::prelude::*;
use std::sync::atomic::AtomicBool;

use super::{
    BoundaryReflect, Channels, Complex, DiffusionKernel, FftPlan2d, check_cancelled, reflect_index,
};

pub(super) const DEFAULT_OLS_BLOCK: usize = 512;
pub(super) const MAX_ACC_W: usize = 3;
pub(super) const MAX_ACC_H: usize = 2;
const MAX_PSF_CHUNK: usize = 3;
const ROWS_PER_TASK: usize = 16;
const COL_BAND: usize = 16;

/// Number of `on_step` ticks emitted by `convolve_windowed_ols`.
pub(super) fn progress_steps(
    out_w: u32,
    out_h: u32,
    radius: usize,
    block_side: usize,
    shared_channels: bool,
) -> u64 {
    let b = block_side as u64;
    let bx = u64::from(out_w).div_ceil(b);
    let by = u64::from(out_h).div_ceil(b);
    let groups = bx.div_ceil(MAX_ACC_W as u64) * by.div_ceil(MAX_ACC_H as u64);
    let p_count = (2 * radius as u64 + 1).div_ceil(b);
    let p_groups = p_count.div_ceil(MAX_PSF_CHUNK as u64);
    let blocks = bx * by;
    let psf_count = if shared_channels { 1 } else { 3 };
    // Input blocks, PSF octants, partition rows and inverse blocks.
    blocks + psf_count + 3 * (groups * p_groups * p_count + blocks)
}

/// Peak working bytes allocated inside `convolve_windowed_ols` for `DEFAULT_OLS_BLOCK`.
pub(super) fn working_bytes(out_w: u32, out_h: u32, radius: usize) -> u64 {
    working_bytes_with_threads(out_w, out_h, radius, rayon::current_num_threads())
}

pub(super) fn working_bytes_with_threads(
    out_w: u32,
    out_h: u32,
    radius: usize,
    threads: usize,
) -> u64 {
    let b = DEFAULT_OLS_BLOCK as u64;
    let nx = 2 * b;
    let ny = 2 * b;
    let half_w = nx / 2 + 1;
    let complex_bytes = size_of::<Complex>() as u64;
    let spec_bytes = half_w * ny * complex_bytes;

    let w_blocks = u64::from(out_w).div_ceil(b).clamp(1, MAX_ACC_W as u64);
    let h_blocks = u64::from(out_h).div_ceil(b).clamp(1, MAX_ACC_H as u64);
    let p_count = (2 * radius as u64 + 1).div_ceil(b);
    let hp = p_count.clamp(1, MAX_PSF_CHUNK as u64);

    let acc_bytes = w_blocks * h_blocks * spec_bytes;
    let x_row_blocks = if h_blocks > 1 { w_blocks + hp - 1 } else { 1 };
    let x_row_bytes = x_row_blocks * spec_bytes;
    let psf_bytes = hp * spec_bytes;
    let row_buf_bytes = ny * half_w * complex_bytes;
    let octant_bytes = DiffusionKernel::octant_bytes(radius);

    let threads = threads as u64;
    let fwd_row_chunks = (2 * b - 1).div_ceil(ROWS_PER_TASK as u64);
    let col_chunks = half_w.div_ceil(COL_BAND as u64);
    let inv_row_chunks = u64::from(out_h)
        .min(b)
        .max(1)
        .div_ceil(ROWS_PER_TASK as u64);
    let fwd_row_bytes = threads.min(fwd_row_chunks) * (2 * nx) * complex_bytes;
    let col_bytes = threads.min(col_chunks) * ny * complex_bytes;
    let inv_row_bytes =
        threads.min(inv_row_chunks) * (2 * nx + ROWS_PER_TASK as u64 * half_w) * complex_bytes;
    let thread_bytes = fwd_row_bytes.max(col_bytes).max(inv_row_bytes);

    let indices = 2 * (2 * b - 1) * size_of::<Option<usize>>() as u64;
    acc_bytes
        + x_row_bytes
        + psf_bytes
        + row_buf_bytes
        + octant_bytes
        + thread_bytes
        + FftPlan2d::scratch_bytes(nx, ny)
        + indices
}

#[allow(clippy::too_many_arguments)]
pub(super) fn convolve_windowed_ols<S: Sync>(
    out: &mut [Channels],
    out_rect: [u32; 4],
    kernel: &DiffusionKernel,
    inv_norm: [f64; 3],
    full_dims: [u32; 2],
    block_side: usize,
    cancelled: &AtomicBool,
    prepare_window: &mut impl FnMut([u32; 4], &AtomicBool) -> Option<S>,
    sample: &(impl Fn(&S, u32, u32) -> Channels + Sync),
    on_step: &mut dyn FnMut(),
) -> Option<()> {
    let [ox, oy, ow, oh] = out_rect;
    let (ow_usize, oh_usize) = (ow as usize, oh as usize);
    assert_eq!(ow_usize.checked_mul(oh_usize), Some(out.len()));
    if out.is_empty() {
        return Some(());
    }

    let b = block_side;
    let n = 2 * b;
    let plan = FftPlan2d::new(n, n);
    debug_assert_eq!(plan.nx, n);
    debug_assert_eq!(plan.ny, n);
    let spec_len = plan.half_w * plan.ny;

    // 1. Initialize `out` with unblurred pixels in bounded windows so `(1 - p_s) * orig`
    //    is ready in-place before each channel's inverse blend.
    for by0 in (0..oh).step_by(b) {
        let bh = (oh - by0).min(b as u32);
        for bx0 in (0..ow).step_by(b) {
            let bw = (ow - bx0).min(b as u32);
            let win = [ox + bx0, oy + by0, bw, bh];
            let state = prepare_window(win, cancelled)?;
            let bw_u = bw as usize;
            let bx0_u = bx0 as usize;
            let by0_u = by0 as usize;
            out[by0_u * ow_usize..(by0_u + bh as usize) * ow_usize]
                .par_chunks_exact_mut(ow_usize)
                .enumerate()
                .try_for_each(|(dy, row)| {
                    check_cancelled(cancelled)?;
                    let gy = oy + by0 + dy as u32;
                    let dst_slice = &mut row[bx0_u..bx0_u + bw_u];
                    for (dx, dst) in dst_slice.iter_mut().enumerate() {
                        *dst = sample(&state, ox + bx0 + dx as u32, gy);
                    }
                    Ok::<_, ()>(())
                })
                .ok()?;
            on_step();
        }
    }

    let r = kernel.radius;
    let k_side = 2 * r + 1;
    let p_count = k_side.div_ceil(b);
    let bx_count = ow_usize.div_ceil(b);
    let by_count = oh_usize.div_ceil(b);
    let max_w_blocks = bx_count.min(MAX_ACC_W);
    let max_h_blocks = by_count.min(MAX_ACC_H);
    let max_hp = p_count.min(MAX_PSF_CHUNK);
    let max_x_blocks = if max_h_blocks > 1 {
        max_w_blocks + max_hp - 1
    } else {
        1
    };

    let mut acc: Vec<Vec<Complex>> = (0..max_w_blocks * max_h_blocks)
        .map(|_| vec![Complex::default(); spec_len])
        .collect();
    let mut x_row: Vec<Vec<Complex>> = (0..max_x_blocks)
        .map(|_| vec![Complex::default(); spec_len])
        .collect();
    let mut h_specs: Vec<Vec<Complex>> = (0..max_hp)
        .map(|_| vec![Complex::default(); spec_len])
        .collect();
    let mut row_buf = vec![Complex::default(); n * plan.half_w];
    let active_in = 2 * b - 1;
    let mut source_x = vec![0_u32; active_in];
    let mut source_y = vec![0_u32; active_in];

    let keep = 1.0 - kernel.p_s;
    let p_s = kernel.p_s;
    let [fw, fh] = full_dims;

    let shared_octant = if kernel.shared_channels {
        let octant = kernel.octant_channel(0, inv_norm[0], cancelled)?;
        on_step();
        octant
    } else {
        None
    };

    for c in 0..3 {
        check_cancelled(cancelled).ok()?;
        let psf_c = if kernel.shared_channels { 0 } else { c };
        let owned_octant = if kernel.shared_channels {
            None
        } else {
            let octant = kernel.octant_channel(psf_c, inv_norm[psf_c], cancelled)?;
            on_step();
            octant
        };
        let octant = shared_octant.as_deref().or(owned_octant.as_deref());

        for by0_blk in (0..by_count).step_by(MAX_ACC_H) {
            let h_blocks = (by_count - by0_blk).min(MAX_ACC_H);
            for b0 in (0..bx_count).step_by(MAX_ACC_W) {
                let w_blocks = (bx_count - b0).min(MAX_ACC_W);
                for slot in &mut acc[..h_blocks * w_blocks] {
                    slot.fill(Complex::default());
                }

                for p0 in (0..p_count).step_by(MAX_PSF_CHUNK) {
                    let hp = (p_count - p0).min(MAX_PSF_CHUNK);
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

                    let transform_x =
                        |ix_b: isize,
                         (min_y, max_y): (u32, u32),
                         source_x: &mut [u32],
                         source_y: &[u32],
                         dst_spec: &mut [Complex],
                         row_buf: &mut [Complex],
                         prepare_window: &mut dyn FnMut([u32; 4], &AtomicBool) -> Option<S>|
                         -> Option<()> {
                            let x_start = ox as isize + (ix_b - 1) * b as isize + r as isize + 1;
                            let mut min_x = u32::MAX;
                            let mut max_x = 0_u32;
                            for (u, slot) in source_x.iter_mut().enumerate() {
                                let sx = reflect_index(x_start + u as isize, fw as usize) as u32;
                                min_x = min_x.min(sx);
                                max_x = max_x.max(sx);
                                *slot = sx;
                            }
                            let state = prepare_window(
                                [min_x, min_y, max_x - min_x + 1, max_y - min_y + 1],
                                cancelled,
                            )?;
                            let sx_ref: &[u32] = source_x;
                            forward_real_block(
                                &plan,
                                active_in,
                                dst_spec,
                                row_buf,
                                cancelled,
                                |y, has_next, row| {
                                    let sy0 = source_y[y];
                                    let sy1 =
                                        source_y[(y + usize::from(has_next)).min(active_in - 1)];
                                    if has_next {
                                        for (dst, &sx) in row[..active_in].iter_mut().zip(sx_ref) {
                                            *dst = Complex::new(
                                                sample(&state, sx, sy0)[c],
                                                sample(&state, sx, sy1)[c],
                                            );
                                        }
                                    } else {
                                        for (dst, &sx) in row[..active_in].iter_mut().zip(sx_ref) {
                                            *dst = Complex::new(sample(&state, sx, sy0)[c], 0.0);
                                        }
                                    }
                                    row[active_in..].fill(Complex::default());
                                },
                            )
                        };

                    let accumulate_into_row = |acc_row: &mut [Vec<Complex>],
                                               x_spec: &[Complex],
                                               ix_b: isize,
                                               h_specs: &[Vec<Complex>]|
                     -> Option<()> {
                        for (slot, acc_slot) in acc_row.iter_mut().enumerate() {
                            let p_signed = (b0 + slot) as isize - ix_b;
                            if p_signed >= p0 as isize && p_signed < (p0 + hp) as isize {
                                let h = &h_specs[(p_signed - p0 as isize) as usize];
                                accumulate_spectrum(acc_slot, x_spec, h, cancelled)?;
                            }
                        }
                        Some(())
                    };

                    if h_blocks == 1 {
                        for q in 0..p_count {
                            for (s, h_spec) in h_specs[..hp].iter_mut().enumerate() {
                                transform_psf_partition(
                                    &plan,
                                    kernel,
                                    octant,
                                    psf_c,
                                    inv_norm[psf_c],
                                    p0 + s,
                                    q,
                                    b,
                                    h_spec,
                                    &mut row_buf,
                                    cancelled,
                                )?;
                            }
                            let y_bounds = fill_y(by0_blk as isize - q as isize, &mut source_y);
                            for idx in 0..x_count {
                                let ix_b = ix_min + idx as isize;
                                transform_x(
                                    ix_b,
                                    y_bounds,
                                    &mut source_x,
                                    &source_y,
                                    &mut x_row[0],
                                    &mut row_buf,
                                    prepare_window,
                                )?;
                                accumulate_into_row(
                                    &mut acc[..w_blocks],
                                    &x_row[0],
                                    ix_b,
                                    &h_specs[..hp],
                                )?;
                            }
                            on_step();
                        }
                    } else {
                        debug_assert_eq!(h_blocks, 2);
                        // q = 0: compute `by_rel = 1` (`by0 + 1`) first using `x_row[0]` as scratch,
                        // then compute `by_rel = 0` (`by0`) into `x_row[0..x_count]` for reuse at `q = 1`.
                        for (s, h_spec) in h_specs[..hp].iter_mut().enumerate() {
                            transform_psf_partition(
                                &plan,
                                kernel,
                                octant,
                                psf_c,
                                inv_norm[psf_c],
                                p0 + s,
                                0,
                                b,
                                h_spec,
                                &mut row_buf,
                                cancelled,
                            )?;
                        }
                        let y_bounds_1 = fill_y(by0_blk as isize + 1, &mut source_y);
                        for idx in 0..x_count {
                            let ix_b = ix_min + idx as isize;
                            transform_x(
                                ix_b,
                                y_bounds_1,
                                &mut source_x,
                                &source_y,
                                &mut x_row[0],
                                &mut row_buf,
                                prepare_window,
                            )?;
                            accumulate_into_row(
                                &mut acc[w_blocks..2 * w_blocks],
                                &x_row[0],
                                ix_b,
                                &h_specs[..hp],
                            )?;
                        }
                        let y_bounds_0 = fill_y(by0_blk as isize, &mut source_y);
                        for (idx, x_spec) in x_row[..x_count].iter_mut().enumerate() {
                            let ix_b = ix_min + idx as isize;
                            transform_x(
                                ix_b,
                                y_bounds_0,
                                &mut source_x,
                                &source_y,
                                x_spec,
                                &mut row_buf,
                                prepare_window,
                            )?;
                            accumulate_into_row(
                                &mut acc[..w_blocks],
                                x_spec,
                                ix_b,
                                &h_specs[..hp],
                            )?;
                        }

                        on_step();

                        // q >= 1: `x_row[idx]` holds `iy_b = by0 - (q - 1) = (by0 + 1) - q` (`by_rel = 1`).
                        for q in 1..p_count {
                            for (s, h_spec) in h_specs[..hp].iter_mut().enumerate() {
                                transform_psf_partition(
                                    &plan,
                                    kernel,
                                    octant,
                                    psf_c,
                                    inv_norm[psf_c],
                                    p0 + s,
                                    q,
                                    b,
                                    h_spec,
                                    &mut row_buf,
                                    cancelled,
                                )?;
                            }
                            let y_bounds_new = fill_y(by0_blk as isize - q as isize, &mut source_y);
                            let (acc_0, acc_1) = acc[..2 * w_blocks].split_at_mut(w_blocks);
                            for (idx, x_spec) in x_row[..x_count].iter_mut().enumerate() {
                                let ix_b = ix_min + idx as isize;
                                accumulate_into_row(acc_1, x_spec, ix_b, &h_specs[..hp])?;
                                transform_x(
                                    ix_b,
                                    y_bounds_new,
                                    &mut source_x,
                                    &source_y,
                                    x_spec,
                                    &mut row_buf,
                                    prepare_window,
                                )?;
                                accumulate_into_row(acc_0, x_spec, ix_b, &h_specs[..hp])?;
                            }
                            on_step();
                        }
                    }
                }

                for by_rel in 0..h_blocks {
                    let by = by0_blk + by_rel;
                    let out_by0 = by * b;
                    let bh = (oh_usize - out_by0).min(b);
                    for slot in 0..w_blocks {
                        let bx = b0 + slot;
                        let out_bx0 = bx * b;
                        let bw = (ow_usize - out_bx0).min(b);
                        inverse_real_block_blend(
                            &plan,
                            &mut acc[by_rel * w_blocks + slot],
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
                            p_s,
                            cancelled,
                        )?;
                        on_step();
                    }
                }
            }
        }
    }

    check_cancelled(cancelled).ok()
}

/// In-place partitioned OLS fallback for `apply_cancellable` when a standalone buffer
/// exceeds the direct-FFT memory threshold.
#[allow(clippy::too_many_arguments)]
pub(super) fn apply_in_place_ols(
    pixels: &mut [Channels],
    width: usize,
    height: usize,
    kernel: &DiffusionKernel,
    inv_norm: [f64; 3],
    reflect: BoundaryReflect,
    block_side: usize,
    cancelled: &AtomicBool,
) -> Option<()> {
    let b = block_side;
    let n = 2 * b;
    let plan = FftPlan2d::new(n, n);
    let spec_len = plan.half_w * plan.ny;

    let r = kernel.radius;
    let k_side = 2 * r + 1;
    let p_count = k_side.div_ceil(b);
    let bx_count = width.div_ceil(b);
    let by_count = height.div_ceil(b);
    let max_w_blocks = bx_count.min(MAX_ACC_W);
    let max_h_blocks = by_count.min(MAX_ACC_H);
    let max_hp = p_count.min(MAX_PSF_CHUNK);
    let max_x_blocks = if max_h_blocks > 1 {
        max_w_blocks + max_hp - 1
    } else {
        1
    };

    let mut acc: Vec<Vec<Complex>> = (0..max_w_blocks * max_h_blocks)
        .map(|_| vec![Complex::default(); spec_len])
        .collect();
    let mut x_row: Vec<Vec<Complex>> = (0..max_x_blocks)
        .map(|_| vec![Complex::default(); spec_len])
        .collect();
    let mut h_specs: Vec<Vec<Complex>> = (0..max_hp)
        .map(|_| vec![Complex::default(); spec_len])
        .collect();
    let mut row_buf = vec![Complex::default(); n * plan.half_w];
    let active_in = 2 * b - 1;
    let mut source_x = vec![None::<usize>; active_in];
    let mut source_y = vec![None::<usize>; active_in];

    let sample_coord = |coord: isize, len: usize, neg_reflect: bool, pos_reflect: bool| {
        if coord < 0 {
            neg_reflect.then(|| reflect_index(coord, len))
        } else if coord >= len as isize {
            pos_reflect.then(|| reflect_index(coord, len))
        } else {
            Some(coord as usize)
        }
    };

    let keep = 1.0 - kernel.p_s;
    let p_s = kernel.p_s;
    let mut orig_channel = vec![0.0_f64; width * height];

    let shared_octant = if kernel.shared_channels {
        kernel.octant_channel(0, inv_norm[0], cancelled)?
    } else {
        None
    };

    for c in 0..3 {
        check_cancelled(cancelled).ok()?;
        orig_channel
            .par_chunks_mut(4096)
            .zip(pixels.par_chunks(4096))
            .try_for_each(|(dst, src)| {
                check_cancelled(cancelled)?;
                for (d, s) in dst.iter_mut().zip(src) {
                    *d = s[c];
                }
                Ok::<_, ()>(())
            })
            .ok()?;

        let psf_c = if kernel.shared_channels { 0 } else { c };
        let owned_octant = if kernel.shared_channels {
            None
        } else {
            kernel.octant_channel(psf_c, inv_norm[psf_c], cancelled)?
        };
        let octant = shared_octant.as_deref().or(owned_octant.as_deref());

        for by0_blk in (0..by_count).step_by(MAX_ACC_H) {
            let h_blocks = (by_count - by0_blk).min(MAX_ACC_H);
            for b0 in (0..bx_count).step_by(MAX_ACC_W) {
                let w_blocks = (bx_count - b0).min(MAX_ACC_W);
                for slot in &mut acc[..h_blocks * w_blocks] {
                    slot.fill(Complex::default());
                }

                for p0 in (0..p_count).step_by(MAX_PSF_CHUNK) {
                    let hp = (p_count - p0).min(MAX_PSF_CHUNK);
                    let ix_min = b0 as isize - (p0 + hp - 1) as isize;
                    let x_count = w_blocks + hp - 1;

                    let fill_y = |iy_b: isize, source_y: &mut [Option<usize>]| {
                        let y_start = (iy_b - 1) * b as isize + r as isize + 1;
                        for (v, slot) in source_y.iter_mut().enumerate() {
                            *slot = sample_coord(
                                y_start + v as isize,
                                height,
                                reflect.top,
                                reflect.bottom,
                            );
                        }
                    };

                    let transform_x = |ix_b: isize,
                                       source_x: &mut [Option<usize>],
                                       source_y: &[Option<usize>],
                                       dst_spec: &mut [Complex],
                                       row_buf: &mut [Complex]|
                     -> Option<()> {
                        let x_start = (ix_b - 1) * b as isize + r as isize + 1;
                        for (u, slot) in source_x.iter_mut().enumerate() {
                            *slot = sample_coord(
                                x_start + u as isize,
                                width,
                                reflect.left,
                                reflect.right,
                            );
                        }
                        let sx_ref: &[Option<usize>] = source_x;
                        forward_real_block(
                            &plan,
                            active_in,
                            dst_spec,
                            row_buf,
                            cancelled,
                            |y, has_next, row| {
                                let sy0 = source_y[y];
                                let sy1 = if has_next { source_y[y + 1] } else { None };
                                for (dst, &sx) in row[..active_in].iter_mut().zip(sx_ref) {
                                    let re = match (sx, sy0) {
                                        (Some(x), Some(y)) => orig_channel[y * width + x],
                                        _ => 0.0,
                                    };
                                    let im = match (sx, sy1) {
                                        (Some(x), Some(y)) => orig_channel[y * width + x],
                                        _ => 0.0,
                                    };
                                    *dst = Complex::new(re, im);
                                }
                                row[active_in..].fill(Complex::default());
                            },
                        )
                    };

                    let accumulate_into_row = |acc_row: &mut [Vec<Complex>],
                                               x_spec: &[Complex],
                                               ix_b: isize,
                                               h_specs: &[Vec<Complex>]|
                     -> Option<()> {
                        for (slot, acc_slot) in acc_row.iter_mut().enumerate() {
                            let p_signed = (b0 + slot) as isize - ix_b;
                            if p_signed >= p0 as isize && p_signed < (p0 + hp) as isize {
                                let h = &h_specs[(p_signed - p0 as isize) as usize];
                                accumulate_spectrum(acc_slot, x_spec, h, cancelled)?;
                            }
                        }
                        Some(())
                    };

                    if h_blocks == 1 {
                        for q in 0..p_count {
                            for (s, h_spec) in h_specs[..hp].iter_mut().enumerate() {
                                transform_psf_partition(
                                    &plan,
                                    kernel,
                                    octant,
                                    psf_c,
                                    inv_norm[psf_c],
                                    p0 + s,
                                    q,
                                    b,
                                    h_spec,
                                    &mut row_buf,
                                    cancelled,
                                )?;
                            }
                            fill_y(by0_blk as isize - q as isize, &mut source_y);
                            for idx in 0..x_count {
                                let ix_b = ix_min + idx as isize;
                                transform_x(
                                    ix_b,
                                    &mut source_x,
                                    &source_y,
                                    &mut x_row[0],
                                    &mut row_buf,
                                )?;
                                accumulate_into_row(
                                    &mut acc[..w_blocks],
                                    &x_row[0],
                                    ix_b,
                                    &h_specs[..hp],
                                )?;
                            }
                        }
                    } else {
                        debug_assert_eq!(h_blocks, 2);
                        for (s, h_spec) in h_specs[..hp].iter_mut().enumerate() {
                            transform_psf_partition(
                                &plan,
                                kernel,
                                octant,
                                psf_c,
                                inv_norm[psf_c],
                                p0 + s,
                                0,
                                b,
                                h_spec,
                                &mut row_buf,
                                cancelled,
                            )?;
                        }
                        fill_y(by0_blk as isize + 1, &mut source_y);
                        for idx in 0..x_count {
                            let ix_b = ix_min + idx as isize;
                            transform_x(
                                ix_b,
                                &mut source_x,
                                &source_y,
                                &mut x_row[0],
                                &mut row_buf,
                            )?;
                            accumulate_into_row(
                                &mut acc[w_blocks..2 * w_blocks],
                                &x_row[0],
                                ix_b,
                                &h_specs[..hp],
                            )?;
                        }
                        fill_y(by0_blk as isize, &mut source_y);
                        for (idx, x_spec) in x_row[..x_count].iter_mut().enumerate() {
                            let ix_b = ix_min + idx as isize;
                            transform_x(ix_b, &mut source_x, &source_y, x_spec, &mut row_buf)?;
                            accumulate_into_row(
                                &mut acc[..w_blocks],
                                x_spec,
                                ix_b,
                                &h_specs[..hp],
                            )?;
                        }

                        for q in 1..p_count {
                            for (s, h_spec) in h_specs[..hp].iter_mut().enumerate() {
                                transform_psf_partition(
                                    &plan,
                                    kernel,
                                    octant,
                                    psf_c,
                                    inv_norm[psf_c],
                                    p0 + s,
                                    q,
                                    b,
                                    h_spec,
                                    &mut row_buf,
                                    cancelled,
                                )?;
                            }
                            fill_y(by0_blk as isize - q as isize, &mut source_y);
                            let (acc_0, acc_1) = acc[..2 * w_blocks].split_at_mut(w_blocks);
                            for (idx, x_spec) in x_row[..x_count].iter_mut().enumerate() {
                                let ix_b = ix_min + idx as isize;
                                accumulate_into_row(acc_1, x_spec, ix_b, &h_specs[..hp])?;
                                transform_x(ix_b, &mut source_x, &source_y, x_spec, &mut row_buf)?;
                                accumulate_into_row(acc_0, x_spec, ix_b, &h_specs[..hp])?;
                            }
                        }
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
                            pixels,
                            width,
                            out_bx0,
                            out_by0,
                            bw,
                            bh,
                            c,
                            keep,
                            p_s,
                            cancelled,
                        )?;
                    }
                }
            }
        }
    }

    check_cancelled(cancelled).ok()
}

#[inline]
fn lookup_psf(
    kernel: &DiffusionKernel,
    octant: Option<&[f64]>,
    qx: usize,
    qy: usize,
    c: usize,
    inv_norm: f64,
) -> f64 {
    if let Some(oct) = octant {
        let (u, v) = if qx <= qy { (qx, qy) } else { (qy, qx) };
        oct[v * (v + 1) / 2 + u]
    } else {
        kernel.eval_channel(qx, qy, c, inv_norm)
    }
}

#[allow(clippy::too_many_arguments)]
fn transform_psf_partition(
    plan: &FftPlan2d,
    kernel: &DiffusionKernel,
    octant: Option<&[f64]>,
    c: usize,
    inv_norm: f64,
    p: usize,
    q: usize,
    b: usize,
    h_spec: &mut [Complex],
    row_buf: &mut [Complex],
    cancelled: &AtomicBool,
) -> Option<()> {
    let r = kernel.radius;
    let k_side = 2 * r + 1;
    let dx0 = -(r as isize) + (p * b) as isize;
    let dy0 = -(r as isize) + (q * b) as isize;
    let pw = b.min(k_side - p * b);
    let ph = b.min(k_side - q * b);
    forward_real_block(plan, ph, h_spec, row_buf, cancelled, |y, has_next, row| {
        let qy0 = (dy0 + y as isize).unsigned_abs();
        let qy1 = (dy0 + (y + 1) as isize).unsigned_abs();
        if has_next {
            for (u, dst) in row[..pw].iter_mut().enumerate() {
                let qx = (dx0 + u as isize).unsigned_abs();
                *dst = Complex::new(
                    lookup_psf(kernel, octant, qx, qy0, c, inv_norm),
                    lookup_psf(kernel, octant, qx, qy1, c, inv_norm),
                );
            }
        } else {
            for (u, dst) in row[..pw].iter_mut().enumerate() {
                let qx = (dx0 + u as isize).unsigned_abs();
                *dst = Complex::new(lookup_psf(kernel, octant, qx, qy0, c, inv_norm), 0.0);
            }
        }
        row[pw..].fill(Complex::default());
    })
}

fn forward_real_block(
    plan: &FftPlan2d,
    active_rows: usize,
    col_major: &mut [Complex],
    row_buf: &mut [Complex],
    cancelled: &AtomicBool,
    fill_pair: impl Fn(usize, bool, &mut [Complex]) + Sync,
) -> Option<()> {
    let nx = plan.nx;
    let ny = plan.ny;
    let half_w = plan.half_w;

    row_buf[..active_rows * half_w]
        .par_chunks_mut(ROWS_PER_TASK * half_w)
        .enumerate()
        .try_for_each_init(
            || (vec![Complex::default(); nx], vec![Complex::default(); nx]),
            |(buf, scratch), (chunk_idx, chunk)| {
                check_cancelled(cancelled)?;
                let y_base = chunk_idx * ROWS_PER_TASK;
                for (pair_idx, out) in chunk.chunks_mut(2 * half_w).enumerate() {
                    let (row0, row1) = out.split_at_mut(half_w);
                    let has_next = !row1.is_empty();
                    fill_pair(y_base + 2 * pair_idx, has_next, buf);
                    plan.row_fwd.execute(buf, scratch);
                    let unpack = |(zk, znk): (&Complex, &Complex)| {
                        [
                            Complex::new(0.5 * (zk.re + znk.re), 0.5 * (zk.im - znk.im)),
                            Complex::new(0.5 * (zk.im + znk.im), 0.5 * (znk.re - zk.re)),
                        ]
                    };
                    let bins = || buf[1..half_w].iter().zip(buf[nx / 2..].iter().rev());
                    row0[0] = Complex::new(buf[0].re, 0.0);
                    if !has_next {
                        for (a, bin) in row0[1..].iter_mut().zip(bins()) {
                            *a = unpack(bin)[0];
                        }
                    } else {
                        row1[0] = Complex::new(buf[0].im, 0.0);
                        for ((a, b), bin) in row0[1..].iter_mut().zip(&mut row1[1..]).zip(bins()) {
                            [*a, *b] = unpack(bin);
                        }
                    }
                }
                Ok::<_, ()>(())
            },
        )
        .ok()?;

    // Fused transpose + L1-cache-resident column forward FFTs.
    col_major
        .par_chunks_mut(COL_BAND * ny)
        .enumerate()
        .try_for_each_init(
            || vec![Complex::default(); ny],
            |scratch, (band, cols)| {
                check_cancelled(cancelled)?;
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
                    plan.col_fwd.execute(col, scratch);
                }
                Ok::<_, ()>(())
            },
        )
        .ok()
}

fn accumulate_spectrum(
    acc: &mut [Complex],
    x_spec: &[Complex],
    h_spec: &[Complex],
    cancelled: &AtomicBool,
) -> Option<()> {
    acc.par_chunks_mut(8192)
        .zip(x_spec.par_chunks(8192).zip(h_spec.par_chunks(8192)))
        .try_for_each(|(dst, (x, h))| {
            check_cancelled(cancelled)?;
            for (d, (&xv, &hv)) in dst.iter_mut().zip(x.iter().zip(h)) {
                *d = d.add(xv.mul(hv));
            }
            Ok::<_, ()>(())
        })
        .ok()
}

#[allow(clippy::too_many_arguments)]
fn inverse_real_block_blend(
    plan: &FftPlan2d,
    col_major: &mut [Complex],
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
    p_s: f64,
    cancelled: &AtomicBool,
) -> Option<()> {
    let nx = plan.nx;
    let ny = plan.ny;
    let half_w = plan.half_w;

    col_major
        .par_chunks_mut(COL_BAND * ny)
        .try_for_each_init(
            || vec![Complex::default(); ny],
            |scratch, cols| {
                check_cancelled(cancelled)?;
                for col in cols.chunks_exact_mut(ny) {
                    plan.col_inv.execute(col, scratch);
                }
                Ok::<_, ()>(())
            },
        )
        .ok()?;

    // Fused gather from `col_major` into L2-resident row tiles + row inverse FFT + blend.
    out[out_by0 * out_stride..(out_by0 + bh) * out_stride]
        .par_chunks_mut(ROWS_PER_TASK * out_stride)
        .enumerate()
        .try_for_each_init(
            || {
                (
                    vec![Complex::default(); ROWS_PER_TASK * half_w],
                    vec![Complex::default(); nx],
                    vec![Complex::default(); nx],
                )
            },
            |(local_rows, buf, scratch), (group_idx, dst_group)| {
                check_cancelled(cancelled)?;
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
                for (dst_rows, rows) in dst_group
                    .chunks_mut(2 * out_stride)
                    .zip(row_tile.chunks(2 * half_w))
                {
                    let (row0, row1) = rows.split_at(half_w);
                    for k in [0, nx / 2] {
                        buf[k] = Complex::new(row0[k].re, row1.get(k).map_or(0.0, |v| v.re));
                    }
                    for (k, &a) in row0.iter().enumerate().take(nx / 2).skip(1) {
                        let b_val = row1.get(k).copied().unwrap_or_default();
                        buf[k] = Complex::new(a.re - b_val.im, a.im + b_val.re);
                        buf[nx - k] = Complex::new(a.re + b_val.im, -a.im + b_val.re);
                    }
                    plan.row_inv.execute(buf, scratch);
                    let cropped = &buf[pad_left..pad_left + bw];
                    let (dst0, dst1) = dst_rows.split_at_mut(out_stride);
                    for (dst, val) in dst0[out_bx0..out_bx0 + bw].iter_mut().zip(cropped) {
                        dst[c] = keep * dst[c] + p_s * val.re;
                    }
                    if !dst1.is_empty() {
                        for (dst, val) in dst1[out_bx0..out_bx0 + bw].iter_mut().zip(cropped) {
                            dst[c] = keep * dst[c] + p_s * val.im;
                        }
                    }
                }
                Ok::<_, ()>(())
            },
        )
        .ok()
}
