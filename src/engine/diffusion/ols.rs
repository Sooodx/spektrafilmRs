//! Exact 2D partitioned Overlap-Save (OLS) convolution for large optical diffusion PSFs.
//!
//! Splits both the output region and the `(2r + 1) × (2r + 1)` radial PSF into `B × B`
//! spatial blocks convolved via `2B × 2B` real-to-complex 2D FFTs (`B + B - 1 < 2B`).
//! Because `B == P`, input block coordinates `(bx - p, by - q)` depend only on the
//! diagonal difference, allowing each forward input FFT to be reused across multiple
//! output blocks while keeping total working memory strictly bounded regardless of
//! image resolution or PSF radius.

use rayon::prelude::*;
use std::sync::atomic::AtomicBool;

use super::{
    BoundaryReflect, Channels, Complex, DiffusionKernel, FftPlan2d, STRIP_ROWS, check_cancelled,
    reflect_index, transpose_cols_to_strip, transpose_strip_to_cols,
};

pub(super) const DEFAULT_OLS_BLOCK: usize = 512;
pub(super) const MAX_ACC_BLOCKS: usize = 3;

/// Peak working bytes allocated inside `convolve_windowed_ols` for `DEFAULT_OLS_BLOCK`.
///
/// Holds 3-channel accumulators (`3 * w_blocks`), a sliding `w_blocks` ring of 3-channel
/// forward input spectra so each input window is prepared and transformed only once per
/// `(by, b0, q)` row, and 1 PSF partition spectrum (`<= 154 MiB` total).
pub(super) fn working_bytes(out_w: u32) -> u64 {
    let b = DEFAULT_OLS_BLOCK as u64;
    let nx = 2 * b;
    let ny = 2 * b;
    let half_w = nx / 2 + 1;
    let spec_bytes = half_w * ny * size_of::<Complex>() as u64;
    let w_blocks = u64::from(out_w).div_ceil(b).clamp(1, MAX_ACC_BLOCKS as u64);
    let acc_bytes = 3 * w_blocks * spec_bytes;
    let x_ring_bytes = 3 * w_blocks * spec_bytes;
    let psf_bytes = spec_bytes;
    let strip_bytes = (STRIP_ROWS as u64) * half_w * size_of::<Complex>() as u64;
    let thread_bytes = rayon::current_num_threads() as u64 * 2 * nx * size_of::<Complex>() as u64;
    acc_bytes + x_ring_bytes + psf_bytes + strip_bytes + thread_bytes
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
    let strip_cap = STRIP_ROWS.min(n);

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
        }
    }

    let r = kernel.radius;
    let k_side = 2 * r + 1;
    let p_count = k_side.div_ceil(b);
    let bx_count = ow_usize.div_ceil(b);
    let by_count = oh_usize.div_ceil(b);
    let max_w_blocks = bx_count.min(MAX_ACC_BLOCKS);

    let mut acc: [Vec<Vec<Complex>>; 3] = std::array::from_fn(|_| {
        (0..max_w_blocks)
            .map(|_| vec![Complex::default(); spec_len])
            .collect()
    });
    let mut x_ring: Vec<[Vec<Complex>; 3]> = (0..max_w_blocks)
        .map(|_| std::array::from_fn(|_| vec![Complex::default(); spec_len]))
        .collect();
    let mut h_spec = vec![Complex::default(); spec_len];
    let mut row_strip = vec![Complex::default(); strip_cap * plan.half_w];
    let active_in = 2 * b - 1;
    let mut source_x = vec![0_u32; active_in];
    let mut source_y = vec![0_u32; active_in];

    let keep = 1.0 - kernel.p_s;
    let p_s = kernel.p_s;
    let [fw, fh] = full_dims;

    for by in 0..by_count {
        let out_by0 = by * b;
        let bh = (oh_usize - out_by0).min(b);
        for b0 in (0..bx_count).step_by(MAX_ACC_BLOCKS) {
            let w_blocks = (bx_count - b0).min(MAX_ACC_BLOCKS);
            for chan_acc in &mut acc {
                for slot in &mut chan_acc[..w_blocks] {
                    slot.fill(Complex::default());
                }
            }
            let ring_slot = |ix_b: isize| ix_b.rem_euclid(w_blocks as isize) as usize;

            for q in 0..p_count {
                let iy_b = by as isize - q as isize;
                let y_start = oy as isize + (iy_b - 1) * b as isize + r as isize + 1;
                let mut min_y = u32::MAX;
                let mut max_y = 0_u32;
                for (v, slot) in source_y.iter_mut().enumerate() {
                    let sy = reflect_index(y_start + v as isize, fh as usize) as u32;
                    min_y = min_y.min(sy);
                    max_y = max_y.max(sy);
                    *slot = sy;
                }

                let mut load_x_block = |ix_b: isize,
                                        x_ring: &mut [[Vec<Complex>; 3]],
                                        row_strip: &mut [Complex]|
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
                    let dst_specs = &mut x_ring[ring_slot(ix_b)];
                    for (c, dst_spec) in dst_specs.iter_mut().enumerate() {
                        forward_real_block(
                            &plan,
                            active_in,
                            dst_spec,
                            row_strip,
                            cancelled,
                            |y, has_next, row| {
                                let sy0 = source_y[y];
                                let sy1 = source_y[(y + usize::from(has_next)).min(active_in - 1)];
                                if has_next {
                                    for (dst, &sx) in row[..active_in].iter_mut().zip(&source_x) {
                                        *dst = Complex::new(
                                            sample(&state, sx, sy0)[c],
                                            sample(&state, sx, sy1)[c],
                                        );
                                    }
                                } else {
                                    for (dst, &sx) in row[..active_in].iter_mut().zip(&source_x) {
                                        *dst = Complex::new(sample(&state, sx, sy0)[c], 0.0);
                                    }
                                }
                                row[active_in..].fill(Complex::default());
                            },
                        )?;
                    }
                    Some(())
                };

                for slot in 0..w_blocks {
                    load_x_block((b0 + slot) as isize, &mut x_ring, &mut row_strip)?;
                }

                for p in 0..p_count {
                    if p > 0 {
                        load_x_block(b0 as isize - p as isize, &mut x_ring, &mut row_strip)?;
                    }
                    if kernel.shared_channels {
                        transform_psf_partition(
                            &plan,
                            kernel,
                            0,
                            inv_norm[0],
                            p,
                            q,
                            b,
                            &mut h_spec,
                            &mut row_strip,
                            cancelled,
                        )?;
                        for c in 0..3 {
                            for (slot, acc_slot) in acc[c][..w_blocks].iter_mut().enumerate() {
                                let ix_b = (b0 + slot) as isize - p as isize;
                                accumulate_spectrum(
                                    acc_slot,
                                    &x_ring[ring_slot(ix_b)][c],
                                    &h_spec,
                                    cancelled,
                                )?;
                            }
                        }
                    } else {
                        for c in 0..3 {
                            transform_psf_partition(
                                &plan,
                                kernel,
                                c,
                                inv_norm[c],
                                p,
                                q,
                                b,
                                &mut h_spec,
                                &mut row_strip,
                                cancelled,
                            )?;
                            for (slot, acc_slot) in acc[c][..w_blocks].iter_mut().enumerate() {
                                let ix_b = (b0 + slot) as isize - p as isize;
                                accumulate_spectrum(
                                    acc_slot,
                                    &x_ring[ring_slot(ix_b)][c],
                                    &h_spec,
                                    cancelled,
                                )?;
                            }
                        }
                    }
                }
            }

            for (c, chan_acc) in acc.iter_mut().enumerate() {
                for (slot, acc_slot) in chan_acc[..w_blocks].iter_mut().enumerate() {
                    let bx = b0 + slot;
                    let out_bx0 = bx * b;
                    let bw = (ow_usize - out_bx0).min(b);
                    inverse_real_block_blend(
                        &plan,
                        acc_slot,
                        &mut row_strip,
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
    let strip_cap = STRIP_ROWS.min(n);

    let r = kernel.radius;
    let k_side = 2 * r + 1;
    let p_count = k_side.div_ceil(b);
    let bx_count = width.div_ceil(b);
    let by_count = height.div_ceil(b);
    let max_w_blocks = bx_count.min(MAX_ACC_BLOCKS);

    let mut acc: Vec<Vec<Complex>> = (0..max_w_blocks)
        .map(|_| vec![Complex::default(); spec_len])
        .collect();
    let mut x_ring: Vec<Vec<Complex>> = (0..max_w_blocks)
        .map(|_| vec![Complex::default(); spec_len])
        .collect();
    let mut h_spec = vec![Complex::default(); spec_len];
    let mut row_strip = vec![Complex::default(); strip_cap * plan.half_w];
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
        for by in 0..by_count {
            let out_by0 = by * b;
            let bh = (height - out_by0).min(b);
            for b0 in (0..bx_count).step_by(MAX_ACC_BLOCKS) {
                let w_blocks = (bx_count - b0).min(MAX_ACC_BLOCKS);
                for slot in &mut acc[..w_blocks] {
                    slot.fill(Complex::default());
                }
                let ring_slot = |ix_b: isize| ix_b.rem_euclid(w_blocks as isize) as usize;

                for q in 0..p_count {
                    let iy_b = by as isize - q as isize;
                    let y_start = (iy_b - 1) * b as isize + r as isize + 1;
                    for (v, slot) in source_y.iter_mut().enumerate() {
                        *slot =
                            sample_coord(y_start + v as isize, height, reflect.top, reflect.bottom);
                    }

                    let mut load_x_block = |ix_b: isize,
                                            x_ring: &mut [Vec<Complex>],
                                            row_strip: &mut [Complex]|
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
                        forward_real_block(
                            &plan,
                            active_in,
                            &mut x_ring[ring_slot(ix_b)],
                            row_strip,
                            cancelled,
                            |y, has_next, row| {
                                let sy0 = source_y[y];
                                let sy1 = if has_next { source_y[y + 1] } else { None };
                                for (dst, &sx) in row[..active_in].iter_mut().zip(&source_x) {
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

                    for slot in 0..w_blocks {
                        load_x_block((b0 + slot) as isize, &mut x_ring, &mut row_strip)?;
                    }

                    for p in 0..p_count {
                        if p > 0 {
                            load_x_block(b0 as isize - p as isize, &mut x_ring, &mut row_strip)?;
                        }
                        transform_psf_partition(
                            &plan,
                            kernel,
                            psf_c,
                            inv_norm[psf_c],
                            p,
                            q,
                            b,
                            &mut h_spec,
                            &mut row_strip,
                            cancelled,
                        )?;
                        for (slot, acc_slot) in acc[..w_blocks].iter_mut().enumerate() {
                            let ix_b = (b0 + slot) as isize - p as isize;
                            accumulate_spectrum(
                                acc_slot,
                                &x_ring[ring_slot(ix_b)],
                                &h_spec,
                                cancelled,
                            )?;
                        }
                    }
                }

                for (slot, acc_slot) in acc[..w_blocks].iter_mut().enumerate() {
                    let bx = b0 + slot;
                    let out_bx0 = bx * b;
                    let bw = (width - out_bx0).min(b);
                    inverse_real_block_blend(
                        &plan,
                        acc_slot,
                        &mut row_strip,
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

    check_cancelled(cancelled).ok()
}

#[allow(clippy::too_many_arguments)]
fn transform_psf_partition(
    plan: &FftPlan2d,
    kernel: &DiffusionKernel,
    c: usize,
    inv_norm: f64,
    p: usize,
    q: usize,
    b: usize,
    h_spec: &mut [Complex],
    row_strip: &mut [Complex],
    cancelled: &AtomicBool,
) -> Option<()> {
    let r = kernel.radius;
    let k_side = 2 * r + 1;
    let dx0 = -(r as isize) + (p * b) as isize;
    let dy0 = -(r as isize) + (q * b) as isize;
    let pw = b.min(k_side - p * b);
    let ph = b.min(k_side - q * b);
    forward_real_block(
        plan,
        ph,
        h_spec,
        row_strip,
        cancelled,
        |y, has_next, row| {
            let qy0 = (dy0 + y as isize).unsigned_abs();
            let qy1 = (dy0 + (y + 1) as isize).unsigned_abs();
            if has_next {
                for (u, dst) in row[..pw].iter_mut().enumerate() {
                    let qx = (dx0 + u as isize).unsigned_abs();
                    *dst = Complex::new(
                        kernel.eval_channel(qx, qy0, c, inv_norm),
                        kernel.eval_channel(qx, qy1, c, inv_norm),
                    );
                }
            } else {
                for (u, dst) in row[..pw].iter_mut().enumerate() {
                    let qx = (dx0 + u as isize).unsigned_abs();
                    *dst = Complex::new(kernel.eval_channel(qx, qy0, c, inv_norm), 0.0);
                }
            }
            row[pw..].fill(Complex::default());
        },
    )
}

fn forward_real_block(
    plan: &FftPlan2d,
    active_rows: usize,
    col_major: &mut [Complex],
    row_strip: &mut [Complex],
    cancelled: &AtomicBool,
    fill_pair: impl Fn(usize, bool, &mut [Complex]) + Sync,
) -> Option<()> {
    let strip_cap = row_strip.len() / plan.half_w;
    for y0 in (0..active_rows).step_by(strip_cap) {
        let strip_h = (active_rows - y0).min(strip_cap);
        let strip = &mut row_strip[..strip_h * plan.half_w];
        plan.real_rows_forward(strip, cancelled, |dy, has_next, buf| {
            fill_pair(y0 + dy, has_next, buf);
        })?;
        transpose_strip_to_cols(
            strip,
            plan.half_w,
            col_major,
            plan.ny,
            y0,
            strip_h,
            active_rows,
            cancelled,
        )?;
    }
    col_major
        .par_chunks_exact_mut(plan.ny)
        .try_for_each_init(
            || vec![Complex::default(); plan.ny],
            |scratch, col| {
                check_cancelled(cancelled)?;
                plan.col_fwd.execute(col, scratch);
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
    acc.par_chunks_mut(4096)
        .zip(x_spec.par_chunks(4096).zip(h_spec.par_chunks(4096)))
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
    row_strip: &mut [Complex],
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
    col_major
        .par_chunks_exact_mut(plan.ny)
        .try_for_each_init(
            || vec![Complex::default(); plan.ny],
            |scratch, col| {
                check_cancelled(cancelled)?;
                plan.col_inv.execute(col, scratch);
                Ok::<_, ()>(())
            },
        )
        .ok()?;

    let strip_cap = row_strip.len() / plan.half_w;
    let nx = plan.nx;
    let half_w = plan.half_w;
    for y0 in (0..bh).step_by(strip_cap) {
        let strip_h = (bh - y0).min(strip_cap);
        transpose_cols_to_strip(
            col_major,
            plan.ny,
            row_strip,
            half_w,
            pad_top + y0,
            strip_h,
            cancelled,
        )?;
        let spec = &row_strip[..strip_h * half_w];
        out[(out_by0 + y0) * out_stride..(out_by0 + y0 + strip_h) * out_stride]
            .par_chunks_mut(2 * out_stride)
            .zip(spec.par_chunks(2 * half_w))
            .try_for_each_init(
                || (vec![Complex::default(); nx], vec![Complex::default(); nx]),
                |(buf, scratch), (dst_rows, rows)| {
                    check_cancelled(cancelled)?;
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
                    Ok::<_, ()>(())
                },
            )
            .ok()?;
    }
    Some(())
}
