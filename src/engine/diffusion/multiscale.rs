//! Multiscale frequency-split optical diffusion for interactive zoomed previews.
//!
//! Splits the 9-term radial exponential PSF (2 core + 3 halo + 4 bloom) by native
//! pixel scale `lambda_native`:
//! - L0 (near-field, current preview grid): `lambda_native <= 16 px` (`r_near <= 128 px`)
//! - L1 (mid-field, fixed 1/4 native pyramid): `16 < lambda_native <= 64 px`
//! - L2 (far-field, fixed 1/16 native pyramid): `lambda_native > 64 px`
//!
//! Each coarse level maintains `lambda / D >= 4.0` (Nyquist aliasing <= 5e-4, -66 dB).
//! The combined L1 + L2 unit-gain far field is cached independently of `strength`,
//! `out_rect`, and `stride`, so a cache hit avoids rebuilding the far field.

use super::{
    ByteQuota, ByteReservation, CacheFootprint, CacheValue, Channels, DiffusionError,
    DiffusionFilterFamily, DiffusionFilterSettings, DiffusionKernel, DiffusionSource,
    PREVIEW_DIRECT_FFT_BUDGET_BYTES, STRIP_ROWS, SingleFlightCache, SpatialOrigin, check_cancelled,
    fft::{
        Complex, FftPlan2d, f32_channel_scales, next_smooth_2357, next_smooth_even,
        transpose_cols_to_strip, transpose_strip_to_cols,
    },
    fft_task_bytes, finite_exposure, radius_px, reflect_index, sanitize_exposure,
};
use rayon::prelude::*;
use std::sync::{Arc, atomic::AtomicBool};

pub(super) const NEAR_LAMBDA_MAX_NATIVE_PX: f64 = 16.0;
pub(super) const MID_LAMBDA_MAX_NATIVE_PX: f64 = 64.0;
pub(super) const NEAR_RADIUS_LIMIT_PX: u32 = 128;
pub(in crate::engine) const L1_FACTOR: u32 = 4;
const L2_FACTOR: u32 = 16;
const MIN_NATIVE_SIDE_FOR_MULTISCALE: u32 = 256;
const MAX_STAGE_ENTRY_BYTES: u64 = 128 * 1024 * 1024;

fn grid_bytes([width, height]: [u32; 2], pixel_bytes: usize) -> u64 {
    (u64::from(width) * u64::from(height)).saturating_mul(pixel_bytes as u64)
}

fn compact_grid_bytes(dims: [u32; 2]) -> u64 {
    grid_bytes(dims, size_of::<[f32; 3]>())
}

fn rgb_grid_bytes(dims: [u32; 2]) -> u64 {
    grid_bytes(dims, size_of::<Channels>())
}

/// This path always materializes a single full PSF column spectrum, unlike the
/// general DirectFft path that can fall back to convolving from PSF rows.
fn subset_fft_bytes([width, height]: [u32; 2], radius: u32) -> u64 {
    let r = u64::from(radius);
    let w = u64::from(width) + 2 * r;
    let h = u64::from(height) + 2 * r;
    let nx = next_smooth_even(w as usize) as u64;
    let ny = next_smooth_2357(h as usize) as u64;
    let half_w = nx / 2 + 1;
    let strip = h.min(STRIP_ROWS as u64) * half_w * 8;
    let columns = half_w * ny * 12; // complex image + scalar PSF
    let psf_rows = (r + 1) * half_w * 4;
    let indices = (w + h) * size_of::<usize>() as u64;
    strip
        + columns
        + psf_rows
        + indices
        + fft_task_bytes(nx, ny, 4)
        + FftPlan2d::<f32>::scratch_bytes(nx, ny)
}

/// Stage-specific linear input identity. Deliberately excludes `settings.strength`,
/// `out_rect`, and preview `stride`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::engine) enum DiffusionStageKey {
    Camera {
        film_index: usize,
        auto_exposure_scale_bits: u64,
        camera_scale_bits: u64,
    },
    Enlarger {
        fingerprint: [u64; 2],
    },
}

/// Identity of the linear exposure field fed into camera or enlarger diffusion.
/// Deliberately excludes `settings.strength`, `out_rect`, and preview `stride`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::engine) struct DiffusionSourceId {
    pub view_tag: u16,
    pub native_dims: [u32; 2],
    pub origin: SpatialOrigin,
    pub stage: DiffusionStageKey,
}

impl DiffusionSourceId {
    #[inline]
    const fn is_enlarger(self) -> bool {
        matches!(self.stage, DiffusionStageKey::Enlarger { .. })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct FarFieldKey {
    source_id: DiffusionSourceId,
    family: DiffusionFilterFamily,
    spatial_scale_bits: u64,
    halo_warmth_bits: u64,
    native_pixel_um_bits: u64,
}

/// Cached 1/4-resolution linear exposure pyramid (`L1` grid) shared across all
/// diffusion parameter changes (`family`, `strength`, `spatial_scale`, `halo_warmth`).
struct BasePyramid {
    dims: [u32; 2],
    /// Per-channel power-of-two scale used to store `pixels` safely in `f32`.
    scale: [f64; 3],
    pixels: Vec<[f32; 3]>,
}

/// Cached unit-gain far-field convolution (`L1 + upsampled L2`) and its
/// f64 weight sum for DC-normalized blending with the near field.
struct FarFieldBuffer {
    dims: [u32; 2],
    factor: u32,
    scale: [f64; 3],
    far_sum: [f64; 3],
    pixels: Vec<[f32; 3]>,
}

struct StageCache {
    base_pyramid: SingleFlightCache<DiffusionSourceId, BasePyramid, 1>,
    far_field: SingleFlightCache<FarFieldKey, FarFieldBuffer, 1>,
}

impl Default for StageCache {
    fn default() -> Self {
        Self {
            base_pyramid: SingleFlightCache::new(MAX_STAGE_ENTRY_BYTES),
            far_field: SingleFlightCache::new(MAX_STAGE_ENTRY_BYTES),
        }
    }
}

/// Opaque multiscale preview cache embedded in `PreviewCache`.
/// Camera and enlarger have separate slots but share one admission quota, including
/// cold builds, borrowed cache values and live near-field work.
pub(in crate::engine) struct DiffusionCache {
    camera: StageCache,
    enlarger: StageCache,
    quota: Arc<ByteQuota>,
}

impl Default for DiffusionCache {
    fn default() -> Self {
        Self {
            camera: StageCache::default(),
            enlarger: StageCache::default(),
            quota: ByteQuota::new(PREVIEW_DIRECT_FFT_BUDGET_BYTES),
        }
    }
}

impl DiffusionCache {
    fn evict_idle(&self) {
        for stage in [&self.camera, &self.enlarger] {
            stage.far_field.evict_idle();
            stage.base_pyramid.evict_idle();
        }
    }

    fn reserve_work(&self, bytes: u64) -> Result<ByteReservation, DiffusionError> {
        if let Some(reservation) = self.quota.reserve(bytes) {
            return Ok(reservation);
        }
        self.evict_idle();
        self.quota.reserve(bytes).ok_or(DiffusionError::OutOfBudget)
    }

    #[inline]
    fn stage(&self, id: DiffusionSourceId) -> &StageCache {
        if id.is_enlarger() {
            &self.enlarger
        } else {
            &self.camera
        }
    }
}

/// Callback type for transforming a downsampled `L1` buffer in place (e.g. film + print exposure).
pub(in crate::engine) type TransformL1Fn<'a> =
    &'a (dyn Fn(&mut [Channels], [u32; 2], u32, &AtomicBool) -> Result<(), DiffusionError> + Sync);

/// How to produce the 1/4-resolution `L1` linear exposure base pyramid on a cache miss.
pub(in crate::engine) enum CoarseInput<'a> {
    /// Sample native linear exposure and reflect-padded `4×4` box-average.
    NativeLinear(&'a (dyn Fn(u32, u32) -> Channels + Sync)),
    /// Downsample native scene samples with reflect-padded `4×4` box averaging, then transform in place.
    DownsampleThenTransform {
        sample_native: &'a (dyn Fn(u32, u32) -> Channels + Sync),
        transform: TransformL1Fn<'a>,
    },
}

/// Context passed by preview callers when executing a multiscale diffusion plan.
pub(in crate::engine) struct FarFieldContext<'a> {
    pub cache: &'a DiffusionCache,
    pub source_id: DiffusionSourceId,
    pub coarse_input: CoarseInput<'a>,
}

/// Classification of the 9 radial exponential terms across `(L0 near, L1 mid, L2 far)`.
#[derive(Clone, Copy, Debug)]
pub(super) struct MultiscaleSplit {
    pub native_dims: [u32; 2],
    pub native_pixel_um: f64,
    pub stride: u32,
    pub near_mask: u16,
    pub mid_mask: u16,
    pub far_mask: u16,
    pub near_radius_px: u32,
    pub mid_radius_px: u32,
    pub far_radius_px: u32,
    pub l1_dims: [u32; 2],
    pub l2_dims: [u32; 2],
}

impl MultiscaleSplit {
    /// Decide whether multiscale decomposition applies for `(settings, native_pixel_um, native_dims, stride)`.
    /// Returns `None` when the full kernel is already small enough for direct exact FFT.
    pub(super) fn plan(
        settings: DiffusionFilterSettings,
        native_pixel_um: f64,
        native_dims: [u32; 2],
        stride: u32,
    ) -> Option<Self> {
        if !settings.is_active()
            || stride == 0
            || native_dims[0].min(native_dims[1]) < MIN_NATIVE_SIDE_FOR_MULTISCALE
        {
            return None;
        }
        let full_r_native = radius_px(settings, native_pixel_um, native_dims);
        if full_r_native <= NEAR_RADIUS_LIMIT_PX {
            return None;
        }
        let grid_dims = [
            native_dims[0].div_ceil(stride),
            native_dims[1].div_ceil(stride),
        ];
        let grid_pixel_um = native_pixel_um * f64::from(stride);
        let full_r_grid = radius_px(settings, grid_pixel_um, grid_dims);
        if full_r_grid <= NEAR_RADIUS_LIMIT_PX {
            return None;
        }

        let lambdas_native = DiffusionKernel::term_lambdas_px(settings, native_pixel_um)?;
        let l1_dims = [
            native_dims[0].div_ceil(L1_FACTOR),
            native_dims[1].div_ceil(L1_FACTOR),
        ];
        let l2_dims = [
            native_dims[0].div_ceil(L2_FACTOR),
            native_dims[1].div_ceil(L2_FACTOR),
        ];

        let mut near_mask = 0_u16;
        let mut mid_mask = 0_u16;
        let mut far_mask = 0_u16;
        let mut near_max_l = 0.0_f64;
        let mut mid_max_l = 0.0_f64;
        let mut far_max_l = 0.0_f64;

        for (i, &l_native) in lambdas_native.iter().enumerate() {
            let bit = 1_u16 << i;
            if l_native <= NEAR_LAMBDA_MAX_NATIVE_PX {
                near_mask |= bit;
                near_max_l = near_max_l.max(l_native / f64::from(stride));
            } else if l_native <= MID_LAMBDA_MAX_NATIVE_PX {
                mid_mask |= bit;
                mid_max_l = mid_max_l.max(l_native / f64::from(L1_FACTOR));
            } else {
                far_mask |= bit;
                far_max_l = far_max_l.max(l_native / f64::from(L2_FACTOR));
            }
        }

        if mid_mask == 0 && far_mask == 0 {
            return None;
        }

        let near_radius_px = if near_mask == 0 {
            0
        } else {
            ((8.0 * near_max_l).max(5.0).ceil() as u32)
                .min(full_r_grid)
                .min(NEAR_RADIUS_LIMIT_PX)
        };
        let l1_max_r = (l1_dims[0].min(l1_dims[1]) / 2).saturating_sub(1).max(1);
        let mid_radius_px = if mid_mask == 0 {
            0
        } else {
            ((8.0 * mid_max_l).max(5.0).ceil() as u32)
                .min(full_r_native.div_ceil(L1_FACTOR))
                .min(l1_max_r)
        };
        let l2_max_r = (l2_dims[0].min(l2_dims[1]) / 2).saturating_sub(1).max(1);
        let far_radius_px = if far_mask == 0 {
            0
        } else {
            ((8.0 * far_max_l).max(5.0).ceil() as u32)
                .min(full_r_native.div_ceil(L2_FACTOR))
                .min(l2_max_r)
        };

        Some(Self {
            native_dims,
            native_pixel_um,
            stride,
            near_mask,
            mid_mask,
            far_mask,
            near_radius_px,
            mid_radius_px,
            far_radius_px,
            l1_dims,
            l2_dims,
        })
    }

    fn far_dims(self) -> [u32; 2] {
        if self.mid_mask != 0 {
            self.l1_dims
        } else {
            self.l2_dims
        }
    }

    pub(super) fn cold_peak_bytes(self, coarse_transform_bytes: u64) -> u64 {
        let base = compact_grid_bytes(self.l1_dims);
        let l1_rgb = rgb_grid_bytes(self.l1_dims);
        let l2_rgb = rgb_grid_bytes(self.l2_dims);
        let l1_out = if self.mid_mask == 0 { 0 } else { l1_rgb };
        let l2_out = if self.far_mask == 0 { 0 } else { l2_rgb };
        let l1_conv = if self.mid_mask == 0 {
            0
        } else {
            base + l1_out + subset_fft_bytes(self.l1_dims, self.mid_radius_px)
        };
        let l2_conv = if self.far_mask == 0 {
            0
        } else {
            base + l1_out + 2 * l2_rgb + subset_fft_bytes(self.l2_dims, self.far_radius_px)
        };
        [
            l1_rgb.saturating_add(base.max(coarse_transform_bytes)),
            l1_conv,
            l2_conv,
            base + l1_out + l2_out + compact_grid_bytes(self.far_dims()),
        ]
        .into_iter()
        .max()
        .unwrap_or_default()
    }

    pub(super) fn near_source_dims(self, dims: [u32; 2], grid: [u32; 2]) -> [u32; 2] {
        std::array::from_fn(|i| dims[i].saturating_add(2 * self.near_radius_px).min(grid[i]))
    }

    pub(super) fn near_peak_bytes(self, dims: [u32; 2], grid: [u32; 2], fill: u64) -> u64 {
        let out = rgb_grid_bytes(dims);
        if self.near_mask == 0 {
            return out.saturating_add(fill);
        }
        let halo_bytes = rgb_grid_bytes(self.near_source_dims(dims, grid));
        halo_bytes.saturating_add(fill.max(out + subset_fft_bytes(dims, self.near_radius_px)))
    }

    pub(super) fn peak_bytes(self, cold: u64, near: u64) -> u64 {
        cold.max(
            near.saturating_add(compact_grid_bytes(self.l1_dims))
                .saturating_add(compact_grid_bytes(self.far_dims())),
        )
    }

    pub(super) fn entries_fit(self) -> bool {
        [self.l1_dims, self.far_dims()]
            .into_iter()
            .all(|dims| compact_grid_bytes(dims) <= MAX_STAGE_ENTRY_BYTES)
    }

    pub(super) fn progress_steps(self, out_h: usize) -> u64 {
        if out_h == 0 {
            return 0;
        }
        if self.near_mask == 0 || self.near_radius_px == 0 {
            return 1;
        }
        1 + super::direct_fft_progress_steps(out_h + 2 * self.near_radius_px as usize, out_h)
    }
}

/// Pack an `f64` `L1` linear buffer into a compact `BasePyramid` with per-channel safe `f32` scaling.
fn pack_base_pyramid(
    dims: [u32; 2],
    raw: &[Channels],
    cancelled: &AtomicBool,
) -> Result<BasePyramid, DiffusionError> {
    let scale = f32_channel_scales(raw, cancelled)?;
    let inv_scale = scale.map(|s| 1.0 / s);
    let mut pixels = vec![[0.0_f32; 3]; raw.len()];
    pixels
        .par_chunks_mut(4096)
        .zip(raw.par_chunks(4096))
        .try_for_each(|(dst, src)| {
            check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
            for (d, s) in dst.iter_mut().zip(src) {
                *d = [
                    (s[0] * inv_scale[0]) as f32,
                    (s[1] * inv_scale[1]) as f32,
                    (s[2] * inv_scale[2]) as f32,
                ];
            }
            Ok::<_, DiffusionError>(())
        })?;
    Ok(BasePyramid {
        dims,
        scale,
        pixels,
    })
}

fn mean_pair(a: Channels, b: Channels) -> Channels {
    std::array::from_fn(|c| {
        if a[c].abs().max(b[c].abs()) <= f64::MAX * 0.5 {
            (a[c] + b[c]) * 0.5
        } else {
            a[c] * 0.5 + b[c] * 0.5
        }
    })
}

fn mean_four([a, b, c, d]: [Channels; L1_FACTOR as usize]) -> Channels {
    mean_pair(mean_pair(a, b), mean_pair(c, d))
}

/// Reflect-padded 4×4 linear RGB box. Pairwise averaging avoids overflowing
/// finite inputs or unnecessarily scaling each subnormal sample down first.
fn downsample_reflect_box(
    native_dims: [u32; 2],
    coarse_dims: [u32; 2],
    sample_native: &(dyn Fn(u32, u32) -> Channels + Sync),
    cancelled: &AtomicBool,
) -> Result<Vec<Channels>, DiffusionError> {
    let [nw, nh] = native_dims;
    let [cw, ch] = coarse_dims;
    let (cw_u, ch_u) = (cw as usize, ch as usize);
    let mut raw = vec![[0.0_f64; 3]; cw_u * ch_u];
    raw.par_chunks_exact_mut(cw_u)
        .enumerate()
        .try_for_each(|(cy, row)| {
            check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
            let y0 = (cy as u32 * L1_FACTOR) as isize;
            let ys: [u32; L1_FACTOR as usize] =
                std::array::from_fn(|dy| reflect_index(y0 + dy as isize, nh as usize) as u32);
            for (cx, dst) in row.iter_mut().enumerate() {
                if cx.is_multiple_of(256) {
                    check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
                }
                let x0 = (cx as u32 * L1_FACTOR) as isize;
                let xs: [u32; L1_FACTOR as usize] =
                    std::array::from_fn(|dx| reflect_index(x0 + dx as isize, nw as usize) as u32);
                *dst = mean_four(
                    ys.map(|y| mean_four(xs.map(|x| sample_native(x, y).map(finite_exposure)))),
                );
            }
            Ok::<_, DiffusionError>(())
        })?;
    Ok(raw)
}

/// Downsample native linear exposure field by factor `L1_FACTOR = 4` using exact
/// `reflect`-padded `4×4` box averaging on the nominal coarse lattice.
fn build_base_pyramid(
    native_dims: [u32; 2],
    l1_dims: [u32; 2],
    coarse_input: &CoarseInput<'_>,
    cancelled: &AtomicBool,
) -> Result<BasePyramid, DiffusionError> {
    let raw = match coarse_input {
        CoarseInput::NativeLinear(sample_native) => {
            downsample_reflect_box(native_dims, l1_dims, *sample_native, cancelled)?
        }
        CoarseInput::DownsampleThenTransform {
            sample_native,
            transform,
        } => {
            let mut l1 = downsample_reflect_box(native_dims, l1_dims, *sample_native, cancelled)?;
            transform(&mut l1, l1_dims, L1_FACTOR, cancelled)?;
            sanitize_exposure(&mut l1, cancelled)?;
            l1
        }
    };
    pack_base_pyramid(l1_dims, &raw, cancelled)
}

/// Downsample `L1` (`BasePyramid`) by 4× to `L2` (`L2_FACTOR = 16`) with reflect-padded `4×4` boxes.
fn downsample_l1_to_l2(
    base: &BasePyramid,
    l2_dims: [u32; 2],
    cancelled: &AtomicBool,
) -> Result<Vec<Channels>, DiffusionError> {
    const RATIO: u32 = L2_FACTOR / L1_FACTOR;
    let [w1, h1] = base.dims;
    let [w2, h2] = l2_dims;
    let (w1_u, h1_u) = (w1 as usize, h1 as usize);
    let (w2_u, h2_u) = (w2 as usize, h2 as usize);
    let inv_area = 1.0 / f64::from(RATIO * RATIO);
    let scale = base.scale;
    let mut out = vec![[0.0_f64; 3]; w2_u * h2_u];

    out.par_chunks_exact_mut(w2_u)
        .enumerate()
        .try_for_each(|(cy, row)| {
            check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
            let y0 = (cy as u32 * RATIO) as isize;
            let mut sy_lut = [0_usize; RATIO as usize];
            for (dy, slot) in sy_lut.iter_mut().enumerate() {
                *slot = reflect_index(y0 + dy as isize, h1_u);
            }
            for (cx, dst) in row.iter_mut().enumerate() {
                let x0 = (cx as u32 * RATIO) as isize;
                let mut sum = [0.0_f64; 3];
                for &sy in &sy_lut {
                    let row_off = sy * w1_u;
                    for dx in 0..RATIO as isize {
                        let sx = reflect_index(x0 + dx, w1_u);
                        let p = base.pixels[row_off + sx];
                        sum[0] += f64::from(p[0]);
                        sum[1] += f64::from(p[1]);
                        sum[2] += f64::from(p[2]);
                    }
                }
                *dst = [
                    sum[0] * inv_area * scale[0],
                    sum[1] * inv_area * scale[1],
                    sum[2] * inv_area * scale[2],
                ];
            }
            Ok::<_, DiffusionError>(())
        })?;
    Ok(out)
}

/// Convolve an entire coarse buffer with an unnormalized subset kernel using SIMD `f32`
/// Direct 2D FFT, reading pre-scaled `[f32; 3]` pixels directly without allocating an
/// intermediate `f64` copy.
fn convolve_full_subset_from_f32(
    input: &[[f32; 3]],
    ch_scale: [f64; 3],
    dims: [u32; 2],
    kernel: &DiffusionKernel,
    cancelled: &AtomicBool,
) -> Result<Vec<Channels>, DiffusionError> {
    convolve_full_subset_core(
        dims,
        kernel,
        ch_scale,
        cancelled,
        |c, src_y, source_x, row| {
            let src_row = &input[src_y * dims[0] as usize..][..dims[0] as usize];
            for (slot, &x) in row.iter_mut().zip(source_x) {
                *slot = src_row[x][c];
            }
        },
    )
}

/// Convolve an entire coarse `f64` buffer with an unnormalized subset kernel using
/// SIMD `f32` Direct 2D FFT, returning the raw convolved output (DC gain == kernel's discrete sum).
fn convolve_full_subset_f32(
    input: &[Channels],
    dims: [u32; 2],
    kernel: &DiffusionKernel,
    cancelled: &AtomicBool,
) -> Result<Vec<Channels>, DiffusionError> {
    let ch_scale = f32_channel_scales(input, cancelled)?;
    let ch_inv_scale = ch_scale.map(|s| 1.0 / s);
    let width = dims[0] as usize;
    convolve_full_subset_core(
        dims,
        kernel,
        ch_scale,
        cancelled,
        |c, src_y, source_x, row| {
            let inv_s = ch_inv_scale[c];
            let src_row = &input[src_y * width..][..width];
            for (slot, &x) in row.iter_mut().zip(source_x) {
                *slot = (src_row[x][c] * inv_s) as f32;
            }
        },
    )
}

fn convolve_full_subset_core(
    dims: [u32; 2],
    kernel: &DiffusionKernel,
    ch_scale: [f64; 3],
    cancelled: &AtomicBool,
    fill_active: impl Fn(usize, usize, &[usize], &mut [f32]) + Sync,
) -> Result<Vec<Channels>, DiffusionError> {
    let [w, h] = dims;
    let (width, height) = (w as usize, h as usize);
    let r = kernel.radius;
    let buf_w = width + 2 * r;
    let buf_h = height + 2 * r;
    let plan = FftPlan2d::<f32>::new(buf_w, buf_h);
    let half_w = plan.half_w;
    let strip_cap = STRIP_ROWS.min(buf_h.max(height));

    let mut row_strip = vec![Complex::<f32>::default(); strip_cap * half_w];
    let mut col_major = vec![Complex::<f32>::default(); half_w * plan.ny];
    let mut psf_rows = vec![0.0_f32; (r + 1) * half_w];
    let mut psf_cols = vec![0.0_f32; plan.ny * half_w];
    let mut psf_ready = false;

    let source_x: Vec<usize> = (0..buf_w)
        .map(|x| reflect_index(x as isize - r as isize, width))
        .collect();
    let source_y = |y: usize| reflect_index(y as isize - r as isize, height);

    let mut out = vec![[0.0_f64; 3]; width * height];

    for (c, &scale_c) in ch_scale.iter().enumerate() {
        check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
        if !psf_ready {
            let psf_c = if kernel.shared_channels { 0 } else { c };
            // inv_norm = 1.0: preserve unnormalized subset discrete sum so layers combine linearly.
            plan.transform_psf_channel(kernel, psf_c, 1.0, &mut psf_rows, &mut psf_cols, cancelled)
                .ok_or(DiffusionError::Cancelled)?;
            psf_ready = kernel.shared_channels;
        }

        for y0 in (0..buf_h).step_by(strip_cap) {
            let strip_h = (buf_h - y0).min(strip_cap);
            let strip = &mut row_strip[..strip_h * half_w];
            plan.real_rows_forward(strip, cancelled, |dy, row| {
                fill_active(c, source_y(y0 + dy), &source_x, &mut row[..buf_w]);
                row[buf_w..].fill(0.0);
            })
            .ok_or(DiffusionError::Cancelled)?;
            transpose_strip_to_cols(
                strip,
                half_w,
                &mut col_major,
                plan.ny,
                y0,
                strip_h,
                buf_h,
                cancelled,
            )
            .ok_or(DiffusionError::Cancelled)?;
        }

        plan.convolve_columns(&mut col_major, &psf_cols, cancelled)
            .ok_or(DiffusionError::Cancelled)?;

        let out_scale = scale_c * plan.inv_scale;
        for y0 in (0..height).step_by(strip_cap) {
            let strip_h = (height - y0).min(strip_cap);
            transpose_cols_to_strip(
                &col_major,
                plan.ny,
                &mut row_strip,
                half_w,
                r + y0,
                strip_h,
                cancelled,
            )
            .ok_or(DiffusionError::Cancelled)?;
            let spec = &mut row_strip[..strip_h * half_w];
            let dst_rows = &mut out[y0 * width..(y0 + strip_h) * width];
            plan.real_rows_inverse_store(spec, dst_rows, width, r, c, out_scale, cancelled)
                .ok_or(DiffusionError::Cancelled)?;
        }
    }

    Ok(out)
}

/// Mitchell-Netravali cubic filter `(B = 1/3, C = 1/3)`: smooth, minimal ringing, exact partition of unity.
#[inline]
fn mitchell_weight(x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 {
        ((7.0 * x - 12.0) * x * x + 16.0 / 3.0) / 6.0
    } else if x < 2.0 {
        (((-7.0 / 3.0 * x + 12.0) * x - 20.0) * x + 32.0 / 3.0) / 6.0
    } else {
        0.0
    }
}

#[inline]
fn cubic_weights_and_indices(coord: f64, len: usize) -> ([usize; 4], [f64; 4]) {
    let base = coord.floor() as isize;
    let frac = coord - base as f64;
    let idx = [
        reflect_index(base - 1, len),
        reflect_index(base, len),
        reflect_index(base + 1, len),
        reflect_index(base + 2, len),
    ];
    let mut w = [
        mitchell_weight(frac + 1.0),
        mitchell_weight(frac),
        mitchell_weight(1.0 - frac),
        mitchell_weight(2.0 - frac),
    ];
    let sum = w[0] + w[1] + w[2] + w[3];
    let inv = 1.0 / sum;
    for v in &mut w {
        *v *= inv;
    }
    (idx, w)
}

#[inline]
fn sample_cubic_channels(
    grid: &[Channels],
    width: usize,
    height: usize,
    u: f64,
    v: f64,
) -> Channels {
    let (xs, wx) = cubic_weights_and_indices(u, width);
    let (ys, wy) = cubic_weights_and_indices(v, height);
    let mut acc = [0.0_f64; 3];
    for (&y, &wy_val) in ys.iter().zip(&wy) {
        let row = &grid[y * width..][..width];
        let mut row_acc = [0.0_f64; 3];
        for (&x, &wx_val) in xs.iter().zip(&wx) {
            let p = row[x];
            row_acc[0] += p[0] * wx_val;
            row_acc[1] += p[1] * wx_val;
            row_acc[2] += p[2] * wx_val;
        }
        acc[0] += row_acc[0] * wy_val;
        acc[1] += row_acc[1] * wy_val;
        acc[2] += row_acc[2] * wy_val;
    }
    acc
}

impl FarFieldBuffer {
    #[inline]
    fn sample_cubic(&self, u: f64, v: f64) -> Channels {
        let width = self.dims[0] as usize;
        let height = self.dims[1] as usize;
        let (xs, wx) = cubic_weights_and_indices(u, width);
        let (ys, wy) = cubic_weights_and_indices(v, height);
        let mut acc = [0.0_f64; 3];
        for (&y, &wy_val) in ys.iter().zip(&wy) {
            let row = &self.pixels[y * width..][..width];
            let mut row_acc = [0.0_f64; 3];
            for (&x, &wx_val) in xs.iter().zip(&wx) {
                let p = row[x];
                row_acc[0] += f64::from(p[0]) * wx_val;
                row_acc[1] += f64::from(p[1]) * wx_val;
                row_acc[2] += f64::from(p[2]) * wx_val;
            }
            acc[0] += row_acc[0] * wy_val;
            acc[1] += row_acc[1] * wy_val;
            acc[2] += row_acc[2] * wy_val;
        }
        [
            acc[0] * self.scale[0],
            acc[1] * self.scale[1],
            acc[2] * self.scale[2],
        ]
    }
}

/// Build or fetch the cached unit-gain far field (`L1 + L2`) for a given filter shape.
fn get_or_build_far_field(
    settings: DiffusionFilterSettings,
    split: MultiscaleSplit,
    ctx: &FarFieldContext<'_>,
    cold_peak: u64,
    cancelled: &AtomicBool,
) -> Result<Arc<CacheValue<FarFieldBuffer>>, DiffusionError> {
    let run = || build_or_fetch_far_field(settings, split, ctx, cold_peak, cancelled);
    match run() {
        Err(DiffusionError::OutOfBudget) => {
            ctx.cache.evict_idle();
            run()
        }
        result => result,
    }
}

fn build_or_fetch_far_field(
    settings: DiffusionFilterSettings,
    split: MultiscaleSplit,
    ctx: &FarFieldContext<'_>,
    cold_peak: u64,
    cancelled: &AtomicBool,
) -> Result<Arc<CacheValue<FarFieldBuffer>>, DiffusionError> {
    let key = FarFieldKey {
        source_id: ctx.source_id,
        family: settings.family,
        spatial_scale_bits: settings.spatial_scale.to_bits(),
        halo_warmth_bits: settings.halo_warmth.to_bits(),
        native_pixel_um_bits: split.native_pixel_um.to_bits(),
    };
    let stage_cache = ctx.cache.stage(ctx.source_id);
    let base_bytes = compact_grid_bytes(split.l1_dims);
    let far_bytes = compact_grid_bytes(split.far_dims());
    stage_cache.far_field.get_or_try_compute(
        key,
        cancelled,
        &ctx.cache.quota,
        CacheFootprint::new(far_bytes, cold_peak - base_bytes - far_bytes),
        || {
            let base = stage_cache.base_pyramid.get_or_try_compute(
                ctx.source_id,
                cancelled,
                &ctx.cache.quota,
                CacheFootprint::new(base_bytes, 0),
                || {
                    build_base_pyramid(
                        split.native_dims,
                        split.l1_dims,
                        &ctx.coarse_input,
                        cancelled,
                    )
                },
            )?;

            let mut far_sum = [0.0_f64; 3];
            let mut l1_conv: Option<Vec<Channels>> = None;
            let mut l2_conv: Option<Vec<Channels>> = None;

            if split.mid_mask != 0 {
                let l1_pixel_um = split.native_pixel_um * f64::from(L1_FACTOR);
                let k1 = DiffusionKernel::new_subset(
                    settings,
                    l1_pixel_um,
                    split.mid_radius_px as usize,
                    split.mid_mask,
                )
                .expect("non-empty mid_mask kernel");
                let s1 = k1
                    .discrete_sum::<3>(cancelled)
                    .ok_or(DiffusionError::Cancelled)?;
                for c in 0..3 {
                    far_sum[c] += s1[c];
                }
                l1_conv = Some(convolve_full_subset_from_f32(
                    &base.pixels,
                    base.scale,
                    split.l1_dims,
                    &k1,
                    cancelled,
                )?);
            }

            if split.far_mask != 0 {
                let l2_pixel_um = split.native_pixel_um * f64::from(L2_FACTOR);
                let k2 = DiffusionKernel::new_subset(
                    settings,
                    l2_pixel_um,
                    split.far_radius_px as usize,
                    split.far_mask,
                )
                .expect("non-empty far_mask kernel");
                let s2 = k2
                    .discrete_sum::<3>(cancelled)
                    .ok_or(DiffusionError::Cancelled)?;
                for c in 0..3 {
                    far_sum[c] += s2[c];
                }
                let l2_input = downsample_l1_to_l2(&base, split.l2_dims, cancelled)?;
                l2_conv = Some(convolve_full_subset_f32(
                    &l2_input,
                    split.l2_dims,
                    &k2,
                    cancelled,
                )?);
            }

            let inv_far_sum = far_sum.map(|s| if s > 0.0 { 1.0 / s } else { 1.0 });

            // Merge L1 + upsampled L2 into a single compact unit-gain f32 buffer.
            let (final_dims, final_factor, merged) = match (l1_conv, l2_conv) {
                (Some(mut f1), Some(f2)) => {
                    let [w1, _h1] = split.l1_dims;
                    let [w2, h2] = split.l2_dims;
                    let (w1_u, w2_u, h2_u) = (w1 as usize, w2 as usize, h2 as usize);
                    let ratio = f64::from(L2_FACTOR / L1_FACTOR);
                    f1.par_chunks_exact_mut(w1_u)
                        .enumerate()
                        .try_for_each(|(y1, row)| {
                            check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
                            let v2 = (y1 as f64 + 0.5) / ratio - 0.5;
                            for (x1, dst) in row.iter_mut().enumerate() {
                                let u2 = (x1 as f64 + 0.5) / ratio - 0.5;
                                let up = sample_cubic_channels(&f2, w2_u, h2_u, u2, v2);
                                for c in 0..3 {
                                    dst[c] = (dst[c] + up[c]) * inv_far_sum[c];
                                }
                            }
                            Ok::<_, DiffusionError>(())
                        })?;
                    (split.l1_dims, L1_FACTOR, f1)
                }
                (Some(mut f1), None) => {
                    f1.par_chunks_mut(4096).try_for_each(|chunk| {
                        check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
                        for dst in chunk {
                            for c in 0..3 {
                                dst[c] *= inv_far_sum[c];
                            }
                        }
                        Ok::<_, DiffusionError>(())
                    })?;
                    (split.l1_dims, L1_FACTOR, f1)
                }
                (None, Some(mut f2)) => {
                    f2.par_chunks_mut(4096).try_for_each(|chunk| {
                        check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
                        for dst in chunk {
                            for c in 0..3 {
                                dst[c] *= inv_far_sum[c];
                            }
                        }
                        Ok::<_, DiffusionError>(())
                    })?;
                    (split.l2_dims, L2_FACTOR, f2)
                }
                (None, None) => unreachable!("MultiscaleSplit guarantees non-empty far field"),
            };

            let scale = f32_channel_scales(&merged, cancelled)?;
            let inv_scale = scale.map(|s| 1.0 / s);
            let mut pixels = vec![[0.0_f32; 3]; merged.len()];
            pixels
                .par_chunks_mut(4096)
                .zip(merged.par_chunks(4096))
                .try_for_each(|(dst, src)| {
                    check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
                    for (d, s) in dst.iter_mut().zip(src) {
                        *d = [
                            (s[0] * inv_scale[0]) as f32,
                            (s[1] * inv_scale[1]) as f32,
                            (s[2] * inv_scale[2]) as f32,
                        ];
                    }
                    Ok::<_, DiffusionError>(())
                })?;

            Ok(FarFieldBuffer {
                dims: final_dims,
                factor: final_factor,
                scale,
                far_sum,
                pixels,
            })
        },
    )
}

/// Project the center of an actual preview sample bin (including partial edge bins)
/// onto a reflected, regularly spaced coarse level.
fn coarse_coord(g: u32, stride: u32, native_len: u32, factor: u32) -> f64 {
    let left = g * stride;
    let count = stride.min(native_len - left);
    (f64::from(left) + 0.5 * f64::from(count)) / f64::from(factor) - 0.5
}

/// Execute multiscale preview convolution on `out_rect` (in current grid coordinates):
/// near-field subset via Direct `f32` FFT + cached far-field cubic upsampling.
#[allow(clippy::too_many_arguments)]
pub(super) fn execute_multiscale_windowed<S: DiffusionSource>(
    out_rect: [u32; 4],
    settings: DiffusionFilterSettings,
    grid_pixel_um: f64,
    grid_dims: [u32; 2],
    split: MultiscaleSplit,
    source: &S,
    far_ctx: &FarFieldContext<'_>,
    [cold_peak, near_peak]: [u64; 2],
    cancelled: &AtomicBool,
    on_step: &mut dyn FnMut(),
) -> Result<Vec<Channels>, DiffusionError> {
    let [ox, oy, ow, oh] = out_rect;
    let (ow_u, oh_u) = (ow as usize, oh as usize);
    let len = ow_u.checked_mul(oh_u).ok_or(DiffusionError::Cancelled)?;
    if len == 0 {
        return Ok(Vec::new());
    }

    // Reserve cold work only on a miss; release it before sampling the near field.
    let far_buf = get_or_build_far_field(settings, split, far_ctx, cold_peak, cancelled)?;
    let _near_work = far_ctx.cache.reserve_work(near_peak)?;
    let p_s = super::strength_to_scatter(settings.strength, settings.family);
    let keep = 1.0 - p_s;

    // 2. If there are no near-field terms (e.g. high spatial_scale), simply blend orig + far.
    if split.near_mask == 0 || split.near_radius_px == 0 {
        let mut out = vec![[0.0_f64; 3]; len];
        source.fill_finite_rect(out_rect, &mut out, cancelled)?;
        out.par_chunks_exact_mut(ow_u)
            .enumerate()
            .try_for_each(|(dy, row)| {
                check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
                let v = coarse_coord(
                    oy + dy as u32,
                    split.stride,
                    split.native_dims[1],
                    far_buf.factor,
                );
                for (dx, dst) in row.iter_mut().enumerate() {
                    let u = coarse_coord(
                        ox + dx as u32,
                        split.stride,
                        split.native_dims[0],
                        far_buf.factor,
                    );
                    let far = far_buf.sample_cubic(u, v);
                    for c in 0..3 {
                        dst[c] = keep * dst[c] + p_s * far[c];
                    }
                }
                Ok::<_, DiffusionError>(())
            })?;
        on_step();
        check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
        return Ok(out);
    }

    // 3. Near-field subset kernel on current grid (r_near <= 128 px -> tiny fast Direct f32 FFT).
    let near_kernel = DiffusionKernel::new_subset(
        settings,
        grid_pixel_um,
        split.near_radius_px as usize,
        split.near_mask,
    )
    .expect("non-empty near_mask kernel");
    let near_sum = near_kernel
        .discrete_sum::<3>(cancelled)
        .ok_or(DiffusionError::Cancelled)?;
    on_step();
    let total_sum: [f64; 3] = std::array::from_fn(|c| near_sum[c] + far_buf.far_sum[c]);
    let inv_total: [f64; 3] = total_sum.map(|s| if s > 0.0 { 1.0 / s } else { 1.0 });
    let far_weight: [f64; 3] = std::array::from_fn(|c| far_buf.far_sum[c] * inv_total[c]);

    let r = near_kernel.radius;
    let buf_w = ow_u + 2 * r;
    let buf_h = oh_u + 2 * r;
    let [gw, gh] = grid_dims;
    let source_x: Vec<u32> = (0..buf_w)
        .map(|u| reflect_index(ox as isize + u as isize - r as isize, gw as usize) as u32)
        .collect();
    let source_y: Vec<u32> = (0..buf_h)
        .map(|v| reflect_index(oy as isize + v as isize - r as isize, gh as usize) as u32)
        .collect();
    let min_x = *source_x.iter().min().unwrap();
    let max_x = *source_x.iter().max().unwrap();
    let min_y = *source_y.iter().min().unwrap();
    let max_y = *source_y.iter().max().unwrap();
    let span_w = max_x - min_x + 1;
    let span_h = max_y - min_y + 1;

    let mut halo = vec![[0.0_f64; 3]; span_w as usize * span_h as usize];
    source.fill_finite_rect([min_x, min_y, span_w, span_h], &mut halo, cancelled)?;

    let ch_scale = f32_channel_scales(&halo, cancelled)?;
    let ch_inv_scale = ch_scale.map(|s| 1.0 / s);

    // Initialize `out` with `keep * orig + p_s * far_weight * far`, then add `p_s * near_conv` in-place!
    let mut out = vec![[0.0_f64; 3]; len];
    let span_w_u = span_w as usize;
    out.par_chunks_exact_mut(ow_u)
        .enumerate()
        .try_for_each(|(dy, row)| {
            check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
            let gy = oy + dy as u32;
            let halo_row = &halo[(gy - min_y) as usize * span_w_u..][..span_w_u];
            let v = coarse_coord(gy, split.stride, split.native_dims[1], far_buf.factor);
            for (dx, dst) in row.iter_mut().enumerate() {
                let gx = ox + dx as u32;
                let orig = halo_row[(gx - min_x) as usize];
                let u = coarse_coord(gx, split.stride, split.native_dims[0], far_buf.factor);
                let far = far_buf.sample_cubic(u, v);
                for c in 0..3 {
                    dst[c] = keep * orig[c] + p_s * far_weight[c] * far[c];
                }
            }
            Ok::<_, DiffusionError>(())
        })?;
    on_step();

    let plan = FftPlan2d::<f32>::new(buf_w, buf_h);
    let half_w = plan.half_w;
    let strip_cap = STRIP_ROWS.min(buf_h);
    let mut row_strip = vec![Complex::<f32>::default(); strip_cap * half_w];
    let mut col_major = vec![Complex::<f32>::default(); half_w * plan.ny];
    let mut psf_rows = vec![0.0_f32; (r + 1) * half_w];
    let mut psf_cols = vec![0.0_f32; plan.ny * half_w];
    let mut psf_ready = false;

    for c in 0..3 {
        check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
        if !psf_ready {
            let psf_c = if near_kernel.shared_channels { 0 } else { c };
            // Keep near PSF unnormalized (`1.0`) so shared-channel kernels truly share
            // spectra even when per-channel `inv_total[c]` differs due to warm far halo.
            plan.transform_psf_channel(
                &near_kernel,
                psf_c,
                1.0,
                &mut psf_rows,
                &mut psf_cols,
                cancelled,
            )
            .ok_or(DiffusionError::Cancelled)?;
            psf_ready = near_kernel.shared_channels;
        }

        let inv_s = ch_inv_scale[c];
        for y0 in (0..buf_h).step_by(strip_cap) {
            let strip_h = (buf_h - y0).min(strip_cap);
            let strip = &mut row_strip[..strip_h * half_w];
            plan.real_rows_forward(strip, cancelled, |dy, row| {
                let sy = source_y[y0 + dy];
                let halo_row = &halo[(sy - min_y) as usize * span_w_u..][..span_w_u];
                for (slot, &sx) in row[..buf_w].iter_mut().zip(&source_x) {
                    *slot = (halo_row[(sx - min_x) as usize][c] * inv_s) as f32;
                }
                row[buf_w..].fill(0.0);
            })
            .ok_or(DiffusionError::Cancelled)?;
            transpose_strip_to_cols(
                strip,
                half_w,
                &mut col_major,
                plan.ny,
                y0,
                strip_h,
                buf_h,
                cancelled,
            )
            .ok_or(DiffusionError::Cancelled)?;
            on_step();
        }

        plan.convolve_columns(&mut col_major, &psf_cols, cancelled)
            .ok_or(DiffusionError::Cancelled)?;
        on_step();

        // `out` already holds `keep * orig + p_s * far_weight * far`, so blend with keep = 1.0!
        let p_s_scaled = p_s * inv_total[c] * ch_scale[c] * plan.inv_scale;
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
            )
            .ok_or(DiffusionError::Cancelled)?;
            let spec = &mut row_strip[..strip_h * half_w];
            let dst_rows = &mut out[y0 * ow_u..(y0 + strip_h) * ow_u];
            plan.real_rows_inverse_blend(spec, dst_rows, ow_u, r, c, 1.0, p_s_scaled, cancelled)
                .ok_or(DiffusionError::Cancelled)?;
            on_step();
        }
    }

    check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::diffusion::{
        BoundaryReflect, DiffusionBudget, DiffusionMode, DiffusionPlan, DiffusionSpec,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct GridSource<'a> {
        pixels: &'a [Channels],
        dims: [u32; 2],
        stride: u32,
    }

    impl GridSource<'_> {
        #[inline]
        fn sample_grid(&self, gx: u32, gy: u32) -> Channels {
            if self.stride == 1 {
                return self.pixels[(gy * self.dims[0] + gx) as usize];
            }
            let x0 = gx * self.stride;
            let y0 = gy * self.stride;
            let x1 = (x0 + self.stride).min(self.dims[0]);
            let y1 = (y0 + self.stride).min(self.dims[1]);
            let mut sum = [0.0; 3];
            let mut n = 0.0;
            for y in y0..y1 {
                for x in x0..x1 {
                    let p = self.pixels[(y * self.dims[0] + x) as usize];
                    sum[0] += p[0];
                    sum[1] += p[1];
                    sum[2] += p[2];
                    n += 1.0;
                }
            }
            [sum[0] / n, sum[1] / n, sum[2] / n]
        }
    }

    impl DiffusionSource for GridSource<'_> {
        fn fill_rect(
            &self,
            [rx, ry, rw, rh]: [u32; 4],
            dst: &mut [Channels],
            cancelled: &AtomicBool,
        ) -> Result<(), DiffusionError> {
            check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
            for dy in 0..rh {
                for dx in 0..rw {
                    dst[(dy * rw + dx) as usize] = self.sample_grid(rx + dx, ry + dy);
                }
            }
            Ok(())
        }
    }

    fn test_source_id(dims: [u32; 2]) -> DiffusionSourceId {
        DiffusionSourceId {
            view_tag: 0,
            native_dims: dims,
            origin: SpatialOrigin::default(),
            stage: DiffusionStageKey::Camera {
                film_index: 0,
                auto_exposure_scale_bits: 1.0_f64.to_bits(),
                camera_scale_bits: 1.0_f64.to_bits(),
            },
        }
    }

    fn cinebloom() -> DiffusionFilterSettings {
        DiffusionFilterSettings {
            enabled: true,
            family: DiffusionFilterFamily::CineBloom,
            strength: 0.75,
            spatial_scale: 1.0,
            halo_warmth: 0.35,
        }
    }

    #[test]
    fn preview_plans_charge_cold_l1_l2_and_decline_it_before_sampling() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        pool.install(|| {
            for (native_dims, min_cold_mib, multiscale) in [
                ([6000, 4000], 63, true),
                ([9504, 6336], 157, true),
                ([11648, 8736], 261, false),
            ] {
                let pixel_um = 36_000.0 / f64::from(native_dims[0]);
                let settings = cinebloom();
                let split = MultiscaleSplit::plan(settings, pixel_um, native_dims, 1).unwrap();
                assert!(split.cold_peak_bytes(0) >= min_cold_mib << 20);
                let spec = DiffusionSpec {
                    settings,
                    pixel_um,
                    full_dims: native_dims,
                    out_rect: [2000, 1200, 64, 64],
                    budget: DiffusionBudget::PREVIEW,
                    mode: DiffusionMode::MultiscalePreview {
                        native_dims,
                        native_pixel_um: pixel_um,
                        stride: 1,
                    },
                };
                let plan = DiffusionPlan::for_window(spec);
                assert_eq!(plan.is_multiscale(), multiscale);
                let bytes = plan.windowed_scratch_bytes(0, false);
                assert!(bytes <= DiffusionBudget::PREVIEW.scratch_bytes);
                if multiscale {
                    assert!(bytes >= min_cold_mib << 20);
                    let too_small = DiffusionPlan::for_window(DiffusionSpec {
                        budget: DiffusionBudget {
                            scratch_bytes: bytes - 1,
                            ..spec.budget
                        },
                        ..spec
                    });
                    assert!(!too_small.is_multiscale());
                    let coarse = DiffusionPlan::for_window_with_coarse_transform(spec, 210 << 20);
                    assert_eq!(coarse.is_multiscale(), native_dims[0] == 6000);
                } else {
                    assert!(plan.uses_ols());
                }
                let export = DiffusionPlan::for_window(DiffusionSpec {
                    budget: DiffusionBudget::EXPORT_TILE,
                    ..spec
                });
                assert!(!export.is_multiscale());
            }
        });
    }

    #[test]
    fn cold_far_field_reserves_before_sampling_and_releases_build_scratch() {
        let dims = [513, 513];
        let settings = cinebloom();
        let split = MultiscaleSplit::plan(settings, 4.5, dims, 1).unwrap();
        let cold = split.cold_peak_bytes(0);
        let reads = AtomicUsize::new(0);
        let sample = |_, _| {
            reads.fetch_add(1, Ordering::Relaxed);
            [0.25; 3]
        };
        let cancelled = AtomicBool::new(false);
        let cache = DiffusionCache {
            quota: ByteQuota::new(cold - 1),
            ..DiffusionCache::default()
        };
        let context = |cache| FarFieldContext {
            cache,
            source_id: test_source_id(dims),
            coarse_input: CoarseInput::NativeLinear(&sample),
        };
        let denied = get_or_build_far_field(settings, split, &context(&cache), cold, &cancelled);
        assert!(matches!(denied, Err(DiffusionError::OutOfBudget)));
        assert_eq!(reads.load(Ordering::Relaxed), 0);

        let cache = DiffusionCache {
            quota: ByteQuota::new(cold),
            ..DiffusionCache::default()
        };
        let abort = AtomicBool::new(false);
        let aborting_sample = |_, _| {
            abort.store(true, Ordering::Relaxed);
            [0.0; 3]
        };
        let aborting_context = FarFieldContext {
            coarse_input: CoarseInput::NativeLinear(&aborting_sample),
            ..context(&cache)
        };
        let aborted = get_or_build_far_field(settings, split, &aborting_context, cold, &abort);
        assert!(matches!(aborted, Err(DiffusionError::Cancelled)));
        let borrowed =
            get_or_build_far_field(settings, split, &context(&cache), cold, &cancelled).unwrap();
        assert!(reads.load(Ordering::Relaxed) > 0);
        assert!(
            borrowed
                .sample_cubic(0.0, 0.0)
                .iter()
                .all(|v| (v - 0.25).abs() < 1e-6)
        );
        cache.evict_idle(); // only the base can go while this reader pins the far field
        let far_bytes = compact_grid_bytes(split.far_dims());
        assert!(cache.quota.reserve(cold - far_bytes + 1).is_none());
        drop(borrowed);
        cache.evict_idle();
        assert!(cache.quota.reserve(cold).is_some());
    }

    #[test]
    fn low_budget_preview_renders_a_window_without_scanning_the_native_source() {
        struct Uniform;
        impl DiffusionSource for Uniform {
            fn fill_rect(
                &self,
                _: [u32; 4],
                dst: &mut [Channels],
                _: &AtomicBool,
            ) -> Result<(), DiffusionError> {
                dst.fill([0.125, 0.25, 0.5]);
                Ok(())
            }
        }
        let native_dims = [6000, 4000];
        let stride = 8;
        let native_pixel_um = 6.0;
        let spec = DiffusionSpec {
            settings: cinebloom(),
            pixel_um: native_pixel_um * f64::from(stride),
            full_dims: [750, 500],
            out_rect: [200, 150, 12, 16],
            mode: DiffusionMode::MultiscalePreview {
                native_dims,
                native_pixel_um,
                stride,
            },
            budget: DiffusionBudget::PREVIEW,
        };
        assert!(DiffusionPlan::for_window(spec).is_multiscale());
        let low = DiffusionPlan::for_window(DiffusionSpec {
            budget: DiffusionBudget {
                scratch_bytes: 32 << 20,
                ..spec.budget
            },
            ..spec
        });
        assert!(!low.is_multiscale());
        let cache = DiffusionCache::default();
        let ctx = FarFieldContext {
            cache: &cache,
            source_id: test_source_id(native_dims),
            coarse_input: CoarseInput::NativeLinear(&|_, _| {
                panic!("native sampling after downgrade")
            }),
        };
        let out = low
            .execute_windowed(
                &Uniform,
                Some(ctx),
                None,
                &AtomicBool::new(false),
                &mut || {},
            )
            .unwrap();
        assert!(out.iter().all(|p| {
            p.iter()
                .zip([0.125, 0.25, 0.5])
                .all(|(v, expected)| (v - expected).abs() < 1e-6)
        }));
    }

    #[test]
    fn multiscale_rejects_missing_context_or_wrong_plan_and_checks_final_tick() {
        let dims = [321, 319];
        let pixels = vec![[-0.4, 0.1, 0.0]; 321 * 319];
        let source = GridSource {
            pixels: &pixels,
            dims,
            stride: 1,
        };
        let cache = DiffusionCache::default();
        let sample = |_, _| pixels[0];
        let ctx = || FarFieldContext {
            cache: &cache,
            source_id: test_source_id(dims),
            coarse_input: CoarseInput::NativeLinear(&sample),
        };
        for (pixel_um, pure_far) in [(4.5, false), (0.8, true)] {
            let settings = DiffusionFilterSettings {
                spatial_scale: if pure_far { 4.0 } else { 1.0 },
                ..cinebloom()
            };
            let plan = DiffusionPlan::for_window(DiffusionSpec {
                settings,
                pixel_um,
                full_dims: dims,
                out_rect: [0, 0, 32, 24],
                budget: DiffusionBudget::PREVIEW,
                mode: DiffusionMode::MultiscalePreview {
                    native_dims: dims,
                    native_pixel_um: pixel_um,
                    stride: 1,
                },
            });
            assert!(plan.is_multiscale());
            assert_eq!(plan.local_pad_px() == 0, pure_far);
            let cancelled = AtomicBool::new(false);
            let mut ticks = 0;
            assert!(matches!(
                plan.execute_windowed(&source, None, None, &cancelled, &mut || ticks += 1),
                Err(DiffusionError::InvalidPlan)
            ));
            assert_eq!(ticks, 0);
            let wrong = DiffusionPlan::for_in_place(
                settings,
                pixel_um,
                dims,
                dims,
                BoundaryReflect::ALL,
                DiffusionBudget::EXPORT_TILE,
            );
            assert!(matches!(
                wrong.execute_windowed(&source, Some(ctx()), None, &cancelled, &mut || {}),
                Err(DiffusionError::InvalidPlan)
            ));

            let result = plan.execute_windowed(&source, Some(ctx()), None, &cancelled, &mut || {
                ticks += 1;
                if ticks == plan.steps() {
                    cancelled.store(true, Ordering::Relaxed);
                }
            });
            assert!(matches!(result, Err(DiffusionError::Cancelled)));
            assert_eq!(ticks, plan.steps());
            cancelled.store(false, Ordering::Relaxed);
            let signed = plan
                .execute_windowed(&source, Some(ctx()), None, &cancelled, &mut || {})
                .unwrap();
            assert!(signed.iter().all(|p| {
                p.iter()
                    .zip(pixels[0])
                    .all(|(actual, expected)| (actual - expected).abs() < 1e-5)
            }));
        }
    }

    #[test]
    fn coarse_boxes_average_finite_extremes_and_replace_only_non_finite_samples() {
        let cancelled = AtomicBool::new(false);
        let signed = downsample_reflect_box(
            [319, 321],
            [80, 81],
            &|_, y| {
                [
                    f64::MAX,
                    -f64::MAX,
                    if y.is_multiple_of(2) { f64::NAN } else { 1.0 },
                ]
            },
            &cancelled,
        )
        .unwrap();
        assert!(signed.iter().all(|&p| p == [f64::MAX, -f64::MAX, 0.5]));
        let invalid = downsample_reflect_box(
            [513, 513],
            [129, 129],
            &|_, _| [f64::NEG_INFINITY, f64::INFINITY, f64::NAN],
            &cancelled,
        )
        .unwrap();
        assert!(invalid.iter().all(|&p| p == [0.0; 3]));
        assert_eq!(coarse_coord(106, 3, 319, 4), 318.5 / 4.0 - 0.5);
    }

    #[test]
    fn odd_preview_corners_and_partial_stride_bins_track_an_exact_f64_reference() {
        let cancelled = AtomicBool::new(false);
        for (dims, stride) in [([319, 321], 1), ([513, 513], 1), ([799, 793], 3)] {
            let [w, h] = dims;
            let grid_dims = dims.map(|d: u32| d.div_ceil(stride));
            let mut pixels = vec![[0.18, -0.22, 0.3]; (w * h) as usize];
            for (x, y) in [(0, 0), (w - 1, h - 1), (w - 3, h - 7)] {
                pixels[(y * w + x) as usize] = [0.95, -0.7, 0.6];
            }
            let source = GridSource {
                pixels: &pixels,
                dims,
                stride,
            };
            let native_pixel_um = 4.5;
            let pixel_um = native_pixel_um * f64::from(stride);
            let settings = cinebloom();
            let [gw, gh] = grid_dims;
            let cache = DiffusionCache::default();
            let sample = |x, y| pixels[(y * w + x) as usize];
            let mut exact = vec![[0.0; 3]; (gw * gh) as usize];
            source
                .fill_rect([0, 0, gw, gh], &mut exact, &cancelled)
                .unwrap();
            DiffusionPlan::for_in_place(
                settings,
                pixel_um,
                grid_dims,
                grid_dims,
                BoundaryReflect::ALL,
                DiffusionBudget::full_frame(super::super::PrecisionPolicy::ExactF64),
            )
            .execute_in_place(&mut exact, &cancelled, &mut || {})
            .unwrap();
            for [x, y, ww, hh] in [[0, 0, 16, 16], [gw - 16, gh - 16, 16, 16]] {
                let run = |rect| {
                    let plan = DiffusionPlan::for_window(DiffusionSpec {
                        settings,
                        pixel_um,
                        full_dims: grid_dims,
                        out_rect: rect,
                        mode: DiffusionMode::MultiscalePreview {
                            native_dims: dims,
                            native_pixel_um,
                            stride,
                        },
                        budget: DiffusionBudget::PREVIEW,
                    });
                    assert!(plan.is_multiscale(), "{dims:?}, stride {stride}");
                    plan.execute_windowed(
                        &source,
                        Some(FarFieldContext {
                            cache: &cache,
                            source_id: test_source_id(dims),
                            coarse_input: CoarseInput::NativeLinear(&sample),
                        }),
                        None,
                        &cancelled,
                        &mut || {},
                    )
                    .unwrap()
                };
                let joined = run([x, y, ww, hh]);
                let split = run([x + ww / 2, y, ww / 2, hh]);
                for dy in 0..hh {
                    for dx in 0..ww {
                        let actual = joined[(dy * ww + dx) as usize];
                        let reference = exact[((y + dy) * gw + x + dx) as usize];
                        assert!(
                            actual
                                .iter()
                                .zip(reference)
                                .all(|(a, r)| (a - r).abs() < 0.025)
                        );
                        if dx >= ww / 2 {
                            let tile = split[(dy * (ww / 2) + dx - ww / 2) as usize];
                            assert!(actual.iter().zip(tile).all(|(a, b)| (a - b).abs() < 2e-5));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn multiscale_conserves_dc_energy_across_families_and_strides() {
        let dims = [1024_u32, 768];
        let native_pixel_um = 4.5;
        let uniform = [0.42, 0.27, 0.81];
        let src = vec![uniform; (dims[0] * dims[1]) as usize];
        let cancelled = AtomicBool::new(false);
        let cache = DiffusionCache::default();
        let sample_native = |x: u32, y: u32| src[(y * dims[0] + x) as usize];

        for family in DiffusionFilterFamily::ALL {
            let settings = DiffusionFilterSettings {
                enabled: true,
                family,
                strength: 0.75,
                spatial_scale: 1.0,
                halo_warmth: 0.35,
            };
            for stride in [1_u32, 2] {
                let split = MultiscaleSplit::plan(settings, native_pixel_um, dims, stride)
                    .expect("4.5um on 512x384 triggers multiscale");
                assert!(split.near_radius_px <= NEAR_RADIUS_LIMIT_PX);
                let gdims = [dims[0].div_ceil(stride), dims[1].div_ceil(stride)];
                let source = GridSource {
                    pixels: &src,
                    dims,
                    stride,
                };
                let ctx = FarFieldContext {
                    cache: &cache,
                    source_id: test_source_id(dims),
                    coarse_input: CoarseInput::NativeLinear(&sample_native),
                };
                let mut ticks = 0_u64;
                let out = execute_multiscale_windowed(
                    [0, 0, 96, 80],
                    settings,
                    native_pixel_um * f64::from(stride),
                    gdims,
                    split,
                    &source,
                    &ctx,
                    [
                        split.cold_peak_bytes(0),
                        split.near_peak_bytes([96, 80], gdims, 0),
                    ],
                    &cancelled,
                    &mut || ticks += 1,
                )
                .unwrap();
                assert_eq!(ticks, split.progress_steps(80));
                let max_err = out
                    .iter()
                    .flat_map(|p| p.iter().zip(uniform).map(|(a, b)| (a - b).abs()))
                    .fold(0.0_f64, f64::max);
                assert!(
                    max_err < 1e-5,
                    "{family:?} stride={stride}: DC drift {max_err:e}"
                );
            }
        }
    }

    #[test]
    fn multiscale_tiles_are_seamless_and_track_exact_fft_closely() {
        let dims @ [w, h] = [512_u32, 384];
        let native_pixel_um = 4.5;
        let cancelled = AtomicBool::new(false);
        let mut src = vec![[0.0; 3]; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let step = if x > w / 2 { 0.45 } else { 0.08 };
                let grad = 0.05 * (y as f64 / h as f64);
                src[(y * w + x) as usize] = [step + grad, step * 0.9 + grad, step * 0.8 + grad];
            }
        }
        // Add HDR specular highlights in interior and near border.
        for (px, py) in [(120, 140), (350, 220), (16, 20)] {
            for dy in 0..4 {
                for dx in 0..4 {
                    src[((py + dy) * w + (px + dx)) as usize] = [8.0, 6.5, 5.0];
                }
            }
        }

        let cache = DiffusionCache::default();
        let sample_native = |x: u32, y: u32| src[(y * w + x) as usize];
        let source = GridSource {
            pixels: &src,
            dims,
            stride: 1,
        };

        for family in DiffusionFilterFamily::ALL {
            let settings = DiffusionFilterSettings {
                enabled: true,
                family,
                strength: 0.75,
                spatial_scale: 1.0,
                halo_warmth: 0.3,
            };
            let ctx = FarFieldContext {
                cache: &cache,
                source_id: test_source_id(dims),
                coarse_input: CoarseInput::NativeLinear(&sample_native),
            };
            let full_plan = DiffusionPlan::for_window(DiffusionSpec {
                settings,
                pixel_um: native_pixel_um,
                full_dims: dims,
                out_rect: [0, 0, w, h],
                mode: DiffusionMode::MultiscalePreview {
                    native_dims: dims,
                    native_pixel_um,
                    stride: 1,
                },
                budget: DiffusionBudget::PREVIEW,
            });
            let mut full_ticks = 0_u64;
            let multi_full = full_plan
                .execute_windowed(&source, Some(ctx), None, &cancelled, &mut || {
                    full_ticks += 1;
                })
                .unwrap();
            assert_eq!(full_ticks, full_plan.steps());

            // Verify zero seam between tiled windows and full-frame multiscale output.
            for rect in [
                [0, 0, 128, 128],
                [128, 0, 128, 128],
                [200, 150, 140, 120],
                [384, 256, 128, 128],
            ] {
                let ctx = FarFieldContext {
                    cache: &cache,
                    source_id: test_source_id(dims),
                    coarse_input: CoarseInput::NativeLinear(&sample_native),
                };
                let tile_plan = DiffusionPlan::for_window(DiffusionSpec {
                    settings,
                    pixel_um: native_pixel_um,
                    full_dims: dims,
                    out_rect: rect,
                    mode: DiffusionMode::MultiscalePreview {
                        native_dims: dims,
                        native_pixel_um,
                        stride: 1,
                    },
                    budget: DiffusionBudget::PREVIEW,
                });
                let mut tile_ticks = 0_u64;
                let tile = tile_plan
                    .execute_windowed(&source, Some(ctx), None, &cancelled, &mut || {
                        tile_ticks += 1;
                    })
                    .unwrap();
                assert_eq!(tile_ticks, tile_plan.steps());
                let [ox, oy, ow, oh] = rect;
                let mut seam_err = 0.0_f64;
                for dy in 0..oh {
                    for dx in 0..ow {
                        let a = tile[(dy * ow + dx) as usize];
                        let b = multi_full[((oy + dy) * w + (ox + dx)) as usize];
                        for c in 0..3 {
                            seam_err = seam_err.max((a[c] - b[c]).abs());
                        }
                    }
                }
                assert!(
                    seam_err < 2e-5,
                    "{family:?} tile {rect:?} seam_err={seam_err:e}"
                );
            }

            // Compare multiscale preview against ExactF64 ground truth (RMS linear error).
            let mut exact = src.clone();
            DiffusionPlan::for_in_place(
                settings,
                native_pixel_um,
                dims,
                dims,
                BoundaryReflect::ALL,
                DiffusionBudget::EXPORT_TILE,
            )
            .execute_in_place(&mut exact, &cancelled, &mut || {})
            .unwrap();
            let mut sq_err = 0.0_f64;
            let mut count = 0.0_f64;
            for (m, e) in multi_full.iter().zip(&exact) {
                for c in 0..3 {
                    let d = m[c] - e[c];
                    sq_err += d * d;
                    count += 1.0;
                }
            }
            let rms = (sq_err / count).sqrt();
            assert!(rms < 5e-3, "{family:?} multiscale vs exact RMS={rms:e}");
        }
    }

    #[test]
    fn multiscale_cache_reuses_far_field_across_pan_zoom_strength_and_base_across_family() {
        let dims @ [w, h] = [512_u32, 384];
        let native_pixel_um = 4.5;
        let src = vec![[0.2, 0.3, 0.4]; (w * h) as usize];
        let cancelled = AtomicBool::new(false);
        let cache = DiffusionCache::default();
        let native_samples = AtomicUsize::new(0);
        let sample_native = |x: u32, y: u32| {
            native_samples.fetch_add(1, Ordering::Relaxed);
            src[(y * w + x) as usize]
        };

        let run = |settings: DiffusionFilterSettings, stride: u32, rect: [u32; 4]| {
            let gdims = [w.div_ceil(stride), h.div_ceil(stride)];
            let source = GridSource {
                pixels: &src,
                dims,
                stride,
            };
            let ctx = FarFieldContext {
                cache: &cache,
                source_id: test_source_id(dims),
                coarse_input: CoarseInput::NativeLinear(&sample_native),
            };
            DiffusionPlan::for_window(DiffusionSpec {
                settings,
                pixel_um: native_pixel_um * f64::from(stride),
                full_dims: gdims,
                out_rect: rect,
                mode: DiffusionMode::MultiscalePreview {
                    native_dims: dims,
                    native_pixel_um,
                    stride,
                },
                budget: DiffusionBudget::PREVIEW,
            })
            .execute_windowed(&source, Some(ctx), None, &cancelled, &mut || {})
            .unwrap()
        };

        let base = DiffusionFilterSettings {
            enabled: true,
            family: DiffusionFilterFamily::CineBloom,
            strength: 0.5,
            spatial_scale: 1.0,
            halo_warmth: 0.2,
        };
        // 1. Cold start scans native frame once to build BasePyramid.
        run(base, 1, [0, 0, 64, 64]);
        let cold_samples = native_samples.swap(0, Ordering::Relaxed);
        assert!(cold_samples > 0);

        // 2. Pan, zoom (stride=2), and strength change all hit both caches (0 native scans).
        run(base, 1, [120, 90, 64, 64]);
        run(base, 2, [10, 10, 64, 64]);
        run(
            DiffusionFilterSettings {
                strength: 1.5,
                ..base
            },
            1,
            [60, 40, 64, 64],
        );
        assert_eq!(native_samples.load(Ordering::Relaxed), 0);

        // 3. Changing family / spatial_scale / halo_warmth still reuses BasePyramid (0 native scans)!
        run(
            DiffusionFilterSettings {
                family: DiffusionFilterFamily::BlackProMist,
                spatial_scale: 1.3,
                halo_warmth: -0.4,
                ..base
            },
            1,
            [30, 30, 64, 64],
        );
        assert_eq!(native_samples.load(Ordering::Relaxed), 0);
    }
}
