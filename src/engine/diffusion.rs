//! Optical diffusion filters (Glimmerglass, Black Pro-Mist, Pro-Mist, CineBloom),
//! following Python spektrafilm 3bb2c2d's exact multi-scale radial exponential PSF
//! convolved via SIMD 2D real-to-complex FFT (`realfft` + `rustfft`).

mod fft;
mod multiscale;
mod ols;

#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct OlsCounters {
    pub input_ffts: usize,
    pub psf_ffts: usize,
    pub inv_ffts: usize,
    pub f32_inv_ffts: usize,
}

#[cfg(test)]
#[derive(Clone, Debug, Default)]
pub(super) struct OlsTrace {
    pub input_keys: std::collections::BTreeMap<(isize, isize, u8, bool), usize>,
    pub psf_keys: std::collections::BTreeMap<(usize, usize, u8, bool), usize>,
    pub inv_keys: std::collections::BTreeMap<(usize, usize, u8, bool), usize>,
}

#[cfg(test)]
struct OlsSummary {
    total: OlsCounters,
    unique: OlsCounters,
}

#[cfg(test)]
impl OlsTrace {
    fn summary(&self) -> OlsSummary {
        let f32_outputs = self.inv_keys.iter().filter(|(key, _)| key.3);
        OlsSummary {
            total: OlsCounters {
                input_ffts: self.input_keys.values().sum(),
                psf_ffts: self.psf_keys.values().sum(),
                inv_ffts: self.inv_keys.values().sum(),
                f32_inv_ffts: f32_outputs.clone().map(|(_, count)| count).sum(),
            },
            unique: OlsCounters {
                input_ffts: self.input_keys.len(),
                psf_ffts: self.psf_keys.len(),
                inv_ffts: self.inv_keys.len(),
                f32_inv_ffts: f32_outputs.count(),
            },
        }
    }
}

#[cfg(test)]
thread_local! {
    pub(super) static OLS_COUNTERS: std::cell::Cell<OlsCounters> = const {
        std::cell::Cell::new(OlsCounters {
            input_ffts: 0,
            psf_ffts: 0,
            inv_ffts: 0,
            f32_inv_ffts: 0,
        })
    };
    pub(super) static OLS_TRACE: std::cell::RefCell<Option<OlsTrace>> = const {
        std::cell::RefCell::new(None)
    };
}

#[cfg(test)]
pub(super) fn reset_ols_counters() {
    OLS_COUNTERS.set(OlsCounters::default());
}

#[cfg(test)]
pub(super) fn ols_counters() -> OlsCounters {
    OLS_COUNTERS.get()
}

#[cfg(test)]
pub(super) fn with_ols_trace<R>(f: impl FnOnce() -> R) -> (R, OlsCounters, OlsTrace) {
    reset_ols_counters();
    OLS_TRACE.with(|cell| *cell.borrow_mut() = Some(OlsTrace::default()));
    let result = f();
    let trace = OLS_TRACE
        .with(|cell| cell.borrow_mut().take())
        .unwrap_or_default();
    let counters = ols_counters();
    assert_eq!(counters, trace.summary().total);
    (result, counters, trace)
}

#[cfg(test)]
pub(super) fn record_ols_input_fft(ix_b: isize, iy_b: isize, c: usize, is_f32: bool) {
    let mut cur = OLS_COUNTERS.get();
    cur.input_ffts += 1;
    OLS_COUNTERS.set(cur);
    OLS_TRACE.with(|cell| {
        if let Some(trace) = cell.borrow_mut().as_mut() {
            *trace
                .input_keys
                .entry((ix_b, iy_b, c as u8, is_f32))
                .or_insert(0) += 1;
        }
    });
}

#[cfg(test)]
pub(super) fn record_ols_psf_fft(p: usize, q: usize, c: usize, is_f32: bool) {
    let mut cur = OLS_COUNTERS.get();
    cur.psf_ffts += 1;
    OLS_COUNTERS.set(cur);
    OLS_TRACE.with(|cell| {
        if let Some(trace) = cell.borrow_mut().as_mut() {
            *trace.psf_keys.entry((p, q, c as u8, is_f32)).or_insert(0) += 1;
        }
    });
}

#[cfg(test)]
pub(super) fn record_ols_inv_fft(bx: usize, by: usize, c: usize, is_f32: bool) {
    let mut cur = OLS_COUNTERS.get();
    cur.inv_ffts += 1;
    cur.f32_inv_ffts += usize::from(is_f32);
    OLS_COUNTERS.set(cur);
    OLS_TRACE.with(|cell| {
        if let Some(trace) = cell.borrow_mut().as_mut() {
            *trace.inv_keys.entry((bx, by, c as u8, is_f32)).or_insert(0) += 1;
        }
    });
}

use rayon::prelude::*;
use std::{
    array,
    f64::consts::PI,
    io,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use super::{
    Channels, CropRect, DiffusionFilterFamily, DiffusionFilterSettings, SpatialOrigin,
    check_cancelled,
};
use fft::{
    Complex, FftPlan2d, FftScalar, StripGeometry, StripWriteback, f32_channel_scales,
    f32_safe_scale, next_smooth_2357, next_smooth_even,
};
pub(super) use multiscale::{
    CoarseInput, DiffusionCache, DiffusionSourceId, DiffusionStageKey, FarFieldContext, L1_FACTOR,
};

pub(super) const STRIP_ROWS: usize = 128;
pub(super) const DIRECT_FFT_BUDGET_BYTES: u64 = 160 * 1024 * 1024;
pub(super) const PREVIEW_DIRECT_FFT_BUDGET_BYTES: u64 = 256 * 1024 * 1024;

pub(super) const SAMPLE_BLOCK_SIDE: u32 = ols::DEFAULT_OLS_BLOCK as u32;
pub(super) const MAX_CACHED_SAMPLE_BLOCKS: usize = 9;
pub(super) const OLS_TILE_SIDE: u32 = (ols::MAX_ACC_W * ols::DEFAULT_OLS_BLOCK) as u32;
pub(super) const OLS_TILE_HEIGHT: u32 = (ols::MAX_ACC_H * ols::DEFAULT_OLS_BLOCK) as u32;

const LOG2_STRENGTH_BREAKS: [f64; 5] = [-3.0, -2.0, -1.0, 0.0, 1.0];
const STRENGTH_FRACTIONS: [f64; 5] = [0.10, 0.20, 0.35, 0.55, 0.75];
const HALO_WARMTH_AXIS: Channels = [1.30, 0.15, -1.45];

/// Execution precision for FFT convolution. PSF evaluation and 2D normalization always
/// run in `f64` so DC energy conservation holds to `< 1e-12`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PrecisionPolicy {
    /// Preview precision: SIMD `f32` FFT with per-channel power-of-two HDR scaling.
    PreviewF32,
    /// Export & reference precision: SIMD `f64` FFT matching reference tests to `< 1e-12`.
    ExactF64,
}

impl PrecisionPolicy {
    #[inline]
    pub(super) const fn is_f32(self) -> bool {
        matches!(self, Self::PreviewF32)
    }
}

/// Diffusion execution mode across the Spatial Render Pipeline seam.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum DiffusionMode {
    Exact,
    MultiscalePreview {
        native_dims: [u32; 2],
        native_pixel_um: f64,
        stride: u32,
    },
}

/// Working-memory budget and precision policy for a diffusion pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct DiffusionBudget {
    pub scratch_bytes: u64,
    pub precision: PrecisionPolicy,
}

impl DiffusionBudget {
    pub(super) const EXPORT_TILE: Self = Self {
        scratch_bytes: DIRECT_FFT_BUDGET_BYTES,
        precision: PrecisionPolicy::ExactF64,
    };

    pub(super) const PREVIEW: Self = Self {
        scratch_bytes: PREVIEW_DIRECT_FFT_BUDGET_BYTES,
        precision: PrecisionPolicy::PreviewF32,
    };

    pub(super) const fn full_frame(precision: PrecisionPolicy) -> Self {
        Self {
            scratch_bytes: u64::MAX,
            precision,
        }
    }
}

/// Static specification of a diffusion operation.
#[derive(Clone, Copy, Debug)]
pub(super) struct DiffusionSpec {
    pub settings: DiffusionFilterSettings,
    pub pixel_um: f64,
    pub full_dims: [u32; 2],
    pub out_rect: [u32; 4],
    pub mode: DiffusionMode,
    pub budget: DiffusionBudget,
}

#[derive(Debug)]
pub(super) enum DiffusionError {
    Cancelled,
    F32Range,
    /// No candidate fits this window's static admission limit.
    WindowTooLarge,
    /// A shared quota reservation failed; a smaller output window may not help.
    OutOfBudget,
    InvalidPlan,
    RenderFailed,
    SourceIo(io::Error),
}

impl From<()> for DiffusionError {
    fn from((): ()) -> Self {
        Self::Cancelled
    }
}

impl DiffusionError {
    pub(super) fn missing_result(cancelled: &AtomicBool) -> Self {
        if cancelled.load(Ordering::Relaxed) {
            Self::Cancelled
        } else {
            Self::RenderFailed
        }
    }
}

/// Internal seam for on-demand linear RGB input samples.
pub(super) trait DiffusionSource: Sync {
    /// Fill `dst` (row-major, length `rect[2] * rect[3]`) with linear RGB pixels for
    /// `rect = [x, y, w, h]` inside `0..full_dims`.
    fn fill_rect(
        &self,
        rect: [u32; 4],
        dst: &mut [Channels],
        cancelled: &AtomicBool,
    ) -> Result<(), DiffusionError>;

    /// Optical diffusion preserves signed finite exposure; invalid samples are treated as zero.
    fn fill_finite_rect(
        &self,
        rect: [u32; 4],
        dst: &mut [Channels],
        cancelled: &AtomicBool,
    ) -> Result<(), DiffusionError> {
        self.fill_rect(rect, dst, cancelled)?;
        sanitize_exposure(dst, cancelled)
    }

    /// `true` when sampling is expensive (e.g., on-demand film spatial development or
    /// disk scratch reads) and benefits from internal block caching during OLS.
    fn is_expensive(&self) -> bool {
        false
    }

    /// Maximum adjacent horizontal blocks to coalesce on a cache miss when `is_expensive()`.
    fn max_coalesce_blocks(&self) -> u32 {
        1
    }
}

fn finite_exposure(v: f64) -> f64 {
    if v.is_finite() { v } else { 0.0 }
}

fn sanitize_exposure(
    pixels: &mut [Channels],
    cancelled: &AtomicBool,
) -> Result<(), DiffusionError> {
    for chunk in pixels.chunks_mut(4096) {
        check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
        for pixel in chunk {
            *pixel = pixel.map(finite_exposure);
        }
    }
    Ok(())
}

struct SampleBlockEntry {
    bx: u32,
    by: u32,
    stride: u32,
    samples: Arc<Vec<Channels>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OlsKernelKey {
    family: DiffusionFilterFamily,
    spatial_scale: u64,
    halo_warmth: u64,
    pixel_um: u64,
    full_dims: [u32; 2],
    is_f32: bool,
}

impl OlsKernelKey {
    fn new(
        settings: DiffusionFilterSettings,
        pixel_um: f64,
        full_dims: [u32; 2],
        is_f32: bool,
    ) -> Self {
        Self {
            family: settings.family,
            spatial_scale: (settings.spatial_scale + 0.0).to_bits(),
            halo_warmth: (settings.halo_warmth + 0.0).to_bits(),
            pixel_um: (pixel_um + 0.0).to_bits(),
            full_dims,
            is_f32,
        }
    }
}

enum OlsOctantData {
    F32(Arc<Vec<f32>>),
    F64(Arc<Vec<f64>>),
}

trait OlsOctantScalar: FftScalar {
    fn wrap_octant(octant: Arc<Vec<Self>>) -> OlsOctantData;
    fn unwrap_octant(data: &OlsOctantData) -> Option<Arc<Vec<Self>>>;
}

impl OlsOctantScalar for f32 {
    fn wrap_octant(octant: Arc<Vec<Self>>) -> OlsOctantData {
        OlsOctantData::F32(octant)
    }

    fn unwrap_octant(data: &OlsOctantData) -> Option<Arc<Vec<Self>>> {
        match data {
            OlsOctantData::F32(octant) => Some(Arc::clone(octant)),
            OlsOctantData::F64(_) => None,
        }
    }
}

impl OlsOctantScalar for f64 {
    fn wrap_octant(octant: Arc<Vec<Self>>) -> OlsOctantData {
        OlsOctantData::F64(octant)
    }

    fn unwrap_octant(data: &OlsOctantData) -> Option<Arc<Vec<Self>>> {
        match data {
            OlsOctantData::F64(octant) => Some(Arc::clone(octant)),
            OlsOctantData::F32(_) => None,
        }
    }
}

struct OlsKernelEntry {
    key: OlsKernelKey,
    inv_norm: [f64; 3],
    shared_octant: Option<OlsOctantData>,
}

/// Bounded LRU cache of `SAMPLE_BLOCK_SIDE × SAMPLE_BLOCK_SIDE` tiles hidden behind
/// the `engine::diffusion` seam for expensive `DiffusionSource` implementations,
/// together with reusable per-filter OLS PSF normalization and shared octant data.
#[derive(Default)]
pub(super) struct InternalBlockCache {
    entries: Vec<SampleBlockEntry>,
    ols_kernel: Option<OlsKernelEntry>,
}

pub(super) struct BlockWindow {
    bx0: u32,
    by0: u32,
    bx_span: usize,
    blocks: Vec<(u32, Arc<Vec<Channels>>)>,
}

impl BlockWindow {
    #[inline]
    pub(super) fn sample(&self, sx: u32, sy: u32) -> Channels {
        let bx = (sx / SAMPLE_BLOCK_SIDE - self.bx0) as usize;
        let by = (sy / SAMPLE_BLOCK_SIDE - self.by0) as usize;
        let lx = (sx % SAMPLE_BLOCK_SIDE) as usize;
        let ly = (sy % SAMPLE_BLOCK_SIDE) as usize;
        let (stride, ref data) = self.blocks[by * self.bx_span + bx];
        data[ly * stride as usize + lx]
    }
}

struct CachedOlsKernel<T> {
    inv_norm: [f64; 3],
    shared_octant: Option<Arc<Vec<T>>>,
}

impl InternalBlockCache {
    pub(super) fn clear(&mut self) {
        self.entries.clear();
        self.ols_kernel = None;
    }

    pub(super) fn clear_ols_kernel(&mut self) {
        self.ols_kernel = None;
    }

    fn get_or_build_ols_kernel<T: OlsOctantScalar>(
        &mut self,
        key: OlsKernelKey,
        kernel: &DiffusionKernel,
        cancelled: &AtomicBool,
    ) -> Option<CachedOlsKernel<T>> {
        if let Some(entry) = &self.ols_kernel
            && entry.key == key
        {
            let shared_octant = entry.shared_octant.as_ref().and_then(T::unwrap_octant);
            return Some(CachedOlsKernel {
                inv_norm: entry.inv_norm,
                shared_octant,
            });
        }
        // Release any stale cached octant before allocating a new one.
        self.ols_kernel = None;
        let inv_norm = if kernel.shared_channels {
            [kernel.normalization::<1>(cancelled)?[0]; 3]
        } else {
            kernel.normalization::<3>(cancelled)?
        };
        let shared_octant = if kernel.shared_channels {
            kernel
                .octant_channel_budgeted::<T>(0, inv_norm[0], 1, cancelled)?
                .map(Arc::new)
        } else {
            None
        };
        self.ols_kernel = Some(OlsKernelEntry {
            key,
            inv_norm,
            shared_octant: shared_octant
                .as_ref()
                .map(|oct| T::wrap_octant(Arc::clone(oct))),
        });
        Some(CachedOlsKernel {
            inv_norm,
            shared_octant,
        })
    }

    fn contains(&self, bx: u32, by: u32) -> bool {
        self.entries
            .iter()
            .any(|entry| entry.bx == bx && entry.by == by)
    }

    fn get_promote(&mut self, bx: u32, by: u32) -> Option<(u32, Arc<Vec<Channels>>)> {
        let pos = self
            .entries
            .iter()
            .position(|entry| entry.bx == bx && entry.by == by)?;
        let entry = self.entries.remove(pos);
        let out = (entry.stride, Arc::clone(&entry.samples));
        self.entries.push(entry);
        Some(out)
    }

    pub(super) fn prepare_window<S: DiffusionSource>(
        &mut self,
        [wx, wy, ww, wh]: [u32; 4],
        [fw, fh]: [u32; 2],
        source: &S,
        cancelled: &AtomicBool,
    ) -> Result<BlockWindow, DiffusionError> {
        check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
        let bx0 = wx / SAMPLE_BLOCK_SIDE;
        let bx1 = (wx + ww - 1) / SAMPLE_BLOCK_SIDE;
        let by0 = wy / SAMPLE_BLOCK_SIDE;
        let by1 = (wy + wh - 1) / SAMPLE_BLOCK_SIDE;
        let bx_span = (bx1 - bx0 + 1) as usize;
        let by_span = (by1 - by0 + 1) as usize;
        let window_blocks = bx_span * by_span;
        let mut blocks = Vec::with_capacity(window_blocks);

        // Make room for the full window before allocating misses so peak live samples obey the budget.
        let outside = |entry: &SampleBlockEntry| {
            !(bx0..=bx1).contains(&entry.bx) || !(by0..=by1).contains(&entry.by)
        };
        let mut excess = self
            .entries
            .iter()
            .filter(|entry| outside(entry))
            .count()
            .saturating_sub(MAX_CACHED_SAMPLE_BLOCKS.saturating_sub(window_blocks));
        if excess > 0 {
            self.entries.retain(|entry| {
                if excess > 0 && outside(entry) {
                    excess -= 1;
                    false
                } else {
                    true
                }
            });
        }

        let total_cols = fw.div_ceil(SAMPLE_BLOCK_SIDE);
        let max_span = source.max_coalesce_blocks().max(1);

        for by in by0..=by1 {
            for bx in bx0..=bx1 {
                if let Some(found) = self.get_promote(bx, by) {
                    blocks.push(found);
                } else {
                    let mut bx_end = bx + 1;
                    while bx_end < total_cols
                        && bx_end <= bx1
                        && bx_end - bx < max_span
                        && !self.contains(bx_end, by)
                    {
                        bx_end += 1;
                    }
                    let x0 = bx * SAMPLE_BLOCK_SIDE;
                    let x1 = bx_end.saturating_mul(SAMPLE_BLOCK_SIDE).min(fw);
                    let y0 = by * SAMPLE_BLOCK_SIDE;
                    let bh = (fh - y0).min(SAMPLE_BLOCK_SIDE);
                    let strip_w = x1 - x0;
                    let mut strip_raw = vec![[0.0; 3]; strip_w as usize * bh as usize];
                    source.fill_finite_rect([x0, y0, strip_w, bh], &mut strip_raw, cancelled)?;

                    if bx_end - bx == 1 {
                        self.entries.push(SampleBlockEntry {
                            bx,
                            by,
                            stride: strip_w,
                            samples: Arc::new(strip_raw),
                        });
                    } else {
                        for cur_bx in bx..bx_end {
                            let sub_x0 = (cur_bx - bx) * SAMPLE_BLOCK_SIDE;
                            let sub_w = (x1 - cur_bx * SAMPLE_BLOCK_SIDE).min(SAMPLE_BLOCK_SIDE);
                            let mut block_vec = Vec::with_capacity(sub_w as usize * bh as usize);
                            for row in 0..bh as usize {
                                let start = row * strip_w as usize + sub_x0 as usize;
                                block_vec
                                    .extend_from_slice(&strip_raw[start..start + sub_w as usize]);
                            }
                            self.entries.push(SampleBlockEntry {
                                bx: cur_bx,
                                by,
                                stride: sub_w,
                                samples: Arc::new(block_vec),
                            });
                        }
                    }
                    let found = self
                        .get_promote(bx, by)
                        .expect("filled block must exist in cache");
                    blocks.push(found);
                }
            }
        }
        if self.entries.len() > MAX_CACHED_SAMPLE_BLOCKS {
            let drop_count = self.entries.len() - MAX_CACHED_SAMPLE_BLOCKS;
            self.entries.drain(0..drop_count);
        }
        Ok(BlockWindow {
            bx0,
            by0,
            bx_span,
            blocks,
        })
    }
}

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

pub(super) struct DiffusionKernel {
    pub(super) p_s: f64,
    pub(super) radius: usize,
    pub(super) shared_channels: bool,
    pub(super) term_mask: u16,
    /// Per-channel list of `(weight_over_2pi_l2, inv_lambda_px)` radial exponential terms.
    terms: [[(f64, f64); 9]; 3],
}

impl DiffusionKernel {
    const ALL_TERMS_MASK: u16 = 0x1FF;

    pub(super) fn term_lambdas_px(
        settings: DiffusionFilterSettings,
        pixel_um: f64,
    ) -> Option<[f64; 9]> {
        if !settings.is_active() || !pixel_um.is_finite() || pixel_um <= 0.0 {
            return None;
        }
        let shape = family_shape(settings.family);
        let scale = settings.spatial_scale.max(1e-6) / pixel_um;
        let (core_l, _) = expand_group::<2>(shape.core_lambda_um, shape.core_spread, None);
        let (halo_l, _) = expand_group::<3>(shape.halo_lambda_um, shape.halo_spread, None);
        let (bloom_l, _) = expand_group::<4>(
            shape.bloom_lambda_um,
            shape.bloom_spread,
            Some(shape.bloom_alpha),
        );
        Some([
            (core_l[0] * scale).max(1e-6),
            (core_l[1] * scale).max(1e-6),
            (halo_l[0] * scale).max(1e-6),
            (halo_l[1] * scale).max(1e-6),
            (halo_l[2] * scale).max(1e-6),
            (bloom_l[0] * scale).max(1e-6),
            (bloom_l[1] * scale).max(1e-6),
            (bloom_l[2] * scale).max(1e-6),
            (bloom_l[3] * scale).max(1e-6),
        ])
    }

    fn new(settings: DiffusionFilterSettings, pixel_um: f64, full_dims: [u32; 2]) -> Option<Self> {
        let radius = radius_px(settings, pixel_um, full_dims) as usize;
        if radius == 0 {
            return None;
        }
        Self::new_subset(settings, pixel_um, radius, Self::ALL_TERMS_MASK)
    }

    pub(super) fn new_subset(
        settings: DiffusionFilterSettings,
        pixel_um: f64,
        radius: usize,
        term_mask: u16,
    ) -> Option<Self> {
        let mask = term_mask & Self::ALL_TERMS_MASK;
        if radius == 0 || mask == 0 {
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
        // Only halo terms (bits 2..=4) differ across channels when eff_warmth != 0.
        let has_halo = (mask & 0b0000_11100) != 0;
        let shared_channels = eff_warmth == 0.0 || !has_halo;

        let make_term = |bit: usize, w: f64, lambda_um: f64| {
            let l_px = (lambda_um * scale).max(1e-6);
            let active_w = if (mask & (1_u16 << bit)) != 0 { w } else { 0.0 };
            (active_w / (2.0 * PI * l_px * l_px), 1.0 / l_px)
        };
        let terms = array::from_fn(|c| {
            [
                make_term(0, shape.w_core * core_w[0], core_l[0]),
                make_term(1, shape.w_core * core_w[1], core_l[1]),
                make_term(2, shape.w_halo * halo_ch[c][0], halo_l[0]),
                make_term(3, shape.w_halo * halo_ch[c][1], halo_l[1]),
                make_term(4, shape.w_halo * halo_ch[c][2], halo_l[2]),
                make_term(5, shape.w_bloom * bloom_w[0], bloom_l[0]),
                make_term(6, shape.w_bloom * bloom_w[1], bloom_l[1]),
                make_term(7, shape.w_bloom * bloom_w[2], bloom_l[2]),
                make_term(8, shape.w_bloom * bloom_w[3], bloom_l[3]),
            ]
        });
        Some(Self {
            p_s,
            radius,
            shared_channels,
            term_mask: mask,
            terms,
        })
    }

    #[inline]
    fn eval_unnormalized(&self, dx: usize, dy: usize, c: usize) -> f64 {
        let dist = ((dx * dx + dy * dy) as f64).sqrt();
        let mut value = 0.0;
        for &(weight, inv_l) in &self.terms[c] {
            if weight != 0.0 {
                value += weight * (-dist * inv_l).exp();
            }
        }
        value
    }

    #[inline]
    pub(super) fn eval_channel(&self, dx: usize, dy: usize, c: usize, inv_norm: f64) -> f64 {
        self.eval_unnormalized(dx, dy, c) * inv_norm
    }

    /// Compute 2D discrete sum over the `(2r + 1) × (2r + 1)` support using 8-fold octant symmetry.
    pub(super) fn discrete_sum<const N: usize>(&self, cancelled: &AtomicBool) -> Option<[f64; N]> {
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
                            if (self.term_mask & (1_u16 << term)) == 0 {
                                continue;
                            }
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
        Some(total)
    }

    /// Compute reciprocal 2D sum-normalization factors using 8-fold octant symmetry
    /// (`0 <= dx <= dy <= radius`) without allocating the `(r+1)²` quadrant.
    fn normalization<const N: usize>(&self, cancelled: &AtomicBool) -> Option<[f64; N]> {
        let total = self.discrete_sum::<N>(cancelled)?;
        Some(total.map(|sum| if sum > 0.0 { 1.0 / sum } else { 1.0 }))
    }

    pub(super) const MAX_OCTANT_ENTRIES: usize = 4_500_000;
    const MAX_OCTANT_TOTAL_BYTES: u64 = 36 * 1024 * 1024;

    fn octant_fits<T: FftScalar>(radius: usize, channels: usize) -> Option<usize> {
        let entries = (radius + 1).checked_mul(radius + 2)? / 2;
        if entries > Self::MAX_OCTANT_ENTRIES {
            return None;
        }
        let total_bytes = (entries as u64)
            .checked_mul(channels as u64)?
            .checked_mul(size_of::<T>() as u64)?;
        (total_bytes <= Self::MAX_OCTANT_TOTAL_BYTES).then_some(entries)
    }

    fn octant_bytes_for_channels<T: FftScalar>(radius: usize, channels: usize) -> u64 {
        Self::octant_fits::<T>(radius, channels)
            .map_or(0, |entries| (entries * channels * size_of::<T>()) as u64)
    }

    /// Precompute normalized PSF values on the `0 <= u <= v <= radius` octant so
    /// partitioned OLS never repeats `sqrt` + 9 `exp` evaluations across blocks,
    /// respecting the total multi-channel octant memory cap.
    fn octant_channel_budgeted<T: FftScalar>(
        &self,
        c: usize,
        inv_norm: f64,
        channels: usize,
        cancelled: &AtomicBool,
    ) -> Option<Option<Vec<T>>> {
        let r = self.radius;
        let Some(entries) = Self::octant_fits::<T>(r, channels) else {
            return Some(None);
        };
        let mut octant = vec![T::zero_val(); entries];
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
                        *slot = T::cast_f64(self.eval_channel(u, v, c, inv_norm));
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
fn radius_px(settings: DiffusionFilterSettings, pixel_um: f64, full_dims: [u32; 2]) -> u32 {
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

#[derive(Clone, Copy, PartialEq, Eq)]
struct PsfCacheKey {
    family: DiffusionFilterFamily,
    spatial_scale: u64,
    halo_warmth: u64,
    pixel_um: u64,
    full_dims: [u32; 2],
    nx: usize,
    ny: usize,
    is_f32: bool,
}

impl PsfCacheKey {
    fn new<T: FftScalar>(
        settings: DiffusionFilterSettings,
        pixel_um: f64,
        full_dims: [u32; 2],
        plan: &FftPlan2d<T>,
    ) -> Self {
        Self {
            family: settings.family,
            spatial_scale: settings.spatial_scale.to_bits(),
            halo_warmth: settings.halo_warmth.to_bits(),
            pixel_um: pixel_um.to_bits(),
            full_dims,
            nx: plan.nx,
            ny: plan.ny,
            is_f32: T::IS_F32,
        }
    }
}

struct PsfSpectrum<T: FftScalar> {
    shared_channels: bool,
    columns: Vec<Vec<T>>,
}

impl<T: FftScalar> PsfSpectrum<T> {
    fn new(kernel: &DiffusionKernel, plan: &FftPlan2d<T>, cancelled: &AtomicBool) -> Option<Self> {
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
        plan: &FftPlan2d<T>,
        cancelled: &AtomicBool,
    ) -> Option<Vec<Vec<T>>> {
        let inv = kernel.normalization::<N>(cancelled)?;
        let mut row_spectra = vec![T::zero_val(); (kernel.radius + 1) * plan.half_w];
        (0..N)
            .map(|c| {
                let mut columns = vec![T::zero_val(); plan.ny * plan.half_w];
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

    fn channel(&self, c: usize) -> &[T] {
        &self.columns[if self.shared_channels { 0 } else { c }]
    }

    fn bytes(&self) -> usize {
        self.columns
            .iter()
            .map(|col| col.len() * size_of::<T>())
            .sum()
    }
}

/// A shared admission limit for payloads (including evicted but borrowed values)
/// and in-flight working buffers. Admission never waits for memory.
struct ByteQuota {
    limit: u64,
    used: std::sync::atomic::AtomicU64,
}

impl ByteQuota {
    fn new(limit: u64) -> Arc<Self> {
        Arc::new(Self {
            limit,
            used: std::sync::atomic::AtomicU64::new(0),
        })
    }

    fn reserve(self: &Arc<Self>, bytes: u64) -> Option<ByteReservation> {
        use std::sync::atomic::Ordering::Relaxed;
        // Explicit CAS loop avoids `AtomicU64::fetch_update` (deprecated in Rust 1.99)
        // while staying compatible with older toolchains that predate `try_update`.
        let mut used = self.used.load(Relaxed);
        loop {
            let total = used
                .checked_add(bytes)
                .filter(|&total| total <= self.limit)?;
            match self
                .used
                .compare_exchange_weak(used, total, Relaxed, Relaxed)
            {
                Ok(_) => {
                    return Some(ByteReservation {
                        quota: Arc::clone(self),
                        bytes,
                    });
                }
                Err(actual) => used = actual,
            }
        }
    }
}

struct ByteReservation {
    quota: Arc<ByteQuota>,
    bytes: u64,
}

impl ByteReservation {
    fn retain(&mut self, bytes: u64) {
        self.quota
            .used
            .fetch_sub(self.bytes - bytes, std::sync::atomic::Ordering::Relaxed);
        self.bytes = bytes;
    }
}

impl Drop for ByteReservation {
    fn drop(&mut self) {
        self.retain(0);
    }
}

struct CacheValue<V> {
    data: V,
    _reservation: ByteReservation,
}

impl<V> std::ops::Deref for CacheValue<V> {
    type Target = V;

    fn deref(&self) -> &V {
        &self.data
    }
}

#[derive(Clone, Copy)]
struct CacheFootprint {
    payload: u64,
    peak: u64,
}

impl CacheFootprint {
    fn new(payload: u64, scratch: u64) -> Self {
        Self {
            payload,
            peak: payload.saturating_add(scratch),
        }
    }
}

/// Rayon-safe single-flight fixed-slot LRU cache shared by `PsfCache` and `DiffusionCache`.
/// Never computes under the mutex and never parks a Rayon worker on an in-flight leader.
struct SingleFlightCache<K: Copy + Eq, V, const SLOTS: usize> {
    state: Mutex<SingleFlightState<K, V, SLOTS>>,
    ready: Condvar,
    max_entry_bytes: u64,
}

struct SingleFlightState<K, V, const SLOTS: usize> {
    slots: [Option<(K, Arc<CacheValue<V>>)>; SLOTS],
    in_flight: Vec<K>,
    latest_build: u64,
}

impl<K: Copy + Eq, V, const SLOTS: usize> SingleFlightState<K, V, SLOTS> {
    fn lookup(&mut self, key: K) -> Option<Arc<CacheValue<V>>> {
        let index = self
            .slots
            .iter()
            .position(|slot| slot.as_ref().is_some_and(|(k, _)| *k == key))?;
        self.slots[..=index].rotate_right(1);
        self.slots[0].as_ref().map(|(_, v)| Arc::clone(v))
    }

    fn evict_idle(&mut self) -> bool {
        let Some(index) = self.slots.iter().rposition(|slot| {
            slot.as_ref()
                .is_some_and(|(_, value)| Arc::strong_count(value) == 1)
        }) else {
            return false;
        };
        self.slots[index..].rotate_left(1);
        self.slots[SLOTS - 1] = None;
        true
    }

    fn insert(&mut self, key: K, value: Arc<CacheValue<V>>) {
        for i in (1..SLOTS).rev() {
            self.slots[i] = self.slots[i - 1].take();
        }
        if SLOTS > 0 {
            self.slots[0] = Some((key, value));
        }
    }

    fn remove_in_flight(&mut self, key: K) {
        if let Some(pos) = self.in_flight.iter().position(|&k| k == key) {
            self.in_flight.swap_remove(pos);
        }
    }
}

struct SingleFlightGuard<'a, K: Copy + Eq, V, const SLOTS: usize> {
    cache: &'a SingleFlightCache<K, V, SLOTS>,
    key: K,
    active: bool,
}

impl<K: Copy + Eq, V, const SLOTS: usize> Drop for SingleFlightGuard<'_, K, V, SLOTS> {
    fn drop(&mut self) {
        if self.active {
            if let Ok(mut state) = self.cache.state.lock() {
                state.remove_in_flight(self.key);
            }
            self.cache.ready.notify_all();
        }
    }
}

impl<K: Copy + Eq, V, const SLOTS: usize> SingleFlightCache<K, V, SLOTS> {
    const fn new(max_entry_bytes: u64) -> Self {
        Self {
            state: Mutex::new(SingleFlightState {
                slots: [const { None }; SLOTS],
                in_flight: Vec::new(),
                latest_build: 0,
            }),
            ready: Condvar::new(),
            max_entry_bytes,
        }
    }

    #[cfg(test)]
    fn lookup(&self, key: K) -> Option<Arc<CacheValue<V>>> {
        self.state.lock().unwrap().lookup(key)
    }

    fn evict_idle(&self) {
        let mut state = self.state.lock().unwrap();
        while state.evict_idle() {}
    }

    fn get_or_try_compute(
        &self,
        key: K,
        cancelled: &AtomicBool,
        quota: &Arc<ByteQuota>,
        footprint: CacheFootprint,
        compute: impl FnOnce() -> Result<V, DiffusionError>,
    ) -> Result<Arc<CacheValue<V>>, DiffusionError> {
        let check = || check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled);
        let build = |mut reservation: ByteReservation| {
            check()?;
            let data = compute()?;
            check()?;
            reservation.retain(footprint.payload);
            Ok(Arc::new(CacheValue {
                data,
                _reservation: reservation,
            }))
        };
        loop {
            check()?;
            let mut state = self.state.lock().unwrap();
            check()?;
            if let Some(value) = state.lookup(key) {
                return Ok(value);
            }
            let already_building = state.in_flight.contains(&key);
            if already_building && rayon::current_thread_index().is_none() {
                // Recheck cancellation and readiness together after waking.
                drop(
                    self.ready
                        .wait_timeout(state, Duration::from_millis(20))
                        .unwrap(),
                );
                continue;
            }
            if footprint.peak > quota.limit {
                return Err(DiffusionError::OutOfBudget);
            }
            let reservation = loop {
                if let Some(reservation) = quota.reserve(footprint.peak) {
                    break reservation;
                }
                if !state.evict_idle() {
                    return Err(DiffusionError::OutOfBudget);
                }
            };
            if already_building {
                // Joining a leader from a Rayon worker can deadlock. Build a
                // private value only if both builds can fit; never publish it.
                drop(state);
                return build(reservation);
            }
            state.in_flight.push(key);
            state.latest_build = state.latest_build.wrapping_add(1);
            let generation = state.latest_build;
            drop(state);

            let mut guard = SingleFlightGuard {
                cache: self,
                key,
                active: true,
            };
            let value = build(reservation)?;
            let mut state = self.state.lock().unwrap();
            check()?;
            if footprint.payload <= self.max_entry_bytes
                && (SLOTS != 1 || state.latest_build == generation)
            {
                state.insert(key, Arc::clone(&value));
            }
            state.remove_in_flight(key);
            guard.active = false;
            self.ready.notify_all();
            return Ok(value);
        }
    }
}

struct PsfCache<T: FftScalar> {
    inner: SingleFlightCache<PsfCacheKey, PsfSpectrum<T>, 2>,
    quota: std::sync::OnceLock<Arc<ByteQuota>>,
}

impl<T: FftScalar> Default for PsfCache<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: FftScalar> PsfCache<T> {
    const MAX_ENTRY_BYTES: usize = 64 * 1024 * 1024;

    const fn new() -> Self {
        Self {
            inner: SingleFlightCache::new(Self::MAX_ENTRY_BYTES as u64),
            quota: std::sync::OnceLock::new(),
        }
    }

    fn fits(spec_len: usize, channels: usize) -> bool {
        spec_len <= Self::MAX_ENTRY_BYTES / (channels * size_of::<T>())
    }

    #[cfg(test)]
    fn lookup(&self, key: PsfCacheKey) -> Option<Arc<CacheValue<PsfSpectrum<T>>>> {
        self.inner.lookup(key)
    }

    fn get_or_compute(
        &self,
        key: PsfCacheKey,
        cancelled: &AtomicBool,
        compute: impl FnOnce() -> Option<PsfSpectrum<T>>,
    ) -> Option<Arc<CacheValue<PsfSpectrum<T>>>> {
        let channels = if (family_shape(key.family).halo_warmth_base
            + f64::from_bits(key.halo_warmth))
        .clamp(-1.5, 1.5)
            == 0.0
        {
            1
        } else {
            3
        };
        let half_w = (key.nx / 2 + 1) as u64;
        let scalar = size_of::<T>() as u64;
        let payload = channels * half_w * key.ny as u64 * scalar;
        let scratch = half_w * (key.nx.min(key.ny) / 2 + 1) as u64 * scalar
            + fft_task_bytes(key.nx as u64, key.ny as u64, scalar);
        self.inner
            .get_or_try_compute(
                key,
                cancelled,
                self.quota.get_or_init(|| ByteQuota::new(128 << 20)),
                CacheFootprint::new(payload, scratch),
                || {
                    let value = compute().ok_or(DiffusionError::Cancelled)?;
                    debug_assert_eq!(payload, value.bytes() as u64);
                    Ok(value)
                },
            )
            .ok()
    }
}

static PSF_CACHE_F32: PsfCache<f32> = PsfCache::new();
static PSF_CACHE_F64: PsfCache<f64> = PsfCache::new();

trait HasPsfCache: FftScalar {
    fn global_psf_cache() -> &'static PsfCache<Self>;
}

impl HasPsfCache for f32 {
    fn global_psf_cache() -> &'static PsfCache<Self> {
        &PSF_CACHE_F32
    }
}

impl HasPsfCache for f64 {
    fn global_psf_cache() -> &'static PsfCache<Self> {
        &PSF_CACHE_F64
    }
}

enum PsfSource<T: FftScalar> {
    Spectrum(Arc<CacheValue<PsfSpectrum<T>>>),
    Uncached {
        inv_norm: [f64; 3],
        row_spectra: Vec<T>,
        rows_ready: bool,
    },
}

impl<T: HasPsfCache> PsfSource<T> {
    fn new(
        kernel: &DiffusionKernel,
        plan: &FftPlan2d<T>,
        key: PsfCacheKey,
        cancelled: &AtomicBool,
    ) -> Option<Self> {
        let len = plan.ny * plan.half_w;
        let channels = if kernel.shared_channels { 1 } else { 3 };
        if !PsfCache::<T>::fits(len, channels) {
            return Self::uncached(kernel, plan, cancelled);
        }
        T::global_psf_cache()
            .get_or_compute(key, cancelled, || PsfSpectrum::new(kernel, plan, cancelled))
            .map(Self::Spectrum)
            .or_else(|| {
                check_cancelled(cancelled).ok()?;
                Self::uncached(kernel, plan, cancelled)
            })
    }

    fn uncached(
        kernel: &DiffusionKernel,
        plan: &FftPlan2d<T>,
        cancelled: &AtomicBool,
    ) -> Option<Self> {
        Some(Self::Uncached {
            inv_norm: if kernel.shared_channels {
                [kernel.normalization::<1>(cancelled)?[0]; 3]
            } else {
                kernel.normalization::<3>(cancelled)?
            },
            row_spectra: vec![T::zero_val(); (kernel.radius + 1) * plan.half_w],
            rows_ready: false,
        })
    }

    fn convolve(
        &mut self,
        c: usize,
        kernel: &DiffusionKernel,
        plan: &FftPlan2d<T>,
        col_major: &mut [Complex<T>],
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

fn fft_task_bytes(nx: u64, ny: u64, scalar: u64) -> u64 {
    // Largest row/column task: real row plus two complex work vectors.
    rayon::current_num_threads() as u64 * (nx * scalar + 4 * nx.max(ny) * scalar)
}

fn direct_fft_working_bytes(
    buf_w: usize,
    buf_h: usize,
    radius: usize,
    shared_channels: bool,
    precision: PrecisionPolicy,
) -> u64 {
    let nx = next_smooth_even(buf_w) as u64;
    let ny = next_smooth_2357(buf_h) as u64;
    let half_w = nx / 2 + 1;
    let spec_len = half_w * ny;
    let channels: u64 = if shared_channels { 1 } else { 3 };
    let real_bytes = if precision.is_f32() { 4_u64 } else { 8_u64 };
    let complex_bytes = 2 * real_bytes;

    let col_major = spec_len * complex_bytes;
    let row_strip = (STRIP_ROWS as u64).min(ny) * half_w * complex_bytes;
    let even_rows = (radius as u64 + 1) * half_w * real_bytes;
    let spectrum = spec_len * real_bytes;
    let cache_limit = PsfCache::<f64>::MAX_ENTRY_BYTES as u64;

    let psf_bytes = if channels * spectrum <= cache_limit {
        channels * spectrum + even_rows.max(row_strip)
    } else {
        even_rows + row_strip
    };
    let thread_scratch = fft_task_bytes(nx, ny, real_bytes);
    let plan_bytes = if precision.is_f32() {
        FftPlan2d::<f32>::scratch_bytes(nx, ny)
    } else {
        FftPlan2d::<f64>::scratch_bytes(nx, ny)
    };
    let source_indices = (buf_w as u64 + buf_h as u64) * size_of::<usize>() as u64;
    col_major + psf_bytes + thread_scratch + plan_bytes + source_indices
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

/// Grid-level optical support, independent of the output rectangle and FFT allocation.
#[derive(Clone, Copy, Debug)]
pub(super) struct DiffusionSupport {
    exact_radius: u32,
    split: Option<multiscale::MultiscaleSplit>,
}

impl DiffusionSupport {
    pub(super) fn new(
        settings: DiffusionFilterSettings,
        pixel_um: f64,
        full_dims: [u32; 2],
        mode: DiffusionMode,
    ) -> Self {
        let exact_radius = radius_px(settings, pixel_um, full_dims);
        let split = match mode {
            DiffusionMode::MultiscalePreview {
                native_dims,
                native_pixel_um,
                stride,
            } if exact_radius > 0
                && stride > 0
                && native_dims.map(|d| d.div_ceil(stride)) == full_dims
                && native_pixel_um * f64::from(stride) == pixel_um =>
            {
                multiscale::MultiscaleSplit::plan(settings, native_pixel_um, native_dims, stride)
                    .filter(|split| split.entries_fit())
            }
            _ => None,
        };
        Self {
            exact_radius,
            split,
        }
    }

    pub(super) fn exact_pad(self) -> u32 {
        self.exact_radius
    }

    pub(super) fn near_pad(self) -> Option<u32> {
        self.split.map(|split| split.near_radius_px)
    }

    /// Cheap scheduling hint, not admission for any actual source or output window.
    pub(super) fn scheduler_pad(
        self,
        grid_dims: [u32; 2],
        budget: DiffusionBudget,
        coarse_transform_bytes: u64,
    ) -> u32 {
        self.split
            .filter(|split| {
                budget.precision.is_f32()
                    && !grid_dims.contains(&0)
                    && split.peak_bytes(
                        split.cold_peak_bytes(coarse_transform_bytes),
                        split.near_peak_bytes([1, 1], grid_dims, 0),
                    ) <= multiscale_scratch_limit(budget)
            })
            .map_or(self.exact_radius, |split| split.near_radius_px)
    }
}

fn multiscale_scratch_limit(budget: DiffusionBudget) -> u64 {
    budget.scratch_bytes.min(PREVIEW_DIRECT_FFT_BUDGET_BYTES)
}

#[derive(Clone, Copy, Default)]
pub(super) struct NearSourceScratch {
    pub fill_bytes: u64,
    pub nested_quota_bytes: u64,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Window;

#[derive(Clone, Copy, Debug)]
pub(super) struct InPlace(BoundaryReflect);

pub(super) type WindowDiffusionPlan = DiffusionPlan<Window>;
pub(super) type InPlaceDiffusionPlan = DiffusionPlan<InPlace>;

#[derive(Clone, Copy, Debug)]
enum Strategy {
    Inactive,
    DirectFft {
        radius: u32,
    },
    PartitionedOls {
        radius: u32,
        config: ols::Config,
    },
    Multiscale {
        split: multiscale::MultiscaleSplit,
        cold_peak: u64,
        near_peak: u64,
        nested_quota: u64,
    },
}

/// Unified single-strategy plan for optical diffusion (windowed pull or in-place).
/// Resolves Inactive / Direct FFT / Partitioned OLS / Multiscale once at construction
/// so padding, scratch estimates, and execution use the same strategy.
#[derive(Clone, Copy, Debug)]
pub(super) struct DiffusionPlan<M> {
    settings: DiffusionFilterSettings,
    pixel_um: f64,
    full_dims: [u32; 2],
    out_rect: [u32; 4],
    budget: DiffusionBudget,
    mode: M,
    strategy: Strategy,
}

impl WindowDiffusionPlan {
    fn with_strategy(spec: DiffusionSpec, strategy: Strategy) -> Self {
        Self {
            settings: spec.settings,
            pixel_um: spec.pixel_um,
            full_dims: spec.full_dims,
            out_rect: spec.out_rect,
            budget: spec.budget,
            mode: Window,
            strategy,
        }
    }

    pub(super) fn exact(mut spec: DiffusionSpec, support: DiffusionSupport) -> Self {
        let [_, _, width, height] = spec.out_rect;
        let radius = support.exact_pad();
        let strategy = if width == 0 || height == 0 || radius == 0 {
            Strategy::Inactive
        } else {
            let r = radius as usize;
            let shared = effective_warmth(spec.settings) == 0.0;
            Self::resolve_exact_strategy(
                width as usize + 2 * r,
                height as usize + 2 * r,
                radius,
                shared,
                &mut spec.budget,
            )
        };
        Self::with_strategy(spec, strategy)
    }

    /// Admit the multiscale candidate with the actual near pull's source cost.
    /// `fill` returns scratch charged to this operation and a separate nested
    /// reservation, which must fit concurrently but is not reserved twice.
    pub(super) fn admit_multiscale(
        spec: DiffusionSpec,
        support: DiffusionSupport,
        coarse_bytes: u64,
        fill: impl FnOnce(CropRect, u64) -> Result<NearSourceScratch, DiffusionError>,
    ) -> Result<Option<Self>, DiffusionError> {
        let [x, y, w, h] = spec.out_rect;
        let Some(split) = support.split.filter(|_| {
            matches!(spec.mode, DiffusionMode::MultiscalePreview { .. })
                && spec.budget.precision.is_f32()
                && w > 0
                && h > 0
        }) else {
            return Ok(None);
        };
        let cold_peak = split.cold_peak_bytes(coarse_bytes);
        let limit = multiscale_scratch_limit(spec.budget);
        if split.peak_bytes(cold_peak, split.near_peak_bytes([w, h], spec.full_dims, 0)) > limit {
            return Ok(None);
        }
        let [fw, fh] = spec.full_dims;
        let pull = CropRect {
            x,
            y,
            width: w,
            height: h,
        }
        .padded(split.near_radius_px, (fw, fh));
        // The source fill overlaps the halo and retained grids, not the FFT
        // or the cold pass. Use the same peak model to isolate that overlap.
        let overlap = split
            .peak_bytes(0, split.near_peak_bytes([w, h], spec.full_dims, limit))
            .saturating_sub(limit);
        let NearSourceScratch {
            fill_bytes,
            nested_quota_bytes: nested_quota,
        } = match fill(pull, limit.saturating_sub(overlap)) {
            Ok(bytes) => bytes,
            Err(DiffusionError::WindowTooLarge) => return Ok(None),
            Err(error) => return Err(error),
        };
        let near_peak = split.near_peak_bytes([w, h], spec.full_dims, fill_bytes);
        Ok(
            (split.peak_bytes(cold_peak, near_peak.saturating_add(nested_quota)) <= limit).then(
                || {
                    Self::with_strategy(
                        spec,
                        Strategy::Multiscale {
                            split,
                            cold_peak,
                            near_peak,
                            nested_quota,
                        },
                    )
                },
            ),
        )
    }

    /// Exact export's FFT limit chooses the algorithm; bounded preview also
    /// admits the output and source scratch before any pixels are pulled.
    pub(super) fn admit_exact<T>(
        spec: DiffusionSpec,
        support: DiffusionSupport,
        blocks: Option<u32>,
        render_bytes: u64,
        fill: impl FnOnce([u32; 2], u64) -> Result<(T, u64), DiffusionError>,
    ) -> Result<(Self, u64, T), DiffusionError> {
        let hard_limit = spec
            .budget
            .precision
            .is_f32()
            .then_some(spec.budget.scratch_bytes);
        let limit = hard_limit.map_or(render_bytes, |bytes| bytes.min(render_bytes));
        Self::exact(spec, support).admit_exact_candidate(blocks, limit, hard_limit, fill)
    }

    /// A detail leaf cannot recover Direct FFT by splitting its output rectangle.
    /// Replan the source against each strategy's own concurrent allocations.
    pub(super) fn admit_detail_leaf_exact<T>(
        spec: DiffusionSpec,
        support: DiffusionSupport,
        blocks: Option<u32>,
        render_bytes: u64,
        mut fill: impl FnMut([u32; 2], u64) -> Result<(T, u64), DiffusionError>,
    ) -> Result<(Self, u64, T), DiffusionError> {
        debug_assert!(spec.budget.precision.is_f32());
        let limit = render_bytes.min(spec.budget.scratch_bytes);
        let preferred = Self::exact(spec, support);
        let mut admit =
            |plan: Self| plan.admit_exact_candidate(blocks, limit, Some(limit), &mut fill);
        match (admit(preferred), preferred.strategy) {
            (Err(DiffusionError::WindowTooLarge), Strategy::DirectFft { radius }) => {
                // Use the request's PreviewF32, not Direct FFT's small-window F64 promotion.
                admit(Self::with_strategy(
                    spec,
                    Strategy::PartitionedOls {
                        radius,
                        config: ols::Config::new(u64::MAX),
                    },
                ))
            }
            (result, _) => result,
        }
    }

    fn admit_exact_candidate<T>(
        self,
        blocks: Option<u32>,
        limit: u64,
        hard_limit: Option<u64>,
        fill: impl FnOnce([u32; 2], u64) -> Result<(T, u64), DiffusionError>,
    ) -> Result<(Self, u64, T), DiffusionError> {
        let [_, _, w, h] = self.out_rect;
        let pad = self.local_pad_px().saturating_mul(2);
        let halo = [w.saturating_add(pad), h.saturating_add(pad)];
        let dims = blocks.map_or(halo, |span| {
            [SAMPLE_BLOCK_SIDE.saturating_mul(span), SAMPLE_BLOCK_SIDE]
        });
        let clipped = std::array::from_fn(|i| dims[i].min(self.full_dims[i]));
        let out = (u64::from(w) * u64::from(h)).saturating_mul(size_of::<Channels>() as u64);
        // Camera f64 OLS also pulls through the sample cache, even in a nested print source.
        let expensive = blocks.is_some() || self.uses_exact_f64_ols();
        let available = limit.saturating_sub(out);
        let overlap = if self.uses_ols() {
            self.with_ols_limit(0).windowed_scratch_bytes(0, expensive)
        } else if blocks.is_some() {
            // Direct FFT and source development are disjoint; only blocks live across both.
            self.sample_bytes(halo)
        } else {
            0
        };
        let (source, fill_bytes) = fill(clipped, available.saturating_sub(overlap))?;
        let plan = if self.uses_ols() {
            let cache = if expensive {
                self.sample_bytes([2 * SAMPLE_BLOCK_SIDE - 1; 2])
            } else {
                0
            };
            self.with_ols_limit(available.saturating_sub(cache).saturating_sub(fill_bytes))
        } else {
            self
        };
        let peak = plan
            .windowed_scratch_bytes(fill_bytes, expensive)
            .saturating_add(out);
        if self.is_active() && hard_limit.is_some_and(|limit| peak > limit) {
            Err(DiffusionError::WindowTooLarge)
        } else {
            Ok((plan, peak, source))
        }
    }

    /// Instantiate a smaller pull from an admitted envelope without changing
    /// its algorithm, precision, or reservation bound.
    pub(super) fn within(mut self, rect: [u32; 4]) -> Self {
        assert!(rect[2] <= self.out_rect[2] && rect[3] <= self.out_rect[3]);
        // A smaller group can unlock full PSF caching. Replan inside the
        // parent's actual reservation, not its potentially much looser limit.
        if self.uses_ols() {
            self = self.with_ols_limit(self.windowed_scratch_bytes(0, false));
        }
        self.out_rect = rect;
        self
    }
}

impl InPlaceDiffusionPlan {
    pub(super) fn for_in_place(
        settings: DiffusionFilterSettings,
        pixel_um: f64,
        full_dims: [u32; 2],
        dims: [u32; 2],
        reflect: BoundaryReflect,
        mut budget: DiffusionBudget,
    ) -> Self {
        let [width, height] = dims;
        let strategy = if width == 0 || height == 0 || !settings.is_active() {
            Strategy::Inactive
        } else {
            let radius = radius_px(settings, pixel_um, full_dims);
            if radius == 0 {
                Strategy::Inactive
            } else {
                let r = radius as usize;
                let [buf_w, buf_h] = reflect.padded_dims([width as usize, height as usize], r);
                let shared = effective_warmth(settings) == 0.0;
                Self::resolve_exact_strategy(buf_w, buf_h, radius, shared, &mut budget)
            }
        };
        Self {
            settings,
            pixel_um,
            full_dims,
            out_rect: [0, 0, width, height],
            budget,
            mode: InPlace(reflect),
            strategy,
        }
    }
}

impl<M> DiffusionPlan<M> {
    const SMALL_EXACT_F64_THRESHOLD_BYTES: u64 = 32 * 1024 * 1024;

    fn resolve_exact_strategy(
        buf_w: usize,
        buf_h: usize,
        radius: u32,
        shared_channels: bool,
        budget: &mut DiffusionBudget,
    ) -> Strategy {
        let r = radius as usize;
        if budget.precision.is_f32()
            && direct_fft_working_bytes(buf_w, buf_h, r, shared_channels, PrecisionPolicy::ExactF64)
                <= Self::SMALL_EXACT_F64_THRESHOLD_BYTES
        {
            // Small windows already run in a few milliseconds in f64 SIMD and avoid 1-LSB batch rounding jitter.
            budget.precision = PrecisionPolicy::ExactF64;
        }
        let direct = direct_fft_working_bytes(buf_w, buf_h, r, shared_channels, budget.precision);
        if direct <= budget.scratch_bytes {
            Strategy::DirectFft { radius }
        } else {
            Strategy::PartitionedOls {
                radius,
                config: ols::Config::new(u64::MAX),
            }
        }
    }

    /// Limit optional storage only. The caller still compares the returned
    /// base peak with its hard bound (export may allow a single over-budget tile).
    pub(super) fn with_ols_limit(mut self, bytes: u64) -> Self {
        if let Strategy::PartitionedOls { ref mut config, .. } = self.strategy {
            config.limit = config.limit.min(bytes);
        }
        self
    }

    pub(super) fn is_active(&self) -> bool {
        !matches!(self.strategy, Strategy::Inactive)
    }

    pub(super) fn is_multiscale(&self) -> bool {
        matches!(self.strategy, Strategy::Multiscale { .. })
    }

    pub(super) fn uses_ols(self) -> bool {
        matches!(self.strategy, Strategy::PartitionedOls { .. })
    }

    pub(super) fn uses_exact_f64_ols(self) -> bool {
        matches!(self.strategy, Strategy::PartitionedOls { .. }) && !self.budget.precision.is_f32()
    }

    pub(super) fn ols_kernel_cache_bytes(self) -> u64 {
        match self.strategy {
            Strategy::PartitionedOls { radius, .. } if effective_warmth(self.settings) == 0.0 => {
                if self.budget.precision.is_f32() {
                    DiffusionKernel::octant_bytes_for_channels::<f32>(radius as usize, 1)
                } else {
                    DiffusionKernel::octant_bytes_for_channels::<f64>(radius as usize, 1)
                }
            }
            _ => 0,
        }
    }

    pub(super) fn local_pad_px(self) -> u32 {
        match self.strategy {
            Strategy::Inactive => 0,
            Strategy::DirectFft { radius } | Strategy::PartitionedOls { radius, .. } => radius,
            Strategy::Multiscale { split, .. } => split.near_radius_px,
        }
    }
}

impl InPlaceDiffusionPlan {
    /// Estimate peak FFT scratch for an in-place materialized region, including the one
    /// original channel retained while the in-place OLS path writes its results.
    pub(super) fn in_place_scratch_bytes(self) -> u64 {
        let [_, _, width, height] = self.out_rect;
        let InPlace(reflect) = self.mode;
        let shared = effective_warmth(self.settings) == 0.0;
        match self.strategy {
            Strategy::Inactive | Strategy::Multiscale { .. } => 0,
            Strategy::DirectFft { radius } => {
                let r = radius as usize;
                let [buf_w, buf_h] = reflect.padded_dims([width as usize, height as usize], r);
                direct_fft_working_bytes(buf_w, buf_h, r, shared, self.budget.precision)
            }
            Strategy::PartitionedOls { radius, config } => config.in_place_working_bytes(
                width,
                height,
                radius as usize,
                shared,
                self.budget.precision.is_f32(),
            ),
        }
    }
}

impl WindowDiffusionPlan {
    /// Estimate peak working bytes for a windowed pull diffusion pass.
    pub(super) fn windowed_scratch_bytes(
        self,
        window_fill_bytes: u64,
        expensive_source: bool,
    ) -> u64 {
        let [_, _, width, height] = self.out_rect;
        let shared = effective_warmth(self.settings) == 0.0;
        match self.strategy {
            Strategy::Inactive => 0,
            Strategy::DirectFft { radius } => {
                let r = radius as usize;
                let direct = direct_fft_working_bytes(
                    width as usize + 2 * r,
                    height as usize + 2 * r,
                    r,
                    shared,
                    self.budget.precision,
                );
                let halo = [
                    width.saturating_add(2 * radius),
                    height.saturating_add(2 * radius),
                ];
                let working = direct.max(window_fill_bytes);
                if !expensive_source {
                    let clipped_w = u64::from(halo[0].min(self.full_dims[0]));
                    let clipped_h = u64::from(halo[1].min(self.full_dims[1]));
                    return working + clipped_w * clipped_h * size_of::<Channels>() as u64;
                }
                working.saturating_add(self.sample_bytes(halo))
            }
            Strategy::PartitionedOls { radius, config } => {
                let working = config
                    .working_bytes(
                        width,
                        height,
                        radius as usize,
                        shared,
                        self.budget.precision.is_f32(),
                    )
                    .saturating_add(window_fill_bytes);
                if !expensive_source {
                    return working;
                }
                working.saturating_add(self.sample_bytes([2 * SAMPLE_BLOCK_SIDE - 1; 2]))
            }
            Strategy::Multiscale {
                split,
                cold_peak,
                near_peak,
                nested_quota,
            } => split.peak_bytes(cold_peak, near_peak.saturating_add(nested_quota)),
        }
    }

    fn sample_bytes(self, window: [u32; 2]) -> u64 {
        let blocks = Self::window_cache_blocks(window, self.full_dims);
        sample_cache_bytes(self.full_dims, blocks.max(MAX_CACHED_SAMPLE_BLOCKS as u64))
    }

    fn window_cache_blocks(window: [u32; 2], full_dims: [u32; 2]) -> u64 {
        let max_blocks = |len: u32, full: u32| {
            len.min(full)
                .saturating_add(SAMPLE_BLOCK_SIDE - 1)
                .div_ceil(SAMPLE_BLOCK_SIDE)
                .min(full.div_ceil(SAMPLE_BLOCK_SIDE))
        };
        u64::from(max_blocks(window[0], full_dims[0]))
            * u64::from(max_blocks(window[1], full_dims[1]))
    }

    pub(super) fn execute_windowed<S: DiffusionSource>(
        self,
        source: &S,
        far_field: Option<FarFieldContext<'_>>,
        cache: Option<&mut InternalBlockCache>,
        cancelled: &AtomicBool,
        report: &mut dyn FnMut(f64),
    ) -> Result<Vec<Channels>, DiffusionError> {
        if let Strategy::Multiscale {
            split,
            cold_peak,
            near_peak,
            ..
        } = self.strategy
        {
            if let Some(cache) = cache {
                cache.clear();
            }
            let far_ctx = far_field.ok_or(DiffusionError::InvalidPlan)?;
            if far_ctx.source_id.native_dims != split.native_dims {
                return Err(DiffusionError::InvalidPlan);
            }
            return multiscale::execute_multiscale_windowed(
                self.out_rect,
                self.settings,
                self.pixel_um,
                self.full_dims,
                split,
                source,
                &far_ctx,
                [cold_peak, near_peak],
                cancelled,
                report,
            );
        }
        let mut local_cache;
        let cache = match cache {
            Some(c) => c,
            None => {
                local_cache = InternalBlockCache::default();
                &mut local_cache
            }
        };
        match self.budget.precision {
            PrecisionPolicy::PreviewF32 => {
                self.execute_windowed_typed::<f32, S>(source, cache, cancelled, report)
            }
            PrecisionPolicy::ExactF64 => {
                self.execute_windowed_typed::<f64, S>(source, cache, cancelled, report)
            }
        }
    }

    fn execute_windowed_typed<T: HasPsfCache + OlsOctantScalar, S: DiffusionSource>(
        self,
        source: &S,
        cache: &mut InternalBlockCache,
        cancelled: &AtomicBool,
        report: &mut dyn FnMut(f64),
    ) -> Result<Vec<Channels>, DiffusionError> {
        check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
        // Drop any cached OLS octant or sample blocks not used by this window's strategy
        // before allocating output or FFT buffers so serial tile reuse obeys per-tile budgets.
        if !self.uses_ols() {
            cache.clear_ols_kernel();
        }
        if !source.is_expensive() {
            cache.entries.clear();
        }
        let [ox, oy, ow, oh] = self.out_rect;
        let len = (ow as usize)
            .checked_mul(oh as usize)
            .ok_or(DiffusionError::Cancelled)?;
        if len == 0 {
            return Ok(Vec::new());
        }
        if !self.is_active() {
            let mut out = vec![[0.0; 3]; len];
            source.fill_rect(self.out_rect, &mut out, cancelled)?;
            check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
            return Ok(out);
        }
        let Some(kernel) = DiffusionKernel::new(self.settings, self.pixel_um, self.full_dims)
        else {
            let mut out = vec![[0.0; 3]; len];
            source.fill_rect(self.out_rect, &mut out, cancelled)?;
            check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
            return Ok(out);
        };

        let r = kernel.radius;
        let ow_u = ow as usize;
        let oh_u = oh as usize;
        let buf_w = ow_u + 2 * r;
        let buf_h = oh_u + 2 * r;
        let mut out = vec![[0.0; 3]; len];

        if let Strategy::PartitionedOls { config, .. } = self.strategy {
            let key = OlsKernelKey::new(self.settings, self.pixel_um, self.full_dims, T::IS_F32);
            let CachedOlsKernel {
                inv_norm,
                shared_octant,
            } = cache
                .get_or_build_ols_kernel::<T>(key, &kernel, cancelled)
                .ok_or(DiffusionError::Cancelled)?;
            report(0.1);
            ols::convolve_windowed_ols::<T, S>(
                &mut out,
                self.out_rect,
                &kernel,
                inv_norm,
                shared_octant,
                self.full_dims,
                config,
                source,
                cache,
                cancelled,
                &mut |fraction| report(0.1 + 0.9 * fraction),
            )?;
            return Ok(out);
        }

        let settings = self.settings;
        let pixel_um = self.pixel_um;
        let full_dims = self.full_dims;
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
        let span_w = max_x - min_x + 1;
        let span_h = max_y - min_y + 1;

        // Materialize the halo window once: via block cache for expensive sources,
        // or a single contiguous rectangle for inexpensive sources.
        enum HaloData {
            Cached(BlockWindow),
            Contiguous {
                min_x: u32,
                min_y: u32,
                stride: usize,
                pixels: Vec<Channels>,
            },
        }
        impl HaloData {
            #[inline]
            fn sample(&self, sx: u32, sy: u32) -> Channels {
                match self {
                    Self::Cached(win) => win.sample(sx, sy),
                    Self::Contiguous {
                        min_x,
                        min_y,
                        stride,
                        pixels,
                    } => pixels[(sy - min_y) as usize * *stride + (sx - min_x) as usize],
                }
            }
        }

        let halo_data = if source.is_expensive() {
            HaloData::Cached(cache.prepare_window(
                [min_x, min_y, span_w, span_h],
                full_dims,
                source,
                cancelled,
            )?)
        } else {
            let mut pixels = vec![[0.0; 3]; span_w as usize * span_h as usize];
            source.fill_finite_rect([min_x, min_y, span_w, span_h], &mut pixels, cancelled)?;
            HaloData::Contiguous {
                min_x,
                min_y,
                stride: span_w as usize,
                pixels,
            }
        };

        let ch_scale = if T::IS_F32 {
            match &halo_data {
                HaloData::Contiguous { pixels, .. } => f32_channel_scales(pixels, cancelled)?,
                HaloData::Cached(win) => {
                    let max_abs = (min_y..=max_y)
                        .into_par_iter()
                        .try_fold(
                            || [0.0_f64; 3],
                            |mut acc, sy| {
                                check_cancelled(cancelled)
                                    .map_err(|_| DiffusionError::Cancelled)?;
                                for sx in min_x..=max_x {
                                    let p = win.sample(sx, sy);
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
                    max_abs.map(f32_safe_scale)
                }
            }
        } else {
            [1.0; 3]
        };
        let ch_inv_scale = ch_scale.map(|s| 1.0 / s);

        out.par_chunks_exact_mut(ow_u)
            .enumerate()
            .try_for_each(|(dy, row)| {
                check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
                let gy = oy + dy as u32;
                for (dx, dst) in row.iter_mut().enumerate() {
                    *dst = halo_data.sample(ox + dx as u32, gy);
                }
                Ok::<_, DiffusionError>(())
            })?;

        report(0.15);
        let plan = FftPlan2d::<T>::new(buf_w, buf_h);
        let key = PsfCacheKey::new(settings, pixel_um, full_dims, &plan);
        let mut psf =
            PsfSource::new(&kernel, &plan, key, cancelled).ok_or(DiffusionError::Cancelled)?;
        let keep = 1.0 - kernel.p_s;
        let scale = ch_scale.map(|s| kernel.p_s * s * plan.inv_scale);
        plan.convolve_strips(
            StripGeometry {
                buf_w,
                buf_h,
                out_w: ow_u,
                out_h: oh_u,
                pad_left: r,
                pad_top: r,
                strip_rows: STRIP_ROWS,
            },
            &mut out,
            StripWriteback::Blend { keep, scale },
            cancelled,
            |c, y, _, row| {
                let sy = source_y[y];
                let inv_s = ch_inv_scale[c];
                for (slot, &sx) in row[..buf_w].iter_mut().zip(&source_x) {
                    *slot = T::cast_f64(halo_data.sample(sx, sy)[c] * inv_s);
                }
                row[buf_w..].fill(T::zero_val());
            },
            |c, col_major| psf.convolve(c, &kernel, &plan, col_major, cancelled),
            &mut |fraction| report(0.15 + 0.85 * fraction),
        )
        .ok_or(DiffusionError::Cancelled)?;
        Ok(out)
    }
}

impl InPlaceDiffusionPlan {
    pub(super) fn execute_in_place(
        self,
        pixels: &mut [Channels],
        cancelled: &AtomicBool,
        report: &mut dyn FnMut(f64),
    ) -> Option<()> {
        let InPlace(reflect) = self.mode;
        let [_, _, width, height] = self.out_rect;
        let (width, height) = (width as usize, height as usize);
        check_cancelled(cancelled).ok()?;
        assert_eq!(width.checked_mul(height), Some(pixels.len()));
        if !self.is_active() || pixels.is_empty() {
            return Some(());
        }
        let Some(kernel) = DiffusionKernel::new(self.settings, self.pixel_um, self.full_dims)
        else {
            return Some(());
        };
        sanitize_exposure(pixels, cancelled).ok()?;
        if let Strategy::PartitionedOls { config, .. } = self.strategy {
            let inv_norm = if kernel.shared_channels {
                [kernel.normalization::<1>(cancelled)?[0]; 3]
            } else {
                kernel.normalization::<3>(cancelled)?
            };
            report(0.1);
            let mut report_pass = |fraction| report(0.1 + 0.9 * fraction);
            return match self.budget.precision {
                PrecisionPolicy::PreviewF32 => ols::apply_in_place_ols::<f32>(
                    pixels,
                    width,
                    height,
                    &kernel,
                    inv_norm,
                    reflect,
                    config,
                    cancelled,
                    &mut report_pass,
                ),
                PrecisionPolicy::ExactF64 => ols::apply_in_place_ols::<f64>(
                    pixels,
                    width,
                    height,
                    &kernel,
                    inv_norm,
                    reflect,
                    config,
                    cancelled,
                    &mut report_pass,
                ),
            };
        }
        match self.budget.precision {
            PrecisionPolicy::PreviewF32 => apply_direct_typed::<f32>(
                pixels,
                [width, height],
                &kernel,
                self.settings,
                self.pixel_um,
                self.full_dims,
                reflect,
                cancelled,
                report,
            ),
            PrecisionPolicy::ExactF64 => apply_direct_typed::<f64>(
                pixels,
                [width, height],
                &kernel,
                self.settings,
                self.pixel_um,
                self.full_dims,
                reflect,
                cancelled,
                report,
            ),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_direct_typed<T: HasPsfCache>(
    pixels: &mut [Channels],
    [width, height]: [usize; 2],
    kernel: &DiffusionKernel,
    settings: DiffusionFilterSettings,
    pixel_um: f64,
    full_dims: [u32; 2],
    reflect: BoundaryReflect,
    cancelled: &AtomicBool,
    report: &mut dyn FnMut(f64),
) -> Option<()> {
    let r = kernel.radius;
    let pad_left = if reflect.left { r } else { 0 };
    let pad_top = if reflect.top { r } else { 0 };
    let [buf_w, buf_h] = reflect.padded_dims([width, height], r);
    let plan = FftPlan2d::<T>::new(buf_w, buf_h);
    let key = PsfCacheKey::new(settings, pixel_um, full_dims, &plan);
    let mut psf = PsfSource::new(kernel, &plan, key, cancelled)?;
    let source_x: Vec<_> = (0..buf_w)
        .map(|x| reflect_index(x as isize - pad_left as isize, width))
        .collect();
    let source_y = |y: usize| reflect_index(y as isize - pad_top as isize, height);
    let ch_scale = if T::IS_F32 {
        f32_channel_scales(pixels, cancelled).ok()?
    } else {
        [1.0; 3]
    };
    let ch_inv_scale = ch_scale.map(|s| 1.0 / s);
    let keep = 1.0 - kernel.p_s;
    let scale = ch_scale.map(|s| kernel.p_s * s * plan.inv_scale);

    plan.convolve_strips(
        StripGeometry {
            buf_w,
            buf_h,
            out_w: width,
            out_h: height,
            pad_left,
            pad_top,
            strip_rows: STRIP_ROWS,
        },
        pixels,
        StripWriteback::Blend { keep, scale },
        cancelled,
        |c, y, pixels, row| {
            let src_row = &pixels[source_y(y) * width..][..width];
            let inv_s = ch_inv_scale[c];
            for (slot, &x) in row[..buf_w].iter_mut().zip(&source_x) {
                *slot = T::cast_f64(src_row[x][c] * inv_s);
            }
            row[buf_w..].fill(T::zero_val());
        },
        |c, col_major| psf.convolve(c, kernel, &plan, col_major, cancelled),
        report,
    )
}

#[cfg(test)]
fn assert_normalized_progress(progress: &[f64]) {
    assert!(!progress.is_empty());
    assert!(
        progress.iter().all(|value| (0.0..=1.0).contains(value)),
        "{progress:?}"
    );
    assert!(
        progress.windows(2).all(|pair| pair[0] <= pair[1]),
        "{progress:?}"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    pub(super) fn test_window(spec: DiffusionSpec) -> WindowDiffusionPlan {
        test_window_with_coarse_transform(spec, 0)
    }

    pub(super) fn test_window_with_coarse_transform(
        spec: DiffusionSpec,
        coarse_bytes: u64,
    ) -> WindowDiffusionPlan {
        let support =
            DiffusionSupport::new(spec.settings, spec.pixel_um, spec.full_dims, spec.mode);
        WindowDiffusionPlan::admit_multiscale(spec, support, coarse_bytes, |_, _| {
            Ok(NearSourceScratch::default())
        })
        .unwrap()
        .unwrap_or_else(|| WindowDiffusionPlan::exact(spec, support))
    }

    #[test]
    fn leaf_ols_keeps_preview_precision_and_checks_the_effective_limit() {
        let spec = DiffusionSpec {
            settings: DiffusionFilterSettings {
                enabled: true,
                family: DiffusionFilterFamily::CineBloom,
                strength: 0.75,
                halo_warmth: -0.85,
                ..Default::default()
            },
            pixel_um: 32.6,
            full_dims: [4096, 3072],
            out_rect: [1400, 1200, 258, 258],
            mode: DiffusionMode::Exact,
            budget: DiffusionBudget::PREVIEW,
        };
        let support =
            DiffusionSupport::new(spec.settings, spec.pixel_um, spec.full_dims, spec.mode);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        pool.install(|| {
            let direct = WindowDiffusionPlan::exact(spec, support);
            assert!(matches!(direct.strategy, Strategy::DirectFft { .. }));
            assert_eq!(direct.budget.precision, PrecisionPolicy::ExactF64);
            let admit = |bytes| {
                WindowDiffusionPlan::admit_detail_leaf_exact(spec, support, None, bytes, |_, _| {
                    Ok(((), 0))
                })
            };
            let (ols, _, ()) = admit(72 << 20).unwrap();
            assert!(ols.uses_ols());
            assert_eq!(ols.budget.precision, PrecisionPolicy::PreviewF32);
            let floor = ols.with_ols_limit(0).windowed_scratch_bytes(0, false) + 258 * 258 * 24;
            assert_eq!(admit(floor).unwrap().1, floor);
            assert!(matches!(
                admit(floor - 1),
                Err(DiffusionError::WindowTooLarge)
            ));
        });
    }

    #[test]
    fn leaf_ols_readmits_expensive_source_and_does_not_retry_other_errors() {
        let spec = DiffusionSpec {
            settings: DiffusionFilterSettings {
                enabled: true,
                family: DiffusionFilterFamily::CineBloom,
                strength: 0.75,
                halo_warmth: 0.35,
                ..Default::default()
            },
            pixel_um: 6.0,
            full_dims: [6000, 4000],
            out_rect: [2000, 1500, 258, 258],
            mode: DiffusionMode::Exact,
            budget: DiffusionBudget::PREVIEW,
        };
        let support =
            DiffusionSupport::new(spec.settings, spec.pixel_um, spec.full_dims, spec.mode);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(6)
            .build()
            .unwrap();
        pool.install(|| {
            let mut available = Vec::new();
            let (window, peak, accepted_source) = WindowDiffusionPlan::admit_detail_leaf_exact(
                spec,
                support,
                Some(3),
                spec.budget.scratch_bytes,
                |dims, budget| {
                    assert_eq!(dims, [1536, 512]);
                    available.push(budget);
                    // The source plan is valid with enough scratch for its development.
                    let fill = 64 << 20;
                    if budget < fill {
                        return Err(DiffusionError::WindowTooLarge);
                    }
                    Ok((available.len(), fill))
                },
            )
            .unwrap();
            assert_eq!(available.len(), 2);
            assert_eq!(available[0], 0);
            assert_eq!(accepted_source, 2);
            assert!(window.uses_ols() && peak <= spec.budget.scratch_bytes);

            for error in [
                DiffusionError::Cancelled,
                DiffusionError::OutOfBudget,
                DiffusionError::SourceIo(io::Error::other("source read failed")),
                DiffusionError::InvalidPlan,
            ] {
                let kind = std::mem::discriminant(&error);
                let mut pending = Some(error);
                let result = WindowDiffusionPlan::admit_detail_leaf_exact::<()>(
                    spec,
                    support,
                    Some(3),
                    spec.budget.scratch_bytes,
                    |_, _| Err(pending.take().unwrap()),
                );
                assert_eq!(std::mem::discriminant(&result.unwrap_err()), kind);
            }
        });
    }

    struct SliceSource<'a> {
        pixels: &'a [Channels],
        width: u32,
        expensive: bool,
        calls: AtomicUsize,
    }

    impl DiffusionSource for SliceSource<'_> {
        fn fill_rect(
            &self,
            [rx, ry, rw, rh]: [u32; 4],
            dst: &mut [Channels],
            cancelled: &AtomicBool,
        ) -> Result<(), DiffusionError> {
            check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
            self.calls.fetch_add(1, Ordering::Relaxed);
            for dy in 0..rh {
                let start = ((ry + dy) * self.width + rx) as usize;
                let dst_start = (dy * rw) as usize;
                dst[dst_start..dst_start + rw as usize]
                    .copy_from_slice(&self.pixels[start..start + rw as usize]);
            }
            Ok(())
        }

        fn is_expensive(&self) -> bool {
            self.expensive
        }
    }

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
    fn diffusion_conserves_energy_in_f64_and_f32() {
        let width = 23;
        let height = 19;
        let pixel_um = 40.0;
        let cancelled = AtomicBool::new(false);
        let full_dims = [width as u32, height as u32];

        for (budget, tol) in [
            (DiffusionBudget::EXPORT_TILE, 1e-12),
            (DiffusionBudget::PREVIEW, 1e-6),
        ] {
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
                DiffusionPlan::for_in_place(
                    settings,
                    pixel_um,
                    full_dims,
                    full_dims,
                    BoundaryReflect::ALL,
                    budget,
                )
                .execute_in_place(&mut pixels, &cancelled, &mut |_| {})
                .unwrap();
                let max_err = pixels
                    .iter()
                    .flat_map(|p| p.iter().zip(uniform_color).map(|(a, b)| (a - b).abs()))
                    .fold(0.0_f64, f64::max);
                assert!(
                    max_err < tol,
                    "{family:?} {:?} uniform drift: {max_err:e}",
                    budget.precision
                );
            }
        }
    }

    #[test]
    fn f32_preview_matches_f64_exact_and_handles_extreme_hdr_scaling() {
        let width = 41_u32;
        let height = 35_u32;
        let pixel_um = 40.0;
        let cancelled = AtomicBool::new(false);
        let full_dims = [width, height];
        let settings = DiffusionFilterSettings {
            enabled: true,
            family: DiffusionFilterFamily::CineBloom,
            strength: 0.75,
            spatial_scale: 1.1,
            halo_warmth: 0.45,
        };

        for scale_factor in [1.0_f64, 1e40, 1e-30] {
            let mut src = vec![[0.0; 3]; (width * height) as usize];
            for y in 0..height {
                for x in 0..width {
                    src[(y * width + x) as usize] = [
                        (0.05 + 0.02 * x as f64) * scale_factor,
                        (0.08 + 0.03 * y as f64) * scale_factor,
                        (0.10 + 0.01 * (x + y) as f64) * scale_factor,
                    ];
                }
            }
            src[(17 * width + 20) as usize] =
                [8.0 * scale_factor, 6.0 * scale_factor, 5.0 * scale_factor];

            let mut exact = src.clone();
            DiffusionPlan::for_in_place(
                settings,
                pixel_um,
                full_dims,
                full_dims,
                BoundaryReflect::ALL,
                DiffusionBudget::EXPORT_TILE,
            )
            .execute_in_place(&mut exact, &cancelled, &mut |_| {})
            .unwrap();

            let mut preview = src.clone();
            DiffusionPlan::for_in_place(
                settings,
                pixel_um,
                full_dims,
                full_dims,
                BoundaryReflect::ALL,
                DiffusionBudget::PREVIEW,
            )
            .execute_in_place(&mut preview, &cancelled, &mut |_| {})
            .unwrap();

            let max_rel = exact
                .iter()
                .zip(&preview)
                .flat_map(|(e, p)| {
                    e.iter().zip(p.iter()).map(|(&ev, &pv)| {
                        assert!(
                            pv.is_finite(),
                            "scale={scale_factor:e} produced non-finite {pv}"
                        );
                        (ev - pv).abs() / ev.abs().max(scale_factor)
                    })
                })
                .fold(0.0_f64, f64::max);
            assert!(
                max_rel < 2e-6,
                "scale={scale_factor:e}: f32 vs f64 max_rel={max_rel:e}"
            );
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
                DiffusionPlan::for_in_place(
                    settings,
                    pixel_um,
                    full_dims,
                    full_dims,
                    BoundaryReflect::ALL,
                    DiffusionBudget::EXPORT_TILE,
                )
                .execute_in_place(&mut fft_out, &cancelled, &mut |_| {})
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
        let cache = PsfCache::<f64>::default();
        let cancelled = AtomicBool::new(false);
        let plan = FftPlan2d::<f64>::new(32, 30);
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
        use std::sync::mpsc;

        let cache = PsfCache::<f64>::default();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let leader_cancelled = AtomicBool::new(false);
        let waiter_cancelled = AtomicBool::new(false);
        let dims = [24, 20];
        let pixel_um = 40.0;
        let plan = FftPlan2d::<f64>::new(32, 30);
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
        let cache = PsfCache::<f64>::default();
        let cancelled = AtomicBool::new(false);
        let plan = FftPlan2d::<f64>::new(32, 30);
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
                        let kernel = DiffusionKernel::new(
                            DiffusionFilterSettings {
                                family: DiffusionFilterFamily::CineBloom,
                                ..settings
                            },
                            pixel_um,
                            dims,
                        )?;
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
    fn single_flight_quota_counts_evicted_readers_and_entry_boundary() {
        let capacity = 16;
        let quota = ByteQuota::new(capacity);
        let cache = SingleFlightCache::<u32, Vec<u8>, 1>::new(capacity);
        let cancelled = AtomicBool::new(false);
        let load = |key, bytes| {
            cache.get_or_try_compute(
                key,
                &cancelled,
                &quota,
                CacheFootprint::new(bytes, 0),
                || Ok(vec![0; bytes as usize]),
            )
        };
        for size in [capacity - 1, capacity] {
            let value = load(1, size).unwrap();
            assert_eq!(value.len() as u64, size);
            assert!(Arc::ptr_eq(&value, &cache.lookup(1).unwrap()));
            drop(value);
            cache.evict_idle();
        }
        assert!(matches!(
            load(1, capacity + 1),
            Err(DiffusionError::OutOfBudget)
        ));
        let old = load(2, 8).unwrap();
        let new = load(3, 8).unwrap();
        assert!(cache.lookup(2).is_none());
        assert_eq!(old.len(), 8);
        assert!(matches!(load(4, 1), Err(DiffusionError::OutOfBudget)));
        drop(old);
        assert!(load(4, 1).is_ok());
        assert_eq!(new.len(), 8);
        drop(new);
        cache.evict_idle();
        assert_eq!(quota.used.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn single_flight_admits_different_keys_by_peak_and_does_not_publish_stale_builds() {
        use std::sync::mpsc;
        let quota = ByteQuota::new(16);
        let cache = SingleFlightCache::<u32, u32, 1>::new(12);
        let cancelled = AtomicBool::new(false);
        let (started, running) = mpsc::channel();
        let (resume, finish) = mpsc::channel();
        std::thread::scope(|scope| {
            let (shared_cache, shared_quota, token) = (&cache, &quota, &cancelled);
            let leader = scope.spawn(move || {
                shared_cache.get_or_try_compute(
                    1,
                    token,
                    shared_quota,
                    CacheFootprint::new(4, 8),
                    || {
                        started.send(()).unwrap();
                        finish.recv().unwrap();
                        Ok(1)
                    },
                )
            });
            running.recv().unwrap();
            let disallowed =
                cache.get_or_try_compute(2, &cancelled, &quota, CacheFootprint::new(4, 1), || {
                    panic!("over-quota build")
                });
            assert!(matches!(disallowed, Err(DiffusionError::OutOfBudget)));
            let worker = rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .unwrap();
            let bypass_cancelled = AtomicBool::new(false);
            let bypass = worker.install(|| {
                cache.get_or_try_compute(
                    1,
                    &bypass_cancelled,
                    &quota,
                    CacheFootprint::new(4, 0),
                    || {
                        bypass_cancelled.store(true, Ordering::Relaxed);
                        Ok(0)
                    },
                )
            });
            assert!(matches!(bypass, Err(DiffusionError::Cancelled)));
            assert!(cache.lookup(1).is_none());
            let newer = cache
                .get_or_try_compute(2, &cancelled, &quota, CacheFootprint::new(4, 0), || Ok(2))
                .unwrap();
            resume.send(()).unwrap();
            let older = leader.join().unwrap().unwrap();
            assert_eq!(older.data, 1);
            assert_eq!(newer.data, 2);
            assert!(Arc::ptr_eq(&cache.lookup(2).unwrap(), &newer));
            assert!(cache.lookup(1).is_none());
        });
    }

    #[test]
    fn cancellation_interrupts_an_in_flight_fft_pass() {
        let plan = FftPlan2d::<f64>::new(64, 64);
        let cancelled = AtomicBool::new(false);
        let mut rows = vec![Complex::default(); plan.half_w * 64];
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| {
                let result = plan.real_rows_forward(&mut rows, &cancelled, |y, buf| {
                    assert_eq!(y, 0, "cancelled rows must not start another FFT");
                    buf[0] = 1.0;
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
        DiffusionPlan::for_in_place(
            settings,
            pixel_um,
            full_dims,
            full_dims,
            BoundaryReflect::ALL,
            DiffusionBudget::EXPORT_TILE,
        )
        .execute_in_place(&mut full, &cancelled, &mut |_| {})
        .unwrap();

        let r = radius_px(settings, pixel_um, full_dims);
        let source = SliceSource {
            pixels: &src,
            width,
            expensive: false,
            calls: AtomicUsize::new(0),
        };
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
            DiffusionPlan::for_in_place(
                settings,
                pixel_um,
                full_dims,
                [rw, rh],
                BoundaryReflect::for_tile([rx, ry, rw, rh], full_dims),
                DiffusionBudget::EXPORT_TILE,
            )
            .execute_in_place(&mut tile, &cancelled, &mut |_| {})
            .unwrap();

            let plan = test_window(DiffusionSpec {
                settings,
                pixel_um,
                full_dims,
                out_rect: [ix, iy, iw, ih],
                mode: DiffusionMode::Exact,
                budget: DiffusionBudget::EXPORT_TILE,
            });
            let windowed = plan
                .execute_windowed(&source, None, None, &cancelled, &mut |_| {})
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
    fn partitioned_ols_matches_direct_fft_in_f64_and_f32_bundled() {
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
            DiffusionPlan::for_in_place(
                settings,
                pixel_um,
                full_dims,
                full_dims,
                BoundaryReflect::ALL,
                DiffusionBudget::EXPORT_TILE,
            )
            .execute_in_place(&mut direct, &cancelled, &mut |_| {})
            .unwrap();

            let mut in_place_ols = src.clone();
            ols::apply_in_place_ols::<f64>(
                &mut in_place_ols,
                width as usize,
                height as usize,
                &kernel,
                inv_norm,
                BoundaryReflect::ALL,
                16,
                &cancelled,
                &mut |_| {},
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

            for rect in [
                [0, 0, 35, 29],
                [19, 13, 67, 41],
                [70, 45, 35, 29],
                [0, 0, 35, 12],
            ] {
                let [ox, oy, ow, oh] = rect;
                for expensive in [false, true] {
                    // ExactF64 sequential OLS
                    let source_f64 = SliceSource {
                        pixels: &src,
                        width,
                        expensive,
                        calls: AtomicUsize::new(0),
                    };
                    let mut ols_f64 = vec![[0.0; 3]; (ow * oh) as usize];
                    let mut progress_f64 = Vec::new();
                    let mut cache = InternalBlockCache::default();
                    ols::convolve_windowed_ols::<f64, _>(
                        &mut ols_f64,
                        rect,
                        &kernel,
                        inv_norm,
                        None,
                        full_dims,
                        16,
                        &source_f64,
                        &mut cache,
                        &cancelled,
                        &mut |fraction| progress_f64.push(fraction),
                    )
                    .unwrap();
                    assert_normalized_progress(&progress_f64);

                    // PreviewF32 3-channel bundled OLS
                    let source_f32 = SliceSource {
                        pixels: &src,
                        width,
                        expensive,
                        calls: AtomicUsize::new(0),
                    };
                    let mut ols_f32 = vec![[0.0; 3]; (ow * oh) as usize];
                    let mut progress_f32 = Vec::new();
                    let mut cache32 = InternalBlockCache::default();
                    ols::convolve_windowed_ols::<f32, _>(
                        &mut ols_f32,
                        rect,
                        &kernel,
                        inv_norm,
                        None,
                        full_dims,
                        16,
                        &source_f32,
                        &mut cache32,
                        &cancelled,
                        &mut |fraction| progress_f32.push(fraction),
                    )
                    .unwrap();
                    assert_normalized_progress(&progress_f32);
                    if !expensive {
                        // Bundled f32 should perform significantly fewer fill_rect calls than 3-pass f64.
                        assert!(
                            source_f32.calls.load(Ordering::Relaxed)
                                < source_f64.calls.load(Ordering::Relaxed),
                            "bundled f32 calls={} vs f64 calls={}",
                            source_f32.calls.load(Ordering::Relaxed),
                            source_f64.calls.load(Ordering::Relaxed)
                        );
                    }

                    let mut max_f64_err = 0.0_f64;
                    let mut max_f32_err = 0.0_f64;
                    for dy in 0..oh {
                        for dx in 0..ow {
                            let exp = direct[((oy + dy) * width + (ox + dx)) as usize];
                            let g64 = ols_f64[(dy * ow + dx) as usize];
                            let g32 = ols_f32[(dy * ow + dx) as usize];
                            for c in 0..3 {
                                max_f64_err = max_f64_err.max((g64[c] - exp[c]).abs());
                                max_f32_err = max_f32_err.max((g32[c] - exp[c]).abs());
                            }
                        }
                    }
                    assert!(
                        max_f64_err < 1e-12,
                        "{:?} f64 OLS rect {rect:?} expensive={expensive} max_err={max_f64_err:e}",
                        settings.family
                    );
                    assert!(
                        max_f32_err < 1e-5,
                        "{:?} f32 OLS rect {rect:?} expensive={expensive} max_err={max_f32_err:e}",
                        settings.family
                    );
                }
            }
        }
    }

    #[test]
    fn uncached_psf_source_matches_cached_spectrum_for_shared_and_tinted_kernels() {
        let dims = [24_u32, 20];
        let pixel_um = 40.0;
        let cancelled = AtomicBool::new(false);
        let plan = FftPlan2d::<f64>::new(40, 36);
        let base_cols: Vec<Complex<f64>> = (0..plan.half_w * plan.ny)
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

            let mut cached = PsfSource::new(
                &kernel,
                &plan,
                PsfCacheKey::new(settings, pixel_um, dims, &plan),
                &cancelled,
            )
            .unwrap();
            assert!(matches!(cached, PsfSource::Spectrum(_)));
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
                    max_err < 1e-11,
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
        for is_f32 in [false, true] {
            for ([w, h], pixel_um) in [
                ([6000, 4000], 6.0),
                ([8988, 5992], 4.0),
                ([9504, 6336], 3.79),
            ] {
                let r = radius_px(settings, pixel_um, [w, h]);
                assert!(r >= 1999, "expected large radius, got {r}");
                for tile_w in [512, 1536, 3072, w] {
                    let bytes = ols::Config::new(u64::MAX).working_bytes(
                        tile_w,
                        h.min(1024),
                        r as usize,
                        false,
                        is_f32,
                    );
                    assert!(
                        bytes <= DIRECT_FFT_BUDGET_BYTES,
                        "is_f32={is_f32} {w}x{h} tile_w={tile_w}: scratch_bytes={bytes} exceeds {DIRECT_FFT_BUDGET_BYTES}"
                    );
                    for threads in [1, 16, 64, 256] {
                        let bytes = ols::Config::new(u64::MAX).working_bytes_with_threads(
                            tile_w,
                            h.min(1024),
                            r as usize,
                            threads,
                            false,
                            is_f32,
                        );
                        assert!(
                            bytes <= DIRECT_FFT_BUDGET_BYTES,
                            "is_f32={is_f32} {w}x{h} tile_w={tile_w} threads={threads}: scratch_bytes={bytes} exceeds {DIRECT_FFT_BUDGET_BYTES}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn f32_safe_scale_handles_subnormals_zero_and_extreme_hdr() {
        for value in [
            0.0_f64,
            -0.0,
            1e-315,
            f64::MIN_POSITIVE / 16.0,
            f64::MIN_POSITIVE,
            1e-30,
            1e-10,
            1.0,
            1e10,
            1e40,
            1e308,
        ] {
            let scale = f32_safe_scale(value);
            assert!(
                scale.is_finite() && scale > 0.0,
                "value={value:e} scale={scale:e}"
            );
            let inv = 1.0 / scale;
            assert!(inv.is_finite(), "value={value:e} inv={inv:e}");
            let scaled = (value * inv) as f32;
            assert!(scaled.is_finite(), "value={value:e} scaled={scaled:e}");
        }
    }

    #[test]
    fn bundled_ols_keeps_dark_output_independent_of_another_slots_hdr() {
        let dims = [2048, 2048];
        let mut pixels = vec![[1e-12; 3]; 2048 * 2048];
        let settings = DiffusionFilterSettings {
            enabled: true,
            ..DiffusionFilterSettings::default()
        };
        let kernel = DiffusionKernel::new(settings, 100_000.0, dims).unwrap();
        assert_eq!(kernel.radius, 5);
        let cancelled = AtomicBool::new(false);
        let norm = kernel.normalization::<3>(&cancelled).unwrap();
        let mut reference = vec![[0.0; 3]; 512 * 512];
        for (mixed, local_check) in [(true, 512 * 512), (false, 512)] {
            if !mixed {
                // No nonzero dark sample in the lower input block. Each block fits
                // f32 by itself, so this case must exercise independent slot scaling.
                pixels[518 * 2048..].fill([0.0; 3]);
            }
            pixels[(512 + 900) * 2048 + 700] = [1e40, 1e33, 1e37];
            for expensive in [false, true] {
                let source = SliceSource {
                    pixels: &pixels,
                    width: dims[0],
                    expensive,
                    calls: AtomicUsize::new(0),
                };
                let mut grouped = vec![[0.0; 3]; 512 * 1024];
                ols::convolve_windowed_ols::<f32, _>(
                    &mut grouped,
                    [512, 512, 512, 1024],
                    &kernel,
                    norm,
                    None,
                    dims,
                    512,
                    &source,
                    &mut InternalBlockCache::default(),
                    &cancelled,
                    &mut |_| {},
                )
                .unwrap();
                ols::convolve_windowed_ols::<f32, _>(
                    &mut reference,
                    [512, 512, 512, 512],
                    &kernel,
                    norm,
                    None,
                    dims,
                    512,
                    &source,
                    &mut InternalBlockCache::default(),
                    &cancelled,
                    &mut |_| {},
                )
                .unwrap();
                // The exact normalized spatial convolution of this constant halo is the constant.
                for (grouped, separate) in grouped[..local_check].iter().zip(&reference) {
                    for (&actual, &single) in grouped.iter().zip(separate) {
                        assert!(
                            (actual / 1e-12 - 1.0).abs() < 2e-5,
                            "dark result {actual:e}"
                        );
                        assert!(((actual - single) / 1e-12).abs() < 2e-5);
                    }
                }
            }
        }
    }

    #[test]
    fn bundled_f32_ols_handles_dark_tile_with_bright_hdr_halo_without_nan() {
        let width = 80_u32;
        let height = 64_u32;
        let pixel_um = 20.0;
        let full_dims = [width, height];
        let cancelled = AtomicBool::new(false);
        let settings = DiffusionFilterSettings {
            enabled: true,
            family: DiffusionFilterFamily::CineBloom,
            strength: 1.0,
            spatial_scale: 0.36,
            halo_warmth: 0.4,
        };
        let kernel = DiffusionKernel::new(settings, pixel_um, full_dims).unwrap();
        let inv_norm = kernel.normalization::<3>(&cancelled).unwrap();

        // Dark interior tile [0..32, 0..32], bright HDR spikes outside it in the halo.
        let out_rect = [0_u32, 0, 32, 32];
        for (dark_floor, halo_peak) in [(0.0_f64, 1000.0_f64), (1e-30, 1e40), (0.0, 1e40)] {
            let mut src = vec![[dark_floor; 3]; (width * height) as usize];
            src[(40 * width + 42) as usize] = [halo_peak, halo_peak * 0.5, halo_peak * 0.25];
            src[(10 * width + 45) as usize] = [halo_peak * 0.8, halo_peak, halo_peak * 0.6];

            let mut exact = src.clone();
            DiffusionPlan::for_in_place(
                settings,
                pixel_um,
                full_dims,
                full_dims,
                BoundaryReflect::ALL,
                DiffusionBudget::EXPORT_TILE,
            )
            .execute_in_place(&mut exact, &cancelled, &mut |_| {})
            .unwrap();

            for expensive in [false, true] {
                let source = SliceSource {
                    pixels: &src,
                    width,
                    expensive,
                    calls: AtomicUsize::new(0),
                };
                let mut ols_out = vec![[0.0; 3]; (32 * 32) as usize];
                let mut cache = InternalBlockCache::default();
                ols::convolve_windowed_ols::<f32, _>(
                    &mut ols_out,
                    out_rect,
                    &kernel,
                    inv_norm,
                    None,
                    full_dims,
                    16,
                    &source,
                    &mut cache,
                    &cancelled,
                    &mut |_| {},
                )
                .unwrap();

                let mut max_rel = 0.0_f64;
                let mut max_peak_rel = 0.0_f64;
                for dy in 0..32 {
                    for dx in 0..32 {
                        let got = ols_out[(dy * 32 + dx) as usize];
                        let exp = exact[(dy * width + dx) as usize];
                        for c in 0..3 {
                            assert!(
                                got[c].is_finite(),
                                "dark={dark_floor:e} peak={halo_peak:e} expensive={expensive} non-finite at ({dx},{dy}) c={c}: {}",
                                got[c]
                            );
                            let err = (got[c] - exp[c]).abs();
                            max_peak_rel = max_peak_rel.max(err / halo_peak);
                            let denom = exp[c].abs().max(halo_peak * 1e-5).max(1e-30);
                            max_rel = max_rel.max(err / denom);
                        }
                    }
                }
                assert!(
                    max_peak_rel < 1e-6 && max_rel < 5e-4,
                    "dark={dark_floor:e} peak={halo_peak:e} expensive={expensive}: max_peak_rel={max_peak_rel:e} max_rel={max_rel:e}"
                );
            }
        }
    }

    #[test]
    fn diffusion_plan_strategies_are_self_consistent_across_window_and_in_place() {
        let cancelled = AtomicBool::new(false);
        let dims @ [w, h] = [48_u32, 40];
        let pixel_um = 40.0;
        let mut src = vec![[0.0; 3]; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                src[(y * w + x) as usize] = [
                    0.1 + 0.01 * f64::from(x),
                    0.15 + 0.01 * f64::from(y),
                    0.2 + 0.005 * f64::from(x ^ y),
                ];
            }
        }
        src[(15 * w + 20) as usize] = [6.0, 5.0, 4.0];
        let source = SliceSource {
            pixels: &src,
            width: w,
            expensive: false,
            calls: AtomicUsize::new(0),
        };

        // 1. Inactive strategy (disabled filter)
        let inactive = DiffusionFilterSettings::default();
        let win_inactive = test_window(DiffusionSpec {
            settings: inactive,
            pixel_um,
            full_dims: dims,
            out_rect: [0, 0, w, h],
            mode: DiffusionMode::Exact,
            budget: DiffusionBudget::EXPORT_TILE,
        });
        assert!(!win_inactive.is_active());
        assert_eq!(win_inactive.local_pad_px(), 0);
        assert_eq!(win_inactive.windowed_scratch_bytes(0, false), 0);
        let mut progress = Vec::new();
        let out_inactive = win_inactive
            .execute_windowed(&source, None, None, &cancelled, &mut |fraction| {
                progress.push(fraction)
            })
            .unwrap();
        assert!(progress.is_empty());
        assert_eq!(out_inactive, src);

        let ip_inactive = DiffusionPlan::for_in_place(
            inactive,
            pixel_um,
            dims,
            dims,
            BoundaryReflect::ALL,
            DiffusionBudget::EXPORT_TILE,
        );
        assert!(!ip_inactive.is_active());
        assert_eq!(ip_inactive.in_place_scratch_bytes(), 0);
        let mut buf = src.clone();
        let mut progress = Vec::new();
        ip_inactive
            .execute_in_place(&mut buf, &cancelled, &mut |fraction| {
                progress.push(fraction)
            })
            .unwrap();
        assert!(progress.is_empty());
        assert_eq!(buf, src);

        // 2. DirectFft vs PartitionedOls (both windowed & in-place)
        let active = DiffusionFilterSettings {
            enabled: true,
            family: DiffusionFilterFamily::CineBloom,
            strength: 0.75,
            spatial_scale: 1.0,
            halo_warmth: 0.35,
        };
        let ip_direct = DiffusionPlan::for_in_place(
            active,
            pixel_um,
            dims,
            dims,
            BoundaryReflect::ALL,
            DiffusionBudget::EXPORT_TILE,
        );
        assert!(ip_direct.is_active() && !ip_direct.uses_ols() && !ip_direct.is_multiscale());
        assert!(ip_direct.local_pad_px() > 0 && ip_direct.in_place_scratch_bytes() > 0);
        let mut direct_buf = src.clone();
        let mut progress = Vec::new();
        ip_direct
            .execute_in_place(&mut direct_buf, &cancelled, &mut |fraction| {
                progress.push(fraction)
            })
            .unwrap();
        assert_normalized_progress(&progress);

        let tight = DiffusionBudget {
            scratch_bytes: 1,
            precision: PrecisionPolicy::ExactF64,
        };
        let ip_ols =
            DiffusionPlan::for_in_place(active, pixel_um, dims, dims, BoundaryReflect::ALL, tight);
        assert!(ip_ols.is_active() && ip_ols.uses_ols() && !ip_ols.is_multiscale());
        assert!(ip_ols.in_place_scratch_bytes() > 0);
        let mut ols_buf = src.clone();
        let mut progress = Vec::new();
        ip_ols
            .execute_in_place(&mut ols_buf, &cancelled, &mut |fraction| {
                progress.push(fraction)
            })
            .unwrap();
        assert_normalized_progress(&progress);
        let max_ip_err = direct_buf
            .iter()
            .zip(&ols_buf)
            .flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs()))
            .fold(0.0_f64, f64::max);
        assert!(
            max_ip_err < 1e-12,
            "in-place OLS vs Direct err={max_ip_err:e}"
        );

        let win_ols = test_window(DiffusionSpec {
            settings: active,
            pixel_um,
            full_dims: dims,
            out_rect: [8, 6, 24, 20],
            mode: DiffusionMode::Exact,
            budget: tight,
        });
        assert!(win_ols.is_active() && win_ols.uses_ols() && !win_ols.is_multiscale());
        assert!(win_ols.windowed_scratch_bytes(0, false) > 0);
        let mut progress = Vec::new();
        let win_ols_out = win_ols
            .execute_windowed(&source, None, None, &cancelled, &mut |fraction| {
                progress.push(fraction)
            })
            .unwrap();
        assert_normalized_progress(&progress);
        for dy in 0..20 {
            for dx in 0..24 {
                let got = win_ols_out[(dy * 24 + dx) as usize];
                let exp = direct_buf[((6 + dy) * w + (8 + dx)) as usize];
                for c in 0..3 {
                    assert!((got[c] - exp[c]).abs() < 1e-12);
                }
            }
        }

        // 3. Multiscale strategy: near+far and pure far-field (near_mask == 0 => local_pad_px == 0)
        // `full_r_native` is capped below `min(w, h) / 2`, so `>= 320` allows `full_r_native > 128`.
        let ms_dims @ [mw, mh] = [320_u32, 320];
        let ms_src = vec![[0.25, 0.35, 0.45]; (mw * mh) as usize];
        let ms_source = SliceSource {
            pixels: &ms_src,
            width: mw,
            expensive: false,
            calls: AtomicUsize::new(0),
        };
        let cache = DiffusionCache::default();
        let sample_native = |x: u32, y: u32| ms_src[(y * mw + x) as usize];
        for (scale, expect_near_pad_zero) in [(1.0_f64, false), (4.0_f64, true)] {
            let ms_settings = DiffusionFilterSettings {
                enabled: true,
                family: DiffusionFilterFamily::CineBloom,
                strength: 0.75,
                spatial_scale: scale,
                halo_warmth: 0.25,
            };
            let ms_pixel_um = if expect_near_pad_zero { 0.8 } else { 4.5 };
            let ms_plan = test_window(DiffusionSpec {
                settings: ms_settings,
                pixel_um: ms_pixel_um,
                full_dims: ms_dims,
                out_rect: [32, 32, 64, 64],
                mode: DiffusionMode::MultiscalePreview {
                    native_dims: ms_dims,
                    native_pixel_um: ms_pixel_um,
                    stride: 1,
                },
                budget: DiffusionBudget::PREVIEW,
            });
            assert!(ms_plan.is_active() && ms_plan.is_multiscale() && !ms_plan.uses_ols());
            assert_eq!(ms_plan.local_pad_px() == 0, expect_near_pad_zero);
            let ctx = FarFieldContext {
                cache: &cache,
                source_id: DiffusionSourceId {
                    view_tag: 0,
                    native_dims: ms_dims,
                    origin: SpatialOrigin {
                        x: 0,
                        y: 0,
                        coord_step: 1,
                    },
                    stage: DiffusionStageKey::Camera {
                        film_index: 0,
                        auto_exposure_scale_bits: 1.0_f64.to_bits(),
                        camera_scale_bits: 1.0_f64.to_bits(),
                    },
                },
                coarse_input: CoarseInput::DownsampleThenTransform {
                    sample_native: &sample_native,
                    transform: &|l1, _dims, _factor, _c| {
                        for p in l1 {
                            *p = [p[0] * 1.0, p[1] * 1.0, p[2] * 1.0];
                        }
                        Ok(())
                    },
                },
            };
            let mut progress = Vec::new();
            let out = ms_plan
                .execute_windowed(&ms_source, Some(ctx), None, &cancelled, &mut |fraction| {
                    progress.push(fraction)
                })
                .unwrap();
            assert_normalized_progress(&progress);
            assert!(out.iter().all(|p| p.iter().all(|v| v.is_finite())));
        }
    }

    #[test]
    fn ols_block_cache_reuses_kernel_and_exposure_blocks_across_windows() {
        let dims @ [w, h] = [64_u32, 48];
        let pixel_um = 40.0;
        let cancelled = AtomicBool::new(false);
        let src: Vec<Channels> = (0..(w * h) as usize)
            .map(|i| {
                let x = (i as u32 % w) as f64;
                let y = (i as u32 / w) as f64;
                [0.1 + 0.01 * x, 0.2 + 0.01 * y, 0.15 + 0.005 * (x + y)]
            })
            .collect();
        let tight = DiffusionBudget {
            scratch_bytes: 1,
            precision: PrecisionPolicy::ExactF64,
        };

        for (family, warmth, expect_shared) in [
            (DiffusionFilterFamily::Glimmerglass, 0.0_f64, true),
            (DiffusionFilterFamily::CineBloom, 0.4_f64, false),
        ] {
            let settings = DiffusionFilterSettings {
                enabled: true,
                family,
                strength: 0.75,
                spatial_scale: 0.5,
                halo_warmth: warmth,
            };
            let mut direct = src.clone();
            DiffusionPlan::for_in_place(
                settings,
                pixel_um,
                dims,
                dims,
                BoundaryReflect::ALL,
                DiffusionBudget::full_frame(PrecisionPolicy::ExactF64),
            )
            .execute_in_place(&mut direct, &cancelled, &mut |_| {})
            .unwrap();

            let win_a = test_window(DiffusionSpec {
                settings,
                pixel_um,
                full_dims: dims,
                out_rect: [0, 0, 32, 48],
                mode: DiffusionMode::Exact,
                budget: tight,
            });
            let win_b = test_window(DiffusionSpec {
                settings,
                pixel_um,
                full_dims: dims,
                out_rect: [32, 0, 32, 48],
                mode: DiffusionMode::Exact,
                budget: tight,
            });
            assert!(win_a.uses_exact_f64_ols() && win_b.uses_exact_f64_ols());
            assert_eq!(win_a.ols_kernel_cache_bytes() > 0, expect_shared);

            let cached_source = SliceSource {
                pixels: &src,
                width: w,
                expensive: true,
                calls: AtomicUsize::new(0),
            };
            let mut cache = InternalBlockCache::default();
            let out_a = win_a
                .execute_windowed(
                    &cached_source,
                    None,
                    Some(&mut cache),
                    &cancelled,
                    &mut |_| {},
                )
                .unwrap();
            let first_entry = cache.ols_kernel.as_ref().expect("OLS kernel cached");
            let first_octant = first_entry.shared_octant.as_ref().map(|oct| match oct {
                OlsOctantData::F64(arc) => Arc::clone(arc),
                OlsOctantData::F32(_) => panic!("expected f64 octant"),
            });
            assert_eq!(first_octant.is_some(), expect_shared);

            let out_b = win_b
                .execute_windowed(
                    &cached_source,
                    None,
                    Some(&mut cache),
                    &cancelled,
                    &mut |_| {},
                )
                .unwrap();
            let second_entry = cache.ols_kernel.as_ref().expect("OLS kernel retained");
            if let Some(first_arc) = first_octant {
                let Some(OlsOctantData::F64(second_arc)) = &second_entry.shared_octant else {
                    panic!("expected shared f64 octant to stay cached");
                };
                assert!(
                    Arc::ptr_eq(&first_arc, second_arc),
                    "second window must reuse cached shared octant allocation"
                );
            }

            let uncached_source = SliceSource {
                pixels: &src,
                width: w,
                expensive: false,
                calls: AtomicUsize::new(0),
            };
            let uncached_a = win_a
                .execute_windowed(&uncached_source, None, None, &cancelled, &mut |_| {})
                .unwrap();
            let uncached_b = win_b
                .execute_windowed(&uncached_source, None, None, &cancelled, &mut |_| {})
                .unwrap();

            assert_eq!(out_a, uncached_a);
            assert_eq!(out_b, uncached_b);
            assert!(
                cached_source.calls.load(Ordering::Relaxed)
                    < uncached_source.calls.load(Ordering::Relaxed),
                "cached source calls={} should be fewer than uncached calls={}",
                cached_source.calls.load(Ordering::Relaxed),
                uncached_source.calls.load(Ordering::Relaxed),
            );
            for (rect, out) in [([0_u32, 0, 32, 48], &out_a), ([32, 0, 32, 48], &out_b)] {
                let [ox, oy, ow, oh] = rect;
                for dy in 0..oh {
                    for dx in 0..ow {
                        let got = out[(dy * ow + dx) as usize];
                        let exp = direct[((oy + dy) * w + (ox + dx)) as usize];
                        for c in 0..3 {
                            assert!((got[c] - exp[c]).abs() < 1e-12);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn ols_cache_clears_on_strategy_switch_key_change_and_f32_range_retry() {
        let dims @ [w, h] = [64_u32, 40];
        let pixel_um = 40.0;
        let cancelled = AtomicBool::new(false);
        let src: Vec<Channels> = (0..(w * h) as usize)
            .map(|i| {
                let x = (i as u32 % w) as f64;
                let y = (i as u32 / w) as f64;
                [0.1 + 0.005 * x, 0.2 + 0.004 * y, 0.15 + 0.003 * (x + y)]
            })
            .collect();
        let settings = DiffusionFilterSettings {
            enabled: true,
            family: DiffusionFilterFamily::Glimmerglass,
            strength: 0.75,
            spatial_scale: 0.5,
            halo_warmth: 0.0,
        };

        let mut direct_ref = src.clone();
        DiffusionPlan::for_in_place(
            settings,
            pixel_um,
            dims,
            dims,
            BoundaryReflect::ALL,
            DiffusionBudget::full_frame(PrecisionPolicy::ExactF64),
        )
        .execute_in_place(&mut direct_ref, &cancelled, &mut |_| {})
        .unwrap();

        let ols_win = test_window(DiffusionSpec {
            settings,
            pixel_um,
            full_dims: dims,
            out_rect: [0, 0, 32, 40],
            mode: DiffusionMode::Exact,
            budget: DiffusionBudget {
                scratch_bytes: 1,
                precision: PrecisionPolicy::ExactF64,
            },
        });
        let direct_win = test_window(DiffusionSpec {
            settings,
            pixel_um,
            full_dims: dims,
            out_rect: [32, 0, 32, 40],
            mode: DiffusionMode::Exact,
            budget: DiffusionBudget::full_frame(PrecisionPolicy::ExactF64),
        });
        assert!(ols_win.uses_exact_f64_ols() && !direct_win.uses_ols());

        let expensive_src = SliceSource {
            pixels: &src,
            width: w,
            expensive: true,
            calls: AtomicUsize::new(0),
        };
        let cheap_src = SliceSource {
            pixels: &src,
            width: w,
            expensive: false,
            calls: AtomicUsize::new(0),
        };

        // 1. OLS -> DirectFft(cheap) clears both ols_kernel and sample entries; -> OLS rebuilds cleanly.
        let mut cache = InternalBlockCache::default();
        let _ = ols_win
            .execute_windowed(
                &expensive_src,
                None,
                Some(&mut cache),
                &cancelled,
                &mut |_| {},
            )
            .unwrap();
        assert!(cache.ols_kernel.is_some() && !cache.entries.is_empty());

        let direct_out = direct_win
            .execute_windowed(&cheap_src, None, Some(&mut cache), &cancelled, &mut |_| {})
            .unwrap();
        assert!(cache.ols_kernel.is_none());
        assert!(cache.entries.is_empty());
        for dy in 0..40 {
            for dx in 0..32 {
                let got = direct_out[(dy * 32 + dx) as usize];
                let exp = direct_ref[(dy * w + (32 + dx)) as usize];
                for c in 0..3 {
                    assert!((got[c] - exp[c]).abs() < 1e-12);
                }
            }
        }

        // 2. OLS -> DirectFft(expensive) drops ols_kernel while preserving sample entries for expensive source.
        let ols_out = ols_win
            .execute_windowed(
                &expensive_src,
                None,
                Some(&mut cache),
                &cancelled,
                &mut |_| {},
            )
            .unwrap();
        assert!(cache.ols_kernel.is_some() && !cache.entries.is_empty());
        let _ = direct_win
            .execute_windowed(
                &expensive_src,
                None,
                Some(&mut cache),
                &cancelled,
                &mut |_| {},
            )
            .unwrap();
        assert!(cache.ols_kernel.is_none());
        assert!(!cache.entries.is_empty());
        for dy in 0..40 {
            for dx in 0..32 {
                let got = ols_out[(dy * 32 + dx) as usize];
                let exp = direct_ref[(dy * w + dx) as usize];
                for c in 0..3 {
                    assert!((got[c] - exp[c]).abs() < 1e-12);
                }
            }
        }

        // 3. Key change (family / precision) replaces cached kernel; clear() empties both caches.
        let kernel_a = DiffusionKernel::new(settings, pixel_um, dims).unwrap();
        let key_f64 = OlsKernelKey::new(settings, pixel_um, dims, false);
        let key_f32 = OlsKernelKey::new(settings, pixel_um, dims, true);
        let hit_f64 = cache
            .get_or_build_ols_kernel::<f64>(key_f64, &kernel_a, &cancelled)
            .unwrap();
        assert!(hit_f64.shared_octant.is_some());
        let hit_f32 = cache
            .get_or_build_ols_kernel::<f32>(key_f32, &kernel_a, &cancelled)
            .unwrap();
        assert!(hit_f32.shared_octant.is_some());
        assert_eq!(cache.ols_kernel.as_ref().unwrap().key, key_f32);
        let alt_settings = DiffusionFilterSettings {
            family: DiffusionFilterFamily::BlackProMist,
            halo_warmth: 0.35,
            ..settings
        };
        let kernel_b = DiffusionKernel::new(alt_settings, pixel_um, dims).unwrap();
        let key_alt = OlsKernelKey::new(alt_settings, pixel_um, dims, false);
        let hit_alt = cache
            .get_or_build_ols_kernel::<f64>(key_alt, &kernel_b, &cancelled)
            .unwrap();
        assert!(hit_alt.shared_octant.is_none());
        assert_eq!(cache.ols_kernel.as_ref().unwrap().key, key_alt);
        cache.clear();
        assert!(cache.ols_kernel.is_none() && cache.entries.is_empty());

        // 4. PreviewF32 F32Range retry with a cached shared f32 octant drops the cached octant
        //    before the f64 sequential pass, matches f64 bitwise, and preserves progress/cancellation.
        let hdr_settings = DiffusionFilterSettings {
            enabled: true,
            family: DiffusionFilterFamily::Glimmerglass,
            strength: 0.75,
            spatial_scale: 1.0,
            halo_warmth: 0.0,
        };
        let hdr_kernel = DiffusionKernel::new(hdr_settings, 6.0, dims).unwrap();
        assert!(hdr_kernel.shared_channels);
        let mut hdr_pixels = vec![[1e-12, 0.3, -2e-7]; (w * h) as usize];
        hdr_pixels[(17 * w + 24) as usize] = [1e40, 3.0, -1e30];
        let hdr_src = SliceSource {
            pixels: &hdr_pixels,
            width: w,
            expensive: true,
            calls: AtomicUsize::new(0),
        };
        let rect = [8_u32, 2, 33, 35];
        let mut retry_cache = InternalBlockCache::default();
        let hdr_key_f32 = OlsKernelKey::new(hdr_settings, 6.0, dims, true);
        let CachedOlsKernel {
            inv_norm,
            shared_octant,
        } = retry_cache
            .get_or_build_ols_kernel::<f32>(hdr_key_f32, &hdr_kernel, &cancelled)
            .unwrap();
        assert!(shared_octant.is_some());
        assert!(retry_cache.ols_kernel.is_some());

        let mut retry_out = vec![[0.0; 3]; (33 * 35) as usize];
        let mut progress = Vec::new();
        ols::convolve_windowed_ols::<f32, _>(
            &mut retry_out,
            rect,
            &hdr_kernel,
            inv_norm,
            shared_octant,
            dims,
            16,
            &hdr_src,
            &mut retry_cache,
            &cancelled,
            &mut |fraction| progress.push(fraction),
        )
        .unwrap();
        assert!(
            retry_cache.ols_kernel.is_none(),
            "F32Range retry must clear cached f32 octant before running f64 pass"
        );
        assert_normalized_progress(&progress);
        assert_eq!(progress.last(), Some(&1.0));

        let mut exact_out = vec![[0.0; 3]; (33 * 35) as usize];
        ols::convolve_windowed_ols::<f64, _>(
            &mut exact_out,
            rect,
            &hdr_kernel,
            inv_norm,
            None,
            dims,
            16,
            &hdr_src,
            &mut InternalBlockCache::default(),
            &cancelled,
            &mut |_| {},
        )
        .unwrap();
        for (a, b) in retry_out.iter().zip(&exact_out) {
            for c in 0..3 {
                assert_eq!(a[c].to_bits(), b[c].to_bits());
            }
        }

        // Mid-retry cancellation with cached shared f32 octant.
        let cancel_retry = AtomicBool::new(false);
        let CachedOlsKernel {
            inv_norm,
            shared_octant,
        } = retry_cache
            .get_or_build_ols_kernel::<f32>(hdr_key_f32, &hdr_kernel, &cancel_retry)
            .unwrap();
        let mut stopped = Vec::new();
        let err = ols::convolve_windowed_ols::<f32, _>(
            &mut retry_out,
            rect,
            &hdr_kernel,
            inv_norm,
            shared_octant,
            dims,
            16,
            &hdr_src,
            &mut retry_cache,
            &cancel_retry,
            &mut |fraction| {
                stopped.push(fraction);
                if fraction > 0.5 {
                    cancel_retry.store(true, Ordering::Relaxed);
                }
            },
        );
        assert!(matches!(err, Err(DiffusionError::Cancelled)));
        assert_normalized_progress(&stopped);
    }
}
