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
const OLS_CACHE_CEILING_BYTES: u64 = 152 * 1024 * 1024;
const MAX_EXTRA_X_SLOTS: usize = 3;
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

// A single partition has no input spectrum shared by adjacent outputs. Stream
// in-place results immediately; windowed sources keep their cache traversal.
fn sequential_group(partitions: u64, in_place: bool) -> [usize; 2] {
    if in_place && partitions == 1 {
        [1, 1]
    } else {
        [MAX_ACC_W, MAX_ACC_H]
    }
}

/// Scratch left after the caller's concurrent allocations, not the FFT selector.
#[derive(Clone, Copy, Debug)]
pub(super) struct Config {
    block_side: usize,
    pub(super) limit: u64,
}

impl Config {
    pub(super) fn new(limit: u64) -> Self {
        Self {
            block_side: DEFAULT_OLS_BLOCK,
            limit,
        }
    }
}

#[cfg(test)]
impl From<usize> for Config {
    fn from(block_side: usize) -> Self {
        Self {
            block_side,
            limit: u64::MAX,
        }
    }
}

fn channel_bytes(w: u32, h: u32) -> u64 {
    (u64::from(w) * u64::from(h)).saturating_mul(size_of::<f64>() as u64)
}

#[derive(Clone, Copy, Debug)]
struct OlsBufferPlan {
    group_w: usize,
    group_h: usize,
    max_w_blocks: usize,
    max_h_blocks: usize,
    psf_slots: usize,
    full_psf_cache: bool,
    x_pool_slots: usize,
    traversal: Traversal,
    schedule: Option<Schedule>,
    prepare_bytes: u64,
    execute_bytes: u64,
}

#[derive(Clone, Copy, Debug)]
struct Traversal {
    bx: usize,
    by: usize,
    p: usize,
    chunk: usize,
}

#[derive(Clone, Copy, Debug)]
struct Schedule {
    steps: usize,
    keys: usize,
    stride: usize,
}

impl Traversal {
    fn schedule(self, group_w: usize, prepare: u64, execute: u64, limit: u64) -> Option<Schedule> {
        let Self { bx, by, p, chunk } = self;
        if p == 1 {
            return None;
        } // each input is consumed exactly once
        // Sum (w_blocks + hp - 1) over x groups and partition chunks.
        // Every q consumes that many inputs per active output row, including tails.
        let groups = bx.div_ceil(group_w);
        let columns = groups
            .checked_mul(p)?
            .checked_add((bx - groups).checked_mul(p.div_ceil(chunk))?)?;
        let steps = columns.checked_mul(by)?.checked_mul(p)?;
        u32::try_from(steps).ok()?; // MAX is reserved; last index is steps - 1
        let stride = bx.checked_add(p - 1)?;
        let keys = stride.checked_mul(by.checked_add(p - 1)?)?;
        let table = (steps as u64).checked_mul(size_of::<u32>() as u64)?;
        let scratch = (keys as u64).checked_mul(size_of::<u32>() as u64)?;
        (prepare.checked_add(scratch)?.checked_add(table)? <= limit
            && execute.checked_add(table)? <= limit)
            .then_some(Schedule {
                steps,
                keys,
                stride,
            })
    }
}

struct Overhead {
    total: u64,
    indices: u64,
    octant: u64,
}

fn fixed_overhead_bytes(
    out_h: u32,
    radius: usize,
    threads: usize,
    h_channels: u64,
    is_f32: bool,
    bundled: bool,
    in_place: bool,
) -> Overhead {
    let b = DEFAULT_OLS_BLOCK as u64;
    let nx = 2 * b;
    let ny = 2 * b;
    let half_w = nx / 2 + 1;
    let scalar_bytes = if is_f32 { 4_u64 } else { 8_u64 };
    let complex_bytes = 2 * scalar_bytes;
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
    Overhead {
        total: row_buf_bytes + rgb_strip_bytes + octant_bytes + thread_bytes + plan_bytes + indices,
        indices,
        octant: octant_bytes,
    }
}

/// Choose bounded spectrum-pool and PSF-table capacities using reference `DEFAULT_OLS_BLOCK`
/// sizes and worst-case thread scratch so runtime allocations stay synchronized with
/// `layout_bytes` and never exceed `DIRECT_FFT_BUDGET_BYTES`.
#[allow(clippy::too_many_arguments)]
fn buffer_plan(
    out_w: u32,
    out_h: u32,
    radius: usize,
    config: impl Into<Config>,
    shared_channels: bool,
    is_f32: bool,
    bundled: bool,
    in_place: bool,
    threads: usize,
) -> Option<OlsBufferPlan> {
    let Config { block_side, limit } = config.into();
    let remaining = if in_place {
        limit.saturating_sub(channel_bytes(out_w, out_h))
    } else {
        limit
    };
    let p_count = radius.checked_mul(2)?.checked_add(1)?.div_ceil(block_side);
    let bx_count = (out_w as usize).div_ceil(block_side).max(1);
    let by_count = (out_h as usize).div_ceil(block_side).max(1);
    let [group_w, group_h] = if bundled {
        [MAX_ACC_W_F32, MAX_ACC_H]
    } else {
        sequential_group(p_count as u64, in_place)
    };
    let max_w_blocks = bx_count.min(group_w);
    let max_h_blocks = by_count.min(group_h);
    let max_psf_chunk = if bundled {
        MAX_PSF_CHUNK_F32
    } else {
        MAX_PSF_CHUNK_F64
    };
    let max_hp = p_count.min(max_psf_chunk);
    let base_x_blocks = if max_h_blocks > 1 {
        max_w_blocks + max_hp - 1
    } else {
        1
    };

    let ref_b = DEFAULT_OLS_BLOCK as u64;
    let ref_half_w = ref_b + 1;
    let ref_ny = 2 * ref_b;
    let scalar_bytes = if is_f32 { 4_u64 } else { 8_u64 };
    // Pool, accumulator and PSF spectra each also occupy a Vec descriptor
    // in their enclosing heap allocation.
    let ref_spec_bytes = ref_half_w * ref_ny * 2 * scalar_bytes + size_of::<Vec<u8>>() as u64;
    let ch_bundle = if bundled { 3_u64 } else { 1_u64 };
    let h_channels = if bundled && !shared_channels {
        3_u64
    } else {
        1_u64
    };
    let acc_bytes = ch_bundle * max_w_blocks as u64 * max_h_blocks as u64 * ref_spec_bytes;
    let base_x_bytes = ch_bundle * base_x_blocks as u64 * ref_spec_bytes;
    let scale_entry = if bundled {
        size_of::<ScaledInput>() as u64
    } else {
        0
    };
    let base_scales = (base_x_blocks as u64 + (max_w_blocks * max_h_blocks) as u64) * scale_entry;
    let overhead = fixed_overhead_bytes(
        out_h,
        radius,
        usize::MAX,
        h_channels,
        is_f32,
        bundled,
        in_place,
    );
    let slot_bytes = size_of::<PoolSlotMeta>() as u64;
    let psf_channels = if bundled {
        h_channels * size_of::<Vec<Vec<u8>>>() as u64
    } else {
        0
    };
    let fixed_without_psf = acc_bytes
        + base_x_bytes
        + base_scales
        + overhead.total
        + base_x_blocks as u64 * slot_bytes
        + psf_channels;

    let traversal = Traversal {
        bx: bx_count,
        by: by_count,
        p: p_count,
        chunk: max_psf_chunk,
    };
    // Init has retired. Sequential indices and any cached shared octant survive
    // construction. The original in-place channel spans both phases.
    let cached = if shared_channels && !in_place {
        overhead.octant
    } else {
        0
    };
    let prepare = cached + if bundled { 0 } else { overhead.indices };
    let actual = fixed_overhead_bytes(
        out_h, radius, threads, h_channels, is_f32, bundled, in_place,
    );
    let slack = overhead.total - actual.total;
    // Reserve the base pool and a rolling PSF row first. Keep Belady ahead
    // of full PSF caching and extra input slots, dropping it only as a last resort.
    let row_bytes = h_channels * max_hp as u64 * ref_spec_bytes;
    let base = fixed_without_psf + row_bytes;
    let limit = remaining.min(super::DIRECT_FFT_BUDGET_BYTES);
    let schedule = traversal.schedule(group_w, prepare, base - slack, limit);
    let table = schedule.map_or(0, |s| s.steps as u64 * size_of::<u32>() as u64);
    let scratch = schedule.map_or(0, |s| s.keys as u64 * size_of::<u32>() as u64);
    // Cache sizes use worst-case worker scratch, but the caller only owes
    // scratch for its actual worker count. Never hide a base-plan overrun.
    let cache_limit = OLS_CACHE_CEILING_BYTES.min(limit.saturating_sub(table) + slack);
    let num_groups = bx_count
        .div_ceil(group_w)
        .saturating_mul(by_count.div_ceil(group_h));
    let psf_reused = num_groups > 1 || (!bundled && shared_channels);
    let full_psf_slots = p_count.saturating_mul(p_count);
    let full_psf_bytes = h_channels
        .saturating_mul(full_psf_slots as u64)
        .saturating_mul(ref_spec_bytes)
        .saturating_add(full_psf_slots as u64 * size_of::<bool>() as u64);
    let full_psf_cache = p_count == 1
        || (psf_reused && fixed_without_psf.saturating_add(full_psf_bytes) <= cache_limit);
    let psf_slots = if full_psf_cache {
        full_psf_slots
    } else {
        max_hp
    };
    let psf_bytes = if full_psf_cache {
        full_psf_bytes
    } else {
        row_bytes
    };
    let bytes_with_psf = fixed_without_psf + psf_bytes;

    let has_input_reuse = p_count > 1 && (num_groups > 1 || p_count > max_hp);
    let x_slot_bytes = ch_bundle * ref_spec_bytes + scale_entry + slot_bytes;
    let extra_x_slots = if has_input_reuse && bytes_with_psf < cache_limit {
        let affordable = ((cache_limit - bytes_with_psf) / x_slot_bytes) as usize;
        let unique_inputs = bx_count
            .saturating_add(p_count - 1)
            .saturating_mul(by_count.saturating_add(p_count - 1));
        let max_useful = unique_inputs.saturating_sub(base_x_blocks);
        affordable.min(MAX_EXTRA_X_SLOTS).min(max_useful)
    } else {
        0
    };

    let execute = bytes_with_psf + extra_x_slots as u64 * x_slot_bytes;
    let init = if in_place {
        0
    } else {
        cached
            + u64::from(out_w).min(ref_b)
                * u64::from(out_h).min(ref_b)
                * size_of::<Channels>() as u64
    };
    Some(OlsBufferPlan {
        group_w,
        group_h,
        max_w_blocks,
        max_h_blocks,
        psf_slots,
        full_psf_cache,
        x_pool_slots: base_x_blocks + extra_x_slots,
        traversal,
        schedule,
        prepare_bytes: init.max(prepare + table + scratch),
        execute_bytes: execute - slack + table,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OutputGroup {
    b0: usize,
    by0_blk: usize,
    w_blocks: usize,
    h_blocks: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PsfRow {
    p0: usize,
    hp: usize,
    q: usize,
}

impl OlsBufferPlan {
    fn groups(self) -> impl Iterator<Item = OutputGroup> {
        let Traversal { bx, by, p, .. } = self.traversal;
        let (outer, inner) = if p == 1 {
            (by.div_ceil(self.group_h), bx.div_ceil(self.group_w))
        } else {
            (bx.div_ceil(self.group_w), by.div_ceil(self.group_h))
        };
        (0..outer).flat_map(move |i| {
            (0..inner).map(move |j| {
                let (b0, by0_blk) = if p == 1 {
                    (j * self.group_w, i * self.group_h)
                } else {
                    (i * self.group_w, (inner - 1 - j) * self.group_h)
                };
                OutputGroup {
                    b0,
                    by0_blk,
                    w_blocks: (bx - b0).min(self.group_w),
                    h_blocks: (by - by0_blk).min(self.group_h),
                }
            })
        })
    }

    fn psf_rows(self) -> impl Iterator<Item = PsfRow> {
        let Traversal { p, chunk, .. } = self.traversal;
        (0..p).step_by(chunk).flat_map(move |p0| {
            let hp = (p - p0).min(chunk);
            (0..p).map(move |q| PsfRow { p0, hp, q })
        })
    }
}

impl OutputGroup {
    /// The input key and destination accumulator row, in accumulation order.
    /// At q=0 consume the entire second row first. Subsequent rows alternate
    /// previous and new inputs at each x; an odd tail only has row zero.
    fn inputs(self, row: PsfRow) -> impl Iterator<Item = ((isize, isize), usize)> {
        const _: () = assert!(MAX_ACC_H == 2);
        let x0 = self.b0 as isize - (row.p0 + row.hp - 1) as isize;
        let y0 = self.by0_blk as isize - row.q as isize;
        let width = self.w_blocks + row.hp - 1;
        (0..width * self.h_blocks).map(move |i| {
            let (idx, target) = if self.h_blocks == 1 {
                (i, 0)
            } else if row.q == 0 {
                (i % width, usize::from(i < width))
            } else {
                (i / 2, 1 - i % 2)
            };
            ((x0 + idx as isize, y0 + target as isize), target)
        })
    }
}

fn reserved<T: Copy>(
    len: usize,
    value: T,
    cancelled: &AtomicBool,
) -> Result<Vec<T>, DiffusionError> {
    check_cancelled(cancelled)?;
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| DiffusionError::OutOfBudget)?;
    if v.capacity() > len {
        return Err(DiffusionError::OutOfBudget);
    }
    while v.len() < len {
        check_cancelled(cancelled)?;
        v.resize(len.min(v.len().saturating_add(16384)), value);
    }
    Ok(v)
}

/// Precompute Belady's exact next-use step for every logical `(ix_b, iy_b)` input access
/// in one channel traversal, preserving the exact `(p0, q, idx)` accumulation order.
fn build_input_next_use(
    plan: OlsBufferPlan,
    schedule: Schedule,
    cancelled: &AtomicBool,
) -> Result<Vec<u32>, DiffusionError> {
    let offset = (plan.traversal.p - 1) as isize;
    let mut last_seen = reserved(schedule.keys, u32::MAX, cancelled)?;
    let mut next_use = reserved(schedule.steps, u32::MAX, cancelled)?;
    let mut step = 0_u32;
    // Link the previous occurrence as we go; no group or access vector.
    for group in plan.groups() {
        for row in plan.psf_rows() {
            check_cancelled(cancelled)?;
            for ((x, y), _) in group.inputs(row) {
                let flat = (y + offset) as usize * schedule.stride + (x + offset) as usize;
                let previous = std::mem::replace(&mut last_seen[flat], step);
                if previous != u32::MAX {
                    next_use[previous as usize] = step;
                }
                step += 1;
            }
        }
    }

    debug_assert_eq!(step as usize, schedule.steps);
    Ok(next_use)
}

#[derive(Clone, Copy)]
struct PoolSlotMeta {
    key: Option<(isize, isize)>,
    next_use: u32,
}

struct InputPoolMeta {
    slots: Vec<PoolSlotMeta>,
    next_use: Vec<u32>,
    cursor: usize,
    fifo: usize,
}

impl InputPoolMeta {
    fn new(plan: OlsBufferPlan, cancelled: &AtomicBool) -> Result<Self, DiffusionError> {
        let next_use = match plan.schedule {
            Some(schedule) => match build_input_next_use(plan, schedule, cancelled) {
                Err(DiffusionError::OutOfBudget) => Vec::new(),
                result => result?,
            },
            None => Vec::new(),
        };
        // last_seen is gone before execution metadata and FFT buffers are allocated.
        let slots = reserved(
            plan.x_pool_slots,
            PoolSlotMeta {
                key: None,
                next_use: u32::MAX,
            },
            cancelled,
        )?;
        Ok(Self {
            slots,
            next_use,
            cursor: 0,
            fifo: 0,
        })
    }

    fn with_storage<S, Scale: Copy>(
        self,
        mut allocate: impl FnMut() -> S,
        empty: Scale,
    ) -> InputPool<S, Scale> {
        let count = self.slots.len();
        InputPool {
            meta: self,
            spectra: (0..count).map(|_| allocate()).collect(),
            scales: vec![empty; count],
        }
    }

    fn reset_channel(&mut self) {
        self.cursor = 0;
        self.fifo = 0;
        for slot in &mut self.slots {
            slot.key = None;
            slot.next_use = u32::MAX;
        }
    }

    fn acquire(&mut self, key: (isize, isize)) -> (usize, bool) {
        if self.next_use.is_empty() {
            // Bounded FIFO: no step counter, even for traversals beyond u32::MAX.
            if let Some(idx) = self.slots.iter().position(|s| s.key == Some(key)) {
                return (idx, true);
            }
            let victim = self.fifo;
            self.fifo = (victim + 1) % self.slots.len();
            self.slots[victim].key = None;
            return (victim, false);
        }
        let next = self.next_use[self.cursor];
        self.cursor += 1;
        if let Some(idx) = self.slots.iter().position(|s| s.key == Some(key)) {
            self.slots[idx].next_use = next;
            return (idx, true);
        }
        let victim = self
            .slots
            .iter()
            .position(|s| s.key.is_none() || s.next_use == u32::MAX)
            .unwrap_or_else(|| {
                self.slots
                    .iter()
                    .enumerate()
                    .max_by_key(|(_, s)| s.next_use)
                    .map(|(i, _)| i)
                    .unwrap_or(0)
            });
        self.slots[victim] = PoolSlotMeta {
            key: None,
            next_use: next,
        };
        (victim, false)
    }
}

// Storage is attached only after last_seen has been released. Sequential
// spectra use Scale = (), so the scale vector has no heap allocation.
struct InputPool<S, Scale> {
    meta: InputPoolMeta,
    spectra: Vec<S>,
    scales: Vec<Scale>,
}

impl<S, Scale: Copy> InputPool<S, Scale> {
    fn reset_channel(&mut self) {
        self.meta.reset_channel();
    }

    fn finish_channel(&self) {
        debug_assert_eq!(self.meta.cursor, self.meta.next_use.len());
    }

    fn get_or_fill(
        &mut self,
        key: (isize, isize),
        cancelled: &AtomicBool,
        fill: impl FnOnce(&mut S) -> Result<Scale, DiffusionError>,
    ) -> Result<(&S, Scale), DiffusionError> {
        let (slot, hit) = self.meta.acquire(key);
        if !hit {
            // acquire invalidates the victim before a potentially partial write.
            let scale = fill(&mut self.spectra[slot])?;
            check_cancelled(cancelled)?;
            self.scales[slot] = scale;
            self.meta.slots[slot].key = Some(key);
        }
        Ok((&self.spectra[slot], self.scales[slot]))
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
        let [w, h] = sequential_group(p_count, !windowed);
        let groups = bx.div_ceil(w as u64) * by.div_ceil(h as u64);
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

impl Config {
    /// Peak working bytes for the window, including a possible sequential retry.
    pub(super) fn working_bytes(
        self,
        out_w: u32,
        out_h: u32,
        radius: usize,
        shared_channels: bool,
        is_f32: bool,
    ) -> u64 {
        self.working_bytes_with_threads(
            out_w,
            out_h,
            radius,
            rayon::current_num_threads(),
            shared_channels,
            is_f32,
        )
    }

    pub(super) fn working_bytes_with_threads(
        self,
        out_w: u32,
        out_h: u32,
        radius: usize,
        threads: usize,
        shared_channels: bool,
        is_f32: bool,
    ) -> u64 {
        let bytes = self.layout_bytes(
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
            bytes.max(self.layout_bytes(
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
        self,
        width: u32,
        height: u32,
        radius: usize,
        shared_channels: bool,
        is_f32: bool,
    ) -> u64 {
        self.layout_bytes(
            width,
            height,
            radius,
            rayon::current_num_threads(),
            shared_channels,
            is_f32,
            true,
        )
        .saturating_add(channel_bytes(width, height))
    }

    #[allow(clippy::too_many_arguments)]
    fn layout_bytes(
        self,
        out_w: u32,
        out_h: u32,
        radius: usize,
        threads: usize,
        shared_channels: bool,
        is_f32: bool,
        in_place: bool,
    ) -> u64 {
        buffer_plan(
            out_w,
            out_h,
            radius,
            self,
            shared_channels,
            is_f32,
            is_f32 && !in_place,
            in_place,
            threads,
        )
        .map_or(u64::MAX, |plan| plan.prepare_bytes.max(plan.execute_bytes))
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
    config: impl Into<Config>,
    source: &S,
    cache: &mut InternalBlockCache,
    cancelled: &AtomicBool,
    report: &mut dyn FnMut(f64),
) -> Result<(), DiffusionError> {
    check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
    let config = config.into();
    let estimate = |bundled| {
        estimated_milestones(
            out_rect[2],
            out_rect[3],
            kernel.radius,
            config.block_side,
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
            config,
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
                    config,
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
            config,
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
    config: impl Into<Config>,
    source: &S,
    cache: &mut InternalBlockCache,
    cancelled: &AtomicBool,
    on_step: &mut dyn FnMut(),
) -> Result<(), DiffusionError> {
    let config = config.into();
    let [ox, oy, ow, oh] = out_rect;
    let (ow_usize, oh_usize) = (ow as usize, oh as usize);
    assert_eq!(ow_usize.checked_mul(oh_usize), Some(out.len()));
    if out.is_empty() {
        return Ok(());
    }

    let b = config.block_side;
    let n = 2 * b;
    init_unblurred_out(
        out, out_rect, full_dims, b, source, cache, cancelled, on_step,
    )?;

    let r = kernel.radius;
    let buf_plan = buffer_plan(
        ow,
        oh,
        r,
        config,
        kernel.shared_channels,
        T::IS_F32,
        true,
        false,
        rayon::current_num_threads(),
    )
    .ok_or(DiffusionError::InvalidPlan)?;
    let h_channels = if kernel.shared_channels { 1 } else { 3 };
    let pool_meta = InputPoolMeta::new(buf_plan, cancelled)?;
    let mut psf = PsfRowCache::new(buf_plan, cancelled)?;
    let plan = FftPlan2d::<T>::new(n, n);
    debug_assert_eq!([plan.nx, plan.ny], [n, n]);
    let spec_len = plan.half_w * plan.ny;

    let mut acc: [Vec<Vec<Complex<T>>>; 3] = std::array::from_fn(|_| {
        (0..buf_plan.max_w_blocks * buf_plan.max_h_blocks)
            .map(|_| vec![Complex::default(); spec_len])
            .collect()
    });
    let mut pool = pool_meta.with_storage(
        || std::array::from_fn::<_, 3, _>(|_| vec![Complex::<T>::default(); spec_len]),
        ScaledInput::empty(),
    );
    let mut acc_scales = vec![ScaledInput::empty(); buf_plan.max_w_blocks * buf_plan.max_h_blocks];
    let mut h_specs: Vec<Vec<Vec<Complex<T>>>> = (0..h_channels)
        .map(|_| {
            (0..buf_plan.psf_slots)
                .map(|_| vec![Complex::default(); spec_len])
                .collect()
        })
        .collect();
    let mut row_buf = vec![Complex::<T>::default(); n * plan.half_w];
    let active_in = 2 * b - 1;
    let mut source_x = vec![0_u32; active_in];
    let mut source_y = vec![0_u32; active_in];
    let mut prepared_y: Option<(isize, (u32, u32))> = None;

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

    for group in buf_plan.groups() {
        let OutputGroup {
            b0,
            by0_blk,
            w_blocks,
            h_blocks,
        } = group;
        let active_acc = h_blocks * w_blocks;
        acc_scales[..active_acc].fill(ScaledInput::empty());
        for acc_c in &mut acc {
            for slot in &mut acc_c[..active_acc] {
                slot.fill(Complex::default());
            }
        }

        for row in buf_plan.psf_rows() {
            let PsfRow { p0, hp, q } = row;
            let ensure_y = |iy_b: isize,
                            prepared_y: &mut Option<(isize, (u32, u32))>,
                            source_y: &mut [u32]|
             -> (u32, u32) {
                if let Some((prev_iy, bounds)) = *prepared_y
                    && prev_iy == iy_b
                {
                    return bounds;
                }
                let y_start = oy as isize + (iy_b - 1) * b as isize + r as isize + 1;
                let mut min_y = u32::MAX;
                let mut max_y = 0_u32;
                for (v, slot) in source_y.iter_mut().enumerate() {
                    let sy = reflect_index(y_start + v as isize, fh as usize) as u32;
                    min_y = min_y.min(sy);
                    max_y = max_y.max(sy);
                    *slot = sy;
                }
                let bounds = (min_y, max_y);
                *prepared_y = Some((iy_b, bounds));
                bounds
            };

            let h_offset = psf.prepare(row, |p, slot| {
                for (hc, ch_h) in h_specs.iter_mut().enumerate() {
                    transform_psf_partition(
                        &plan,
                        kernel,
                        octant_for(hc),
                        hc,
                        inv_norm[hc],
                        p,
                        q,
                        b,
                        &mut ch_h[slot],
                        &mut row_buf,
                        cancelled,
                    )?;
                }
                Ok(())
            })?;

            let transform_x_all = |ix_b: isize,
                                   iy_b: isize,
                                   (min_y, max_y): (u32, u32),
                                   source_x: &mut [u32],
                                   source_y: &[u32],
                                   dst_specs: [&mut [Complex<T>]; 3],
                                   row_buf: &mut [Complex<T>],
                                   cache: &mut InternalBlockCache|
             -> Result<ScaledInput, DiffusionError> {
                #[cfg(not(test))]
                let _ = iy_b;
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
                let res = if source.is_expensive() {
                    let window = cache.prepare_window(
                        [min_x, min_y, span_w, max_y - min_y + 1],
                        full_dims,
                        source,
                        cancelled,
                    )?;
                    let range = (min_y..=max_y)
                        .into_par_iter()
                        .try_fold(InputRange::new, |mut range, sy| {
                            check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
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
                }?;
                #[cfg(test)]
                for (c, &s) in res.scale.iter().enumerate() {
                    if s != 0.0 {
                        super::record_ols_input_fft(ix_b, iy_b, c, T::IS_F32);
                    }
                }
                Ok(res)
            };

            for ((ix_b, iy_b), target) in group.inputs(row) {
                let (x_spec, x_scale) =
                    pool.get_or_fill((ix_b, iy_b), cancelled, |[xr, xg, xb]| {
                        let y_bounds = ensure_y(iy_b, &mut prepared_y, &mut source_y);
                        transform_x_all(
                            ix_b,
                            iy_b,
                            y_bounds,
                            &mut source_x,
                            &source_y,
                            [xr, xg, xb],
                            &mut row_buf,
                            cache,
                        )
                    })?;
                let row_offset = target * w_blocks;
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
                            let h = &h_specs[hc][h_offset + (p_signed - p0 as isize) as usize];
                            accumulate_spectrum_scaled(
                                acc_slot,
                                &x_spec[c],
                                h,
                                T::cast_f64(ratio),
                                cancelled,
                            )?;
                        }
                    }
                }
            }
            on_step();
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
                            let row = &mut out[(out_by0 + dy) * ow_usize..][out_bx0..out_bx0 + bw];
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

    pool.finish_channel();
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
    config: impl Into<Config>,
    source: &S,
    cache: &mut InternalBlockCache,
    cancelled: &AtomicBool,
    on_step: &mut dyn FnMut(),
) -> Result<(), DiffusionError> {
    let config = config.into();
    let block_side = config.block_side;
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
        config,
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
    const IN_PLACE: bool;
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
    const IN_PLACE: bool = false;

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
    const IN_PLACE: bool = true;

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

struct PsfRowCache {
    stride: usize,
    ready: Vec<bool>,
}

impl PsfRowCache {
    fn new(plan: OlsBufferPlan, cancelled: &AtomicBool) -> Result<Self, DiffusionError> {
        let slots = if plan.full_psf_cache {
            plan.psf_slots
        } else {
            0
        };
        Ok(Self {
            stride: plan.traversal.p,
            ready: reserved(slots, false, cancelled)?,
        })
    }

    fn reset_channel(&mut self, shared: bool) {
        if !shared {
            self.ready.fill(false);
        }
    }

    /// A rolling row always starts at zero and never retains ready bits.
    /// A bundled slot becomes ready only after all its channels succeed.
    fn prepare(
        &mut self,
        row: PsfRow,
        mut transform: impl FnMut(usize, usize) -> Result<(), DiffusionError>,
    ) -> Result<usize, DiffusionError> {
        let offset = if self.ready.is_empty() {
            0
        } else {
            row.q * self.stride + row.p0
        };
        for s in 0..row.hp {
            let slot = offset + s;
            let ready = self.ready.get_mut(slot);
            if !matches!(ready, Some(true)) {
                transform(row.p0 + s, slot)?;
                if let Some(bit) = ready {
                    *bit = true;
                }
            }
        }
        Ok(offset)
    }
}

#[allow(clippy::too_many_arguments)]
fn convolve_ols_sequential<T: FftScalar, I: SequentialOlsInput<T>>(
    out: &mut [Channels],
    [width, height]: [usize; 2],
    kernel: &DiffusionKernel,
    inv_norm: [f64; 3],
    cached_shared_octant: Option<&[T]>,
    config: Config,
    mut input: I,
    cancelled: &AtomicBool,
    on_step: &mut dyn FnMut(),
) -> Result<(), DiffusionError> {
    let b = config.block_side;
    let n = 2 * b;
    let buf_plan = buffer_plan(
        width as u32,
        height as u32,
        kernel.radius,
        config,
        kernel.shared_channels,
        T::IS_F32,
        false,
        I::IN_PLACE,
        rayon::current_num_threads(),
    )
    .ok_or(DiffusionError::InvalidPlan)?;
    let pool_meta = InputPoolMeta::new(buf_plan, cancelled)?;
    let mut psf = PsfRowCache::new(buf_plan, cancelled)?;
    let plan = FftPlan2d::<T>::new(n, n);
    debug_assert_eq!([plan.nx, plan.ny], [n, n]);
    let spec_len = plan.half_w * plan.ny;

    let spectra = |count| vec![vec![Complex::default(); spec_len]; count];
    let mut acc = spectra(buf_plan.max_w_blocks * buf_plan.max_h_blocks);
    let mut pool = pool_meta.with_storage(|| vec![Complex::<T>::default(); spec_len], ());
    let mut h_specs = spectra(buf_plan.psf_slots);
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
        pool.reset_channel();
        psf.reset_channel(kernel.shared_channels);
        let mut prepared_y: Option<isize> = None;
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

        for group in buf_plan.groups() {
            let OutputGroup {
                b0,
                by0_blk,
                w_blocks,
                h_blocks,
            } = group;
            for slot in &mut acc[..h_blocks * w_blocks] {
                slot.fill(Complex::default());
            }
            for row in buf_plan.psf_rows() {
                let PsfRow { p0, hp, q } = row;
                let h_offset = psf.prepare(row, |p, slot| {
                    transform_psf_partition(
                        &plan,
                        kernel,
                        octant,
                        psf_c,
                        inv_norm[psf_c],
                        p,
                        q,
                        b,
                        &mut h_specs[slot],
                        &mut row_buf,
                        cancelled,
                    )
                })?;
                let h_slice = &h_specs[h_offset..h_offset + hp];
                for ((ix_b, iy_b), target) in group.inputs(row) {
                    let (x_spec, ()) = pool.get_or_fill((ix_b, iy_b), cancelled, |dst| {
                        if prepared_y != Some(iy_b) {
                            input.prepare_y(iy_b);
                            prepared_y = Some(iy_b);
                        }
                        #[cfg(test)]
                        super::record_ols_input_fft(ix_b, iy_b, c, T::IS_F32);
                        input.transform_block(&plan, c, ix_b, dst, &mut row_buf, cancelled)
                    })?;
                    let offset = target * w_blocks;
                    for (slot, acc_slot) in acc[offset..offset + w_blocks].iter_mut().enumerate() {
                        let p_signed = (b0 + slot) as isize - ix_b;
                        if p_signed >= p0 as isize && p_signed < (p0 + hp) as isize {
                            let h = &h_slice[(p_signed - p0 as isize) as usize];
                            accumulate_spectrum(acc_slot, x_spec, h, cancelled)?;
                        }
                    }
                }
                on_step();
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
        pool.finish_channel();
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
    config: impl Into<Config>,
    cancelled: &AtomicBool,
    report: &mut dyn FnMut(f64),
) -> Option<()> {
    check_cancelled(cancelled).ok()?;
    let config = config.into();
    let block_side = config.block_side;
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
        config,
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
    #[cfg(test)]
    super::record_ols_psf_fft(p, q, c, T::IS_F32);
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
    #[cfg(test)]
    super::record_ols_inv_fft(out_bx0 / (nx / 2), out_by0 / (ny / 2), c, T::IS_F32);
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

    const ROOMY: Config = Config {
        block_side: DEFAULT_OLS_BLOCK,
        limit: u64::MAX,
    };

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
        kernel_with_radius(warmth, RADIUS)
    }

    fn kernel_with_radius(warmth: f64, radius: usize) -> DiffusionKernel {
        DiffusionKernel::new_subset(
            DiffusionFilterSettings {
                enabled: true,
                family: DiffusionFilterFamily::Glimmerglass,
                strength: 0.75,
                spatial_scale: 1.0,
                halo_warmth: warmth,
            },
            40.0,
            radius,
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
    fn single_partition_transforms_each_distinct_psf_once() {
        use super::super::OLS_PSF_FFTS;
        let [w, h] = DIMS;
        let src = pixels();
        let cancel = AtomicBool::new(false);
        let source = TestSource {
            pixels: &src,
            width: w,
            expensive: false,
            fail: AtomicBool::new(false),
        };
        for (warmth, expected) in [(0.0, 1), (0.6, 3)] {
            let kernel = kernel_with_radius(warmth, BLOCK / 2 - 1);
            let norm = kernel.normalization::<3>(&cancel).unwrap();
            let mut reference = src.clone();
            let mut progress = Vec::new();
            OLS_PSF_FFTS.set(0);
            apply_in_place_ols::<f64>(
                &mut reference,
                w as usize,
                h as usize,
                &kernel,
                norm,
                BoundaryReflect::ALL,
                BLOCK,
                &cancel,
                &mut |v| progress.push(v),
            )
            .unwrap();
            super::super::assert_normalized_progress(&progress);
            assert_eq!(OLS_PSF_FFTS.get(), expected);
            let mut out = vec![[0.0; 3]; src.len()];
            OLS_PSF_FFTS.set(0);
            convolve_windowed_ols::<f64, _>(
                &mut out,
                [0, 0, w, h],
                &kernel,
                norm,
                None,
                DIMS,
                BLOCK,
                &source,
                &mut InternalBlockCache::default(),
                &cancel,
                &mut |_| {},
            )
            .unwrap();
            assert_eq!(OLS_PSF_FFTS.get(), expected);
            assert_same_bits(&reference, &out);
            OLS_PSF_FFTS.set(0);
            convolve_windowed_ols::<f32, _>(
                &mut out,
                [0, 0, w, h],
                &kernel,
                norm,
                None,
                DIMS,
                BLOCK,
                &source,
                &mut InternalBlockCache::default(),
                &cancel,
                &mut |_| {},
            )
            .unwrap();
            assert_eq!(OLS_PSF_FFTS.get(), expected);
            let error = reference
                .iter()
                .flatten()
                .zip(out.iter().flatten())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            eprintln!("single partition warmth={warmth} f32 vs f64 max_abs={error:e}");
            assert!(error < 1e-5);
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

            // Force the bundled pass and the sequential retry to share a
            // cap that covers the larger base peak but not both expanded plans.
            let mut config = Config {
                block_side: 16,
                limit: 0,
            };
            config.limit =
                config.working_bytes(33, 35, kernel.radius, kernel.shared_channels, true);
            assert_eq!(
                config.working_bytes(33, 35, kernel.radius, kernel.shared_channels, true),
                config.limit
            );
            assert!(
                Config::from(16).working_bytes(33, 35, kernel.radius, kernel.shared_channels, true)
                    > config.limit
            );
            let retry = |out: &mut [Channels], report: &mut dyn FnMut(f64)| {
                convolve_windowed_ols::<f32, _>(
                    out,
                    rect,
                    &kernel,
                    norm,
                    None,
                    dims,
                    config,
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

    #[test]
    fn traversal_orders_tail_groups_chunks_and_accumulator_rows() {
        // 4 x 3 output blocks; 4 partitions on each axis. Start at the odd
        // bottom tail, then visit the two-row group above it.
        let plan = |bundled, radius| {
            buffer_plan(27, 19, radius, 8, true, bundled, bundled, false, 6).unwrap()
        };
        let seq = plan(false, 13);
        let groups = seq
            .groups()
            .map(|g| (g.b0, g.by0_blk, g.w_blocks, g.h_blocks));
        assert!(groups.eq([(0, 2, 3, 1), (0, 0, 3, 2), (3, 2, 1, 1), (3, 0, 1, 2)]));
        assert!(seq.psf_rows().map(|r| (r.p0, r.hp, r.q)).eq([
            (0, 3, 0),
            (0, 3, 1),
            (0, 3, 2),
            (0, 3, 3),
            (3, 1, 0),
            (3, 1, 1),
            (3, 1, 2),
            (3, 1, 3)
        ]));
        let mut rows = seq.psf_rows();
        let first = rows.next().unwrap();
        let second = rows.next().unwrap();
        let last = rows.last().unwrap();
        let tail = seq.groups().next().unwrap();
        assert!(tail.inputs(first).eq([
            ((-2, 2), 0),
            ((-1, 2), 0),
            ((0, 2), 0),
            ((1, 2), 0),
            ((2, 2), 0)
        ]));
        let right = seq.groups().last().unwrap();
        assert!(right.inputs(first).eq([
            ((1, 1), 1),
            ((2, 1), 1),
            ((3, 1), 1),
            ((1, 0), 0),
            ((2, 0), 0),
            ((3, 0), 0)
        ]));
        assert!(right.inputs(second).eq([
            ((1, 0), 1),
            ((1, -1), 0),
            ((2, 0), 1),
            ((2, -1), 0),
            ((3, 0), 1),
            ((3, -1), 0)
        ]));
        assert!(right.inputs(last).eq([((0, -2), 1), ((0, -3), 0)]));
        let rgb = plan(true, 13);
        let chunk = rgb.psf_rows().nth(4).unwrap();
        assert_eq!((chunk.p0, chunk.hp, chunk.q), (2, 2, 0));
        assert!(rgb.groups().last().unwrap().inputs(chunk).eq([
            ((-1, 1), 1),
            ((0, 1), 1),
            ((1, 1), 1),
            ((-1, 0), 0),
            ((0, 0), 0),
            ((1, 0), 0)
        ]));
        let single = plan(true, 3);
        assert!(single.schedule.is_none());
        assert!(
            single
                .groups()
                .map(|g| (g.b0, g.by0_blk))
                .eq([(0, 0), (2, 0), (0, 2), (2, 2)])
        );
    }

    #[test]
    fn input_pool_never_publishes_partial_spectra_or_stale_scales() {
        let cancel = AtomicBool::new(false);
        let plan = buffer_plan(8, 8, 3, 8, true, false, false, true, 6).unwrap();
        let mut pool = InputPoolMeta::new(plan, &cancel)
            .unwrap()
            .with_storage(|| [0; 2], 0);
        let fill = |dst: &mut [i32; 2]| {
            *dst = [1, 2];
            Ok(17)
        };
        pool.get_or_fill((0, 0), &cancel, fill).unwrap();
        assert_eq!(
            pool.get_or_fill((0, 0), &cancel, |_| panic!("cache hit"))
                .unwrap(),
            (&[1, 2], 17)
        );
        let failed = pool.get_or_fill((1, 0), &cancel, |dst| {
            dst[0] = 9;
            Err(DiffusionError::F32Range)
        });
        assert!(matches!(failed, Err(DiffusionError::F32Range)));
        // Neither the evicted nor the failed key may hit this slot.
        assert!(pool.meta.slots[0].key.is_none());
        let stopped = pool.get_or_fill((1, 0), &cancel, |dst| {
            cancel.store(true, Relaxed);
            fill(dst)
        });
        assert!(matches!(stopped, Err(DiffusionError::Cancelled)));
        cancel.store(false, Relaxed);
        assert_eq!(
            pool.get_or_fill((1, 0), &cancel, |dst| {
                *dst = [3, 4];
                Ok(42)
            })
            .unwrap(),
            (&[3, 4], 42)
        );
        pool.reset_channel();
        assert_eq!(
            pool.get_or_fill((1, 0), &cancel, fill).unwrap(),
            (&[1, 2], 17)
        );
    }

    #[test]
    fn psf_slots_commit_complete_partitions_and_obey_channel_scope() {
        let cancel = AtomicBool::new(false);
        let plan = |limit| {
            buffer_plan(
                3072,
                2048,
                500,
                Config::new(limit),
                true,
                false,
                false,
                false,
                6,
            )
            .unwrap()
        };
        let row = PsfRow { p0: 0, hp: 2, q: 1 };
        let mut cache = PsfRowCache::new(plan(u64::MAX), &cancel).unwrap();
        let failed = cache.prepare(row, |p, _| {
            if p == 0 {
                Ok(())
            } else {
                Err(DiffusionError::Cancelled)
            }
        });
        assert!(matches!(failed, Err(DiffusionError::Cancelled)));
        assert_eq!(
            cache
                .prepare(row, |p, s| {
                    assert_eq!((p, s), (1, 3));
                    Ok(())
                })
                .unwrap(),
            2
        );
        cache.reset_channel(true);
        cache
            .prepare(row, |_, _| panic!("shared PSF should hit"))
            .unwrap();
        cache.reset_channel(false);
        let mut calls = 0;
        cache
            .prepare(row, |_, _| {
                calls += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(calls, 2);
        let mut rolling = PsfRowCache::new(plan(0), &cancel).unwrap();
        for _ in 0..2 {
            assert_eq!(
                rolling
                    .prepare(row, |p, s| {
                        assert_eq!(p, s);
                        calls += 1;
                        Ok(())
                    })
                    .unwrap(),
                0
            );
        }
        assert_eq!(calls, 6);
    }

    #[test]
    fn belady_peak_tracks_traversal_length() {
        // Same pool geometry, but twice as many full groups and next-use entries.
        for (f32, width) in [(false, 6), (true, 4)] {
            let bytes = |w: u32| ROOMY.layout_bytes(w * 512, 2048, 500, 6, true, f32, false);
            // Two partitions, one chunk: (group width + 1) * 2 rows * 2 q * 4 groups.
            assert_eq!(
                bytes(width * 2) - bytes(width),
                (width as u64 / 2 + 1) * 16 * 4
            );
        }
    }

    #[test]
    fn belady_phase_peaks_include_live_buffers() {
        // 6x4 blocks, p=2: four groups of 16 accesses; 7x5 distinct keys.
        let (w, h) = (3072, 2048);
        let cancel = AtomicBool::new(false);
        let plan = buffer_plan(w, h, 500, 512, true, false, false, true, 6).unwrap();
        let meta = InputPoolMeta::new(plan, &cancel).unwrap();
        let ready = PsfRowCache::new(plan, &cancel).unwrap().ready;
        assert_eq!(meta.next_use.capacity(), 64);
        assert_eq!(ready.capacity(), 4);
        let indices = 2 * 1023 * size_of::<Option<usize>>() as u64;
        assert_eq!(plan.prepare_bytes, indices + (35 + 64) * 4);
        let overhead = fixed_overhead_bytes(h, 500, 6, 1, false, false, true);
        let spectrum = 1024 * 513 * 16 + size_of::<Vec<Complex<f64>>>() as u64;
        let slots = meta.slots.capacity() as u64;
        assert_eq!(
            plan.execute_bytes,
            overhead.total
                + (6 + 4 + slots) * spectrum
                + 64 * 4
                + slots * size_of::<PoolSlotMeta>() as u64
                + 4
        );
        assert_eq!(
            ROOMY.in_place_working_bytes(w, h, 500, true, false),
            ROOMY.layout_bytes(w, h, 500, rayon::current_num_threads(), true, false, true)
                + u64::from(w) * u64::from(h) * 8
        );
        // Window init has retired and FFT plans have not started during a large build.
        // The cached octant survives both init and construction, but not an f64 retry.
        let w = 3072 * 20000;
        let win = buffer_plan(w, h, 500, 512, true, false, false, false, 6).unwrap();
        let octant = 501 * 502 / 2 * 8;
        assert_eq!(
            win.prepare_bytes,
            octant + 2 * 1023 * 4 + ((120000 + 1) * 5 + 64 * 20000) * 4
        );
        assert_eq!(
            ROOMY.working_bytes_with_threads(w, h, 500, 6, true, true),
            ROOMY
                .layout_bytes(w, h, 500, 6, true, true, false)
                .max(win.execute_bytes.max(win.prepare_bytes))
        );
    }

    #[test]
    fn belady_checks_both_limits_overflow_and_cancellation() {
        let t = Traversal {
            bx: 6,
            by: 4,
            p: 2,
            chunk: 3,
        };
        for (prepare, execute, peak) in [(1000, 0, 1396), (0, 1000, 1256)] {
            assert!(t.schedule(3, prepare, execute, peak).is_some());
            assert!(t.schedule(3, prepare, execute, peak - 1).is_none());
        }
        assert!(
            Traversal {
                bx: 1,
                by: 1,
                p: 65536,
                ..t
            }
            .schedule(3, 0, 0, u64::MAX)
            .is_none()
        );
        assert!(
            Traversal {
                bx: usize::MAX,
                ..t
            }
            .schedule(3, 0, 0, u64::MAX)
            .is_none()
        );
        assert_eq!(
            ROOMY.layout_bytes(512, 512, usize::MAX, 1, true, false, false),
            u64::MAX
        );
        assert_eq!(
            ROOMY.in_place_working_bytes(u32::MAX, u32::MAX, 500, true, false),
            u64::MAX
        );
        for side in [2_000_000, u32::MAX] {
            let huge = buffer_plan(side, side, 500, 512, false, false, false, false, 6).unwrap();
            assert!(huge.schedule.is_none());
            let meta = InputPoolMeta::new(huge, &AtomicBool::new(false)).unwrap();
            assert_eq!(meta.next_use.capacity(), 0);
            assert!(huge.execute_bytes <= super::super::DIRECT_FFT_BUDGET_BYTES);
        }
        let plan = buffer_plan(3072, 2048, 500, 512, true, false, false, true, 6).unwrap();
        assert!(matches!(
            build_input_next_use(plan, plan.schedule.unwrap(), &AtomicBool::new(true)),
            Err(DiffusionError::Cancelled)
        ));
        assert!(matches!(
            reserved(usize::MAX, 0_u32, &AtomicBool::new(false)),
            Err(DiffusionError::OutOfBudget)
        ));
    }

    #[test]
    fn optional_spectra_shrink_before_the_schedule() {
        // Two partitions per axis: full table = 4 spectra, row = 2;
        // base pool = 3 + 2 - 1. Keep each tier at its exact byte boundary.
        let plan = |limit| {
            buffer_plan(
                3072,
                2048,
                500,
                Config::new(limit),
                true,
                false,
                false,
                false,
                6,
            )
            .unwrap()
        };
        let roomy = plan(u64::MAX);
        assert!(roomy.full_psf_cache && roomy.x_pool_slots > 4);
        let one_less = plan(roomy.execute_bytes - 1);
        assert!(one_less.full_psf_cache);
        assert_eq!(one_less.x_pool_slots, roomy.x_pool_slots - 1);
        let base = plan(0);
        assert_eq!((base.psf_slots, base.x_pool_slots), (2, 4));
        let scheduled = base.execute_bytes + 64 * 4;
        let row = plan(scheduled);
        assert!(row.schedule.is_some() && !row.full_psf_cache);
        assert_eq!(row.execute_bytes, scheduled);
        assert!(plan(scheduled - 1).schedule.is_none());
        assert_eq!(
            plan(base.execute_bytes - 1).execute_bytes,
            base.execute_bytes
        );
        let full = scheduled + 2 * (1024 * 513 * 16 + size_of::<Vec<Complex<f64>>>() as u64) + 4;
        assert!(plan(full).full_psf_cache);
        assert!(!plan(full - 1).full_psf_cache);
    }

    #[test]
    fn bounded_fifo_matches_belady_bitwise() {
        fn compare<T: FftScalar>(warmth: f64, in_place: bool, radius: usize) {
            let [w, h] = DIMS;
            let src = pixels();
            let cancel = AtomicBool::new(false);
            let source = TestSource {
                pixels: &src,
                width: w,
                expensive: false,
                fail: AtomicBool::new(false),
            };
            let k = kernel_with_radius(warmth, radius);
            let norm = k.normalization::<3>(&cancel).unwrap();
            let base = Config {
                block_side: BLOCK,
                limit: 0,
            };
            let minimum = if in_place {
                base.in_place_working_bytes(w, h, radius, k.shared_channels, T::IS_F32)
            } else {
                base.working_bytes(w, h, radius, k.shared_channels, T::IS_F32)
            };
            let run = |limit| {
                let config = Config {
                    block_side: BLOCK,
                    limit,
                };
                let plan = buffer_plan(
                    w,
                    h,
                    radius,
                    config,
                    k.shared_channels,
                    T::IS_F32,
                    T::IS_F32 && !in_place,
                    in_place,
                    rayon::current_num_threads(),
                )
                .unwrap();
                let channel = if in_place { channel_bytes(w, h) } else { 0 };
                assert!(plan.execute_bytes + channel <= limit);
                if plan.traversal.p == 1 {
                    assert!(plan.schedule.is_none());
                } else if limit == u64::MAX {
                    assert!(plan.schedule.is_some());
                } else if in_place || !T::IS_F32 {
                    assert!(plan.schedule.is_none() && !plan.full_psf_cache);
                }
                let mut out = src.clone();
                if in_place {
                    apply_in_place_ols::<T>(
                        &mut out,
                        w as usize,
                        h as usize,
                        &k,
                        norm,
                        BoundaryReflect::ALL,
                        config,
                        &cancel,
                        &mut |_| {},
                    )
                    .unwrap();
                } else {
                    convolve_windowed_ols::<T, _>(
                        &mut out,
                        [0, 0, w, h],
                        &k,
                        norm,
                        None,
                        DIMS,
                        config,
                        &source,
                        &mut InternalBlockCache::default(),
                        &cancel,
                        &mut |_| {},
                    )
                    .unwrap();
                }
                out
            };
            assert_same_bits(&run(u64::MAX), &run(minimum));
        }
        for warmth in [0.0, 0.6] {
            for in_place in [false, true] {
                for radius in [3, 6, RADIUS] {
                    compare::<f32>(warmth, in_place, radius);
                    compare::<f64>(warmth, in_place, radius);
                }
            }
        }
    }

    #[test]
    fn multipartition_reuses_psf_and_input_spectra_within_budget() {
        use super::super::{DIRECT_FFT_BUDGET_BYTES, with_ols_trace};

        let cancel = AtomicBool::new(false);
        let b = 16_usize;

        // 1. 2x2 PSF across 6x4 output blocks (multiple groups): full PSF table caches
        // every distinct partition once, and input FFTs drop to the exact unique minimum in f64.
        let dims_2x2 = [6 * b as u32, 4 * b as u32];
        let src_2x2: Vec<Channels> = (0..(dims_2x2[0] * dims_2x2[1]) as usize)
            .map(|i| {
                let x = i % dims_2x2[0] as usize;
                let y = i / dims_2x2[0] as usize;
                [
                    0.1 + (x % 19) as f64 / 32.0,
                    0.2 + (y % 17) as f64 / 32.0,
                    0.15 + ((x ^ y) % 13) as f64 / 24.0,
                ]
            })
            .collect();
        for (warmth, expected_psf) in [(0.0, 4_usize), (0.6, 12_usize)] {
            let k = kernel_with_radius(warmth, 12); // 2*12+1 = 25 -> p_count = 2
            let norm = k.normalization::<3>(&cancel).unwrap();
            let mut in_place = src_2x2.clone();
            let (res, c_ip, t_ip) = with_ols_trace(|| {
                apply_in_place_ols::<f64>(
                    &mut in_place,
                    dims_2x2[0] as usize,
                    dims_2x2[1] as usize,
                    &k,
                    norm,
                    BoundaryReflect::ALL,
                    b,
                    &cancel,
                    &mut |_| {},
                )
            });
            res.unwrap();
            let (it, iu, pt, pu, vt, vu) = t_ip.summary();
            assert_eq!(c_ip.psf_ffts, expected_psf);
            assert_eq!(pt, pu);
            assert_eq!(
                it, iu,
                "2x2 6x4 f64 should reach unique input FFT lower bound"
            );
            assert_eq!(vt, vu);

            for expensive in [false, true] {
                let source = TestSource {
                    pixels: &src_2x2,
                    width: dims_2x2[0],
                    expensive,
                    fail: AtomicBool::new(false),
                };
                let mut out_f64 = vec![[0.0; 3]; src_2x2.len()];
                let (res, c_win, _) = with_ols_trace(|| {
                    convolve_windowed_ols::<f64, _>(
                        &mut out_f64,
                        [0, 0, dims_2x2[0], dims_2x2[1]],
                        &k,
                        norm,
                        None,
                        dims_2x2,
                        b,
                        &source,
                        &mut InternalBlockCache::default(),
                        &cancel,
                        &mut |_| {},
                    )
                });
                res.unwrap();
                assert_eq!(c_win.psf_ffts, expected_psf);
                assert_eq!(c_win.input_ffts, iu);
                assert_same_bits(&in_place, &out_f64);

                let mut out_f32 = vec![[0.0; 3]; src_2x2.len()];
                let (res, c_f32, _) = with_ols_trace(|| {
                    convolve_windowed_ols::<f32, _>(
                        &mut out_f32,
                        [0, 0, dims_2x2[0], dims_2x2[1]],
                        &k,
                        norm,
                        None,
                        dims_2x2,
                        b,
                        &source,
                        &mut InternalBlockCache::default(),
                        &cancel,
                        &mut |_| {},
                    )
                });
                res.unwrap();
                assert_eq!(c_f32.psf_ffts, expected_psf);
                assert!(c_f32.input_ffts < 162, "expected f32 input FFT reuse");
                let err = in_place
                    .iter()
                    .flatten()
                    .zip(out_f32.iter().flatten())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                assert!(err < 1e-5, "2x2 f32 vs f64 error too large: {err:e}");
            }
        }

        // 2. 4x4 PSF (crosses both MAX_PSF_CHUNK_F64=3 and MAX_PSF_CHUNK_F32=2) across 4x3
        // output blocks (crosses output groups + odd tail height and width) with asymmetric
        // BoundaryReflect (zero-pad on right/top, reflect on left/bottom).
        let dims_4x4 = [27_u32, 19_u32]; // 4x3 blocks with B=8
        let src_4x4 = pixels();
        let k4 = kernel(0.6); // r=13 -> p_count=4 with B=8
        let norm4 = k4.normalization::<3>(&cancel).unwrap();
        let asym = BoundaryReflect {
            left: true,
            right: false,
            top: false,
            bottom: true,
        };
        let mut got_asym = src_4x4.clone();
        let (res, c_asym, _) = with_ols_trace(|| {
            apply_in_place_ols::<f64>(
                &mut got_asym,
                dims_4x4[0] as usize,
                dims_4x4[1] as usize,
                &k4,
                norm4,
                asym,
                BLOCK,
                &cancel,
                &mut |_| {},
            )
        });
        res.unwrap();
        // Baseline 4x4 on 4x3 blocks would run 3*( (5+3)*5 + (3+1)*5 + (5+3)*4 + (3+1)*4 ) = 324 input FFTs.
        assert!(
            c_asym.input_ffts < 324,
            "expected cross-chunk/cross-group input reuse, got {}",
            c_asym.input_ffts
        );
        let r = RADIUS as isize;
        for (i, (orig, got)) in src_4x4.iter().zip(&got_asym).enumerate() {
            let (x, y) = (i % dims_4x4[0] as usize, i / dims_4x4[0] as usize);
            let mut sum = [0.0; 3];
            for dy in -r..=r {
                let sy = sample_coord(y as isize + dy, dims_4x4[1] as usize, asym.top, asym.bottom);
                let Some(sy) = sy else { continue };
                for dx in -r..=r {
                    let sx =
                        sample_coord(x as isize + dx, dims_4x4[0] as usize, asym.left, asym.right);
                    let Some(sx) = sx else { continue };
                    let px = src_4x4[sy * dims_4x4[0] as usize + sx];
                    for c in 0..3 {
                        let w = k4.eval_channel(dx.unsigned_abs(), dy.unsigned_abs(), c, norm4[c]);
                        sum[c] += w * px[c];
                    }
                }
            }
            for c in 0..3 {
                let exp = (1.0 - k4.p_s) * orig[c] + k4.p_s * sum[c];
                assert!((got[c] - exp).abs() < 1e-12, "asym pixel {i} ch {c}");
            }
        }

        // 3. Peak working_bytes stays strictly within DIRECT_FFT_BUDGET_BYTES for all radii & threads.
        for radius in [256_usize, 500, 650, 900, 1100, 1999, 2995] {
            for shared in [false, true] {
                for is_f32 in [false, true] {
                    for threads in [1_usize, 6, 64, 256] {
                        for (w, h) in [(512, 512), (1536, 1024), (3072, 2048), (6000, 4000)] {
                            let win_b = ROOMY
                                .working_bytes_with_threads(w, h, radius, threads, shared, is_f32);
                            assert!(
                                win_b <= DIRECT_FFT_BUDGET_BYTES,
                                "windowed r={radius} shared={shared} f32={is_f32} t={threads} {w}x{h}: {win_b}"
                            );
                            let ip_scratch =
                                ROOMY.layout_bytes(w, h, radius, threads, shared, is_f32, true);
                            assert!(
                                ip_scratch <= DIRECT_FFT_BUDGET_BYTES,
                                "in-place layout r={radius} shared={shared} f32={is_f32} t={threads} {w}x{h}: {ip_scratch}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "diagnostic audit of multi-partition OLS FFTs and source reads"]
    fn ols_multipartition_fft_audit() {
        use std::sync::atomic::AtomicUsize;

        struct CountingSource<'a> {
            pixels: &'a [Channels],
            width: u32,
            expensive: bool,
            calls: AtomicUsize,
            read_pixels: AtomicUsize,
        }

        impl DiffusionSource for CountingSource<'_> {
            fn fill_rect(
                &self,
                [x, y, w, h]: [u32; 4],
                out: &mut [Channels],
                _: &AtomicBool,
            ) -> Result<(), DiffusionError> {
                self.calls.fetch_add(1, Relaxed);
                self.read_pixels.fetch_add(w as usize * h as usize, Relaxed);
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

        // Use B=16 so logical block counts match real B=512 production geometries identically.
        let b = 16_usize;
        let cancel = AtomicBool::new(false);
        let cases: &[(&str, [u32; 2], usize, f64)] = &[
            ("2x2_4x3_shared (6x4->4x3)", [4 * 16, 3 * 16], 24, 0.0), // p=4 (r=24->49/16=4)? Wait: r=12 -> 25/16=2
            ("2x2_6x4_shared", [6 * 16, 4 * 16], 12, 0.0),
            ("2x2_6x4_tinted", [6 * 16, 4 * 16], 12, 0.6),
            ("3x3_4x3_shared", [4 * 16, 3 * 16], 20, 0.0),
            ("3x3_4x3_tinted", [4 * 16, 3 * 16], 20, 0.6),
            ("4x4_3x2_shared", [3 * 16, 2 * 16], 28, 0.0),
            ("4x4_4x4_shared", [4 * 16, 4 * 16], 28, 0.0),
            ("4x4_4x4_tinted", [4 * 16, 4 * 16], 28, 0.6),
            ("5x5_5x5_shared", [5 * 16, 5 * 16], 36, 0.0),
            ("8x8_3x2_shared", [3 * 16, 2 * 16], 60, 0.0),
            ("8x8_6x4_shared", [6 * 16, 4 * 16], 60, 0.0),
        ];

        eprintln!(
            "{:<22} {:<12} {:>4} {:>6}/{:<5} {:>6}/{:<5} {:>5}/{:<4} {:>7} {:>8}",
            "case",
            "mode",
            "p",
            "in_tot",
            "uniq",
            "psf_t",
            "uniq",
            "inv",
            "uniq",
            "src_cls",
            "src_px"
        );
        for &(name, dims, radius, warmth) in cases {
            if name.starts_with("2x2_4x3") {
                continue;
            }
            let p_count = (2 * radius + 1).div_ceil(b);
            let k = kernel_with_radius(warmth, radius);
            let inv_norm = k.normalization::<3>(&cancel).unwrap();
            let src: Vec<Channels> = (0..(dims[0] * dims[1]) as usize)
                .map(|i| [0.1 + (i % 13) as f64 * 0.05, 0.2, 0.3])
                .collect();

            // 1. in-place f64
            {
                let mut buf = src.clone();
                let (res, _, trace) = super::super::with_ols_trace(|| {
                    apply_in_place_ols::<f64>(
                        &mut buf,
                        dims[0] as usize,
                        dims[1] as usize,
                        &k,
                        inv_norm,
                        BoundaryReflect::ALL,
                        b,
                        &cancel,
                        &mut |_| {},
                    )
                });
                res.unwrap();
                let (it, iu, pt, pu, vt, vu) = trace.summary();
                eprintln!(
                    "{:<22} {:<12} {:>4} {:>6}/{:<5} {:>6}/{:<5} {:>5}/{:<4} {:>7} {:>8}",
                    name, "in_place_f64", p_count, it, iu, pt, pu, vt, vu, 0, 0
                );
            }
            // 2. windowed f64 (cheap & expensive)
            for expensive in [false, true] {
                let source = CountingSource {
                    pixels: &src,
                    width: dims[0],
                    expensive,
                    calls: AtomicUsize::new(0),
                    read_pixels: AtomicUsize::new(0),
                };
                let mut out = vec![[0.0; 3]; src.len()];
                let (res, _, trace) = super::super::with_ols_trace(|| {
                    convolve_windowed_ols::<f64, _>(
                        &mut out,
                        [0, 0, dims[0], dims[1]],
                        &k,
                        inv_norm,
                        None,
                        dims,
                        b,
                        &source,
                        &mut InternalBlockCache::default(),
                        &cancel,
                        &mut |_| {},
                    )
                });
                res.unwrap();
                let (it, iu, pt, pu, vt, vu) = trace.summary();
                let mode = if expensive {
                    "win_f64_exp"
                } else {
                    "win_f64_chp"
                };
                eprintln!(
                    "{:<22} {:<12} {:>4} {:>6}/{:<5} {:>6}/{:<5} {:>5}/{:<4} {:>7} {:>8}",
                    name,
                    mode,
                    p_count,
                    it,
                    iu,
                    pt,
                    pu,
                    vt,
                    vu,
                    source.calls.load(Relaxed),
                    source.read_pixels.load(Relaxed)
                );
            }
            // 3. windowed f32 bundled (cheap & expensive)
            for expensive in [false, true] {
                let source = CountingSource {
                    pixels: &src,
                    width: dims[0],
                    expensive,
                    calls: AtomicUsize::new(0),
                    read_pixels: AtomicUsize::new(0),
                };
                let mut out = vec![[0.0; 3]; src.len()];
                let (res, _, trace) = super::super::with_ols_trace(|| {
                    convolve_windowed_ols::<f32, _>(
                        &mut out,
                        [0, 0, dims[0], dims[1]],
                        &k,
                        inv_norm,
                        None,
                        dims,
                        b,
                        &source,
                        &mut InternalBlockCache::default(),
                        &cancel,
                        &mut |_| {},
                    )
                });
                res.unwrap();
                let (it, iu, pt, pu, vt, vu) = trace.summary();
                let mode = if expensive {
                    "win_f32_exp"
                } else {
                    "win_f32_chp"
                };
                eprintln!(
                    "{:<22} {:<12} {:>4} {:>6}/{:<5} {:>6}/{:<5} {:>5}/{:<4} {:>7} {:>8}",
                    name,
                    mode,
                    p_count,
                    it,
                    iu,
                    pt,
                    pu,
                    vt,
                    vu,
                    source.calls.load(Relaxed),
                    source.read_pixels.load(Relaxed)
                );
            }
        }
    }
}
