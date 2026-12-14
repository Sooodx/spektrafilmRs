use super::*;
use std::cmp::Reverse;

pub(super) const TILE_SCRATCH_BUDGET_BYTES: u64 = 256 * 1024 * 1024;
pub(super) const FULL_FRAME_SCRATCH_BUDGET_BYTES: u64 = 4 * 1024 * 1024 * 1024;

pub(super) fn full_frame_scratch_budget(available: u64, live_image_bytes: u64) -> u64 {
    // Leave half the currently available memory for the system and concurrent jobs,
    // and reserve the image buffers, including output pages that may be untouched.
    (available / 2)
        .saturating_sub(live_image_bytes)
        .min(FULL_FRAME_SCRATCH_BUDGET_BYTES)
}

pub(super) struct TileGrid {
    pub full_dims: [u32; 2],
    pub tile_dims: [u32; 2],
}

impl TileGrid {
    pub(super) fn count(&self) -> u64 {
        let [w, h] = self.full_dims;
        let [tw, th] = self.tile_dims;
        u64::from(w.div_ceil(tw)) * u64::from(h.div_ceil(th))
    }

    pub(super) fn interiors(self) -> impl Iterator<Item = CropRect> {
        let [w, h] = self.full_dims;
        let [tw, th] = self.tile_dims;
        (0..h).step_by(th as usize).flat_map(move |y| {
            (0..w).step_by(tw as usize).map(move |x| CropRect {
                x,
                y,
                width: tw.min(w - x),
                height: th.min(h - y),
            })
        })
    }
}

#[derive(Clone, Copy)]
pub(super) enum TileAdmission {
    Export,
    Bounded {
        max_render_bytes: u64,
        may_share_negative: bool,
    },
    // A second static attempt, only after an indivisible detail tile was refused.
    DetailLeafRetry {
        max_render_bytes: u64,
    },
}

impl TileAdmission {
    fn fits(self, bytes: u64) -> bool {
        match self {
            Self::Export => true,
            Self::Bounded {
                max_render_bytes, ..
            }
            | Self::DetailLeafRetry { max_render_bytes } => bytes <= max_render_bytes,
        }
    }

    fn retrying_detail_leaf(self) -> bool {
        matches!(self, Self::DetailLeafRetry { .. })
    }

    fn exact_window<T>(
        self,
        spec: DiffusionSpec,
        support: DiffusionSupport,
        blocks: Option<u32>,
        bytes: u64,
        fill: impl FnMut([u32; 2], u64) -> Result<(T, u64), DiffusionError>,
    ) -> Result<(WindowDiffusionPlan, u64, T), DiffusionError> {
        if self.retrying_detail_leaf() {
            WindowDiffusionPlan::admit_detail_leaf_exact(spec, support, blocks, bytes, fill)
        } else {
            WindowDiffusionPlan::admit_exact(spec, support, blocks, bytes, fill)
        }
    }

    // Export's worker target limits optional caches, not the minimum tile.
    fn ols_budget(self) -> u64 {
        match self {
            Self::Export => TILE_SCRATCH_BUDGET_BYTES,
            Self::Bounded {
                max_render_bytes, ..
            }
            | Self::DetailLeafRetry { max_render_bytes } => max_render_bytes,
        }
    }

    fn multiscale_spec(self, mut spec: DiffusionSpec) -> DiffusionSpec {
        if let Self::Bounded {
            max_render_bytes, ..
        }
        | Self::DetailLeafRetry { max_render_bytes } = self
        {
            spec.budget.scratch_bytes = spec.budget.scratch_bytes.min(max_render_bytes);
        }
        spec
    }
}

#[derive(Clone, Copy)]
struct ScanScratch {
    develop_peak_bytes: u64,
    retained_bytes: u64,
}

impl ScanScratch {
    fn render_peak(self, finish_bytes: u64) -> u64 {
        self.develop_peak_bytes
            .max(finish_bytes.saturating_add(self.retained_bytes))
            .max(1)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct TileScratchPeaks {
    pub prepare_peak_bytes: u64,
    pub render_peak_bytes: u64,
}

impl TileScratchPeaks {
    pub(super) fn peak_bytes(self) -> u64 {
        self.prepare_peak_bytes.max(self.render_peak_bytes)
    }

    fn include(&mut self, other: Self) {
        self.prepare_peak_bytes = self.prepare_peak_bytes.max(other.prepare_peak_bytes);
        self.render_peak_bytes = self.render_peak_bytes.max(other.render_peak_bytes);
    }
}

pub(super) struct ViewportPaddingHint {
    pub camera: u32,
    pub enlarger: u32,
    pub total: u32,
}

#[derive(Clone, Copy)]
pub(super) struct SpatialTilePlan {
    pub(super) grid: SampleGrid,
    pub(super) pixel_um: f64,
    pub(super) diffusion_budget: DiffusionBudget,
    diffusion_mode: DiffusionMode,
    camera_support: DiffusionSupport,
    enlarger_support: DiffusionSupport,
    post_camera_neg_pad: u32,
    pub(super) scan_pad: u32,
    pub(super) unsharp: Option<(f64, f64)>,
}

impl SpatialTilePlan {
    pub(super) fn new(grid: SampleGrid, full_pixel_um: f64, engine: &Engine) -> Self {
        Self::build(
            grid,
            full_pixel_um,
            engine,
            DiffusionBudget::EXPORT_TILE,
            DiffusionMode::Exact,
        )
    }

    pub(super) fn for_overview(
        grid: SampleGrid,
        pixel_um: f64,
        scale: f64,
        engine: &Engine,
    ) -> Self {
        let mut plan = Self::new(grid, pixel_um, engine);
        plan.unsharp = engine
            .unsharp_mask()
            .map(|(sigma, amount)| (sigma * scale, amount));
        plan.scan_pad = plan
            .unsharp
            .map_or(0, |(sigma, _)| spatial::unsharp_padding_px(sigma));
        plan
    }

    pub(super) fn new_preview(
        grid: SampleGrid,
        full_pixel_um: f64,
        engine: &Engine,
        multiscale: bool,
    ) -> Self {
        let mode = if multiscale {
            DiffusionMode::MultiscalePreview {
                native_dims: grid.native_dims,
                native_pixel_um: full_pixel_um,
                stride: grid.stride,
            }
        } else {
            DiffusionMode::Exact
        };
        Self::build(grid, full_pixel_um, engine, DiffusionBudget::PREVIEW, mode)
    }

    fn build(
        grid: SampleGrid,
        full_pixel_um: f64,
        engine: &Engine,
        diffusion_budget: DiffusionBudget,
        diffusion_mode: DiffusionMode,
    ) -> Self {
        let stride = f64::from(grid.stride);
        let pixel_um = full_pixel_um * stride;
        let (width, height) = grid.dimensions();
        let dims = [width, height];
        let unsharp = engine
            .unsharp_mask()
            .map(|(sigma, amount)| (sigma / stride, amount));
        let support = |filter| DiffusionSupport::new(filter, pixel_um, dims, diffusion_mode);
        let camera_support = support(engine.active_camera_diffusion());
        let enlarger_support = support(engine.active_enlarger_diffusion());
        Self {
            grid,
            pixel_um,
            diffusion_budget,
            diffusion_mode,
            camera_support,
            enlarger_support,
            post_camera_neg_pad: engine.post_camera_spatial_padding_px(pixel_um),
            scan_pad: unsharp.map_or(0, |(sigma, _)| spatial::unsharp_padding_px(sigma)),
            unsharp,
        }
    }

    pub(super) fn print_block_coalesce_span(self, engine: &Engine) -> u32 {
        engine.print_block_coalesce_span(self.camera_support.exact_pad() > 0)
    }

    pub(super) fn camera_exact_pad(self) -> u32 {
        self.camera_support.exact_pad()
    }

    pub(super) fn enlarger_exact_pad(self) -> u32 {
        self.enlarger_support.exact_pad()
    }

    pub(super) fn local_pad(self) -> u32 {
        self.post_camera_neg_pad.saturating_add(self.scan_pad)
    }

    fn exact_total_pad(self) -> u32 {
        self.local_pad()
            .saturating_add(self.camera_exact_pad())
            .saturating_add(self.enlarger_exact_pad())
    }

    pub(super) fn viewport_padding_hint(
        self,
        engine: &Engine,
        scratch_limit: u64,
    ) -> ViewportPaddingHint {
        let dims = self.dims();
        let budget = DiffusionBudget {
            scratch_bytes: self.diffusion_budget.scratch_bytes.min(scratch_limit),
            ..self.diffusion_budget
        };
        let camera = self.camera_support.scheduler_pad(dims, budget, 0);
        let coarse_bytes = self
            .coarse_print_plan(engine, budget.scratch_bytes)
            .map_or(0, |plan| plan.scratch);
        let enlarger = self
            .enlarger_support
            .scheduler_pad(dims, budget, coarse_bytes);
        ViewportPaddingHint {
            camera,
            enlarger,
            total: self
                .local_pad()
                .saturating_add(camera)
                .saturating_add(enlarger),
        }
    }

    fn coarse_print_plan(self, engine: &Engine, limit: u64) -> Option<CoarsePrintPlan> {
        let DiffusionMode::MultiscalePreview {
            native_pixel_um, ..
        } = self.diffusion_mode
        else {
            return None;
        };
        // A near support implies the diffusion descriptor already checked the
        // native L1 and far cache entry sizes, even for a downsampled viewport.
        (self.enlarger_support.near_pad().is_some() && engine.has_active_film_spatial_effects())
            .then(|| {
                engine.coarse_enlarger_plan(
                    self.grid.native_dims,
                    native_pixel_um,
                    self.diffusion_budget,
                    limit,
                )
            })
    }

    fn optical_export_tiles(
        self,
        engine: &Engine,
        separate_optical_stages: bool,
        full_tile: Option<(TileJob, TileScratchPeaks)>,
        cancelled: &AtomicBool,
    ) -> Result<TiledPlan, RenderError> {
        check_cancelled(cancelled)?;
        let (width, height) = self.grid.dimensions();
        let preferred = [width.min(OLS_TILE_SIDE), height.min(OLS_TILE_HEIGHT)];
        let candidate =
            |dims| TiledPlan::build(self, engine, dims, separate_optical_stages, cancelled);
        let (mut best, peaks) = if let Some((job, peaks)) =
            full_tile.filter(|_| !separate_optical_stages && preferred == [width, height])
        {
            (TiledPlan::single(preferred, job, peaks), peaks)
        } else {
            candidate(preferred)?
        };
        let preferred_bytes = peaks.peak_bytes();
        if preferred_bytes <= TILE_SCRATCH_BUDGET_BYTES {
            return Ok(best);
        }

        // Preserve sample-block alignment for scratch-file reads and writes.
        let key = |bytes: u64, [w, h]: [u32; 2]| {
            let over_budget = bytes > TILE_SCRATCH_BUDGET_BYTES;
            (
                over_budget,
                if over_budget { bytes } else { 0 },
                Reverse(u64::from(w) * u64::from(h)),
            )
        };
        let mut best_key = key(preferred_bytes, preferred);
        for h in 1..=OLS_TILE_HEIGHT / SAMPLE_BLOCK_SIDE {
            for w in 1..=OLS_TILE_SIDE / SAMPLE_BLOCK_SIDE {
                let dims = [
                    width.min(w * SAMPLE_BLOCK_SIDE),
                    height.min(h * SAMPLE_BLOCK_SIDE),
                ];
                if dims == preferred {
                    continue;
                }
                let (plan, peaks) = candidate(dims)?;
                // A single padded tile can exceed the worker budget for very
                // wide recursive halos. Minimize its working set in that case.
                let candidate_key = key(peaks.peak_bytes(), dims);
                if candidate_key < best_key {
                    best = plan;
                    best_key = candidate_key;
                }
            }
        }
        Ok(best)
    }
}

impl Engine {
    fn post_camera_spatial_padding_px(&self, pixel_size_um: f64) -> u32 {
        if !self.has_active_film_spatial_effects() {
            return 0;
        }
        assert!(pixel_size_um.is_finite() && pixel_size_um > 0.0);
        let filming_pad = spatial::padding_px(self.spatial, self.film, pixel_size_um);
        let dir_pad = spatial::dir_diffusion_padding_px(self.spatial, pixel_size_um);
        let grain_pad = self
            .grain
            .as_ref()
            .map_or(0, |grain| grain.padding_px(pixel_size_um));
        filming_pad
            .saturating_add(dir_pad)
            .saturating_add(grain_pad)
    }

    fn materialized_enlarger(
        &self,
        padded: CropRect,
        full_dims: [u32; 2],
        pixel_size_um: f64,
        budget: DiffusionBudget,
    ) -> InPlaceDiffusionPlan {
        DiffusionPlan::for_in_place(
            self.active_enlarger_diffusion(),
            pixel_size_um,
            full_dims,
            [padded.width, padded.height],
            diffusion::BoundaryReflect::for_tile(rect_args(padded), full_dims),
            budget,
        )
    }

    fn print_block_coalesce_span(&self, camera_active: bool) -> u32 {
        // Amortize the halation/DIR halos only if the camera optical stage is inactive.
        if self.has_active_film_spatial_effects() && !camera_active {
            3
        } else {
            1
        }
    }

    fn coarse_enlarger_plan(
        &self,
        native: [u32; 2],
        native_pixel_um: f64,
        budget: DiffusionBudget,
        limit: u64,
    ) -> CoarsePrintPlan {
        let factor = diffusion::L1_FACTOR;
        let [w, h] = native.map(|dim| dim.div_ceil(factor));
        let dims = [w, h];
        let rect = CropRect::full(w, h);
        let raw_bytes = rect.pixels() * size_of::<Channels>() as u64;
        let camera = DiffusionPlan::for_in_place(
            self.active_camera_diffusion(),
            native_pixel_um * f64::from(factor),
            dims,
            dims,
            diffusion::BoundaryReflect::ALL,
            budget,
        )
        .with_ols_limit(limit.saturating_sub(raw_bytes));
        CoarsePrintPlan {
            camera,
            scratch: camera.in_place_scratch_bytes().max(
                self.film_stage_scratch_bytes(rect)
                    .saturating_sub(raw_bytes),
            ),
        }
    }

    fn film_stage_scratch_bytes(&self, rect: CropRect) -> u64 {
        // RGB exposure plus RGB silver density and four scalar planes during DIR.
        // Without DIR the largest overlap is the RGB frame and grain/film planes.
        let per_pixel = if self.spatial.has_active_dir_diffusion() {
            80
        } else {
            64
        };
        rect.pixels() * per_pixel + spatial::gaussian_worker_scratch_bytes(rect.width, rect.height)
    }

    fn spatial_export_finish_bytes(&self, rect: CropRect, [fw, fh]: [u32; 2]) -> u64 {
        let scan_bytes = rect.pixels() * size_of::<Channels>() as u64;
        let glare_peak = if self.has_active_print_glare() {
            spatial::GlareField::scratch_bytes(rect, (fw, fh))
        } else {
            0
        };
        let unsharp = if self.unsharp_mask().is_some() {
            2 * scan_bytes + 3 * spatial::gaussian_worker_scratch_bytes(rect.width, rect.height)
        } else {
            0
        };
        scan_bytes + glare_peak.max(unsharp)
    }

    /// Use a single exact FFT per optical stage when the frame and working
    /// buffers fit the export budget. The tile path uses a smaller FFT budget.
    pub(super) fn full_frame_diffusion_export_plans(
        &self,
        dims: [u32; 2],
        pixel_um: f64,
        budget: u64,
    ) -> Option<[InPlaceDiffusionPlan; 2]> {
        let plans = [
            self.active_camera_diffusion(),
            self.active_enlarger_diffusion(),
        ]
        .map(|filter| {
            DiffusionPlan::for_in_place(
                filter,
                pixel_um,
                dims,
                dims,
                diffusion::BoundaryReflect::ALL,
                DiffusionBudget::full_frame(PrecisionPolicy::ExactF64),
            )
        });
        if !plans.iter().any(|plan| plan.is_active()) {
            return None;
        }
        let pixels = u64::from(dims[0]) * u64::from(dims[1]);
        let fft = plans
            .into_iter()
            .map(DiffusionPlan::in_place_scratch_bytes)
            .max()
            .unwrap_or_default();
        let rect = CropRect::full(dims[0], dims[1]);
        let peak = (pixels * size_of::<Channels>() as u64 + fft)
            .max(self.film_stage_scratch_bytes(rect))
            .max(self.spatial_export_finish_bytes(rect, dims));
        (peak <= budget).then_some(plans)
    }
}

use super::progress::{Stage, Weight};

// About 108 MiB of f64 RGB. Above this, generate enlarger input in bounded windows.
const MAX_MATERIALIZED_ENLARGER_PIXELS: u64 = 4_500_000;

fn rect_args(r: CropRect) -> [u32; 4] {
    [r.x, r.y, r.width, r.height]
}

#[derive(Clone, Copy)]
pub(super) struct NegativePlan {
    pub interior: CropRect,
    pub padded: CropRect,
    /// Present iff camera_exact_pad() > 0. Admission errors never bypass diffusion.
    pub camera: Option<WindowDiffusionPlan>,
}

impl NegativePlan {
    fn retained_cache_bytes(self, full_dims: [u32; 2]) -> u64 {
        self.camera.map_or(0, |camera| {
            let blocks = if camera.uses_exact_f64_ols() {
                diffusion::sample_cache_bytes(full_dims, MAX_CACHED_SAMPLE_BLOCKS as u64)
            } else {
                0
            };
            blocks.saturating_add(camera.ols_kernel_cache_bytes())
        })
    }

    fn peak(
        self,
        engine: &Engine,
        nested_quota: bool,
        full_dims: [u32; 2],
        retain_camera_cache: bool,
    ) -> u64 {
        let film = engine.film_stage_scratch_bytes(self.padded);
        let retained = if retain_camera_cache {
            self.retained_cache_bytes(full_dims)
        } else {
            0
        };
        self.camera.map_or(film, |camera| {
            // A nested multiscale camera takes its own quota reservation.
            if nested_quota && camera.is_multiscale() {
                film
            } else if camera.is_multiscale() {
                film.max(camera.windowed_scratch_bytes(0, false))
            } else {
                let use_block_cache = camera.uses_exact_f64_ols();
                (film + retained)
                    .max(rgb_bytes(self.padded) + camera.windowed_scratch_bytes(0, use_block_cache))
            }
        })
    }

    pub(super) fn camera_weight(self) -> Weight {
        self.camera.map_or(0, |_| Stage::Camera.weight(self.padded))
    }

    pub(super) fn weight(self) -> Weight {
        Stage::Film.weight(self.padded) + self.camera_weight()
    }
}

#[derive(Clone, Copy)]
pub(super) struct CoarsePrintPlan {
    pub camera: InPlaceDiffusionPlan,
    scratch: u64,
}

/// On-demand print development uses an admitted camera plan for its largest
/// pull. Edge pulls reuse that strategy on their smaller clipped geometry.
#[derive(Clone, Copy)]
pub(super) struct PrintPullPlan {
    pub camera: Option<WindowDiffusionPlan>,
    pub blocks: u32,
}

pub(super) enum ScanSource {
    Negative(NegativePlan),
    Materialized(NegativePlan, InPlaceDiffusionPlan),
    Windowed {
        window: WindowDiffusionPlan,
        pull: PrintPullPlan,
        coarse: Option<CoarsePrintPlan>,
    },
    Scratch(WindowDiffusionPlan),
}

impl ScanSource {
    fn weight(&self, scan_rect: CropRect) -> Weight {
        match self {
            Self::Negative(negative) => negative.weight(),
            Self::Materialized(negative, _) => {
                negative.weight() + Stage::MaterializedEnlarger.weight(negative.interior)
            }
            Self::Windowed { .. } | Self::Scratch(_) => Stage::Enlarger.weight(scan_rect),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Finish {
    pub interior: CropRect,
    pub unsharp: Option<(f64, f64)>,
}

impl Finish {
    fn weight(self) -> Weight {
        Stage::Raster.weight(self.interior)
            + self
                .unsharp
                .map_or(0, |_| Stage::Sharpen.weight(self.interior))
    }
}

/// The original in-place overview algorithms are the preferred exact path.
/// Oversized working sets use the same exact tile jobs as native exports.
#[derive(Clone, Copy)]
pub(super) struct OverviewFrame {
    pub camera: Option<InPlaceDiffusionPlan>,
    pub enlarger: Option<InPlaceDiffusionPlan>,
    pub finish: Finish,
}

impl OverviewFrame {
    pub(super) fn admit(
        spatial: SpatialTilePlan,
        engine: &Engine,
        thumbnail: u64,
        cached_negative: bool,
        budget: u64,
    ) -> Option<Self> {
        let dims @ [w, h] = spatial.dims();
        let rect = CropRect::full(w, h);
        let rgb = rgb_bytes(rect);
        let retained = if cached_negative { rgb } else { 0 };
        let available = budget.saturating_sub(thumbnail).saturating_sub(rgb);
        let make_plan = |filter| {
            let plan = DiffusionPlan::for_in_place(
                filter,
                spatial.pixel_um,
                dims,
                dims,
                diffusion::BoundaryReflect::ALL,
                spatial.diffusion_budget,
            );
            plan.is_active().then_some(plan.with_ols_limit(available))
        };
        let camera = make_plan(engine.active_camera_diffusion());
        let enlarger = engine.has_active_enlarger_diffusion().then(|| {
            engine
                .materialized_enlarger(rect, dims, spatial.pixel_um, spatial.diffusion_budget)
                .with_ols_limit(available.saturating_sub(retained))
        });
        let camera_peak = rgb + camera.map_or(0, InPlaceDiffusionPlan::in_place_scratch_bytes);
        let film_peak = if engine.has_active_film_spatial_effects() {
            engine.film_stage_scratch_bytes(rect)
        } else {
            rgb
        };
        let print_peak = enlarger.map_or(0, |plan| rgb + retained + plan.in_place_scratch_bytes());
        let finish_peak = engine.spatial_export_finish_bytes(rect, dims) + retained;
        let peak = camera_peak
            .max(film_peak)
            .max(print_peak)
            .max(finish_peak)
            .saturating_add(thumbnail);
        (peak <= budget).then_some(Self {
            camera,
            enlarger,
            finish: Finish {
                interior: rect,
                unsharp: spatial.unsharp,
            },
        })
    }
}

pub(super) struct TileJob {
    pub prepare: Option<NegativePlan>,
    pub scan_rect: CropRect,
    pub source: ScanSource,
    pub finish: Finish,
}

impl TileJob {
    fn weight(&self) -> Weight {
        self.prepare.map_or(0, |negative| {
            negative.weight() + Stage::ScratchWrite.weight(negative.interior)
        }) + self.source.weight(self.scan_rect)
            + Stage::Glare.weight(self.scan_rect)
            + self.finish.weight()
    }
}

fn rgb_bytes(rect: CropRect) -> u64 {
    rect.pixels() * size_of::<Channels>() as u64
}

impl SpatialTilePlan {
    /// Keep the job even when its peak exceeds the worker budget. Export can still
    /// select that geometry with a single worker.
    fn full_tile(
        self,
        engine: &Engine,
    ) -> Result<Option<(TileJob, TileScratchPeaks)>, DiffusionError> {
        let [width, height] = self.dims();
        let rect = CropRect::full(width, height);
        let exact_full =
            |filter, support| WindowDiffusionPlan::exact(self.spec(rect, filter), support);
        if exact_full(engine.active_camera_diffusion(), self.camera_support).uses_ols()
            || (self.enlarger_exact_pad() > 0
                && (rect.pixels() > MAX_MATERIALIZED_ENLARGER_PIXELS
                    || exact_full(engine.active_enlarger_diffusion(), self.enlarger_support)
                        .uses_ols()))
        {
            return Ok(None);
        }
        match self.tile_job(rect, engine, false, TileAdmission::Export) {
            Ok(tile) => Ok(Some(tile)),
            Err(DiffusionError::WindowTooLarge) => Ok(None),
            Err(error) => Err(error),
        }
    }

    fn spec(
        self,
        rect: CropRect,
        settings: super::super::DiffusionFilterSettings,
    ) -> DiffusionSpec {
        DiffusionSpec {
            settings,
            pixel_um: self.pixel_um,
            full_dims: self.dims(),
            out_rect: rect_args(rect),
            mode: self.diffusion_mode,
            budget: self.diffusion_budget,
        }
    }

    fn camera_window(
        self,
        padded: CropRect,
        engine: &Engine,
        admission: TileAdmission,
        ols_budget: u64,
    ) -> Result<Option<WindowDiffusionPlan>, DiffusionError> {
        let support = self.camera_support;
        if support.exact_pad() == 0 {
            return Ok(None);
        }
        let spec = self.spec(padded, engine.active_camera_diffusion());
        let mut multiscale = admission.multiscale_spec(spec);
        if admission.retrying_detail_leaf() {
            // In a print source this is the remainder after the outer window's overlap.
            multiscale.budget.scratch_bytes = multiscale.budget.scratch_bytes.min(ols_budget);
        }
        if let Some(window) =
            WindowDiffusionPlan::admit_multiscale(multiscale, support, 0, |_, _| {
                Ok(NearSourceScratch::default())
            })?
        {
            return Ok(Some(window));
        }
        admission
            .exact_window(spec, support, None, ols_budget, |_, _| Ok(((), 0)))
            .map(|(window, _, ())| Some(window))
    }

    pub(super) fn negative_with_pull(
        self,
        interior: CropRect,
        pull: PrintPullPlan,
    ) -> NegativePlan {
        let padded = interior.padded(self.post_camera_neg_pad, self.grid.dimensions());
        NegativePlan {
            interior,
            padded,
            camera: pull.camera.map(|camera| camera.within(rect_args(padded))),
        }
    }

    fn negative(
        self,
        interior: CropRect,
        engine: &Engine,
        admission: TileAdmission,
        ols_budget: u64,
    ) -> Result<NegativePlan, DiffusionError> {
        let padded = interior.padded(self.post_camera_neg_pad, self.grid.dimensions());
        self.admit_negative(interior, padded, engine, admission, ols_budget)
    }

    fn admit_negative(
        self,
        interior: CropRect,
        padded: CropRect,
        engine: &Engine,
        admission: TileAdmission,
        ols_budget: u64,
    ) -> Result<NegativePlan, DiffusionError> {
        if admission.retrying_detail_leaf() && engine.film_stage_scratch_bytes(padded) > ols_budget
        {
            return Err(DiffusionError::WindowTooLarge);
        }
        Ok(NegativePlan {
            interior,
            padded,
            camera: self.camera_window(padded, engine, admission, ols_budget)?,
        })
    }

    fn print_pull(
        self,
        [w, h]: [u32; 2],
        engine: &Engine,
        blocks: u32,
        admission: TileAdmission,
        ols_budget: u64,
    ) -> Result<(PrintPullPlan, u64), DiffusionError> {
        if !engine.has_active_film_spatial_effects() {
            return Ok((
                PrintPullPlan {
                    camera: None,
                    blocks,
                },
                0,
            ));
        }
        let [fw, fh] = self.dims();
        let pad = self.post_camera_neg_pad.saturating_mul(2);
        let padded = CropRect::full(w.saturating_add(pad).min(fw), h.saturating_add(pad).min(fh));
        let negative =
            self.admit_negative(CropRect::full(w, h), padded, engine, admission, ols_budget)?;
        Ok((
            PrintPullPlan {
                camera: negative.camera,
                blocks,
            },
            negative.peak(engine, false, self.dims(), false),
        ))
    }

    pub(super) fn dims(self) -> [u32; 2] {
        let (w, h) = self.grid.dimensions();
        [w, h]
    }

    /// Admit the chosen optical/source combination before executing any tile.
    /// Returns the plan and peak bytes across development and retained cache.
    fn admit_scan(
        self,
        scan: CropRect,
        engine: &Engine,
        separate: bool,
        admission: TileAdmission,
        finish_bytes: u64,
    ) -> Result<(ScanSource, ScanScratch), DiffusionError> {
        let support = self.enlarger_support;
        let spec = self.spec(scan, engine.active_enlarger_diffusion());
        let cache_bytes =
            diffusion::sample_cache_bytes(self.dims(), MAX_CACHED_SAMPLE_BLOCKS as u64);
        if separate {
            let block_bytes = diffusion::sample_cache_bytes(self.dims(), 1);
            let (window, peak, ()) = admission.exact_window(
                spec,
                support,
                Some(1),
                admission.ols_budget(),
                |_, _| Ok(((), block_bytes)),
            )?;
            return Ok((
                ScanSource::Scratch(window),
                ScanScratch {
                    develop_peak_bytes: peak,
                    retained_bytes: cache_bytes.saturating_add(window.ols_kernel_cache_bytes()),
                },
            ));
        }
        if support.exact_pad() == 0 {
            let negative = self.negative(scan, engine, admission, admission.ols_budget())?;
            return Ok((
                ScanSource::Negative(negative),
                ScanScratch {
                    develop_peak_bytes: negative.peak(engine, false, self.dims(), true),
                    retained_bytes: negative.retained_cache_bytes(self.dims()),
                },
            ));
        }
        let blocks = self.print_block_coalesce_span(engine);
        if support.near_pad().is_some() {
            let coarse = self
                .coarse_print_plan(engine, admission.multiscale_spec(spec).budget.scratch_bytes);
            let mut pull = None;
            if let Some(window) = WindowDiffusionPlan::admit_multiscale(
                admission.multiscale_spec(spec),
                support,
                coarse.map_or(0, |plan| plan.scratch),
                |near, available| {
                    let negative = self.negative(near, engine, admission, available)?;
                    pull = Some(PrintPullPlan {
                        camera: negative.camera,
                        blocks,
                    });
                    let nested_quota = negative
                        .camera
                        .filter(|camera| camera.is_multiscale())
                        .map_or(0, |camera| camera.windowed_scratch_bytes(0, false));
                    let fill = if engine.has_active_film_spatial_effects() {
                        negative.peak(engine, true, self.dims(), false)
                    } else {
                        0
                    };
                    Ok(NearSourceScratch {
                        fill_bytes: fill,
                        nested_quota_bytes: nested_quota,
                    })
                },
            )? {
                let peak = window.windowed_scratch_bytes(0, false);
                return Ok((
                    ScanSource::Windowed {
                        window,
                        pull: pull.expect("admitted near source"),
                        coarse,
                    },
                    ScanScratch {
                        develop_peak_bytes: peak,
                        retained_bytes: 0,
                    },
                ));
            }
        }
        let rect = scan.padded(support.exact_pad(), self.grid.dimensions());
        // The first pass already considered materialization. On retry, bound the print
        // source by its block pulls instead of retrying a large materialized negative.
        if !admission.retrying_detail_leaf()
            && rect.pixels() <= MAX_MATERIALIZED_ENLARGER_PIXELS
            && let Some(candidate) = self.admit_materialized(scan, rect, engine, admission)?
            && admission.fits(candidate.1.render_peak(finish_bytes))
        {
            return Ok(candidate);
        }
        if admission.retrying_detail_leaf()
            && !admission.fits(finish_bytes.saturating_add(cache_bytes))
        {
            return Err(DiffusionError::WindowTooLarge);
        }
        let (window, peak, pull) = admission.exact_window(
            spec,
            support,
            Some(blocks),
            admission.ols_budget(),
            |dims, available| self.print_pull(dims, engine, blocks, admission, available),
        )?;
        Ok((
            ScanSource::Windowed {
                window,
                pull,
                coarse: None,
            },
            ScanScratch {
                develop_peak_bytes: peak,
                retained_bytes: cache_bytes.saturating_add(window.ols_kernel_cache_bytes()),
            },
        ))
    }

    fn admit_materialized(
        self,
        scan: CropRect,
        rect: CropRect,
        engine: &Engine,
        admission: TileAdmission,
    ) -> Result<Option<(ScanSource, ScanScratch)>, DiffusionError> {
        let negative = match self.negative(rect, engine, admission, admission.ols_budget()) {
            Ok(negative) => negative,
            Err(DiffusionError::WindowTooLarge) => return Ok(None),
            Err(error) => return Err(error),
        };
        let enlarger =
            engine.materialized_enlarger(rect, self.dims(), self.pixel_um, self.diffusion_budget);
        let crop = if rect == scan { 0 } else { rgb_bytes(scan) };
        // A shared negative may survive print exposure and overlap the finish stage.
        let retained_bytes = match admission {
            TileAdmission::Bounded {
                may_share_negative: true,
                ..
            } => rgb_bytes(rect),
            _ => 0,
        };
        let enlarger = enlarger.with_ols_limit(
            admission
                .ols_budget()
                .saturating_sub(retained_bytes)
                .saturating_sub(rgb_bytes(rect)),
        );
        let develop_peak_bytes = negative.peak(engine, false, self.dims(), false).max(
            retained_bytes
                .saturating_add(rgb_bytes(rect))
                .saturating_add(enlarger.in_place_scratch_bytes().max(crop)),
        );
        Ok(Some((
            ScanSource::Materialized(negative, enlarger),
            ScanScratch {
                develop_peak_bytes,
                retained_bytes,
            },
        )))
    }

    pub(super) fn detail_leaf_job(
        self,
        interior: CropRect,
        engine: &Engine,
        max_render_bytes: u64,
        may_share_negative: bool,
    ) -> Result<TileJob, DiffusionError> {
        let ordinary = TileAdmission::Bounded {
            max_render_bytes,
            may_share_negative,
        };
        let result = self.tile_job(interior, engine, false, ordinary);
        match result {
            Err(DiffusionError::WindowTooLarge) => self.tile_job(
                interior,
                engine,
                false,
                TileAdmission::DetailLeafRetry { max_render_bytes },
            ),
            _ => result,
        }
        .map(|(job, _)| job)
    }

    pub(super) fn tile_job(
        self,
        interior: CropRect,
        engine: &Engine,
        separate: bool,
        admission: TileAdmission,
    ) -> Result<(TileJob, TileScratchPeaks), DiffusionError> {
        let scan_rect = interior.padded(self.scan_pad, self.grid.dimensions());
        let prepare = separate
            .then(|| self.negative(interior, engine, admission, admission.ols_budget()))
            .transpose()?;
        let finish = engine.spatial_export_finish_bytes(scan_rect, self.dims());
        if admission.retrying_detail_leaf() && !admission.fits(finish) {
            return Err(DiffusionError::WindowTooLarge);
        }
        let (source, scratch) = self.admit_scan(scan_rect, engine, separate, admission, finish)?;
        let render_peak_bytes = scratch.render_peak(finish);
        if !admission.fits(render_peak_bytes) {
            return Err(DiffusionError::WindowTooLarge);
        }
        let prepare_bytes = prepare.map_or(0, |negative| {
            negative.peak(engine, false, self.dims(), true).max(
                rgb_bytes(interior)
                    + diffusion::sample_cache_bytes(self.dims(), 1)
                    + negative.retained_cache_bytes(self.dims()),
            )
        });
        let job = TileJob {
            prepare,
            scan_rect,
            source,
            finish: Finish {
                interior,
                unsharp: self.unsharp,
            },
        };
        Ok((
            job,
            TileScratchPeaks {
                prepare_peak_bytes: prepare_bytes,
                render_peak_bytes,
            },
        ))
    }
}

pub(super) struct TiledPlan {
    pub tile_dims: [u32; 2],
    pub separate: bool,
    pub workers: usize,
    pub jobs: Vec<TileJob>,
}

impl TiledPlan {
    fn single(tile_dims: [u32; 2], job: TileJob, peaks: TileScratchPeaks) -> Self {
        Self::with_jobs(tile_dims, false, vec![job], peaks)
    }

    fn with_jobs(
        tile_dims: [u32; 2],
        separate: bool,
        jobs: Vec<TileJob>,
        peaks: TileScratchPeaks,
    ) -> Self {
        // The scratch preparation pass is serial; only the render peak limits concurrency.
        Self {
            tile_dims,
            separate,
            workers: (TILE_SCRATCH_BUDGET_BYTES / peaks.render_peak_bytes).max(1) as usize,
            jobs,
        }
    }

    fn build(
        spatial: SpatialTilePlan,
        engine: &Engine,
        tile_dims: [u32; 2],
        separate: bool,
        cancelled: &AtomicBool,
    ) -> Result<(Self, TileScratchPeaks), RenderError> {
        check_cancelled(cancelled)?;
        let grid = TileGrid {
            full_dims: spatial.dims(),
            tile_dims,
        };
        let mut jobs = Vec::new();
        let mut peaks = TileScratchPeaks {
            render_peak_bytes: 1,
            ..Default::default()
        };
        for interior in grid.interiors() {
            check_cancelled(cancelled)?;
            let (job, job_peaks) =
                spatial.tile_job(interior, engine, separate, TileAdmission::Export)?;
            peaks.include(job_peaks);
            jobs.push(job);
        }
        Ok((Self::with_jobs(tile_dims, separate, jobs, peaks), peaks))
    }
}

pub(super) struct FullFramePlan {
    pub camera: Option<InPlaceDiffusionPlan>,
    pub enlarger: Option<InPlaceDiffusionPlan>,
    pub post_camera: bool,
    pub finish: Finish,
}

impl FullFramePlan {
    pub(super) fn new(
        spatial: SpatialTilePlan,
        engine: &Engine,
        [camera, enlarger]: [InPlaceDiffusionPlan; 2],
    ) -> Self {
        let [w, h] = spatial.dims();
        Self {
            camera: camera.is_active().then_some(camera),
            enlarger: enlarger.is_active().then_some(enlarger),
            post_camera: engine.has_active_film_spatial_effects(),
            finish: Finish {
                interior: CropRect::full(w, h),
                unsharp: spatial.unsharp,
            },
        }
    }

    fn weight(&self) -> Weight {
        let rect = self.finish.interior;
        Stage::Sample.weight(rect)
            + Stage::Glare.weight(rect)
            + self.finish.weight()
            + self.camera.map_or(0, |_| Stage::Camera.weight(rect))
            + self.enlarger.map_or(0, |_| {
                Stage::Enlarger.weight(rect) + Stage::PrintExposure.weight(rect)
            })
            + if self.post_camera {
                Stage::Film.weight(rect)
            } else {
                0
            }
    }
}

pub(super) struct StagedCameraTile {
    pub scan_rect: CropRect,
    pub padded: CropRect,
    pub finish: Finish,
}

impl StagedCameraTile {
    fn weight(&self) -> Weight {
        Stage::Film.weight(self.padded) + Stage::Glare.weight(self.scan_rect) + self.finish.weight()
    }
}

/// Run camera optical diffusion once at full frame, then execute post-camera
/// film/DIR/grain/glare/USM stages in bounded bands or tiles from the diffused
/// exposure buffer.
pub(super) struct StagedCameraPlan {
    pub camera: InPlaceDiffusionPlan,
    pub full_rect: CropRect,
    pub tile_dims: [u32; 2],
    pub tiles: Vec<StagedCameraTile>,
}

impl StagedCameraPlan {
    fn admit(
        spatial: SpatialTilePlan,
        engine: &Engine,
        budget: u64,
        cancelled: &AtomicBool,
    ) -> Result<Option<Self>, RenderError> {
        check_cancelled(cancelled)?;
        if spatial.camera_exact_pad() == 0 || spatial.enlarger_exact_pad() > 0 {
            return Ok(None);
        }
        let dims @ [width, height] = spatial.dims();
        let full_rect = CropRect::full(width, height);
        let raw_bytes = rgb_bytes(full_rect);
        if raw_bytes >= budget {
            return Ok(None);
        }
        let remaining = budget - raw_bytes;
        let camera = DiffusionPlan::for_in_place(
            engine.active_camera_diffusion(),
            spatial.pixel_um,
            dims,
            dims,
            diffusion::BoundaryReflect::ALL,
            DiffusionBudget {
                scratch_bytes: remaining,
                precision: PrecisionPolicy::ExactF64,
            },
        )
        .with_ols_limit(remaining);
        if !camera.is_active() {
            return Ok(None);
        }
        let camera_peak = raw_bytes.saturating_add(camera.in_place_scratch_bytes());
        if camera_peak > budget {
            return Ok(None);
        }
        // Prefer full-width horizontal bands first to avoid horizontal halo
        // duplication (especially wide DIR tails), then progressively smaller
        // 2D tiles if a full-width band does not fit in the remaining budget.
        let candidates = [
            [width, height.min(1024)],
            [width, height.min(512)],
            [width, height.min(256)],
            [width.min(2048), height.min(1024)],
            [width.min(1536), height.min(1024)],
            [width.min(1024), height.min(1024)],
            [width.min(1024), height.min(512)],
            [width.min(512), height.min(512)],
        ];
        let mut seen = Vec::with_capacity(candidates.len());
        for tile_dims in candidates {
            check_cancelled(cancelled)?;
            if seen.contains(&tile_dims) {
                continue;
            }
            seen.push(tile_dims);
            let grid = TileGrid {
                full_dims: dims,
                tile_dims,
            };
            let mut tiles = Vec::with_capacity(grid.count() as usize);
            let mut fits = true;
            for interior in grid.interiors() {
                let scan_rect = interior.padded(spatial.scan_pad, (width, height));
                let padded = scan_rect.padded(spatial.post_camera_neg_pad, (width, height));
                let tile_peak = engine
                    .film_stage_scratch_bytes(padded)
                    .max(engine.spatial_export_finish_bytes(scan_rect, dims));
                if tile_peak > remaining {
                    fits = false;
                    break;
                }
                tiles.push(StagedCameraTile {
                    scan_rect,
                    padded,
                    finish: Finish {
                        interior,
                        unsharp: spatial.unsharp,
                    },
                });
            }
            if fits {
                return Ok(Some(Self {
                    camera,
                    full_rect,
                    tile_dims,
                    tiles,
                }));
            }
        }
        Ok(None)
    }

    fn weight(&self) -> Weight {
        Stage::Sample.weight(self.full_rect)
            + Stage::Camera.weight(self.full_rect)
            + self
                .tiles
                .iter()
                .map(StagedCameraTile::weight)
                .sum::<Weight>()
    }

    #[cfg(test)]
    pub(super) fn for_test(
        spatial: SpatialTilePlan,
        camera: InPlaceDiffusionPlan,
        tile_dims: [u32; 2],
    ) -> Self {
        let dims @ [width, height] = spatial.dims();
        let grid = TileGrid {
            full_dims: dims,
            tile_dims,
        };
        let tiles = grid
            .interiors()
            .map(|interior| {
                let scan_rect = interior.padded(spatial.scan_pad, (width, height));
                let padded = scan_rect.padded(spatial.post_camera_neg_pad, (width, height));
                StagedCameraTile {
                    scan_rect,
                    padded,
                    finish: Finish {
                        interior,
                        unsharp: spatial.unsharp,
                    },
                }
            })
            .collect();
        Self {
            camera,
            full_rect: CropRect::full(width, height),
            tile_dims,
            tiles,
        }
    }
}

pub(super) enum ExportPlan {
    Pointwise(CropRect),
    FullFrame(SpatialTilePlan, Box<FullFramePlan>),
    StagedCamera(SpatialTilePlan, Box<StagedCameraPlan>),
    Tiled(SpatialTilePlan, TiledPlan),
}

impl ExportPlan {
    pub(super) fn new(
        engine: &Engine,
        grid: SampleGrid,
        info: GridInfo,
        observe_headroom: impl FnOnce() -> Option<u64>,
        output_bytes: u64,
        cancelled: &AtomicBool,
    ) -> Result<Self, RenderError> {
        check_cancelled(cancelled)?;
        if !engine.has_spatial_effects() && engine.unsharp_mask().is_none() {
            return Ok(Self::Pointwise(CropRect::full(info.dims[0], info.dims[1])));
        }
        validate_spatial_extent(info.dims)?;
        let plan = SpatialTilePlan::new(grid, info.pixel_um, engine);
        let [width, height] = info.dims;
        let diffusion_pad = plan.camera_exact_pad().max(plan.enlarger_exact_pad());
        let full_tile = plan.full_tile(engine)?;
        check_cancelled(cancelled)?;
        let single_pass_fits = full_tile
            .as_ref()
            .is_some_and(|(_, peaks)| peaks.render_peak_bytes <= TILE_SCRATCH_BUDGET_BYTES);
        if !single_pass_fits && diffusion_pad > 0 {
            let budget = full_frame_scratch_budget(
                observe_headroom().unwrap_or(0),
                info.resident_input_bytes.saturating_add(output_bytes),
            );
            if let Some(diffusion) =
                engine.full_frame_diffusion_export_plans(info.dims, plan.pixel_um, budget)
            {
                return Ok(Self::FullFrame(
                    plan,
                    Box::new(FullFramePlan::new(plan, engine, diffusion)),
                ));
            }
            if let Some(staged) = StagedCameraPlan::admit(plan, engine, budget, cancelled)? {
                return Ok(Self::StagedCamera(plan, Box::new(staged)));
            }
        }
        let separate =
            !single_pass_fits && plan.camera_exact_pad() > 0 && plan.enlarger_exact_pad() > 0;
        if diffusion_pad > 0 && !single_pass_fits {
            return Ok(Self::Tiled(
                plan,
                plan.optical_export_tiles(engine, separate, full_tile, cancelled)?,
            ));
        }
        let local_pad = plan.local_pad();
        let tile_dims = if !single_pass_fits && local_pad >= 256 && width <= 8192 {
            // Wide IIR halos without optical diffusion avoid horizontal halo duplication.
            [width, height.min(1024)]
        } else {
            let base = (plan.exact_total_pad().saturating_mul(2)).clamp(512, 2048);
            info.dims.map(|size| {
                if size <= base
                    || local_pad >= size.saturating_sub(base)
                    || (single_pass_fits && diffusion_pad.saturating_mul(3) >= size)
                {
                    size
                } else {
                    base
                }
            })
        };
        let tiled = if let Some((job, peaks)) = full_tile.filter(|_| tile_dims == info.dims) {
            TiledPlan::single(tile_dims, job, peaks)
        } else {
            TiledPlan::build(plan, engine, tile_dims, false, cancelled)?.0
        };
        Ok(Self::Tiled(plan, tiled))
    }

    pub(super) fn weight(&self) -> Weight {
        match self {
            Self::Pointwise(rect) => Stage::Pointwise.weight(*rect),
            Self::FullFrame(_, plan) => plan.weight(),
            Self::StagedCamera(_, plan) => plan.weight(),
            Self::Tiled(_, plan) => plan.jobs.iter().map(TileJob::weight).sum(),
        }
    }
}

pub(super) fn validate_spatial_extent([w, h]: [u32; 2]) -> Result<(), RenderError> {
    // Budget calculations sum several f64 planes plus temporary FFT storage.
    // Validate arithmetic even for synthetic grids that have no resident allocation.
    if CropRect::full(w, h).pixels() > (isize::MAX as u64) / 128 {
        return Err(RenderError::OutputTooLarge);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{
        DiffusionFilterFamily, DiffusionFilterSettings, Settings, SpatialSettings,
    };

    #[test]
    fn high_megapixel_spatial_tile_scratch_stays_within_export_budget() {
        use crate::engine::ScannerSettings;
        let cancelled = AtomicBool::new(false);

        const BUDGET: u64 = TILE_SCRATCH_BUDGET_BYTES;
        let cinebloom_warm = DiffusionFilterSettings {
            enabled: true,
            family: DiffusionFilterFamily::CineBloom,
            strength: 1.0,
            spatial_scale: 1.5,
            halo_warmth: 0.5,
        };
        let cinebloom_cool = DiffusionFilterSettings {
            halo_warmth: -0.4,
            ..cinebloom_warm
        };

        let configs = [
            SpatialSettings {
                camera_diffusion: cinebloom_warm,
                ..SpatialSettings::default()
            },
            SpatialSettings {
                enlarger_diffusion: cinebloom_cool,
                ..SpatialSettings::default()
            },
            SpatialSettings {
                camera_diffusion: cinebloom_warm,
                enlarger_diffusion: cinebloom_cool,
                grain_enabled: true,
                print_glare_enabled: true,
                ..SpatialSettings::default()
            },
        ];

        for spatial in configs {
            let engine = Engine::new(Settings {
                spatial,
                scanner: ScannerSettings {
                    unsharp_enabled: true,
                    unsharp_sigma: 1.8,
                    unsharp_amount: 0.8,
                    ..ScannerSettings::default()
                },
                ..Settings::default()
            })
            .unwrap();

            // 24 MP, 60 MP, and 100 MP exports use OLS-aligned tiles within the 256 MiB scratch budget.
            for [w, h] in [[6000, 4000], [9504, 6336], [11648, 8736]] {
                let pixel_um = 36_000.0 / f64::from(w);
                let plan = SpatialTilePlan::new(
                    SampleGrid {
                        native_dims: [w, h],
                        origin: SpatialOrigin::default(),
                        stride: 1,
                    },
                    pixel_um,
                    &engine,
                );
                assert!(
                    plan.full_tile(&engine)
                        .unwrap()
                        .is_none_or(|(_, peaks)| { peaks.render_peak_bytes > BUDGET })
                );
                let separate = plan.camera_exact_pad() > 0 && plan.enlarger_exact_pad() > 0;
                let tile_dims = plan
                    .optical_export_tiles(&engine, separate, None, &cancelled)
                    .unwrap()
                    .tile_dims;
                assert!(tile_dims[0] <= OLS_TILE_SIDE);
                assert!(tile_dims[1] <= OLS_TILE_HEIGHT);
                assert!(
                    tile_dims
                        .into_iter()
                        .all(|dim| dim.is_multiple_of(SAMPLE_BLOCK_SIDE))
                );
                let (_, peaks) =
                    TiledPlan::build(plan, &engine, tile_dims, separate, &cancelled).unwrap();
                let (prepare, render) = (peaks.prepare_peak_bytes, peaks.render_peak_bytes);
                assert_eq!(prepare > 0, separate);
                assert!(
                    prepare.max(render) <= BUDGET,
                    "{w}x{h}, {tile_dims:?}: prepare={prepare}, render={render}, budget={BUDGET}"
                );
                println!("{w}x{h}, {tile_dims:?}: prepare={prepare}, render={render}");
            }
        }

        // A machine's live buffers reduce its available FFT budget. Known
        // headroom permits the 24 MP direct path. Low or unknown memory keeps the
        // same image on the bounded tile path.
        let dims = [6000, 4000];
        let engine = Engine::new(Settings {
            spatial: SpatialSettings {
                camera_diffusion: cinebloom_warm,
                enlarger_diffusion: cinebloom_cool,
                ..SpatialSettings::default()
            },
            ..Settings::default()
        })
        .unwrap();
        let gib = 1024_u64.pow(3);
        let info = GridInfo {
            dims,
            pixel_um: 6.0,
            origin: SpatialOrigin::default(),
            view_tag: 0,
            resident_input_bytes: u64::from(dims[0]) * u64::from(dims[1]) * 12,
        };
        let grid = SampleGrid {
            native_dims: dims,
            origin: info.origin,
            stride: 1,
        };
        let output_bytes = u64::from(dims[0]) * u64::from(dims[1]) * 6;
        for (available, expect_full_frame) in [(0, false), (2 * gib, false), (8 * gib, true)] {
            let budget =
                full_frame_scratch_budget(available, info.resident_input_bytes + output_bytes);
            assert!(budget <= FULL_FRAME_SCRATCH_BUDGET_BYTES);
            assert_eq!(
                engine
                    .full_frame_diffusion_export_plans(dims, 6.0, budget)
                    .is_some(),
                expect_full_frame,
            );
            match ExportPlan::new(
                &engine,
                grid,
                info,
                || Some(available),
                output_bytes,
                &cancelled,
            )
            .unwrap()
            {
                ExportPlan::FullFrame(..) => assert!(expect_full_frame),
                ExportPlan::StagedCamera(..) => {
                    panic!("dual optical stages cannot use camera-only staging")
                }
                ExportPlan::Tiled(_, tiled) => assert!(!expect_full_frame && tiled.separate),
                ExportPlan::Pointwise(_) => panic!("active spatial effects"),
            }
        }

        // The camera prepass owns the wider halo when both optical stages use scratch.
        let all_stages = Engine::new(Settings {
            spatial: SpatialSettings {
                camera_diffusion: cinebloom_warm,
                enlarger_diffusion: cinebloom_cool,
                halation_enabled: true,
                scatter_enabled: true,
                dir_diffusion_enabled: true,
                grain_enabled: true,
                print_glare_enabled: true,
                ..SpatialSettings::default()
            },
            ..Settings::default()
        })
        .unwrap();
        let plan = SpatialTilePlan::new(
            SampleGrid {
                native_dims: [6000, 4000],
                origin: SpatialOrigin::default(),
                stride: 1,
            },
            6.0,
            &all_stages,
        );
        let preferred = [OLS_TILE_SIDE, OLS_TILE_HEIGHT];
        let (_, preferred_peaks) =
            TiledPlan::build(plan, &all_stages, preferred, true, &cancelled).unwrap();
        let preferred_prepare = preferred_peaks.prepare_peak_bytes;
        let tile_dims = plan
            .optical_export_tiles(&all_stages, true, None, &cancelled)
            .unwrap()
            .tile_dims;
        let (_, peaks) = TiledPlan::build(plan, &all_stages, tile_dims, true, &cancelled).unwrap();
        let (prepare, render) = (peaks.prepare_peak_bytes, peaks.render_peak_bytes);
        assert!(preferred_prepare > BUDGET);
        assert!(prepare < preferred_prepare);
        assert!(render <= BUDGET);
        assert!(prepare < 900 * 1024 * 1024, "prepare={prepare}");
        println!("6000x4000, all stages, {tile_dims:?}: prepare={prepare}, render={render}");

        let wide_iir = Engine::new(Settings {
            spatial: SpatialSettings {
                camera_diffusion: DiffusionFilterSettings::default(),
                enlarger_diffusion: DiffusionFilterSettings::default(),
                ..all_stages.spatial
            },
            ..Settings::default()
        })
        .unwrap();
        let ExportPlan::Tiled(spatial, bands) =
            ExportPlan::new(&wide_iir, grid, info, || Some(0), output_bytes, &cancelled).unwrap()
        else {
            panic!("wide recursive film halos use tiled export");
        };
        assert!(spatial.local_pad() >= 256);
        assert!(!bands.separate);
        assert_eq!(bands.tile_dims, [6000, 1024]);
        assert_eq!(bands.workers, 1);

        let moderate = Engine::new(Settings {
            spatial: SpatialSettings {
                camera_diffusion: DiffusionFilterSettings {
                    enabled: true,
                    family: DiffusionFilterFamily::CineBloom,
                    strength: 0.75,
                    spatial_scale: 1.0,
                    halo_warmth: 0.0,
                },
                ..SpatialSettings::default()
            },
            ..Settings::default()
        })
        .unwrap();
        let info = GridInfo {
            dims: [1900, 1333],
            pixel_um: 18.0,
            ..info
        };
        let grid = SampleGrid {
            native_dims: info.dims,
            ..grid
        };
        let ExportPlan::Tiled(_, tiled) = ExportPlan::new(
            &moderate,
            grid,
            info,
            || panic!("a fitting tile needs no full-frame memory probe"),
            1900 * 1333 * 6,
            &cancelled,
        )
        .unwrap() else {
            panic!("moderate-resolution diffusion uses windowed export");
        };
        assert!(!tiled.separate);
        assert_eq!(tiled.tile_dims, info.dims);
        assert_eq!(tiled.jobs.len(), 1);
        assert_eq!(tiled.jobs[0].finish.interior, CropRect::full(1900, 1333));
    }

    #[test]
    fn tile_grid_covers_clipped_edges_in_row_major_order() {
        let grid = TileGrid {
            full_dims: [5, 3],
            tile_dims: [3, 2],
        };
        assert_eq!(grid.count(), 4);
        assert_eq!(
            grid.interiors().map(rect_args).collect::<Vec<_>>(),
            [[0, 0, 3, 2], [3, 0, 2, 2], [0, 2, 3, 1], [3, 2, 2, 1],]
        );
    }

    #[test]
    fn enlarger_hint_accounts_for_the_coarse_film_transform() {
        let filter = DiffusionFilterSettings {
            enabled: true,
            family: DiffusionFilterFamily::CineBloom,
            strength: 0.75,
            spatial_scale: 3.0,
            halo_warmth: 0.25,
        };
        let engine = Engine::new(Settings {
            spatial: SpatialSettings {
                camera_diffusion: filter,
                enlarger_diffusion: filter,
                ..Default::default()
            },
            ..Default::default()
        })
        .unwrap();
        let dims = [512, 384];
        let plan = SpatialTilePlan::new_preview(
            SampleGrid {
                native_dims: dims,
                origin: SpatialOrigin::default(),
                stride: 1,
            },
            0.6,
            &engine,
            true,
        );
        let support = plan.enlarger_support;
        let near = support.near_pad().unwrap();
        assert!(near < support.exact_pad());
        let (mut low, mut high) = (0, TILE_SCRATCH_BUDGET_BYTES);
        while low < high {
            let mid = (low + high) / 2;
            let budget = DiffusionBudget {
                scratch_bytes: mid,
                ..DiffusionBudget::PREVIEW
            };
            if support.scheduler_pad(dims, budget, 0) == near {
                high = mid;
            } else {
                low = mid + 1;
            }
        }
        let hint = plan.viewport_padding_hint(&engine, low);
        assert_eq!(hint.camera, near);
        assert_eq!(hint.enlarger, support.exact_pad());
        let roomy = plan.viewport_padding_hint(&engine, TILE_SCRATCH_BUDGET_BYTES);
        assert_eq!(roomy.enlarger, near);
    }

    #[test]
    fn staged_camera_sheds_optional_ols_before_rejecting() {
        let engine = Engine::new(Settings {
            spatial: SpatialSettings {
                camera_diffusion: DiffusionFilterSettings {
                    enabled: true,
                    family: DiffusionFilterFamily::CineBloom,
                    strength: 0.75,
                    spatial_scale: 1.0,
                    halo_warmth: 0.25,
                },
                ..SpatialSettings::default()
            },
            ..Settings::default()
        })
        .unwrap();
        let dims = [6000, 4000];
        let spatial = SpatialTilePlan::new(
            SampleGrid {
                native_dims: dims,
                origin: SpatialOrigin::default(),
                stride: 1,
            },
            6.0,
            &engine,
        );
        let raw = rgb_bytes(CropRect::full(6000, 4000));
        let admit = |budget| {
            StagedCameraPlan::admit(spatial, &engine, budget, &AtomicBool::new(false)).unwrap()
        };
        let roomy = admit(raw + (400 << 20)).unwrap();
        assert!(roomy.camera.uses_ols());
        let tight = raw + roomy.camera.in_place_scratch_bytes() - 1;
        let staged = admit(tight).expect("a one-byte shortfall must shed optional OLS storage");
        assert!(staged.camera.uses_ols());
        assert!(raw + staged.camera.in_place_scratch_bytes() <= tight);
        let floor = raw + roomy.camera.with_ols_limit(0).in_place_scratch_bytes();
        assert!(floor < tight);
        let minimum = admit(floor).unwrap();
        assert_eq!(raw + minimum.camera.in_place_scratch_bytes(), floor);
        assert!(admit(floor - 1).is_none());
    }

    #[test]
    fn bounded_camera_preserves_the_base_window_and_its_edge_pulls() {
        let engine = Engine::new(Settings {
            spatial: SpatialSettings {
                camera_diffusion: DiffusionFilterSettings {
                    enabled: true,
                    family: DiffusionFilterFamily::CineBloom,
                    strength: 0.75,
                    spatial_scale: 1.0,
                    halo_warmth: 0.0,
                },
                ..SpatialSettings::default()
            },
            ..Settings::default()
        })
        .unwrap();
        let grid = SampleGrid {
            native_dims: [16000, 12000],
            origin: SpatialOrigin::default(),
            stride: 1,
        };
        let rect = CropRect::full(1024, 1024);
        for preview in [true, false] {
            let mut spatial = if preview {
                SpatialTilePlan::new_preview(grid, 3.0, &engine, false)
            } else {
                SpatialTilePlan::new(grid, 40.0, &engine)
            };
            if !preview {
                spatial.diffusion_budget.scratch_bytes = 1;
            } // selector, not the worker limit
            let admit = |max_render_bytes| {
                spatial.tile_job(
                    rect,
                    &engine,
                    false,
                    TileAdmission::Bounded {
                        max_render_bytes,
                        may_share_negative: false,
                    },
                )
            };
            let (job, roomy) = admit(TILE_SCRATCH_BUDGET_BYTES).unwrap();
            let ScanSource::Negative(negative) = job.source else {
                panic!("expected camera window")
            };
            let camera = negative.camera.unwrap();
            assert!(camera.uses_ols());
            let base = NegativePlan {
                camera: Some(camera.with_ols_limit(0)),
                ..negative
            }
            .peak(&engine, false, spatial.dims(), true);
            assert!(base < roomy.render_peak_bytes);
            let (job, tight) = admit(base).expect("RGB + base OLS + source cache must fit exactly");
            assert_eq!(tight.render_peak_bytes, base);
            assert!(matches!(
                admit(base - 1),
                Err(DiffusionError::WindowTooLarge)
            ));
            let ScanSource::Negative(negative) = job.source else {
                unreachable!()
            };
            for parent in [camera, negative.camera.unwrap()] {
                let envelope = parent.windowed_scratch_bytes(0, !preview);
                for [w, h] in [[1, 1], [512, 1024], [1024, 513], [1023, 1023]] {
                    let edge = parent.within([0, 0, w, h]);
                    assert!(edge.windowed_scratch_bytes(0, !preview) <= envelope);
                }
            }
        }
    }

    #[test]
    fn detail_leaf_enlarger_readmits_block_sources_without_bypassing_dir() {
        let optical = DiffusionFilterSettings {
            enabled: true,
            family: DiffusionFilterFamily::CineBloom,
            strength: 0.75,
            halo_warmth: 0.35,
            ..Default::default()
        };
        let rect = CropRect {
            x: 3000,
            y: 2100,
            width: 258,
            height: 258,
        };
        let make = |dims: [u32; 2], dir: Option<f64>, camera: bool| {
            let engine = Engine::new(Settings {
                spatial: SpatialSettings {
                    camera_diffusion: DiffusionFilterSettings {
                        enabled: camera,
                        family: DiffusionFilterFamily::BlackProMist,
                        halo_warmth: -0.65,
                        ..optical
                    },
                    enlarger_diffusion: optical,
                    dir_diffusion_enabled: dir.is_some(),
                    dir_diffusion_scale: dir.unwrap_or(1.0),
                    ..Default::default()
                },
                ..Default::default()
            })
            .unwrap();
            let spatial = SpatialTilePlan::new_preview(
                SampleGrid {
                    native_dims: dims,
                    origin: SpatialOrigin::default(),
                    stride: 1,
                },
                35_000.0 / f64::from(dims[0]),
                &engine,
                false,
            );
            (engine, spatial)
        };
        let limit = TILE_SCRATCH_BUDGET_BYTES;
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(6)
            .build()
            .unwrap();
        pool.install(|| {
            for (dims, dir, camera, blocks) in [
                ([6000, 4000], None, false, 1),
                ([5200, 3400], Some(0.25), false, 3),
                ([6000, 4000], None, true, 1),
            ] {
                let (engine, spatial) = make(dims, dir, camera);
                assert!(matches!(
                    spatial.tile_job(
                        rect,
                        &engine,
                        false,
                        TileAdmission::Bounded {
                            max_render_bytes: limit,
                            may_share_negative: false,
                        }
                    ),
                    Err(DiffusionError::WindowTooLarge)
                ));
                let job = spatial
                    .detail_leaf_job(rect, &engine, limit, false)
                    .unwrap_or_else(|err| {
                        panic!("{dims:?}, DIR {dir:?}, camera {camera}: {err:?}")
                    });
                let ScanSource::Windowed { window, pull, .. } = job.source else {
                    panic!("expected windowed enlarger for DIR {dir:?}, camera {camera}");
                };
                assert!(window.uses_ols());
                assert_eq!(pull.blocks, blocks);
                if camera {
                    let parent = pull.camera.unwrap();
                    assert!(parent.uses_ols() && !parent.uses_exact_f64_ols());
                    let edge = spatial
                        .negative_with_pull(CropRect::full(175, 119), pull)
                        .camera
                        .unwrap();
                    assert!(edge.uses_ols() && !edge.uses_exact_f64_ols());
                    assert!(
                        edge.windowed_scratch_bytes(0, false)
                            <= parent.windowed_scratch_bytes(0, false)
                    );
                } else {
                    assert!(pull.camera.is_none());
                }
            }
            let (engine, spatial) = make([9504, 6336], Some(1.0), false);
            assert_eq!(spatial.enlarger_exact_pad(), 3167);
            assert!(matches!(
                spatial.detail_leaf_job(rect, &engine, limit, false),
                Err(DiffusionError::WindowTooLarge)
            ));

            let (engine, spatial) = make([128, 96], None, false);
            let job = spatial
                .detail_leaf_job(CropRect::full(64, 48), &engine, limit, false)
                .unwrap();
            assert!(matches!(job.source, ScanSource::Materialized(..)));
        });
    }

    #[test]
    fn detail_leaf_does_not_relax_a_finish_only_refusal() {
        let engine = Engine::new(Settings {
            spatial: SpatialSettings {
                camera_diffusion: DiffusionFilterSettings {
                    enabled: true,
                    strength: 0.75,
                    ..Default::default()
                },
                ..Default::default()
            },
            scanner: crate::engine::ScannerSettings {
                unsharp_enabled: true,
                unsharp_sigma: 1.8,
                ..Default::default()
            },
            ..Default::default()
        })
        .unwrap();
        let dims = [900, 700];
        let spatial = SpatialTilePlan::new_preview(
            SampleGrid {
                native_dims: dims,
                origin: SpatialOrigin::default(),
                stride: 1,
            },
            1000.0,
            &engine,
            false,
        );
        let rect = CropRect::full(dims[0], dims[1]);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        pool.install(|| {
            let finish = engine.spatial_export_finish_bytes(rect, dims);
            let (_, scratch) = spatial
                .admit_scan(rect, &engine, false, TileAdmission::Export, 0)
                .unwrap();
            assert!(scratch.render_peak(0) < finish);
            let job = spatial
                .detail_leaf_job(rect, &engine, finish, false)
                .unwrap();
            let ScanSource::Negative(negative) = job.source else {
                panic!("expected camera")
            };
            assert!(!negative.camera.unwrap().uses_ols());
            assert!(matches!(
                spatial.detail_leaf_job(rect, &engine, finish - 1, false),
                Err(DiffusionError::WindowTooLarge)
            ));
        });
    }

    #[test]
    fn overview_and_nested_print_charge_only_simultaneously_live_buffers() {
        let filter = DiffusionFilterSettings {
            enabled: true,
            family: DiffusionFilterFamily::CineBloom,
            strength: 0.75,
            spatial_scale: 1.0,
            halo_warmth: -0.85,
        };
        let engine = Engine::new(Settings {
            spatial: SpatialSettings {
                camera_diffusion: filter,
                enlarger_diffusion: filter,
                ..SpatialSettings::default()
            },
            ..Settings::default()
        })
        .unwrap();
        let make = |native_dims| {
            let mut spatial = SpatialTilePlan::new(
                SampleGrid {
                    native_dims,
                    origin: SpatialOrigin::default(),
                    stride: 1,
                },
                40.0,
                &engine,
            );
            spatial.diffusion_budget.scratch_bytes = 1;
            spatial
        };
        let overview = make([1536, 1024]);
        let thumbnail = 1 << 20;
        let admit = |budget| OverviewFrame::admit(overview, &engine, thumbnail, true, budget);
        let roomy = admit(u64::MAX).unwrap().enlarger.unwrap();
        assert!(roomy.uses_ols());
        let base = roomy.with_ols_limit(0).in_place_scratch_bytes();
        assert!(base < roomy.in_place_scratch_bytes());
        let floor = thumbnail + 2 * rgb_bytes(CropRect::full(1536, 1024)) + base;
        assert_eq!(
            admit(floor)
                .unwrap()
                .enlarger
                .unwrap()
                .in_place_scratch_bytes(),
            base
        );
        assert!(admit(floor - 1).is_none());

        // The padded print exceeds the materialization limit. Its source
        // develops a camera window while the outer spectra and blocks live.
        let spatial = make([6000, 4000]);
        let rect = CropRect {
            x: 1024,
            y: 1024,
            width: 1536,
            height: 1024,
        };
        let admit = |max_render_bytes| {
            spatial.tile_job(
                rect,
                &engine,
                false,
                TileAdmission::Bounded {
                    max_render_bytes,
                    may_share_negative: false,
                },
            )
        };
        let (job, roomy) = admit(u64::MAX).unwrap();
        let ScanSource::Windowed { window, pull, .. } = job.source else {
            panic!("expected nested window")
        };
        assert!(window.uses_ols() && pull.camera.unwrap().uses_ols());
        let (_, fill) = spatial
            .print_pull(
                [pull.blocks * SAMPLE_BLOCK_SIDE, SAMPLE_BLOCK_SIDE],
                &engine,
                pull.blocks,
                TileAdmission::Export,
                0,
            )
            .unwrap();
        let floor =
            rgb_bytes(job.scan_rect) + window.with_ols_limit(0).windowed_scratch_bytes(fill, true);
        assert!(floor < roomy.render_peak_bytes);
        assert_eq!(admit(floor).unwrap().1.render_peak_bytes, floor);
        assert!(matches!(
            admit(floor - 1),
            Err(DiffusionError::WindowTooLarge)
        ));
    }

    #[test]
    fn staged_camera_and_raised_full_frame_admission() {
        use crate::engine::ScannerSettings;
        let cancelled = AtomicBool::new(false);
        let gib = 1024_u64.pow(3);
        let engine = Engine::new(Settings {
            spatial: SpatialSettings {
                camera_diffusion: DiffusionFilterSettings {
                    enabled: true,
                    family: DiffusionFilterFamily::CineBloom,
                    strength: 0.75,
                    spatial_scale: 1.0,
                    halo_warmth: 0.25,
                },
                dir_diffusion_enabled: true,
                grain_enabled: true,
                grain_sublayers: true,
                ..SpatialSettings::default()
            },
            scanner: ScannerSettings {
                unsharp_enabled: true,
                unsharp_sigma: 1.4,
                unsharp_amount: 0.65,
                ..ScannerSettings::default()
            },
            ..Settings::default()
        })
        .unwrap();

        let make_plan = |dims: [u32; 2], available: u64| {
            let pixel_um = 36_000.0 / f64::from(dims[0]);
            let pixels = u64::from(dims[0]) * u64::from(dims[1]);
            let info = GridInfo {
                dims,
                pixel_um,
                origin: SpatialOrigin::default(),
                view_tag: 0,
                resident_input_bytes: pixels * 12,
            };
            let grid = SampleGrid {
                native_dims: dims,
                origin: info.origin,
                stride: 1,
            };
            ExportPlan::new(
                &engine,
                grid,
                info,
                || Some(available),
                pixels * 6,
                &cancelled,
            )
            .unwrap()
        };

        // 33 MP and 45 MP on a 16 GiB-headroom machine fit FullFrame under the 4 GiB ceiling.
        assert!(matches!(
            make_plan([7008, 4672], 16 * gib),
            ExportPlan::FullFrame(..)
        ));
        assert!(matches!(
            make_plan([8192, 5464], 16 * gib),
            ExportPlan::FullFrame(..)
        ));

        // 45 MP on moderate headroom (8 GiB available) exceeds FullFrame DIR+USM scratch,
        // so it promotes into StagedCamera with full-width horizontal bands instead of 2D tiles.
        match make_plan([8192, 5464], 8 * gib) {
            ExportPlan::StagedCamera(_, staged) => {
                assert_eq!(staged.tile_dims[0], 8192);
            }
            _ => panic!("expected 45 MP camera+DIR+USM at 8 GiB headroom to select StagedCamera"),
        }

        // 60 MP on 16 GiB headroom exceeds FullFrame DIR scratch (> 4 GiB), so StagedCamera
        // runs a single full-frame DirectFft camera pass and tiles post-camera stages in bands.
        match make_plan([9504, 6336], 16 * gib) {
            ExportPlan::StagedCamera(_, staged) => {
                assert!(!staged.camera.uses_ols());
                assert_eq!(staged.tile_dims[0], 9504);
                assert!(!staged.tiles.is_empty());
            }
            _ => panic!("expected 60 MP camera+DIR+USM at 16 GiB headroom to select StagedCamera"),
        }

        // 60 MP on moderate headroom (8 GiB available) cannot fit full-frame DirectFft alongside
        // the exposure buffer, so StagedCamera falls back to full-frame in-place OLS (zero overlap)
        // while keeping post-camera stages in bounded bands/tiles.
        match make_plan([9504, 6336], 8 * gib) {
            ExportPlan::StagedCamera(_, staged) => {
                assert!(staged.camera.uses_ols());
                assert!(!staged.tiles.is_empty());
            }
            _ => panic!("expected 60 MP camera+DIR+USM at 8 GiB headroom to select StagedCamera"),
        }

        // Tight-RAM 24 MP (4 GiB available) cannot fit FullFrame DIR scratch (~1.92 GiB),
        // so it promotes into StagedCamera with full-width horizontal bands.
        match make_plan([6000, 4000], 4 * gib) {
            ExportPlan::StagedCamera(_, staged) => {
                assert_eq!(staged.tile_dims[0], 6000);
            }
            _ => panic!("expected tight-RAM 24 MP camera+DIR+USM to select StagedCamera"),
        }

        // Unknown / zero headroom still falls back to bounded Tiled export.
        match make_plan([6000, 4000], 0) {
            ExportPlan::Tiled(_, tiled) => {
                assert!(!tiled.separate);
            }
            _ => panic!("expected zero headroom to fall back to Tiled"),
        }
    }
}
