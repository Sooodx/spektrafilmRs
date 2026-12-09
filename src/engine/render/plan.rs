use super::*;
use std::cmp::Reverse;

pub(super) const TILE_SCRATCH_BUDGET_BYTES: u64 = 256 * 1024 * 1024;
pub(super) const FULL_FRAME_SCRATCH_BUDGET_BYTES: u64 = 2 * 1024 * 1024 * 1024;

pub(super) fn full_frame_scratch_budget(available: u64, live_image_bytes: u64) -> u64 {
    // Leave half the currently available memory for the system and concurrent jobs,
    // and reserve the image buffers, including output pages that may be untouched.
    (available / 2)
        .saturating_sub(live_image_bytes)
        .min(FULL_FRAME_SCRATCH_BUDGET_BYTES)
}

#[derive(Clone, Copy)]
pub(super) struct SpatialTilePlan {
    pub(super) grid: SampleGrid,
    pub(super) pixel_um: f64,
    pub(super) diffusion_budget: DiffusionBudget,
    pub(super) diffusion_mode: DiffusionMode,
    pub(super) camera_pad: u32,
    camera_active: bool,
    post_camera_neg_pad: u32,
    pub(super) enlarger_pad: u32,
    coarse_enlarger_bytes: u64,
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
        let camera_stage = DiffusionPlan::for_window(DiffusionSpec {
            settings: engine.active_camera_diffusion(),
            pixel_um,
            full_dims: dims,
            out_rect: [0, 0, width.min(1), height.min(1)],
            mode: diffusion_mode,
            budget: diffusion_budget,
        });
        let coarse_enlarger_bytes =
            if matches!(diffusion_mode, DiffusionMode::MultiscalePreview { .. })
                && engine.has_active_enlarger_diffusion()
                && engine.has_active_film_spatial_effects()
            {
                engine.coarse_enlarger_scratch(grid.native_dims, full_pixel_um, diffusion_budget)
            } else {
                0
            };
        let enlarger_stage = DiffusionPlan::for_window_with_coarse_transform(
            DiffusionSpec {
                settings: engine.active_enlarger_diffusion(),
                pixel_um,
                full_dims: dims,
                out_rect: [0, 0, width.min(1), height.min(1)],
                mode: diffusion_mode,
                budget: diffusion_budget,
            },
            coarse_enlarger_bytes,
        );
        Self {
            grid,
            pixel_um,
            diffusion_budget,
            diffusion_mode,
            camera_pad: camera_stage.local_pad_px(),
            camera_active: camera_stage.is_active(),
            post_camera_neg_pad: engine.post_camera_spatial_padding_px(pixel_um),
            enlarger_pad: enlarger_stage.local_pad_px(),
            coarse_enlarger_bytes,
            scan_pad: unsharp.map_or(0, |(sigma, _)| engine.unsharp_padding_px(sigma)),
            unsharp,
        }
    }

    pub(super) fn print_block_coalesce_span(self, engine: &Engine) -> u32 {
        engine.print_block_coalesce_span(self.camera_active)
    }

    fn neg_pad(self) -> u32 {
        self.camera_pad.saturating_add(self.post_camera_neg_pad)
    }

    pub(super) fn local_pad(self) -> u32 {
        self.post_camera_neg_pad.saturating_add(self.scan_pad)
    }

    pub(super) fn total_pad(self) -> u32 {
        self.neg_pad()
            .saturating_add(self.enlarger_pad)
            .saturating_add(self.scan_pad)
    }

    pub(super) fn export_tile_scratch(
        self,
        engine: &Engine,
        [tile_width, tile_height]: [u32; 2],
        separate_optical_stages: bool,
        cancelled: &AtomicBool,
    ) -> Result<(u64, u64), RenderError> {
        let (width, height) = self.grid.dimensions();
        let mut peak = (0, 0);
        // The clipped halos of edge tiles can select a different FFT path.
        for y in (0..height).step_by(tile_height as usize) {
            for x in (0..width).step_by(tile_width as usize) {
                check_cancelled(cancelled)?;
                let rect = CropRect {
                    x,
                    y,
                    width: tile_width.min(width - x),
                    height: tile_height.min(height - y),
                };
                let (prepare, render) = engine.spatial_tile_scratch_bytes(
                    rect,
                    [width, height],
                    self.pixel_um,
                    separate_optical_stages,
                );
                peak = (peak.0.max(prepare), peak.1.max(render));
            }
        }
        Ok(peak)
    }

    pub(super) fn optical_export_tile_dims(
        self,
        engine: &Engine,
        separate_optical_stages: bool,
        cancelled: &AtomicBool,
    ) -> Result<[u32; 2], RenderError> {
        let (width, height) = self.grid.dimensions();
        let preferred = [width.min(OLS_TILE_SIDE), height.min(OLS_TILE_HEIGHT)];
        let footprint = |dims| {
            let (prepare, render) =
                self.export_tile_scratch(engine, dims, separate_optical_stages, cancelled)?;
            Ok::<_, RenderError>(prepare.max(render))
        };
        let preferred_bytes = footprint(preferred)?;
        if preferred_bytes <= TILE_SCRATCH_BUDGET_BYTES {
            return Ok(preferred);
        }

        // Preserve sample-block alignment for scratch-file reads and writes.
        let mut best = preferred;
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
                let bytes = footprint(dims)?;
                // A single padded tile can exceed the worker budget for very
                // wide recursive halos. Minimize its working set in that case.
                let candidate_key = key(bytes, dims);
                if candidate_key < best_key {
                    best = dims;
                    best_key = candidate_key;
                }
            }
        }
        Ok(best)
    }
}

impl Engine {
    fn print_block_coalesce_span(&self, camera_active: bool) -> u32 {
        // Amortize the halation/DIR halos only if the camera optical stage is inactive.
        if self.has_active_film_spatial_effects() && !camera_active {
            3
        } else {
            1
        }
    }

    fn coarse_enlarger_scratch(
        &self,
        native: [u32; 2],
        native_pixel_um: f64,
        budget: DiffusionBudget,
    ) -> u64 {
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
        );
        camera.in_place_scratch_bytes().max(
            self.film_stage_scratch_bytes(rect)
                .saturating_sub(raw_bytes),
        )
    }

    /// Peak working buffers for scratch-file preparation and for final rendering.
    /// The two passes run in sequence and have separate sample caches.
    fn spatial_tile_scratch_bytes(
        &self,
        interior: CropRect,
        full_dims: [u32; 2],
        pixel_um: f64,
        separate_optical_stages: bool,
    ) -> (u64, u64) {
        let [fw, fh] = full_dims;
        let scan_pad = self
            .unsharp_mask()
            .map_or(0, |(sigma, _)| self.unsharp_padding_px(sigma));
        let scan_rect = interior.padded(scan_pad, (fw, fh));
        let scan_bytes = scan_rect.pixels() * size_of::<Channels>() as u64;
        let post_cam_pad = self.post_camera_spatial_padding_px(pixel_um);
        let cache_bytes = diffusion::sample_cache_bytes(full_dims, MAX_CACHED_SAMPLE_BLOCKS as u64);
        let budget = DiffusionBudget::EXPORT_TILE;

        let neg_stage_bytes = |post_cam_rect: CropRect| {
            let film_bytes = self.film_stage_scratch_bytes(post_cam_rect);
            if self.spatial.has_active_camera_diffusion() {
                let cam_plan = DiffusionPlan::for_window(DiffusionSpec {
                    settings: self.active_camera_diffusion(),
                    pixel_um,
                    full_dims,
                    out_rect: rect_args(post_cam_rect),
                    mode: DiffusionMode::Exact,
                    budget,
                });
                let cam_bytes = post_cam_rect.pixels() * size_of::<Channels>() as u64
                    + cam_plan.windowed_scratch_bytes(0, false);
                film_bytes.max(cam_bytes)
            } else {
                film_bytes
            }
        };

        let finish = self.spatial_export_finish_bytes(scan_rect, full_dims);
        if separate_optical_stages {
            // Scratch I/O uses one packed block alongside the exposure pixels.
            let block_bytes = diffusion::sample_cache_bytes(full_dims, 1);
            let prepare = neg_stage_bytes(interior.padded(post_cam_pad, (fw, fh)))
                .max(interior.pixels() * size_of::<Channels>() as u64 + block_bytes);
            let enl_plan = DiffusionPlan::for_window(DiffusionSpec {
                settings: self.active_enlarger_diffusion(),
                pixel_um,
                full_dims,
                out_rect: rect_args(scan_rect),
                mode: DiffusionMode::Exact,
                budget,
            });
            let render = scan_bytes + enl_plan.windowed_scratch_bytes(block_bytes, true);
            return (prepare, render.max(finish + cache_bytes));
        }

        let (develop, retained) = if self.has_active_enlarger_diffusion() {
            let enlarger_pad = DiffusionPlan::for_window(DiffusionSpec {
                settings: self.active_enlarger_diffusion(),
                pixel_um,
                full_dims,
                out_rect: [0, 0, fw, fh],
                mode: DiffusionMode::Exact,
                budget,
            })
            .local_pad_px();
            let enlarger_rect = scan_rect.padded(enlarger_pad, (fw, fh));
            let enlarger_pixels = enlarger_rect.pixels();
            if enlarger_pixels <= MAX_MATERIALIZED_ENLARGER_PIXELS {
                let fft = DiffusionPlan::for_in_place(
                    self.active_enlarger_diffusion(),
                    pixel_um,
                    full_dims,
                    [enlarger_rect.width, enlarger_rect.height],
                    diffusion::BoundaryReflect::for_tile(rect_args(enlarger_rect), full_dims),
                    budget,
                )
                .in_place_scratch_bytes();
                let crop_bytes = if enlarger_rect == scan_rect {
                    0
                } else {
                    scan_bytes
                };
                let develop = neg_stage_bytes(enlarger_rect.padded(post_cam_pad, (fw, fh)))
                    .max(enlarger_pixels * size_of::<Channels>() as u64 + fft.max(crop_bytes));
                (develop, 0)
            } else {
                let fill_bytes = if self.has_active_film_spatial_effects() {
                    let coalesce_blocks =
                        self.print_block_coalesce_span(self.spatial.has_active_camera_diffusion());
                    let width = coalesce_blocks * SAMPLE_BLOCK_SIDE;
                    let double_pad = post_cam_pad.saturating_mul(2);
                    neg_stage_bytes(CropRect::full(
                        width.saturating_add(double_pad).min(fw),
                        SAMPLE_BLOCK_SIDE.saturating_add(double_pad).min(fh),
                    ))
                } else {
                    0
                };
                let window = DiffusionPlan::for_window(DiffusionSpec {
                    settings: self.active_enlarger_diffusion(),
                    pixel_um,
                    full_dims,
                    out_rect: rect_args(scan_rect),
                    mode: DiffusionMode::Exact,
                    budget,
                })
                .windowed_scratch_bytes(fill_bytes, true);
                (scan_bytes + window, cache_bytes)
            }
        } else {
            (neg_stage_bytes(scan_rect.padded(post_cam_pad, (fw, fh))), 0)
        };
        (0, develop.max(finish + retained).max(1))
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

    pub(super) fn fits_single_pass_spatial_export(
        &self,
        full_dims: [u32; 2],
        pixel_um: f64,
        budget_bytes: u64,
    ) -> bool {
        let exact_full = |settings| {
            DiffusionPlan::for_window(DiffusionSpec {
                settings,
                pixel_um,
                full_dims,
                out_rect: [0, 0, full_dims[0], full_dims[1]],
                mode: DiffusionMode::Exact,
                budget: DiffusionBudget::EXPORT_TILE,
            })
        };
        if self.spatial.has_active_camera_diffusion()
            && exact_full(self.active_camera_diffusion()).uses_ols()
        {
            return false;
        }
        if self.has_active_enlarger_diffusion()
            && (u64::from(full_dims[0]) * u64::from(full_dims[1])
                > MAX_MATERIALIZED_ENLARGER_PIXELS
                || exact_full(self.active_enlarger_diffusion()).uses_ols())
        {
            return false;
        }
        self.spatial_tile_scratch_bytes(
            CropRect::full(full_dims[0], full_dims[1]),
            full_dims,
            pixel_um,
            false,
        )
        .1 <= budget_bytes
    }

    /// Use a single exact FFT per optical stage when the frame and working
    /// buffers fit the export budget. The tile path uses a smaller FFT budget.
    pub(super) fn full_frame_diffusion_export_steps(
        &self,
        dims: [u32; 2],
        pixel_um: f64,
        budget: u64,
    ) -> Option<[u64; 2]> {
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
        let steps = plans.map(DiffusionPlan::steps);
        if steps == [0, 0] {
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
        (peak <= budget).then_some(steps)
    }
}

use super::progress::Work;

// About 108 MiB of f64 RGB. Above this, generate enlarger input in bounded windows.
const MAX_MATERIALIZED_ENLARGER_PIXELS: u64 = 4_500_000;

pub(super) fn rect_args(r: CropRect) -> [u32; 4] {
    [r.x, r.y, r.width, r.height]
}

#[derive(Clone, Copy)]
pub(super) struct NegativePlan {
    pub interior: CropRect,
    pub padded: CropRect,
    pub camera: Option<DiffusionPlan>,
}

impl NegativePlan {
    pub(super) fn steps(self) -> u64 {
        match self.camera {
            Some(window) => Work::Camera(window.steps()).steps() + Work::PostCamera.steps(),
            None => Work::Film.steps(),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum ScanSource {
    Negative(NegativePlan),
    Materialized(NegativePlan),
    Windowed(DiffusionPlan),
    Scratch(DiffusionPlan),
}

impl ScanSource {
    fn steps(self) -> u64 {
        match self {
            Self::Negative(negative) => negative.steps(),
            Self::Materialized(negative) => negative.steps() + Work::MaterializedEnlarger.steps(),
            Self::Windowed(window) | Self::Scratch(window) => {
                Work::Enlarger(window.steps()).steps()
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Finish {
    pub interior: CropRect,
    pub unsharp: Option<(f64, f64)>,
}

impl Finish {
    fn steps(self) -> u64 {
        Work::Glare.steps()
            + Work::Encode(self.interior.height).steps()
            + self.unsharp.map_or(0, |_| Work::Sharpen.steps())
    }
}

pub(super) struct TileJob {
    pub prepare: Option<NegativePlan>,
    pub scan_rect: CropRect,
    pub source: ScanSource,
    pub finish: Finish,
}

impl TileJob {
    fn steps(&self) -> u64 {
        self.prepare
            .map_or(0, |negative| negative.steps() + Work::ScratchWrite.steps())
            + self.source.steps()
            + self.finish.steps()
    }
}

impl SpatialTilePlan {
    pub(super) fn negative(self, interior: CropRect, engine: &Engine) -> NegativePlan {
        let padded = interior.padded(self.post_camera_neg_pad, self.grid.dimensions());
        NegativePlan {
            interior,
            padded,
            camera: self.camera_window(padded, engine),
        }
    }

    fn camera_window(self, padded: CropRect, engine: &Engine) -> Option<DiffusionPlan> {
        self.camera_active.then(|| {
            DiffusionPlan::for_window(DiffusionSpec {
                settings: engine.active_camera_diffusion(),
                pixel_um: self.pixel_um,
                full_dims: self.dims(),
                out_rect: rect_args(padded),
                mode: self.diffusion_mode,
                budget: self.diffusion_budget,
            })
        })
    }

    pub(super) fn print_window_fill_bytes(self, [w, h]: [u32; 2], engine: &Engine) -> u64 {
        if !engine.has_active_film_spatial_effects() {
            return 0;
        }
        let [fw, fh] = self.dims();
        let pad = self.post_camera_neg_pad.saturating_mul(2);
        let padded = CropRect::full(w.saturating_add(pad).min(fw), h.saturating_add(pad).min(fh));
        let film = engine.film_stage_scratch_bytes(padded);
        // A nested multiscale camera reserves its own window separately in the shared quota.
        let camera = self
            .camera_window(padded, engine)
            .filter(|cam| !cam.is_multiscale());
        film.max(camera.map_or(0, |cam| {
            padded.pixels() * size_of::<Channels>() as u64 + cam.windowed_scratch_bytes(0, false)
        }))
    }

    pub(super) fn dims(self) -> [u32; 2] {
        let (w, h) = self.grid.dimensions();
        [w, h]
    }

    pub(super) fn scan_source(
        self,
        scan_rect: CropRect,
        engine: &Engine,
        separate: bool,
    ) -> ScanSource {
        let enlarger = || {
            let spec = DiffusionSpec {
                settings: engine.active_enlarger_diffusion(),
                pixel_um: self.pixel_um,
                full_dims: self.dims(),
                out_rect: rect_args(scan_rect),
                mode: self.diffusion_mode,
                budget: self.diffusion_budget,
            };
            let plan =
                DiffusionPlan::for_window_with_coarse_transform(spec, self.coarse_enlarger_bytes);
            if plan.is_multiscale() {
                let pad = plan.local_pad_px().saturating_mul(2);
                let [fw, fh] = self.dims();
                let halo = [
                    scan_rect.width.saturating_add(pad).min(fw),
                    scan_rect.height.saturating_add(pad).min(fh),
                ];
                let fill = self.print_window_fill_bytes(halo, engine);
                if plan.windowed_scratch_bytes(fill, true) > self.diffusion_budget.scratch_bytes {
                    // Resolve this fallback before any caller reads the plan's pad/steps.
                    return DiffusionPlan::for_window(DiffusionSpec {
                        mode: DiffusionMode::Exact,
                        ..spec
                    });
                }
            }
            plan
        };
        if separate {
            ScanSource::Scratch(enlarger())
        } else if engine.has_active_enlarger_diffusion() {
            let window = enlarger();
            if window.is_multiscale() {
                ScanSource::Windowed(window)
            } else {
                let rect = scan_rect.padded(window.local_pad_px(), self.grid.dimensions());
                if rect.pixels() <= MAX_MATERIALIZED_ENLARGER_PIXELS {
                    ScanSource::Materialized(self.negative(rect, engine))
                } else {
                    ScanSource::Windowed(window)
                }
            }
        } else {
            ScanSource::Negative(self.negative(scan_rect, engine))
        }
    }
}

pub(super) struct TiledPlan {
    pub tile_dims: [u32; 2],
    pub separate: bool,
    pub workers: usize,
    pub jobs: Vec<TileJob>,
}

impl TiledPlan {
    pub(super) fn new(
        spatial: SpatialTilePlan,
        engine: &Engine,
        tile_dims: [u32; 2],
        separate: bool,
        cancelled: &AtomicBool,
    ) -> Result<Self, RenderError> {
        let [w, h] = spatial.dims();
        let [tw, th] = tile_dims;
        let mut jobs = Vec::new();
        for y in (0..h).step_by(th as usize) {
            for x in (0..w).step_by(tw as usize) {
                check_cancelled(cancelled)?;
                let interior = CropRect {
                    x,
                    y,
                    width: tw.min(w - x),
                    height: th.min(h - y),
                };
                let scan_rect = interior.padded(spatial.scan_pad, (w, h));
                jobs.push(TileJob {
                    prepare: separate.then(|| spatial.negative(interior, engine)),
                    scan_rect,
                    source: spatial.scan_source(scan_rect, engine, separate),
                    finish: Finish {
                        interior,
                        unsharp: spatial.unsharp,
                    },
                });
            }
        }
        // Developed pixels, DIR silver densities and filter scratch all limit concurrency.
        let (_, bytes) = spatial.export_tile_scratch(engine, tile_dims, separate, cancelled)?;
        Ok(Self {
            tile_dims,
            separate,
            workers: (TILE_SCRATCH_BUDGET_BYTES / bytes).max(1) as usize,
            jobs,
        })
    }
}

pub(super) struct FullFramePlan {
    pub camera: Option<Work>,
    pub enlarger: Option<Work>,
    pub post_camera: bool,
    pub finish: Finish,
}

impl FullFramePlan {
    pub(super) fn new(
        spatial: SpatialTilePlan,
        engine: &Engine,
        [camera, enlarger]: [u64; 2],
    ) -> Self {
        let [w, h] = spatial.dims();
        Self {
            camera: (camera > 0).then_some(Work::Camera(camera)),
            enlarger: (enlarger > 0).then_some(Work::Enlarger(enlarger)),
            post_camera: engine.has_active_film_spatial_effects(),
            finish: Finish {
                interior: CropRect::full(w, h),
                unsharp: spatial.unsharp,
            },
        }
    }

    fn steps(&self) -> u64 {
        Work::Sample(self.finish.interior.height).steps()
            + self.finish.steps()
            + self.camera.map_or(0, Work::steps)
            + self
                .enlarger
                .map_or(0, |work| work.steps() + Work::PrintExposure.steps())
            + if self.post_camera {
                Work::PostCamera.steps()
            } else {
                0
            }
    }
}

pub(super) enum ExportPlan {
    Pointwise(u32),
    FullFrame(SpatialTilePlan, FullFramePlan),
    Tiled(SpatialTilePlan, TiledPlan),
}

impl ExportPlan {
    pub(super) fn new(
        engine: &Engine,
        grid: SampleGrid,
        info: GridInfo,
        available: u64,
        output_bytes: u64,
        cancelled: &AtomicBool,
    ) -> Result<Self, RenderError> {
        check_cancelled(cancelled)?;
        if !engine.has_spatial_effects() && engine.unsharp_mask().is_none() {
            return Ok(Self::Pointwise(info.dims[1]));
        }
        output_bytes_for_spatial(info.dims)?;
        let plan = SpatialTilePlan::new(grid, info.pixel_um, engine);
        let [width, height] = info.dims;
        let diffusion_pad = plan.camera_pad.max(plan.enlarger_pad);
        let single_pass_fits = engine.fits_single_pass_spatial_export(
            info.dims,
            plan.pixel_um,
            TILE_SCRATCH_BUDGET_BYTES,
        );
        if !single_pass_fits && diffusion_pad > 0 {
            let budget = full_frame_scratch_budget(
                available,
                info.resident_input_bytes.saturating_add(output_bytes),
            );
            if let Some(steps) =
                engine.full_frame_diffusion_export_steps(info.dims, plan.pixel_um, budget)
            {
                return Ok(Self::FullFrame(
                    plan,
                    FullFramePlan::new(plan, engine, steps),
                ));
            }
        }
        let separate = !single_pass_fits && plan.camera_pad > 0 && plan.enlarger_pad > 0;
        let local_pad = plan.local_pad();
        let tile_dims = if diffusion_pad > 0 && !single_pass_fits {
            plan.optical_export_tile_dims(engine, separate, cancelled)?
        } else if !single_pass_fits && local_pad >= 256 && width <= 8192 {
            // Wide IIR halos without optical diffusion avoid horizontal halo duplication.
            [width, height.min(1024)]
        } else {
            let base = (plan.total_pad().saturating_mul(2)).clamp(512, 2048);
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
        Ok(Self::Tiled(
            plan,
            TiledPlan::new(plan, engine, tile_dims, separate, cancelled)?,
        ))
    }

    pub(super) fn steps(&self) -> u64 {
        match self {
            Self::Pointwise(height) => Work::Pointwise(*height).steps(),
            Self::FullFrame(_, plan) => plan.steps(),
            Self::Tiled(_, plan) => plan.jobs.iter().map(TileJob::steps).sum(),
        }
    }
}

fn output_bytes_for_spatial([w, h]: [u32; 2]) -> Result<(), RenderError> {
    // Budget calculations sum several f64 planes plus temporary FFT storage.
    // Validate arithmetic even for synthetic grids that have no resident allocation.
    if CropRect::full(w, h).pixels() > (isize::MAX as u64) / 128 {
        return Err(RenderError::OutputTooLarge);
    }
    Ok(())
}
