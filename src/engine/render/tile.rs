use super::*;
use super::{
    cache::try_cached,
    plan::{NegativePlan, ScanSource, rect_args},
    progress::{Progress, Work},
};

const MAX_CACHED_DETAIL_PIXELS: u64 = 3_840 * 2_160;

pub(super) enum SpatialTileStage {
    Negative(Arc<Vec<[f64; 3]>>),
    PrintRaw(Vec<[f64; 3]>),
}

pub(super) struct SpatialTile {
    pub rect: CropRect,
    pub stage: SpatialTileStage,
    pub glare: Option<GlareField>,
}

impl SpatialTile {
    pub(super) fn render(&self, engine: &Engine, x: u32, y: u32) -> [f64; 3] {
        let index = self.rect.pixel_index(x, y);
        let glare = self.glare.as_ref().map(|field| field.amount(x, y));
        match &self.stage {
            SpatialTileStage::Negative(densities) => {
                engine.print_negative_with_glare(densities[index], glare)
            }
            SpatialTileStage::PrintRaw(print_raw) => {
                encode_scan(engine.linear_output_from_print_raw(print_raw[index], glare))
            }
        }
    }

    pub(super) fn export_pixel(
        &self,
        engine: &Engine,
        transform: &OutputTransform,
        x: u32,
        y: u32,
    ) -> [f64; 3] {
        let index = self.rect.pixel_index(x, y);
        let glare = self.glare.as_ref().map(|field| field.amount(x, y));
        match &self.stage {
            SpatialTileStage::Negative(densities) => {
                engine.print_negative_with_output(densities[index], glare, transform)
            }
            SpatialTileStage::PrintRaw(print_raw) => transform.encode_rgb(
                engine.linear_output_from_print_raw_in(print_raw[index], glare, transform),
            ),
        }
    }

    pub(super) fn sharpen(
        self,
        interior: CropRect,
        (sigma, amount): (f64, f64),
        engine: &Engine,
        output: Option<&OutputTransform>,
        cancelled: &AtomicBool,
    ) -> Option<Vec<[f64; 3]>> {
        let Self { rect, stage, glare } = self;
        let mut pixels = match stage {
            SpatialTileStage::Negative(pixels) => {
                check_cancelled(cancelled).ok()?;
                let mut pixels = Arc::unwrap_or_clone(pixels);
                pixels
                    .par_chunks_exact_mut(rect.width as usize)
                    .enumerate()
                    .try_for_each(|(row, pixels)| {
                        check_cancelled(cancelled)?;
                        let y = rect.y + row as u32;
                        for (pixel, x) in pixels.iter_mut().zip(rect.x..rect.x + rect.width) {
                            let glare = glare.as_ref().map(|field| field.amount(x, y));
                            *pixel = match output {
                                Some(transform) => {
                                    engine.linear_output_in(*pixel, glare, transform)
                                }
                                None => engine.linear_output(*pixel, glare),
                            };
                        }
                        Ok::<_, ()>(())
                    })
                    .ok()?;
                pixels
            }
            SpatialTileStage::PrintRaw(mut pixels) => {
                pixels
                    .par_chunks_exact_mut(rect.width as usize)
                    .enumerate()
                    .try_for_each(|(row, pixels)| {
                        check_cancelled(cancelled)?;
                        let y = rect.y + row as u32;
                        for (pixel, x) in pixels.iter_mut().zip(rect.x..rect.x + rect.width) {
                            let glare = glare.as_ref().map(|field| field.amount(x, y));
                            *pixel = match output {
                                Some(transform) => {
                                    engine.linear_output_from_print_raw_in(*pixel, glare, transform)
                                }
                                None => engine.linear_output_from_print_raw(*pixel, glare),
                            };
                        }
                        Ok::<_, ()>(())
                    })
                    .ok()?;
                pixels
            }
        };
        drop(glare);
        apply_unsharp_mask_cancellable(
            &mut pixels,
            rect.width as usize,
            rect.height as usize,
            sigma,
            amount,
            cancelled,
        )?;
        crop_channels(
            pixels,
            rect.width as usize,
            (interior.x - rect.x) as usize,
            (interior.y - rect.y) as usize,
            interior.width as usize,
            interior.height as usize,
            cancelled,
        )
    }
}

struct CameraGridSource<'a, G> {
    input: &'a Input<G>,
    grid: SampleGrid,
    engine: &'a Engine,
}

impl<G: PixelGrid> DiffusionSource for CameraGridSource<'_, G> {
    fn fill_rect(
        &self,
        [rx, ry, rw, rh]: [u32; 4],
        dst: &mut [Channels],
        cancelled: &AtomicBool,
    ) -> Result<(), DiffusionError> {
        let rw_u = rw as usize;
        if rh <= 4 {
            check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
            for (dy, row) in dst.chunks_exact_mut(rw_u).enumerate() {
                let gy = ry + dy as u32;
                for (dx, slot) in row.iter_mut().enumerate() {
                    *slot = self.engine.film_raw_exposure(self.grid.sample(
                        self.input,
                        rx + dx as u32,
                        gy,
                    ));
                }
            }
            return Ok(());
        }
        dst.par_chunks_exact_mut(rw_u)
            .enumerate()
            .try_for_each(|(dy, row)| {
                check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
                let gy = ry + dy as u32;
                for (dx, slot) in row.iter_mut().enumerate() {
                    *slot = self.engine.film_raw_exposure(self.grid.sample(
                        self.input,
                        rx + dx as u32,
                        gy,
                    ));
                }
                Ok::<_, DiffusionError>(())
            })
    }
}

struct OnDemandPrintSource<'a, G> {
    input: &'a Input<G>,
    plan: SpatialTilePlan,
    engine: &'a Engine,
    diffusion_cache: Option<&'a DiffusionCache>,
}

impl<G: PixelGrid> DiffusionSource for OnDemandPrintSource<'_, G> {
    fn fill_rect(
        &self,
        [rx, ry, rw, rh]: [u32; 4],
        dst: &mut [Channels],
        cancelled: &AtomicBool,
    ) -> Result<(), DiffusionError> {
        let rw_u = rw as usize;
        if !self.engine.has_active_film_spatial_effects() {
            return dst
                .par_chunks_exact_mut(rw_u)
                .enumerate()
                .try_for_each(|(dy, row)| {
                    check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
                    let gy = ry + dy as u32;
                    for (dx, slot) in row.iter_mut().enumerate() {
                        let density = self.engine.develop_negative(self.plan.grid.sample(
                            self.input,
                            rx + dx as u32,
                            gy,
                        ));
                        *slot = self
                            .engine
                            .print_linear_exposure(density)
                            .expect("enlarger diffusion requires Print stage");
                    }
                    Ok::<_, DiffusionError>(())
                });
        }
        let strip_rect = CropRect {
            x: rx,
            y: ry,
            width: rw,
            height: rh,
        };
        let densities = self.input.develop_tile_negative_with_caches(
            self.plan,
            self.plan.negative(strip_rect, self.engine),
            self.engine,
            cancelled,
            None,
            self.diffusion_cache,
            None,
        )?;
        let mut strip_raw = Arc::unwrap_or_clone(densities);
        self.engine
            .map_print_linear_exposure_in_place(&mut strip_raw, cancelled)
            .ok_or(DiffusionError::Cancelled)?;
        dst.copy_from_slice(&strip_raw);
        Ok(())
    }

    fn is_expensive(&self) -> bool {
        true
    }

    fn fill_scratch_bytes(&self, dims: [u32; 2]) -> u64 {
        self.plan.print_window_fill_bytes(dims, self.engine)
    }

    fn max_coalesce_blocks(&self) -> u32 {
        self.plan.print_block_coalesce_span(self.engine)
    }
}

impl<G: PixelGrid> Input<G> {
    pub(super) fn sample_grid(
        &self,
        grid: SampleGrid,
        rect: CropRect,
        cancelled: &AtomicBool,
    ) -> Option<Vec<[f64; 3]>> {
        check_cancelled(cancelled).ok()?;
        let mut samples = vec![[0.0; 3]; rect.width as usize * rect.height as usize];
        samples
            .par_chunks_exact_mut(rect.width as usize)
            .zip((rect.y..rect.y + rect.height).into_par_iter())
            .try_for_each(|(row, y)| {
                check_cancelled(cancelled)?;
                for (pixel, x) in row.iter_mut().zip(rect.x..rect.x + rect.width) {
                    *pixel = grid.sample(self, x, y);
                }
                Ok::<_, ()>(())
            })
            .ok()?;
        Some(samples)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn develop_tile_negative(
        &self,
        plan: SpatialTilePlan,
        job: NegativePlan,
        engine: &Engine,
        cancelled: &AtomicBool,
        preview_cache: Option<&PreviewCache>,
        progress: Option<&Progress<'_>>,
    ) -> Result<Arc<Vec<Channels>>, DiffusionError> {
        self.develop_tile_negative_with_caches(
            plan,
            job,
            engine,
            cancelled,
            preview_cache,
            preview_cache.map(|c| &c.diffusion),
            progress,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn develop_tile_negative_with_caches(
        &self,
        plan: SpatialTilePlan,
        job: NegativePlan,
        engine: &Engine,
        cancelled: &AtomicBool,
        detail_cache: Option<&PreviewCache>,
        diffusion_cache: Option<&DiffusionCache>,
        progress: Option<&Progress<'_>>,
    ) -> Result<Arc<Vec<Channels>>, DiffusionError> {
        let grid = plan.grid;
        let [width, height] = plan.dims();
        let develop = || {
            if let Some(window) = job.camera {
                let source = CameraGridSource {
                    input: self,
                    grid,
                    engine,
                };
                let sample_native = |x, y| engine.film_raw_exposure(self.grid.sample(x, y));
                let far_field = diffusion_cache
                    .filter(|_| window.is_multiscale())
                    .map(|cache| FarFieldContext {
                        cache,
                        source_id: engine.camera_diffusion_source_id(
                            self.info.view_tag,
                            self.info.dims,
                            self.info.origin,
                        ),
                        coarse_input: CoarseInput::NativeLinear(&sample_native),
                    });
                let raw = Work::Camera(progress.map_or(0, |_| window.steps()))
                    .run(progress, |on_step| {
                        window.execute_windowed(&source, far_field, None, cancelled, on_step)
                    })?;
                post_camera(
                    engine,
                    raw,
                    job.padded,
                    job.interior,
                    plan,
                    cancelled,
                    progress,
                )
                .ok_or_else(|| DiffusionError::missing_result(cancelled))
            } else {
                let pixels = self
                    .sample_grid(grid, job.padded, cancelled)
                    .ok_or(DiffusionError::Cancelled)?;
                Work::Film
                    .once(
                        progress,
                        engine.develop_negative_tile_cancellable(
                            pixels,
                            rect_args(job.padded),
                            rect_args(job.interior),
                            [width, height],
                            plan.pixel_um,
                            grid.origin(),
                            cancelled,
                        ),
                    )
                    .ok_or_else(|| DiffusionError::missing_result(cancelled))
            }
        };
        match detail_cache.filter(|_| job.interior.pixels() <= MAX_CACHED_DETAIL_PIXELS) {
            Some(cache) => try_cached(
                Some(&cache.detail),
                DetailNegativeKey {
                    grid,
                    view_tag: self.info.view_tag,
                    enlarger_rect: job.interior,
                    pixel_um_bits: if engine.has_active_film_spatial_effects() {
                        plan.pixel_um.to_bits()
                    } else {
                        0
                    },
                    negative: engine.negative_key(),
                },
                cancelled,
                develop,
            ),
            None => develop().map(Arc::new),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn develop_spatial_tile(
        &self,
        plan: SpatialTilePlan,
        interior: CropRect,
        source: ScanSource,
        engine: &Engine,
        cancelled: &AtomicBool,
        cache: Option<&PreviewCache>,
        caches: &mut TileSampleCaches,
        progress: Option<&Progress<'_>>,
    ) -> Result<SpatialTile, DiffusionError> {
        let grid = plan.grid;
        let [width, height] = plan.dims();
        let stage = match source {
            ScanSource::Negative(negative) => SpatialTileStage::Negative(
                self.develop_tile_negative(plan, negative, engine, cancelled, cache, progress)?,
            ),
            ScanSource::Materialized(negative) => {
                caches.print_raw.clear();
                let densities =
                    self.develop_tile_negative(plan, negative, engine, cancelled, cache, progress)?;
                SpatialTileStage::PrintRaw(
                    Work::MaterializedEnlarger
                        .once(
                            progress,
                            engine.expose_and_diffuse_print_owned_cancellable(
                                densities,
                                rect_args(negative.interior),
                                rect_args(interior),
                                [width, height],
                                plan.pixel_um,
                                plan.diffusion_budget,
                                cancelled,
                            ),
                        )
                        .ok_or_else(|| DiffusionError::missing_result(cancelled))?,
                )
            }
            ScanSource::Windowed(window) => {
                let print_source = OnDemandPrintSource {
                    input: self,
                    plan,
                    engine,
                    diffusion_cache: cache.map(|c| &c.diffusion),
                };
                let sample_native_print = |x, y| {
                    let density = engine.develop_negative(self.grid.sample(x, y));
                    engine
                        .print_linear_exposure(density)
                        .expect("enlarger diffusion requires Print stage")
                };
                let sample_native_scene = |x, y| self.grid.sample(x, y);
                let transform_l1 = |l1: &mut [Channels],
                                    l1_dims: [u32; 2],
                                    factor: u32,
                                    cancelled: &AtomicBool| {
                    let l1_origin = SpatialOrigin {
                        coord_step: factor,
                        ..self.info.origin
                    };
                    engine
                        .develop_negative_in_place_with_budget(
                            l1,
                            l1_dims[0] as usize,
                            l1_dims[1] as usize,
                            self.info.pixel_um * f64::from(factor),
                            l1_origin,
                            plan.diffusion_budget,
                            cancelled,
                        )
                        .ok_or(DiffusionError::Cancelled)?;
                    engine
                        .map_print_linear_exposure_in_place(l1, cancelled)
                        .ok_or(DiffusionError::Cancelled)?;
                    Ok(())
                };
                let coarse_input = if engine.has_active_film_spatial_effects() {
                    CoarseInput::DownsampleThenTransform {
                        sample_native: &sample_native_scene,
                        transform: &transform_l1,
                    }
                } else {
                    // Pure enlarger diffusion: evaluate nonlinear film development & 10^(-D)
                    // print exposure per native pixel before 4×4 averaging to avoid Jensen bias.
                    CoarseInput::NativeLinear(&sample_native_print)
                };
                let far_field =
                    cache
                        .filter(|_| window.is_multiscale())
                        .map(|cache| FarFieldContext {
                            cache: &cache.diffusion,
                            source_id: engine.enlarger_diffusion_source_id(
                                self.info.view_tag,
                                self.info.dims,
                                self.info.origin,
                                self.info.pixel_um,
                            ),
                            coarse_input,
                        });
                SpatialTileStage::PrintRaw(
                    Work::Enlarger(progress.map_or(0, |_| window.steps())).run(
                        progress,
                        |on_step| {
                            window.execute_windowed(
                                &print_source,
                                far_field,
                                Some(&mut caches.print_raw),
                                cancelled,
                                on_step,
                            )
                        },
                    )?,
                )
            }
            ScanSource::Scratch(_) => return Err(DiffusionError::InvalidPlan),
        };
        let glare = Work::Glare
            .once(progress, grid.print_glare(engine, interior, cancelled))
            .ok_or_else(|| DiffusionError::missing_result(cancelled))?;
        Ok(SpatialTile {
            rect: interior,
            stage,
            glare,
        })
    }
}

pub(super) fn post_camera(
    engine: &Engine,
    raw: Vec<Channels>,
    padded: CropRect,
    interior: CropRect,
    plan: SpatialTilePlan,
    cancelled: &AtomicBool,
    progress: Option<&Progress<'_>>,
) -> Option<Vec<Channels>> {
    Work::PostCamera
        .run(progress, |tick| {
            let mut stages = super::super::PostCameraStage::ALL.into_iter();
            engine
                .develop_post_camera_tile(
                    raw,
                    rect_args(padded),
                    rect_args(interior),
                    plan.pixel_um,
                    plan.grid.origin(),
                    cancelled,
                    &mut |stage| {
                        debug_assert_eq!(stages.next(), Some(stage));
                        tick();
                    },
                )
                .ok_or(())
        })
        .ok()
}
