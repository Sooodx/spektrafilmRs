use super::*;
use super::{
    cache::try_cached,
    plan::{Finish, NegativePlan, OverviewFrame, PrintPullPlan, ScanSource},
    progress::{Progress, Stage, measure},
};
use crate::engine::map_pixels;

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

pub(super) enum PreparedTile {
    Unsharpened(SpatialTile),
    Sharpened(CropRect, Vec<Channels>),
}

impl PreparedTile {
    pub(super) fn pixel(
        &self,
        engine: &Engine,
        output: Option<&OutputTransform>,
        x: u32,
        y: u32,
    ) -> Channels {
        match self {
            Self::Unsharpened(tile) => match output {
                Some(transform) => tile.export_pixel(engine, transform, x, y),
                None => tile.render(engine, x, y),
            },
            Self::Sharpened(rect, pixels) => {
                let rgb = pixels[rect.pixel_index(x, y)];
                match output {
                    Some(transform) => transform.encode_rgb(rgb),
                    None => encode_scan(rgb),
                }
            }
        }
    }
}

pub(super) fn pointwise_output(
    engine: Option<&Engine>,
    output: Option<&OutputTransform>,
    rgb: Channels,
) -> Channels {
    match (engine, output) {
        (Some(engine), Some(transform)) => {
            engine.print_negative_with_output(engine.develop_negative(rgb), None, transform)
        }
        (Some(engine), None) => engine.pixel(rgb),
        (None, _) => rgb.map(encode_srgb),
    }
}

impl SpatialTile {
    pub(super) fn from_negative(
        densities: Arc<Vec<Channels>>,
        enlarger: Option<InPlaceDiffusionPlan>,
        padded: CropRect,
        rect: CropRect,
        engine: &Engine,
        cancelled: &AtomicBool,
        progress: Option<&Progress<'_>>,
    ) -> Result<Self, DiffusionError> {
        let stage = match enlarger {
            Some(enlarger) => SpatialTileStage::PrintRaw(Stage::MaterializedEnlarger.run(
                padded,
                progress,
                |report| {
                    engine
                        .expose_and_diffuse_print_owned_with_plan(
                            densities, padded, rect, enlarger, cancelled, report,
                        )
                        .ok_or_else(|| DiffusionError::missing_result(cancelled))
                },
            )?),
            None => SpatialTileStage::Negative(densities),
        };
        Ok(Self {
            rect,
            stage,
            glare: None,
        })
    }

    pub(super) fn with_glare(
        mut self,
        grid: SampleGrid,
        engine: &Engine,
        cancelled: &AtomicBool,
        progress: Option<&Progress<'_>>,
    ) -> Result<Self, DiffusionError> {
        self.glare = Stage::Glare
            .once(
                self.rect,
                progress,
                grid.print_glare(engine, self.rect, cancelled),
            )
            .ok_or_else(|| DiffusionError::missing_result(cancelled))?;
        Ok(self)
    }

    pub(super) fn prepare_output(
        self,
        finish: Finish,
        engine: &Engine,
        output: Option<&OutputTransform>,
        cancelled: &AtomicBool,
        progress: Option<&Progress<'_>>,
    ) -> Result<PreparedTile, DiffusionError> {
        match finish.unsharp {
            Some(mask) => Stage::Sharpen
                .once(
                    finish.interior,
                    progress,
                    self.sharpen(finish.interior, mask, engine, output, cancelled),
                )
                .map(|pixels| PreparedTile::Sharpened(finish.interior, pixels))
                .ok_or_else(|| DiffusionError::missing_result(cancelled)),
            None => Ok(PreparedTile::Unsharpened(self)),
        }
    }

    fn render(&self, engine: &Engine, x: u32, y: u32) -> [f64; 3] {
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

    fn export_pixel(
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

    fn sharpen(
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
        crop_channels(pixels, rect, interior, cancelled)
    }
}

struct CameraGridSource<'a, G> {
    input: &'a Input<G>,
    grid: SampleGrid,
    engine: &'a Engine,
    use_block_cache: bool,
}

impl<G: PixelGrid> DiffusionSource for CameraGridSource<'_, G> {
    fn is_expensive(&self) -> bool {
        self.use_block_cache
    }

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
    pull: PrintPullPlan,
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
            self.plan.negative_with_pull(strip_rect, self.pull),
            self.engine,
            cancelled,
            None,
            self.diffusion_cache,
            None,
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

    fn max_coalesce_blocks(&self) -> u32 {
        self.pull.blocks
    }
}

impl<G: PixelGrid> Input<G> {
    /// Materialize a complete sampled grid for the exact in-place negative pass.
    pub(super) fn sampled_negative(
        &self,
        spatial: SpatialTilePlan,
        frame: OverviewFrame,
        engine: &Engine,
        cancelled: &AtomicBool,
    ) -> Result<Vec<Channels>, DiffusionError> {
        let rect = frame.finish.interior;
        let mut pixels = self
            .sample_grid(spatial.grid, rect, cancelled)
            .ok_or(DiffusionError::Cancelled)?;
        engine
            .develop_negative_in_place(
                &mut pixels,
                rect.width as usize,
                rect.height as usize,
                spatial.pixel_um,
                spatial.grid.origin(),
                frame.camera,
                cancelled,
            )
            .ok_or_else(|| DiffusionError::missing_result(cancelled))?;
        Ok(pixels)
    }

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
        camera_cache: Option<&mut InternalBlockCache>,
        progress: Option<&Progress<'_>>,
    ) -> Result<Arc<Vec<Channels>>, DiffusionError> {
        self.develop_tile_negative_with_caches(
            plan,
            job,
            engine,
            cancelled,
            preview_cache,
            preview_cache.map(|c| &c.diffusion),
            camera_cache,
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
        camera_cache: Option<&mut InternalBlockCache>,
        progress: Option<&Progress<'_>>,
    ) -> Result<Arc<Vec<Channels>>, DiffusionError> {
        let grid = plan.grid;
        debug_assert_eq!(job.camera.is_some(), plan.camera_exact_pad() > 0);
        let develop = |report: &mut dyn FnMut(f64)| {
            if let Some(window) = job.camera {
                let source = CameraGridSource {
                    input: self,
                    grid,
                    engine,
                    use_block_cache: window.uses_exact_f64_ols(),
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
                let camera_share = job.camera_weight() as f64 / job.weight() as f64;
                let raw = window.execute_windowed(
                    &source,
                    far_field,
                    camera_cache,
                    cancelled,
                    &mut |fraction| {
                        report(camera_share * fraction);
                    },
                )?;
                report(camera_share);
                engine
                    .develop_post_camera_tile(
                        raw,
                        job.padded,
                        job.interior,
                        plan.pixel_um,
                        grid.origin(),
                        cancelled,
                        &mut |fraction| report(camera_share + (1.0 - camera_share) * fraction),
                    )
                    .ok_or_else(|| DiffusionError::missing_result(cancelled))
            } else {
                let mut pixels = self
                    .sample_grid(grid, job.padded, cancelled)
                    .ok_or(DiffusionError::Cancelled)?;
                if pixels.is_empty() || !engine.has_active_film_spatial_effects() {
                    pixels = crop_channels(pixels, job.padded, job.interior, cancelled)
                        .ok_or(DiffusionError::Cancelled)?;
                    map_pixels(&mut pixels, cancelled, |p| engine.develop_negative(p))
                        .ok_or(DiffusionError::Cancelled)?;
                    return Ok(pixels);
                }
                engine
                    .map_film_raw_exposure_in_place(&mut pixels, cancelled)
                    .ok_or(DiffusionError::Cancelled)?;
                engine
                    .develop_post_camera_tile(
                        pixels,
                        job.padded,
                        job.interior,
                        plan.pixel_um,
                        grid.origin(),
                        cancelled,
                        &mut |_| {},
                    )
                    .ok_or_else(|| DiffusionError::missing_result(cancelled))
            }
        };
        measure(progress, job.weight(), |report| {
            match detail_cache.filter(|_| job.interior.pixels() <= MAX_CACHED_DETAIL_PIXELS) {
                Some(cache) => try_cached(
                    Some(&cache.detail),
                    DetailNegativeKey {
                        grid,
                        view_tag: self.info.view_tag,
                        enlarger_rect: job.interior,
                        camera_multiscale: job.camera.is_some_and(|camera| camera.is_multiscale()),
                        pixel_um_bits: if engine.has_active_film_spatial_effects() {
                            plan.pixel_um.to_bits()
                        } else {
                            0
                        },
                        negative: engine.negative_key(),
                    },
                    cancelled,
                    || develop(report),
                ),
                None => develop(report).map(Arc::new),
            }
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn develop_spatial_tile(
        &self,
        plan: SpatialTilePlan,
        interior: CropRect,
        source: &ScanSource,
        engine: &Engine,
        cancelled: &AtomicBool,
        cache: Option<&PreviewCache>,
        caches: &mut TileSampleCaches,
        progress: Option<&Progress<'_>>,
    ) -> Result<SpatialTile, DiffusionError> {
        let grid = plan.grid;
        let stage = match *source {
            ScanSource::Negative(negative) => {
                SpatialTileStage::Negative(self.develop_tile_negative(
                    plan,
                    negative,
                    engine,
                    cancelled,
                    cache,
                    Some(&mut caches.camera_raw),
                    progress,
                )?)
            }
            ScanSource::Materialized(negative, enlarger) => {
                caches.camera_raw.clear();
                caches.print_raw.clear();
                let densities = self.develop_tile_negative(
                    plan, negative, engine, cancelled, cache, None, progress,
                )?;
                return SpatialTile::from_negative(
                    densities,
                    Some(enlarger),
                    negative.interior,
                    interior,
                    engine,
                    cancelled,
                    progress,
                )?
                .with_glare(grid, engine, cancelled, progress);
            }
            ScanSource::Windowed {
                window,
                pull,
                coarse,
            } => {
                let print_source = OnDemandPrintSource {
                    input: self,
                    plan,
                    pull,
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
                        .develop_negative_in_place(
                            l1,
                            l1_dims[0] as usize,
                            l1_dims[1] as usize,
                            self.info.pixel_um * f64::from(factor),
                            l1_origin,
                            Some(coarse.ok_or(DiffusionError::InvalidPlan)?.camera),
                            cancelled,
                        )
                        .ok_or_else(|| DiffusionError::missing_result(cancelled))?;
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
                SpatialTileStage::PrintRaw(Stage::Enlarger.run(interior, progress, |report| {
                    window.execute_windowed(
                        &print_source,
                        far_field,
                        Some(&mut caches.print_raw),
                        cancelled,
                        report,
                    )
                })?)
            }
            ScanSource::Scratch(_) => return Err(DiffusionError::InvalidPlan),
        };
        SpatialTile {
            rect: interior,
            stage,
            glare: None,
        }
        .with_glare(grid, engine, cancelled, progress)
    }
}
