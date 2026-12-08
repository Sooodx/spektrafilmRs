use super::*;
use super::{
    cache::cached,
    plan::{NegativePlan, ScanSource, rect_args},
    progress::{Progress, Work},
};

const MAX_CACHED_DETAIL_PIXELS: u64 = 2_048 * 1_536;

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
        cam_cache: &mut BlockSampleCache,
        progress: Option<&Progress<'_>>,
    ) -> Option<Arc<Vec<Channels>>> {
        let grid = plan.grid;
        let [width, height] = plan.dims();
        let mut develop = || {
            if let Some(window) = job.camera {
                let raw = Work::Camera(progress.map_or(0, |_| window.steps())).run(
                    progress,
                    |on_step| {
                        window.run(
                            cancelled,
                            |win, cancelled| {
                                cam_cache.prepare_window(
                                    win,
                                    cancelled,
                                    |bx, by, _, cancelled, cache| {
                                        let x0 = bx * SAMPLE_BLOCK_SIDE;
                                        let y0 = by * SAMPLE_BLOCK_SIDE;
                                        let bw = (width - x0).min(SAMPLE_BLOCK_SIDE);
                                        let bh = (height - y0).min(SAMPLE_BLOCK_SIDE);
                                        let mut samples = vec![[0.0; 3]; bw as usize * bh as usize];
                                        samples
                                            .par_chunks_exact_mut(bw as usize)
                                            .enumerate()
                                            .try_for_each(|(dy, row)| {
                                                check_cancelled(cancelled)?;
                                                let gy = y0 + dy as u32;
                                                for (dx, dst) in row.iter_mut().enumerate() {
                                                    *dst = engine.film_raw_exposure(grid.sample(
                                                        self,
                                                        x0 + dx as u32,
                                                        gy,
                                                    ));
                                                }
                                                Ok::<_, ()>(())
                                            })
                                            .ok()?;
                                        cache.entries.push(SampleBlockEntry {
                                            bx,
                                            by,
                                            stride: bw,
                                            samples: Arc::new(samples),
                                        });
                                        Some(())
                                    },
                                )
                            },
                            |win, sx, sy| win.sample(sx, sy),
                            on_step,
                        )
                    },
                )?;
                post_camera(
                    engine,
                    raw,
                    job.padded,
                    job.interior,
                    plan,
                    cancelled,
                    progress,
                )
            } else {
                let pixels = self.sample_grid(grid, job.padded, cancelled)?;
                Work::Film.once(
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
            }
        };
        match preview_cache.filter(|_| job.interior.pixels() <= MAX_CACHED_DETAIL_PIXELS) {
            Some(cache) => cached(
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
            None => Some(Arc::new(develop()?)),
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
    ) -> Option<SpatialTile> {
        let grid = plan.grid;
        let [width, height] = plan.dims();
        let stage = match source {
            ScanSource::Negative(negative) => {
                SpatialTileStage::Negative(self.develop_tile_negative(
                    plan,
                    negative,
                    engine,
                    cancelled,
                    cache,
                    &mut caches.cam_raw,
                    progress,
                )?)
            }
            ScanSource::Materialized(negative) => {
                // A previous streamed tile may have left print exposures cached.
                caches.print_raw.entries.clear();
                let densities = self.develop_tile_negative(
                    plan,
                    negative,
                    engine,
                    cancelled,
                    cache,
                    &mut caches.cam_raw,
                    progress,
                )?;
                SpatialTileStage::PrintRaw(Work::MaterializedEnlarger.once(
                    progress,
                    engine.expose_and_diffuse_print_owned_cancellable(
                        densities,
                        rect_args(negative.interior),
                        rect_args(interior),
                        [width, height],
                        plan.pixel_um,
                        cancelled,
                    ),
                )?)
            }
            ScanSource::Windowed(window) => {
                let cam_cache = &mut caches.cam_raw;
                let print_cache = &mut caches.print_raw;
                let total_cols = width.div_ceil(SAMPLE_BLOCK_SIDE);
                SpatialTileStage::PrintRaw(
                    Work::Enlarger(progress.map_or(0, |_| window.steps())).run(
                        progress,
                        |on_step| {
                            window.run(
                                cancelled,
                                |win, cancelled| {
                                    print_cache.prepare_window(
                                        win,
                                        cancelled,
                                        |bx, by, bx1, cancelled, cache| {
                                            let y0 = by * SAMPLE_BLOCK_SIDE;
                                            let bh = (height - y0).min(SAMPLE_BLOCK_SIDE);
                                            if !engine.has_active_film_spatial_effects() {
                                                let x0 = bx * SAMPLE_BLOCK_SIDE;
                                                let bw = (width - x0).min(SAMPLE_BLOCK_SIDE);
                                                let mut samples =
                                                    vec![[0.0; 3]; bw as usize * bh as usize];
                                                samples
                                                    .par_chunks_exact_mut(bw as usize)
                                                    .enumerate()
                                                    .try_for_each(|(dy, row)| {
                                                        check_cancelled(cancelled)?;
                                                        let gy = y0 + dy as u32;
                                                        for (dx, dst) in row.iter_mut().enumerate()
                                                        {
                                                            let density = engine.develop_negative(
                                                                grid.sample(
                                                                    self,
                                                                    x0 + dx as u32,
                                                                    gy,
                                                                ),
                                                            );
                                                            *dst =
                                                    engine.print_linear_exposure(density).expect(
                                                        "enlarger diffusion requires Print stage",
                                                    );
                                                        }
                                                        Ok::<_, ()>(())
                                                    })
                                                    .ok()?;
                                                cache.entries.push(SampleBlockEntry {
                                                    bx,
                                                    by,
                                                    stride: bw,
                                                    samples: Arc::new(samples),
                                                });
                                                return Some(());
                                            }

                                            // Group up to 3 missing horizontal blocks into one negative pass when
                                            // camera OLS isn't active, amortizing halation/DIR halos across blocks.
                                            let max_span = if plan.camera_pad > 0 { 1 } else { 3 };
                                            let mut bx_end = bx + 1;
                                            while bx_end < total_cols
                                                && bx_end <= bx1
                                                && bx_end - bx < max_span
                                                && !cache.contains(bx_end, by)
                                            {
                                                bx_end += 1;
                                            }
                                            let x0 = bx * SAMPLE_BLOCK_SIDE;
                                            let x1 =
                                                bx_end.saturating_mul(SAMPLE_BLOCK_SIDE).min(width);
                                            let strip_w = x1 - x0;
                                            let strip_rect = CropRect {
                                                x: x0,
                                                y: y0,
                                                width: strip_w,
                                                height: bh,
                                            };
                                            let densities = self.develop_tile_negative(
                                                plan,
                                                plan.negative(strip_rect, engine),
                                                engine,
                                                cancelled,
                                                None,
                                                cam_cache,
                                                None,
                                            )?;
                                            let mut strip_raw = Arc::unwrap_or_clone(densities);
                                            engine.map_print_linear_exposure_in_place(
                                                &mut strip_raw,
                                                cancelled,
                                            )?;

                                            if bx_end - bx == 1 {
                                                cache.entries.push(SampleBlockEntry {
                                                    bx,
                                                    by,
                                                    stride: strip_w,
                                                    samples: Arc::new(strip_raw),
                                                });
                                            } else {
                                                for cur_bx in bx..bx_end {
                                                    let sub_x0 = (cur_bx - bx) * SAMPLE_BLOCK_SIDE;
                                                    let sub_w = (x1 - cur_bx * SAMPLE_BLOCK_SIDE)
                                                        .min(SAMPLE_BLOCK_SIDE);
                                                    let mut block_vec = Vec::with_capacity(
                                                        sub_w as usize * bh as usize,
                                                    );
                                                    for row in 0..bh as usize {
                                                        let start = row * strip_w as usize
                                                            + sub_x0 as usize;
                                                        block_vec.extend_from_slice(
                                                            &strip_raw
                                                                [start..start + sub_w as usize],
                                                        );
                                                    }
                                                    cache.entries.push(SampleBlockEntry {
                                                        bx: cur_bx,
                                                        by,
                                                        stride: sub_w,
                                                        samples: Arc::new(block_vec),
                                                    });
                                                }
                                            }
                                            Some(())
                                        },
                                    )
                                },
                                |win, sx, sy| win.sample(sx, sy),
                                on_step,
                            )
                        },
                    )?,
                )
            }
            ScanSource::Scratch(_) => return None,
        };
        let glare = Work::Glare.once(progress, grid.print_glare(engine, interior, cancelled))?;
        Some(SpatialTile {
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
    Work::PostCamera.run(progress, |tick| {
        let mut stages = super::super::PostCameraStage::ALL.into_iter();
        engine.develop_post_camera_tile(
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
    })
}
