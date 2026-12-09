use super::*;
use super::{
    plan::{ExportPlan, Finish, FullFramePlan, TiledPlan},
    progress::{Progress, ROWS_PER_GROUP, Work},
    scratch::PrintExposureScratch,
    tile::post_camera,
};
use std::sync::atomic::AtomicU32;

pub(crate) struct Export<'e, G> {
    engine: &'e Engine,
    input: Input<G>,
}

impl<'e, G: PixelGrid> Export<'e, G> {
    pub(crate) fn bind(engine: &'e Engine, grid: G) -> Result<Self, RenderError> {
        Ok(Self {
            engine,
            input: Input::bind(grid)?,
        })
    }

    /// Render directly into the target buffer. Reports are serialized, and 1000
    /// means pixels are complete, not that the caller has encoded or committed a file.
    pub(crate) fn render<Q: PixelMap>(
        &self,
        target: ExportTarget<Q>,
        resources: ExportResources<'_>,
        cancelled: &AtomicBool,
        report: &(dyn Fn(ProgressUpdate) + Sync),
    ) -> Result<Raster<Q::Pixel>, RenderError> {
        check_cancelled(cancelled)?;
        let info = self.input.info;
        let [w, h] = info.dims;
        let bytes = output_bytes::<Q::Pixel>(w, h)?;
        let plan = ExportPlan::new(
            self.engine,
            self.input.sampling(1),
            info,
            resources.available_memory_bytes,
            bytes as u64,
            cancelled,
        )?;
        self.execute(target, plan, resources.scratch_dir, cancelled, report)
    }

    pub(super) fn execute<Q: PixelMap>(
        &self,
        target: ExportTarget<Q>,
        plan: ExportPlan,
        scratch_dir: &Path,
        cancelled: &AtomicBool,
        report: &(dyn Fn(ProgressUpdate) + Sync),
    ) -> Result<Raster<Q::Pixel>, RenderError> {
        let [width, height] = self.input.info.dims;
        let progress = Progress::start(plan.steps(), cancelled, report)?;
        let mut output = ImageBuffer::new(width, height);
        let frame = FrameOutput {
            engine: self.engine,
            transform: self
                .engine
                .output_transform(target.space, matches!(target.transfer, Transfer::Encoded)),
            map: target.map,
            progress: &progress,
        };
        match plan {
            ExportPlan::Pointwise(_) => {
                frame.pointwise(&self.input, output.as_mut())?;
            }
            ExportPlan::FullFrame(spatial, plan) => {
                frame.full_frame(&self.input, spatial, plan, output.as_mut())?;
            }
            ExportPlan::Tiled(spatial, plan) => {
                frame.tiled(&self.input, spatial, plan, scratch_dir, output.as_mut())?;
            }
        }
        progress.finish(height)?;
        Ok(output)
    }
}

type Subpixel<Q> = <<Q as PixelMap>::Pixel as Pixel>::Subpixel;

struct FrameOutput<'a, Q> {
    engine: &'a Engine,
    transform: OutputTransform,
    map: Q,
    progress: &'a Progress<'a>,
}

impl<Q: PixelMap> FrameOutput<'_, Q> {
    #[inline]
    fn write(&self, rgb: Channels, dst: &mut [Subpixel<Q>]) {
        dst.copy_from_slice(self.map.map(rgb).channels());
    }

    fn pointwise(
        &self,
        input: &Input<impl PixelGrid>,
        output: &mut [Subpixel<Q>],
    ) -> Result<(), RenderError> {
        let [width, height] = input.info.dims;
        let channels = usize::from(Q::Pixel::CHANNEL_COUNT);
        let work = Work::Pointwise(height);
        output
            .par_chunks_exact_mut(width as usize * channels)
            .enumerate()
            .try_for_each(|(y, row)| {
                check_cancelled(self.progress.cancelled)?;
                for (x, dst) in row.chunks_exact_mut(channels).enumerate() {
                    let density = self
                        .engine
                        .develop_negative(input.grid.sample(x as u32, y as u32));
                    self.write(
                        self.engine
                            .print_negative_with_output(density, None, &self.transform),
                        dst,
                    );
                }
                work.tick(self.progress, 1);
                Ok::<_, ()>(())
            })?;
        Ok(())
    }

    fn full_frame(
        &self,
        input: &Input<impl PixelGrid>,
        plan: SpatialTilePlan,
        full: FullFramePlan,
        output: &mut [Subpixel<Q>],
    ) -> Result<(), RenderError> {
        let dims @ [width, height] = plan.dims();
        let rect = full.finish.interior;
        let engine = self.engine;
        let progress = self.progress;
        let cancelled = progress.cancelled;
        let mut raw = vec![[0.0; 3]; rect.pixels() as usize];
        let work = Work::Sample(height);
        raw.par_chunks_mut(width as usize * ROWS_PER_GROUP)
            .enumerate()
            .try_for_each(|(group, pixels)| {
                let y0 = group * ROWS_PER_GROUP;
                for (dy, row) in pixels.chunks_exact_mut(width as usize).enumerate() {
                    check_cancelled(cancelled)?;
                    for (x, dst) in row.iter_mut().enumerate() {
                        let rgb = input.grid.sample(x as u32, (y0 + dy) as u32);
                        *dst = if full.post_camera {
                            engine.film_raw_exposure(rgb)
                        } else {
                            engine.develop_negative(rgb)
                        };
                    }
                }
                work.tick(progress, 0);
                Ok::<_, ()>(())
            })?;
        if let Some(work) = full.camera {
            let cam_plan = DiffusionPlan::for_in_place(
                engine.active_camera_diffusion(),
                plan.pixel_um,
                dims,
                dims,
                diffusion::BoundaryReflect::ALL,
                DiffusionBudget::full_frame(PrecisionPolicy::ExactF64),
            );
            work.run(Some(progress), |tick| {
                cam_plan
                    .execute_in_place(&mut raw, cancelled, tick)
                    .ok_or(RenderError::Cancelled)
            })?;
        }
        if full.post_camera {
            raw = post_camera(engine, raw, rect, rect, plan, cancelled, Some(progress))
                .ok_or(RenderError::Cancelled)?;
        }
        let stage = if let Some(work) = full.enlarger {
            Work::PrintExposure
                .once(
                    Some(progress),
                    engine.map_print_linear_exposure_in_place(&mut raw, cancelled),
                )
                .ok_or(RenderError::Cancelled)?;
            let enl_plan = DiffusionPlan::for_in_place(
                engine.active_enlarger_diffusion(),
                plan.pixel_um,
                dims,
                dims,
                diffusion::BoundaryReflect::ALL,
                DiffusionBudget::full_frame(PrecisionPolicy::ExactF64),
            );
            work.run(Some(progress), |tick| {
                enl_plan
                    .execute_in_place(&mut raw, cancelled, tick)
                    .ok_or(RenderError::Cancelled)
            })?;
            SpatialTileStage::PrintRaw(raw)
        } else {
            SpatialTileStage::Negative(Arc::new(raw))
        };
        let glare = Work::Glare
            .once(
                Some(progress),
                plan.grid.print_glare(engine, rect, cancelled),
            )
            .ok_or(RenderError::Cancelled)?;
        let tile = SpatialTile { rect, stage, glare };
        let channels = usize::from(Q::Pixel::CHANNEL_COUNT);
        let mut rows: Vec<_> = output.chunks_exact_mut(width as usize * channels).collect();
        self.encode(full.finish, tile, &mut rows, true)
    }

    fn tiled(
        &self,
        input: &Input<impl PixelGrid>,
        spatial: SpatialTilePlan,
        plan: TiledPlan,
        scratch_dir: &Path,
        output: &mut [Subpixel<Q>],
    ) -> Result<(), RenderError> {
        let [width, _] = spatial.dims();
        let [tw, th] = plan.tile_dims;
        let channels = usize::from(Q::Pixel::CHANNEL_COUNT);
        let row_samples = width as usize * channels;
        let tile_row_samples = tw as usize * channels;
        let tiles_per_band = width.div_ceil(tw) as usize;
        let progress = self.progress;
        let cancelled = progress.cancelled;

        // These are disjoint views into the final encoder buffer, not separate pixel allocations.
        let mut tiles = Vec::with_capacity(plan.jobs.len());
        let mut tiles_left_in_band = Vec::new();
        for rows in output.chunks_mut(row_samples * th as usize) {
            check_cancelled(cancelled)?;
            let first_tile = tiles.len();
            let height = rows.len() / row_samples;
            tiles.extend((0..tiles_per_band).map(|_| Vec::with_capacity(height)));
            tiles_left_in_band.push(AtomicU32::new(tiles_per_band as u32));
            for row in rows.chunks_exact_mut(row_samples) {
                for (tile_rows, fragment) in tiles[first_tile..]
                    .iter_mut()
                    .zip(row.chunks_mut(tile_row_samples))
                {
                    tile_rows.push(fragment);
                }
            }
        }
        let print_scratch = plan
            .separate
            .then(|| {
                PrintExposureScratch::prepare(
                    scratch_dir,
                    input,
                    spatial,
                    &plan.jobs,
                    self.engine,
                    progress,
                )
            })
            .transpose()?;
        let run_one = |(job, rows): (_, &mut Vec<&mut [Subpixel<Q>]>),
                       caches: &mut TileSampleCaches| {
            let job: &super::plan::TileJob = job;
            check_cancelled(cancelled)?;
            let tile = if let Some(scratch) = &print_scratch {
                scratch.diffuse_tile(spatial, job, self.engine, progress, &mut caches.print_raw)?
            } else {
                input
                    .develop_spatial_tile(
                        spatial,
                        job.scan_rect,
                        job.source,
                        self.engine,
                        cancelled,
                        None,
                        caches,
                        Some(progress),
                    )
                    .map_err(|_| RenderError::Cancelled)?
            };
            self.encode(job.finish, tile, rows, tiles_per_band == 1)?;
            let rect = job.finish.interior;
            if tiles_per_band > 1
                && tiles_left_in_band[(rect.y / th) as usize].fetch_sub(1, Ordering::Relaxed) == 1
            {
                progress.complete_rows(rect.height);
            }
            Ok::<_, RenderError>(())
        };
        if plan.workers == 1 {
            // Reuse blocks across adjacent tiles when the budget allows only one worker.
            let mut shared = TileSampleCaches::default();
            for tile in plan.jobs.iter().zip(&mut tiles) {
                run_one(tile, &mut shared)?;
            }
        } else {
            for (jobs, batch) in plan
                .jobs
                .chunks(plan.workers)
                .zip(tiles.chunks_mut(plan.workers))
            {
                jobs.par_iter()
                    .zip(batch.par_iter_mut())
                    .try_for_each(|tile| run_one(tile, &mut TileSampleCaches::default()))?;
            }
        }
        Ok(())
    }

    fn encode(
        &self,
        finish: Finish,
        tile: SpatialTile,
        rows: &mut [&mut [Subpixel<Q>]],
        full_width: bool,
    ) -> Result<(), RenderError> {
        enum ExportTile {
            Unsharpened(SpatialTile),
            Sharpened(Vec<Channels>),
        }
        let Finish { interior, unsharp } = finish;
        let progress = self.progress;
        let cancelled = progress.cancelled;
        let tile = if let Some(mask) = unsharp {
            let pixels = Work::Sharpen
                .once(
                    Some(progress),
                    tile.sharpen(
                        interior,
                        mask,
                        self.engine,
                        Some(&self.transform),
                        cancelled,
                    ),
                )
                .ok_or(RenderError::Cancelled)?;
            ExportTile::Sharpened(pixels)
        } else {
            ExportTile::Unsharpened(tile)
        };
        let channels = usize::from(Q::Pixel::CHANNEL_COUNT);
        let work = Work::Encode(interior.height);
        rows.par_chunks_mut(ROWS_PER_GROUP)
            .enumerate()
            .try_for_each(|(group, rows)| {
                let y0 = interior.y + (group * ROWS_PER_GROUP) as u32;
                for (dy, row) in rows.iter_mut().enumerate() {
                    check_cancelled(cancelled)?;
                    let y = y0 + dy as u32;
                    for (x, dst) in (interior.x..interior.x + interior.width)
                        .zip(row.chunks_exact_mut(channels))
                    {
                        let rgb = match &tile {
                            ExportTile::Sharpened(pixels) => self
                                .transform
                                .encode_rgb(pixels[interior.pixel_index(x, y)]),
                            ExportTile::Unsharpened(tile) => {
                                tile.export_pixel(self.engine, &self.transform, x, y)
                            }
                        };
                        self.write(rgb, dst);
                    }
                }
                work.tick(progress, if full_width { rows.len() as u32 } else { 0 });
                Ok::<_, ()>(())
            })?;
        Ok(())
    }
}
