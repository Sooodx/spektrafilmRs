use super::*;
use super::{
    plan::{ExportPlan, Finish, FullFramePlan, StagedCameraPlan, TiledPlan},
    progress::{Progress, ROWS_PER_GROUP, Stage},
    scratch::PrintExposureScratch,
};
use std::sync::atomic::AtomicU32;

pub(crate) struct Export<'e, G>(SpatialRender<G, &'e Engine>);

impl<'e, G: PixelGrid> Export<'e, G> {
    pub(crate) fn bind(engine: &'e Engine, grid: G) -> Result<Self, RenderError> {
        SpatialRender::bind(engine, grid).map(Self)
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
        self.0.render(
            Frame {
                target,
                scratch_dir: resources.scratch_dir,
                report,
            },
            RenderContext {
                cancelled,
                memory_headroom: resources.memory_headroom,
            },
        )
    }
}

impl<Q: PixelMap> RenderRequest<&Engine> for Frame<'_, Q> {
    type Output = Raster<Q::Pixel>;

    fn run<G: PixelGrid>(
        self,
        pipeline: &SpatialRender<G, &Engine>,
        context: RenderContext<'_>,
    ) -> Result<Self::Output, RenderError> {
        let info = pipeline.input.info;
        let [w, h] = info.dims;
        let bytes = output_bytes::<Q::Pixel>(w, h)?;
        let plan = ExportPlan::new(
            pipeline.engine,
            pipeline.input.sampling(1),
            info,
            || context.observed_headroom(),
            bytes as u64,
            context.cancelled,
        )?;
        pipeline.execute_frame(
            self.target,
            plan,
            self.scratch_dir,
            context.cancelled,
            self.report,
        )
    }
}

impl<G: PixelGrid> SpatialRender<G, &Engine> {
    pub(super) fn execute_frame<Q: PixelMap>(
        &self,
        target: ExportTarget<Q>,
        plan: ExportPlan,
        scratch_dir: &Path,
        cancelled: &AtomicBool,
        report: &(dyn Fn(ProgressUpdate) + Sync),
    ) -> Result<Raster<Q::Pixel>, RenderError> {
        let [width, height] = self.input.info.dims;
        let progress = Progress::start(plan.weight(), cancelled, report)?;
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
                frame.full_frame(&self.input, spatial, &plan, output.as_mut())?;
            }
            ExportPlan::StagedCamera(spatial, plan) => {
                frame.staged_camera(&self.input, spatial, &plan, output.as_mut())?;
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
        let width = input.info.dims[0];
        let channels = usize::from(Q::Pixel::CHANNEL_COUNT);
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
                Stage::Pointwise.rows(self.progress, width, 1, 1);
                Ok::<_, ()>(())
            })?;
        Ok(())
    }

    fn full_frame(
        &self,
        input: &Input<impl PixelGrid>,
        plan: SpatialTilePlan,
        full: &FullFramePlan,
        output: &mut [Subpixel<Q>],
    ) -> Result<(), RenderError> {
        let rect = full.finish.interior;
        let width = rect.width;
        let engine = self.engine;
        let progress = self.progress;
        let cancelled = progress.cancelled;
        let mut raw = vec![[0.0; 3]; rect.pixels() as usize];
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
                Stage::Sample.rows(progress, width, (pixels.len() / width as usize) as u32, 0);
                Ok::<_, ()>(())
            })?;
        if let Some(camera) = full.camera {
            Stage::Camera.run(rect, Some(progress), |report| {
                camera
                    .execute_in_place(&mut raw, cancelled, report)
                    .ok_or_else(|| DiffusionError::missing_result(cancelled))
            })?;
        }
        if full.post_camera {
            raw = Stage::Film.run(rect, Some(progress), |report| {
                engine
                    .develop_post_camera_tile(
                        raw,
                        rect,
                        rect,
                        plan.pixel_um,
                        plan.grid.origin(),
                        cancelled,
                        report,
                    )
                    .ok_or_else(|| DiffusionError::missing_result(cancelled))
            })?;
        }
        let stage = if let Some(enlarger) = full.enlarger {
            Stage::PrintExposure
                .once(
                    rect,
                    Some(progress),
                    engine.map_print_linear_exposure_in_place(&mut raw, cancelled),
                )
                .ok_or_else(|| DiffusionError::missing_result(cancelled))?;
            Stage::Enlarger.run(rect, Some(progress), |report| {
                enlarger
                    .execute_in_place(&mut raw, cancelled, report)
                    .ok_or_else(|| DiffusionError::missing_result(cancelled))
            })?;
            SpatialTileStage::PrintRaw(raw)
        } else {
            SpatialTileStage::Negative(Arc::new(raw))
        };
        let tile = SpatialTile {
            rect,
            stage,
            glare: None,
        }
        .with_glare(plan.grid, engine, cancelled, Some(progress))?;
        let channels = usize::from(Q::Pixel::CHANNEL_COUNT);
        let mut rows: Vec<_> = output.chunks_exact_mut(width as usize * channels).collect();
        self.encode(full.finish, tile, &mut rows, true)
    }

    fn staged_camera(
        &self,
        input: &Input<impl PixelGrid>,
        spatial: SpatialTilePlan,
        staged: &StagedCameraPlan,
        output: &mut [Subpixel<Q>],
    ) -> Result<(), RenderError> {
        let rect = staged.full_rect;
        let width = rect.width;
        let engine = self.engine;
        let progress = self.progress;
        let cancelled = progress.cancelled;
        let mut raw = vec![[0.0; 3]; rect.pixels() as usize];
        raw.par_chunks_mut(width as usize * ROWS_PER_GROUP)
            .enumerate()
            .try_for_each(|(group, pixels)| {
                let y0 = group * ROWS_PER_GROUP;
                for (dy, row) in pixels.chunks_exact_mut(width as usize).enumerate() {
                    check_cancelled(cancelled)?;
                    for (x, dst) in row.iter_mut().enumerate() {
                        *dst =
                            engine.film_raw_exposure(input.grid.sample(x as u32, (y0 + dy) as u32));
                    }
                }
                Stage::Sample.rows(progress, width, (pixels.len() / width as usize) as u32, 0);
                Ok::<_, ()>(())
            })?;
        Stage::Camera.run(rect, Some(progress), |report| {
            staged
                .camera
                .execute_in_place(&mut raw, cancelled, report)
                .ok_or_else(|| DiffusionError::missing_result(cancelled))
        })?;

        let tw = staged.tile_dims[0];
        let channels = usize::from(Q::Pixel::CHANNEL_COUNT);
        let row_stride = width as usize * channels;
        let tiles_per_band = width.div_ceil(tw) as usize;
        for job in &staged.tiles {
            check_cancelled(cancelled)?;
            let padded = job.padded;
            let mut buf = vec![[0.0; 3]; padded.pixels() as usize];
            buf.par_chunks_exact_mut(padded.width as usize)
                .enumerate()
                .try_for_each(|(dy, dst)| {
                    check_cancelled(cancelled)?;
                    let src_start = (padded.y as usize + dy) * width as usize + padded.x as usize;
                    dst.copy_from_slice(&raw[src_start..src_start + padded.width as usize]);
                    Ok::<_, ()>(())
                })?;
            let densities = Stage::Film.run(padded, Some(progress), |report| {
                engine
                    .develop_post_camera_tile(
                        buf,
                        padded,
                        job.scan_rect,
                        spatial.pixel_um,
                        spatial.grid.origin(),
                        cancelled,
                        report,
                    )
                    .ok_or_else(|| DiffusionError::missing_result(cancelled))
            })?;
            let tile = SpatialTile {
                rect: job.scan_rect,
                stage: SpatialTileStage::Negative(Arc::new(densities)),
                glare: None,
            }
            .with_glare(spatial.grid, engine, cancelled, Some(progress))?;
            let interior = job.finish.interior;
            let x0 = interior.x as usize * channels;
            let x1 = (interior.x + interior.width) as usize * channels;
            let start = interior.y as usize * row_stride;
            let end = (interior.y + interior.height) as usize * row_stride;
            let mut rows: Vec<&mut [Subpixel<Q>]> = output[start..end]
                .chunks_exact_mut(row_stride)
                .map(|row| &mut row[x0..x1])
                .collect();
            self.encode(job.finish, tile, &mut rows, tiles_per_band == 1)?;
            if tiles_per_band > 1 && interior.x + interior.width == width {
                progress.complete_rows(interior.height);
            }
        }
        Ok(())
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
        let tiles_per_band = width.div_ceil(tw) as usize;
        let progress = self.progress;
        let cancelled = progress.cancelled;

        // These are disjoint views into the final encoder buffer, not separate pixel allocations.
        let (mut tiles, tiles_left_in_band) =
            slice_output_tiles(output, width, tw, th, channels, plan.jobs.len(), cancelled)?;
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
                input.develop_spatial_tile(
                    spatial,
                    job.scan_rect,
                    &job.source,
                    self.engine,
                    cancelled,
                    None,
                    caches,
                    Some(progress),
                )?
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
        let interior = finish.interior;
        let progress = self.progress;
        let cancelled = progress.cancelled;
        let tile = tile.prepare_output(
            finish,
            self.engine,
            Some(&self.transform),
            cancelled,
            Some(progress),
        )?;
        let channels = usize::from(Q::Pixel::CHANNEL_COUNT);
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
                        self.write(tile.pixel(self.engine, Some(&self.transform), x, y), dst);
                    }
                }
                let written = rows.len() as u32;
                Stage::Raster.rows(
                    progress,
                    interior.width,
                    written,
                    if full_width { written } else { 0 },
                );
                Ok::<_, ()>(())
            })?;
        Ok(())
    }
}

type TileOutputRows<'a, S> = Vec<Vec<&'a mut [S]>>;

fn slice_output_tiles<'a, S>(
    output: &'a mut [S],
    width: u32,
    tw: u32,
    th: u32,
    channels: usize,
    tile_count: usize,
    cancelled: &AtomicBool,
) -> Result<(TileOutputRows<'a, S>, Vec<AtomicU32>), RenderError> {
    let row_samples = width as usize * channels;
    let tile_row_samples = tw as usize * channels;
    let tiles_per_band = width.div_ceil(tw) as usize;
    let mut tiles = Vec::with_capacity(tile_count);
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
    Ok((tiles, tiles_left_in_band))
}
