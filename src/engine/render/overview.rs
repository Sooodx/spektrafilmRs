use super::{
    cache::{PreviewNegativeKey, ThumbnailKey, cached, try_cached},
    plan::{OverviewFrame, TileAdmission, TileGrid, TileJob, validate_spatial_extent},
    tile::pointwise_output,
    *,
};
use crate::engine::sampling::{downsample_linear, proportional_bin};

const MAX_CACHED_PREVIEW_PIXELS: u64 = 800 * 800;

impl<Q: PixelMap> RenderRequest<Option<&Engine>> for Overview<'_, Q> {
    type Output = Raster<Q::Pixel>;

    fn run<G: PixelGrid>(
        self,
        pipeline: &SpatialRender<G, Option<&Engine>>,
        context: RenderContext<'_>,
    ) -> Result<Self::Output, RenderError> {
        let engine = pipeline.engine;
        let output = self
            .color_space
            .map(|space| {
                engine
                    .ok_or(RenderError::MissingEngine)
                    .map(|engine| engine.output_transform(space, true))
            })
            .transpose()?;
        let info = pipeline.input.info;
        let layout = OverviewLayout::new(info, self.max_side)?;
        let rect = layout.rect();
        let bytes = output_bytes::<Q::Pixel>(rect.width, rect.height)? as u64;
        let budget = memory::preview_scratch_budget(
            context.observed_headroom(),
            info.resident_input_bytes,
            bytes,
        );
        let target = OverviewOutput {
            map: self.map,
            transform: output.as_ref(),
            cancelled: context.cancelled,
        };
        let source = OverviewSource {
            input: &pipeline.input,
            layout,
            cache: self.cache,
        };
        let needs_spatial = engine
            .is_some_and(|engine| engine.has_spatial_effects() || engine.unsharp_mask().is_some());
        let (cacheable, negative_cache) = layout.negative_cache(self.cache);
        if let Some(engine) = engine.filter(|_| needs_spatial || (!layout.native() && cacheable)) {
            validate_spatial_extent(layout.dims)?;
            let spatial =
                SpatialTilePlan::for_overview(layout.grid(), layout.pixel_um, layout.scale, engine);
            if let Some(frame) = OverviewFrame::admit(
                spatial,
                engine,
                layout.thumbnail_bytes(),
                negative_cache.is_some(),
                budget,
            ) {
                let densities =
                    source.densities(spatial, frame, engine, negative_cache, context.cancelled)?;
                return target.materialized(spatial.grid, frame, densities, engine);
            }
            if needs_spatial {
                return target.bounded(&source.bind(None)?, spatial, engine, budget);
            }
        }
        let thumb = if layout.thumbnail_bytes() <= budget {
            source.thumbnail(context.cancelled)?
        } else {
            None
        };
        let input = source.bind(thumb.as_deref())?;
        target.render(rect, |x, y| {
            pointwise_output(engine, target.transform, input.grid.sample(x, y))
        })
    }
}

#[derive(Clone, Copy)]
struct OverviewLayout {
    key: ThumbnailKey,
    dims: [u32; 2],
    pixel_um: f64,
    scale: f64,
}

impl OverviewLayout {
    fn new(info: GridInfo, max_side: u32) -> Result<Self, RenderError> {
        let [w, h] = info.dims;
        let native_side = w.max(h);
        let max_side = max_side.clamp(1, native_side);
        let (width, height) = CropRect::full(w, h).thumbnail_dimensions(max_side);
        let side = f64::from(width.max(height));
        let pixel_um = info.pixel_um * (f64::from(native_side) / side);
        if !pixel_um.is_finite() {
            return Err(RenderError::InvalidInput("像素物理尺寸无效"));
        }
        Ok(Self {
            key: ThumbnailKey {
                dims: info.dims,
                origin: info.origin,
                view_tag: info.view_tag,
                max_side,
            },
            dims: [width, height],
            pixel_um,
            scale: side / f64::from(native_side),
        })
    }

    fn native(self) -> bool {
        self.dims == self.key.dims
    }

    fn rect(self) -> CropRect {
        CropRect::full(self.dims[0], self.dims[1])
    }

    fn negative_cache(self, cache: Option<&PreviewCache>) -> (bool, Option<&PreviewCache>) {
        let eligible = self.rect().pixels() <= MAX_CACHED_PREVIEW_PIXELS;
        (eligible, cache.filter(|_| eligible))
    }

    fn thumbnail_bytes(self) -> u64 {
        if self.native() {
            0
        } else {
            self.rect()
                .pixels()
                .saturating_mul(size_of::<[f32; 3]>() as u64)
        }
    }

    fn grid(self) -> SampleGrid {
        // This is the already sampled Overview grid, not an integer stride
        // on the native grid. Preserve the original crop origin for effects.
        SampleGrid {
            native_dims: self.dims,
            origin: self.key.origin,
            stride: 1,
        }
    }
}

struct OverviewSource<'a, G> {
    input: &'a Input<G>,
    layout: OverviewLayout,
    cache: Option<&'a PreviewCache>,
}

impl<G: PixelGrid> OverviewSource<'_, G> {
    fn densities(
        &self,
        spatial: SpatialTilePlan,
        frame: OverviewFrame,
        engine: &Engine,
        negative_cache: Option<&PreviewCache>,
        cancelled: &AtomicBool,
    ) -> Result<Arc<Vec<Channels>>, RenderError> {
        let slot = negative_cache.map(|cache| &cache.overview);
        let key = PreviewNegativeKey {
            layout: self.layout.key,
            pixel_um_bits: if engine.has_active_film_spatial_effects() {
                self.layout.pixel_um.to_bits()
            } else {
                0
            },
            negative: engine.negative_key(),
        };
        try_cached(slot, key, cancelled, || {
            let thumb = self.thumbnail(cancelled)?;
            let input = self.bind(thumb.as_deref())?;
            Ok(input.sampled_negative(spatial, frame, engine, cancelled)?)
        })
    }

    fn thumbnail(&self, cancelled: &AtomicBool) -> Result<Option<Arc<Rgb32FImage>>, RenderError> {
        if self.layout.native() {
            return Ok(None);
        }
        let key = self.layout.key;
        let [w, h] = self.layout.dims;
        output_bytes::<Rgb<f32>>(w, h)?;
        cached(
            self.cache.map(|cache| &cache.thumbnail),
            key,
            cancelled,
            || {
                downsample_linear(self.layout.dims, key.dims, cancelled, |x, y| {
                    self.input.grid.sample(x, y)
                })
            },
        )
        .map(Some)
        .ok_or(RenderError::Cancelled)
    }

    fn bind<'s>(
        &'s self,
        thumbnail: Option<&'s Rgb32FImage>,
    ) -> Result<Input<OverviewGrid<'s, G>>, RenderError> {
        Input::bind(OverviewGrid {
            input: self.input,
            layout: self.layout,
            thumbnail,
        })
    }
}

struct OverviewGrid<'a, G> {
    input: &'a Input<G>,
    layout: OverviewLayout,
    thumbnail: Option<&'a Rgb32FImage>,
}

impl<G: PixelGrid> PixelGrid for OverviewGrid<'_, G> {
    fn info(&self) -> GridInfo {
        GridInfo {
            dims: self.layout.dims,
            pixel_um: self.layout.pixel_um,
            ..self.input.info
        }
    }

    fn sample(&self, x: u32, y: u32) -> Channels {
        if self.layout.native() {
            self.input.grid.sample(x, y)
        } else if let Some(thumb) = self.thumbnail {
            thumb[(x, y)].0.map(f64::from)
        } else {
            // The bounded path pulls bins lazily; the f32 round-trip is the same
            // as reading the cached thumbnail, not Viewport Detail averaging.
            proportional_bin([x, y], self.layout.dims, self.layout.key.dims, |x, y| {
                self.input.grid.sample(x, y)
            })
            .map(f64::from)
        }
    }
}

fn plan_bounded_overview_jobs(
    spatial: SpatialTilePlan,
    engine: &Engine,
    scratch_limit: u64,
    cancelled: &AtomicBool,
) -> Result<Vec<TileJob>, RenderError> {
    let full_dims @ [width, height] = spatial.dims();
    let mut tile_dims = [width.min(OLS_TILE_SIDE), height.min(OLS_TILE_HEIGHT)];
    'candidate: loop {
        check_cancelled(cancelled)?;
        let grid = TileGrid {
            full_dims,
            tile_dims,
        };
        let count = grid.count();
        // Smaller tiles can only increase metadata, so this refusal is terminal.
        let max_render_bytes = count
            .checked_mul(size_of::<TileJob>() as u64)
            .and_then(|bytes| scratch_limit.checked_sub(bytes))
            .ok_or(RenderError::WindowTooLarge)?;
        let count = usize::try_from(count).map_err(|_| RenderError::WindowTooLarge)?;
        let admission = TileAdmission::Bounded {
            max_render_bytes,
            may_share_negative: false,
        };
        let mut jobs = Vec::new();
        for interior in grid.interiors() {
            check_cancelled(cancelled)?;
            let job = match spatial.tile_job(interior, engine, false, admission) {
                Ok((job, _)) => job,
                Err(DiffusionError::WindowTooLarge) if tile_dims != [1, 1] => {
                    let longest = usize::from(tile_dims[1] > tile_dims[0]);
                    tile_dims[longest] = tile_dims[longest].div_ceil(2);
                    continue 'candidate;
                }
                Err(error) => return Err(error.into()),
            };
            if jobs.is_empty() {
                jobs.try_reserve_exact(count)
                    .map_err(|_| RenderError::OutOfBudget)?;
            }
            jobs.push(job);
        }
        return Ok(jobs);
    }
}

struct OverviewOutput<'a, Q> {
    map: Q,
    transform: Option<&'a OutputTransform>,
    cancelled: &'a AtomicBool,
}

impl<Q: PixelMap> OverviewOutput<'_, Q> {
    fn render(
        &self,
        rect: CropRect,
        pixel: impl Fn(u32, u32) -> Channels + Sync,
    ) -> Result<Raster<Q::Pixel>, RenderError> {
        render_pixels(rect.width, rect.height, self.cancelled, |x, y| {
            self.map.map(pixel(x, y))
        })
        .ok_or(RenderError::Cancelled)
    }

    fn materialized(
        &self,
        grid: SampleGrid,
        frame: OverviewFrame,
        densities: Arc<Vec<Channels>>,
        engine: &Engine,
    ) -> Result<Raster<Q::Pixel>, RenderError> {
        let rect = frame.finish.interior;
        let tile = SpatialTile::from_negative(
            densities,
            frame.enlarger,
            rect,
            rect,
            engine,
            self.cancelled,
            None,
        )?
        .with_glare(grid, engine, self.cancelled, None)?;
        let pixels =
            tile.prepare_output(frame.finish, engine, self.transform, self.cancelled, None)?;
        self.render(rect, |x, y| pixels.pixel(engine, self.transform, x, y))
    }

    fn bounded(
        &self,
        input: &Input<impl PixelGrid>,
        spatial: SpatialTilePlan,
        engine: &Engine,
        scratch_limit: u64,
    ) -> Result<Raster<Q::Pixel>, RenderError> {
        let jobs = plan_bounded_overview_jobs(spatial, engine, scratch_limit, self.cancelled)?;
        let [width, height] = spatial.dims();
        let mut output: Raster<Q::Pixel> = ImageBuffer::new(width, height);
        let mut caches = TileSampleCaches::default();
        let channels = usize::from(Q::Pixel::CHANNEL_COUNT);
        let row_samples = width as usize * channels;
        let buffer = output.as_mut();
        for job in jobs {
            check_cancelled(self.cancelled)?;
            let tile = input.develop_spatial_tile(
                spatial,
                job.scan_rect,
                &job.source,
                engine,
                self.cancelled,
                None,
                &mut caches,
                None,
            )?;
            let tile =
                tile.prepare_output(job.finish, engine, self.transform, self.cancelled, None)?;
            let rect = job.finish.interior;
            buffer[rect.y as usize * row_samples..(rect.y + rect.height) as usize * row_samples]
                .par_chunks_exact_mut(row_samples)
                .enumerate()
                .try_for_each(|(dy, row)| {
                    check_cancelled(self.cancelled)?;
                    let y = rect.y + dy as u32;
                    let samples = &mut row
                        [rect.x as usize * channels..(rect.x + rect.width) as usize * channels];
                    for (x, dst) in
                        (rect.x..rect.x + rect.width).zip(samples.chunks_exact_mut(channels))
                    {
                        dst.copy_from_slice(
                            self.map
                                .map(tile.pixel(engine, self.transform, x, y))
                                .channels(),
                        );
                    }
                    Ok::<_, ()>(())
                })?;
        }
        check_cancelled(self.cancelled)?;
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout(dims: [u32; 2]) -> OverviewLayout {
        OverviewLayout::new(
            GridInfo {
                dims,
                pixel_um: 100.0,
                origin: SpatialOrigin::default(),
                view_tag: 0,
                resident_input_bytes: 0,
            },
            dims[0].max(dims[1]),
        )
        .unwrap()
    }

    #[test]
    fn overview_negative_cache_threshold_is_inclusive_and_requires_a_handle() {
        let cache = PreviewCache::default();
        for (dims, eligible) in [([800, 800], true), ([640_001, 1], false)] {
            let layout = layout(dims);
            for cache in [None, Some(&cache)] {
                let (can_materialize, negative_cache) = layout.negative_cache(cache);
                assert_eq!(can_materialize, eligible);
                assert_eq!(negative_cache.is_some(), eligible && cache.is_some());
            }
        }
    }

    #[test]
    fn a_sequential_overview_job_must_fit_alongside_its_metadata() {
        let engine = Engine::new(crate::engine::Settings::default()).unwrap();
        let layout = layout([1, 1]);
        let spatial =
            SpatialTilePlan::for_overview(layout.grid(), layout.pixel_um, layout.scale, &engine);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        pool.install(|| {
            let (_, peaks) = spatial
                .tile_job(layout.rect(), &engine, false, TileAdmission::Export)
                .unwrap();
            let metadata = size_of::<TileJob>() as u64;
            let cancelled = AtomicBool::new(false);
            for limit in [metadata - 1, metadata + peaks.render_peak_bytes - 1] {
                assert!(matches!(
                    plan_bounded_overview_jobs(spatial, &engine, limit, &cancelled),
                    Err(RenderError::WindowTooLarge)
                ));
            }
            let jobs = plan_bounded_overview_jobs(
                spatial,
                &engine,
                metadata + peaks.render_peak_bytes,
                &cancelled,
            )
            .unwrap();
            assert_eq!(jobs.len(), 1);
            assert_eq!(jobs[0].finish.interior, layout.rect());
        });
    }
}
