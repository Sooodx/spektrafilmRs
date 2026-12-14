use super::plan::{TILE_SCRATCH_BUDGET_BYTES, TileAdmission, TileJob, validate_spatial_extent};
use super::tile::pointwise_output;
use super::*;
const MAX_BATCH_MATERIALIZED_PIXELS: u64 = 12_000_000;

/// A rectangle in a sample grid aligned to the active crop. A stride of one reads exact
/// source pixels. Coordinates beyond the grid repeat its outermost sample.
#[derive(Clone, Copy)]
pub struct PreviewRegion {
    pub x: i64,
    pub y: i64,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
}

impl PreviewRegion {
    fn interior(self, dims: (u32, u32)) -> Option<CropRect> {
        if self.width == 0 || self.height == 0 {
            return None;
        }
        let (x, y) = self.coordinate(0, 0, dims);
        let (right, bottom) = self.coordinate(self.width - 1, self.height - 1, dims);
        Some(CropRect {
            x,
            y,
            width: right - x + 1,
            height: bottom - y + 1,
        })
    }

    fn coordinate(self, x: u32, y: u32, (width, height): (u32, u32)) -> (u32, u32) {
        let coordinate = |origin: i64, offset: u32, size: u32| {
            origin
                .saturating_add(i64::from(offset))
                .clamp(0, i64::from(size) - 1) as u32
        };
        (coordinate(self.x, x, width), coordinate(self.y, y, height))
    }
}

pub(crate) struct Preview<'e, G>(SpatialRender<G, Option<&'e Engine>>);

impl<'e, G: PixelGrid> Preview<'e, G> {
    pub(crate) fn bind(engine: Option<&'e Engine>, grid: G) -> Result<Self, RenderError> {
        SpatialRender::bind(engine, grid).map(Self)
    }

    pub(crate) fn overview(
        &self,
        max_side: u32,
        cache: Option<&PreviewCache>,
        cancelled: &AtomicBool,
    ) -> Result<RgbaImage, RenderError> {
        self.0.render(
            Overview {
                max_side,
                cache,
                color_space: None,
                map: DisplayRgba,
            },
            RenderContext {
                cancelled,
                memory_headroom: None,
            },
        )
    }

    pub(crate) fn overview_rgb16(
        &self,
        max_side: u32,
        color_space: OutputColorSpace,
        cache: Option<&PreviewCache>,
        cancelled: &AtomicBool,
    ) -> Result<Raster<Rgb<u16>>, RenderError> {
        self.0.render(
            Overview {
                max_side,
                cache,
                color_space: Some(color_space),
                map: Rgb16,
            },
            RenderContext {
                cancelled,
                memory_headroom: None,
            },
        )
    }

    pub(crate) fn region(
        &self,
        request: PreviewRegion,
        cache: Option<&PreviewCache>,
        cancelled: &AtomicBool,
    ) -> Result<RgbaImage, RenderError> {
        let mut images = self.regions(std::slice::from_ref(&request), cache, cancelled)?;
        Ok(images.pop().expect("one image for one viewport region"))
    }

    pub(crate) fn regions(
        &self,
        requests: &[PreviewRegion],
        cache: Option<&PreviewCache>,
        cancelled: &AtomicBool,
    ) -> Result<Vec<RgbaImage>, RenderError> {
        self.0.render(
            ViewportRegions { requests, cache },
            RenderContext {
                cancelled,
                memory_headroom: None,
            },
        )
    }

    pub(crate) fn prefers_batch(&self, stride: u32, tile_side: u32) -> bool {
        self.0.prefers_batch(stride, tile_side)
    }
}

impl RenderRequest<Option<&Engine>> for ViewportRegions<'_> {
    type Output = Vec<RgbaImage>;

    fn run<G: PixelGrid>(
        self,
        pipeline: &SpatialRender<G, Option<&Engine>>,
        context: RenderContext<'_>,
    ) -> Result<Self::Output, RenderError> {
        let cancelled = context.cancelled;
        let spatial = pipeline
            .engine
            .filter(|engine| engine.has_spatial_effects() || engine.unsharp_mask().is_some());
        let mut final_output_bytes = 0_u64;
        for &request in self.requests {
            check_cancelled(cancelled)?;
            final_output_bytes = final_output_bytes
                .saturating_add(pipeline.validate_region(request, spatial.is_some())?);
        }
        let rendered = if let Some(engine) = spatial.filter(|_| final_output_bytes > 0) {
            let scratch_limit = memory::preview_scratch_budget(
                context.observed_headroom(),
                pipeline.input.info.resident_input_bytes,
                final_output_bytes,
            );
            pipeline.render_regions(self.requests, engine, self.cache, scratch_limit, cancelled)?
        } else {
            self.requests
                .iter()
                .map(|&request| pipeline.render_pointwise_region(request, cancelled))
                .collect::<Result<_, _>>()?
        };
        check_cancelled(cancelled)?;
        Ok(rendered)
    }
}

impl<G: PixelGrid> SpatialRender<G, Option<&Engine>> {
    fn prefers_batch(&self, stride: u32, tile_side: u32) -> bool {
        let Some(engine) = self.engine else {
            return false;
        };
        if stride == 0
            || tile_side == 0
            || !(self.input.info.pixel_um * f64::from(stride)).is_finite()
        {
            return false;
        }
        let grid = self.input.sampling(stride);
        let (w, h) = grid.dimensions();
        if validate_spatial_extent([w, h]).is_err() {
            return false;
        }
        let plan = SpatialTilePlan::new_preview(grid, self.input.info.pixel_um, engine, true);
        let hint = plan.viewport_padding_hint(engine, TILE_SCRATCH_BUDGET_BYTES);
        hint.total >= tile_side / 2
            || (engine.spatial.has_active_camera_diffusion() && hint.camera >= tile_side / 8)
            || (engine.has_active_enlarger_diffusion() && hint.enlarger >= tile_side / 8)
    }

    fn validate_region(&self, request: PreviewRegion, spatial: bool) -> Result<u64, RenderError> {
        if request.stride == 0
            || !(self.input.info.pixel_um * f64::from(request.stride)).is_finite()
        {
            return Err(RenderError::InvalidInput("预览采样步长无效"));
        }
        let bytes = output_bytes::<Rgba<u8>>(request.width, request.height)?;
        if bytes != 0 && spatial {
            let (w, h) = self.input.sampling(request.stride).dimensions();
            validate_spatial_extent([w, h])?;
        }
        Ok(bytes as u64)
    }

    fn render_pointwise_region(
        &self,
        region: PreviewRegion,
        cancelled: &AtomicBool,
    ) -> Result<RgbaImage, DiffusionError> {
        let grid = self.input.sampling(region.stride);
        let dims = grid.dimensions();
        render_linear_display(
            region.width,
            region.height,
            self.engine,
            cancelled,
            |x, y| {
                let (x, y) = region.coordinate(x, y, dims);
                grid.sample(&self.input, x, y)
            },
        )
        .ok_or_else(|| DiffusionError::missing_result(cancelled))
    }

    fn render_regions(
        &self,
        regions: &[PreviewRegion],
        engine: &Engine,
        cache: Option<&PreviewCache>,
        scratch_limit: u64,
        cancelled: &AtomicBool,
    ) -> Result<Vec<RgbaImage>, DiffusionError> {
        check_cancelled(cancelled)?;
        if regions.len() < 2 || regions.iter().any(|r| r.stride != regions[0].stride) {
            let jobs = regions
                .iter()
                .map(|&region| {
                    check_cancelled(cancelled)?;
                    let grid = self.input.sampling(region.stride);
                    region
                        .interior(grid.dimensions())
                        .map(|interior| {
                            let plan = SpatialTilePlan::new_preview(
                                grid,
                                self.input.info.pixel_um,
                                engine,
                                cache.is_some(),
                            );
                            let job = plan.detail_leaf_job(
                                interior,
                                engine,
                                scratch_limit,
                                cache.is_some(),
                            )?;
                            Ok((plan, job))
                        })
                        .transpose()
                })
                .collect::<Result<Vec<_>, DiffusionError>>()?;
            return regions
                .iter()
                .zip(jobs)
                .map(|(&region, job)| {
                    check_cancelled(cancelled)?;
                    match job {
                        Some((plan, job)) => self
                            .render_spatial_preview(plan, &job, region, engine, cache, cancelled),
                        None => Ok(RgbaImage::new(region.width, region.height)),
                    }
                })
                .collect();
        }
        let grid = self.input.sampling(regions[0].stride);
        let plan =
            SpatialTilePlan::new_preview(grid, self.input.info.pixel_um, engine, cache.is_some());
        let dims = grid.dimensions();
        check_cancelled(cancelled)?;
        let mut images = vec![None; regions.len()];
        let mut interiors = Vec::with_capacity(regions.len());
        for (i, &region) in regions.iter().enumerate() {
            if let Some(interior) = region.interior(dims) {
                interiors.push((i, interior));
            } else {
                images[i] = Some(RgbaImage::new(region.width, region.height));
            }
        }

        let pad = plan.viewport_padding_hint(engine, scratch_limit).total;
        let local_pad = plan.local_pad();
        let padded_pixels = |rect: CropRect| rect.padded(pad, dims).pixels();
        let materialized_pixels = |rect: CropRect| rect.padded(local_pad, dims).pixels();
        if let Some(union) = interiors
            .iter()
            .map(|&(_, rect)| rect)
            .reduce(CropRect::union)
            && materialized_pixels(union) > MAX_BATCH_MATERIALIZED_PIXELS
        {
            // Keep adjacent rows together when the viewport exceeds the batch limit.
            interiors.sort_by_key(|&(_, rect)| (rect.y, rect.x));
        }
        let mut remaining = interiors.as_slice();
        let mut jobs = Vec::new();
        while let Some(&(_, first)) = remaining.first() {
            let mut union = first;
            let mut count = 1;
            for &(_, rect) in &remaining[1..] {
                let candidate = union.union(rect);
                if materialized_pixels(candidate) > MAX_BATCH_MATERIALIZED_PIXELS {
                    break;
                }
                union = candidate;
                count += 1;
            }
            let (group, rest) = remaining.split_at(count);
            remaining = rest;
            jobs.extend(plan_spatial_detail_group(
                group,
                padded_pixels,
                cancelled,
                plan,
                engine,
                scratch_limit,
                cache.is_some(),
            )?);
        }
        for (group, job) in jobs {
            check_cancelled(cancelled)?;
            if let [(i, _)] = group {
                images[*i] = Some(self.render_spatial_preview(
                    plan,
                    &job,
                    regions[*i],
                    engine,
                    cache,
                    cancelled,
                )?);
                continue;
            }
            let union = job.finish.interior;
            let union_region = PreviewRegion {
                x: i64::from(union.x),
                y: i64::from(union.y),
                width: union.width,
                height: union.height,
                stride: grid.stride,
            };
            let rendered =
                self.render_spatial_preview(plan, &job, union_region, engine, cache, cancelled)?;
            for &(i, _) in group {
                let region = regions[i];
                images[i] = Some(
                    render_rgba(region.width, region.height, cancelled, |x, y| {
                        let (x, y) = region.coordinate(x, y, dims);
                        rendered[(x - union.x, y - union.y)].0
                    })
                    .ok_or_else(|| DiffusionError::missing_result(cancelled))?,
                );
            }
        }
        images
            .into_iter()
            .map(|image| image.ok_or(DiffusionError::RenderFailed))
            .collect()
    }

    fn render_spatial_preview(
        &self,
        plan: SpatialTilePlan,
        job: &TileJob,
        region: PreviewRegion,
        engine: &Engine,
        cache: Option<&PreviewCache>,
        cancelled: &AtomicBool,
    ) -> Result<RgbaImage, DiffusionError> {
        let dims = plan.grid.dimensions();
        let tile = self.input.develop_spatial_tile(
            plan,
            job.scan_rect,
            &job.source,
            engine,
            cancelled,
            cache,
            &mut TileSampleCaches::default(),
            None,
        )?;
        let tile = tile.prepare_output(job.finish, engine, None, cancelled, None)?;
        render_display(region.width, region.height, cancelled, |x, y| {
            let (x, y) = region.coordinate(x, y, dims);
            tile.pixel(engine, None, x, y)
        })
        .ok_or_else(|| DiffusionError::missing_result(cancelled))
    }
}

fn detail_scratch_limit(
    scratch_limit: u64,
    group_len: usize,
    rect: CropRect,
) -> Result<u64, DiffusionError> {
    if group_len <= 1 {
        return Ok(scratch_limit);
    }
    // The union raster overlaps the tile working set and is not one of the final rasters.
    let union_bytes = output_bytes::<Rgba<u8>>(rect.width, rect.height)
        .map_err(|_| DiffusionError::WindowTooLarge)?;
    scratch_limit
        .checked_sub(union_bytes as u64)
        .ok_or(DiffusionError::WindowTooLarge)
}

type DetailGroup<'a> = &'a [(usize, CropRect)];

fn plan_spatial_detail_group<'a>(
    group: DetailGroup<'a>,
    padded_pixels: impl Fn(CropRect) -> u64,
    cancelled: &AtomicBool,
    plan: SpatialTilePlan,
    engine: &Engine,
    scratch_limit: u64,
    may_share_negative: bool,
) -> Result<Vec<(DetailGroup<'a>, TileJob)>, DiffusionError> {
    plan_detail_group(group, padded_pixels, cancelled, |group, rect| {
        if group.len() == 1 {
            return plan.detail_leaf_job(rect, engine, scratch_limit, may_share_negative);
        }
        let limit = detail_scratch_limit(scratch_limit, group.len(), rect)?;
        plan.tile_job(
            rect,
            engine,
            false,
            TileAdmission::Bounded {
                max_render_bytes: limit,
                may_share_negative,
            },
        )
        .map(|(job, _)| job)
    })
}

fn plan_detail_group<'a, T>(
    group: DetailGroup<'a>,
    padded_pixels: impl Fn(CropRect) -> u64,
    cancelled: &AtomicBool,
    mut admit: impl FnMut(DetailGroup<'a>, CropRect) -> Result<T, DiffusionError>,
) -> Result<Vec<(DetailGroup<'a>, T)>, DiffusionError> {
    let mut jobs = Vec::new();
    let mut groups = vec![group];
    while let Some(group) = groups.pop() {
        check_cancelled(cancelled)?;
        let Some((&(_, first), rest)) = group.split_first() else {
            continue;
        };
        if rest.is_empty() {
            jobs.push((group, admit(group, first)?));
            continue;
        }
        let union = rest
            .iter()
            .fold(first, |union, &(_, rect)| union.union(rect));
        let individual_pixels: u128 = group
            .iter()
            .map(|&(_, rect)| u128::from(padded_pixels(rect)))
            .sum();
        if u128::from(padded_pixels(union)) * 4 <= individual_pixels * 3 {
            match admit(group, union) {
                Ok(job) => {
                    jobs.push((group, job));
                    continue;
                }
                // Only static size refusal can change the geometry.
                Err(DiffusionError::WindowTooLarge) => {}
                Err(error) => return Err(error),
            }
        }
        let (left, right) = group.split_at(group.len() / 2);
        groups.extend([right, left]);
    }
    Ok(jobs)
}

fn render_linear_display(
    width: u32,
    height: u32,
    engine: Option<&Engine>,
    cancelled: &AtomicBool,
    sample: impl Fn(u32, u32) -> [f64; 3] + Sync,
) -> Option<RgbaImage> {
    render_display(width, height, cancelled, |x, y| {
        pointwise_output(engine, None, sample(x, y))
    })
}

fn render_display(
    width: u32,
    height: u32,
    cancelled: &AtomicBool,
    encoded_pixel: impl Fn(u32, u32) -> [f64; 3] + Sync,
) -> Option<RgbaImage> {
    render_pixels(width, height, cancelled, |x, y| {
        display_pixel(encoded_pixel(x, y))
    })
}

fn render_rgba(
    width: u32,
    height: u32,
    cancelled: &AtomicBool,
    pixel_at: impl Fn(u32, u32) -> [u8; 4] + Sync,
) -> Option<RgbaImage> {
    render_pixels(width, height, cancelled, |x, y| Rgba(pixel_at(x, y)))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct HintOnlyGrid(GridInfo);

    impl PixelGrid for HintOnlyGrid {
        fn info(&self) -> GridInfo {
            self.0
        }
        fn sample(&self, _: u32, _: u32) -> Channels {
            panic!("the scheduler must not sample")
        }
    }

    #[test]
    fn detail_scheduler_uses_near_support_instead_of_connecting_distant_regions() {
        use crate::engine::{
            DiffusionFilterFamily, DiffusionFilterSettings, Settings, SpatialSettings,
        };
        let dims = [320, 320];
        for (pixel_um, spatial_scale, far_only) in [(4.5, 1.0, false), (0.6, 3.0, true)] {
            let engine = Engine::new(Settings {
                spatial: SpatialSettings {
                    camera_diffusion: DiffusionFilterSettings {
                        enabled: true,
                        family: DiffusionFilterFamily::CineBloom,
                        strength: 0.75,
                        spatial_scale,
                        halo_warmth: 0.25,
                    },
                    ..Default::default()
                },
                ..Default::default()
            })
            .unwrap();
            let pipeline = SpatialRender::bind(
                Some(&engine),
                HintOnlyGrid(GridInfo {
                    dims,
                    pixel_um,
                    origin: SpatialOrigin::default(),
                    view_tag: 0,
                    resident_input_bytes: 0,
                }),
            )
            .unwrap();
            let grid = pipeline.input.sampling(1);
            let plan = SpatialTilePlan::new_preview(grid, pixel_um, &engine, true);
            let hint = plan.viewport_padding_hint(&engine, TILE_SCRATCH_BUDGET_BYTES);
            let near = hint.camera;
            let exact = plan.camera_exact_pad();
            assert_eq!(near == 0, far_only);
            assert!(near < exact);
            assert_eq!(hint.total, near);
            assert!(!pipeline.prefers_batch(1, 8 * (near + 1)));
            assert_eq!(plan.viewport_padding_hint(&engine, 0).camera, exact);
            let exact_only = SpatialTilePlan::new_preview(grid, pixel_um, &engine, false);
            assert_eq!(
                exact_only
                    .viewport_padding_hint(&engine, TILE_SCRATCH_BUDGET_BYTES)
                    .camera,
                exact
            );

            if far_only {
                let first = CropRect {
                    x: 0,
                    y: 120,
                    width: 20,
                    height: 20,
                };
                let distant = CropRect { x: 128, ..first };
                let area = |pad, rect: CropRect| rect.padded(pad, grid.dimensions()).pixels();
                let groups = |second, pad| {
                    let pair = [(7, first), (3, second)];
                    plan_detail_group(
                        &pair,
                        |rect| area(pad, rect),
                        &AtomicBool::new(false),
                        |_, rect| Ok(rect),
                    )
                    .unwrap()
                    .into_iter()
                    .map(|(group, _)| group.iter().map(|&(i, _)| i).collect::<Vec<_>>())
                    .collect::<Vec<_>>()
                };
                assert_eq!(groups(distant, exact), [vec![7, 3]]);
                assert_eq!(groups(distant, hint.total), [vec![7], vec![3]]);
                assert_eq!(groups(CropRect { x: 3, ..first }, hint.total), [vec![7, 3]]);
            }
        }
    }

    #[test]
    fn static_admission_splits_a_real_over_budget_union() {
        use crate::engine::{DiffusionFilterSettings, Settings, SpatialSettings};

        let engine = Engine::new(Settings {
            spatial: SpatialSettings {
                camera_diffusion: DiffusionFilterSettings {
                    enabled: true,
                    strength: 1.0,
                    ..DiffusionFilterSettings::default()
                },
                ..SpatialSettings::default()
            },
            ..Settings::default()
        })
        .unwrap();
        let dims = [5600, 2000];
        let spatial = SpatialTilePlan::new_preview(
            SampleGrid {
                native_dims: dims,
                origin: SpatialOrigin::default(),
                stride: 1,
            },
            80.0,
            &engine,
            false,
        );
        // Repeat each narrow slice so the union is worth trying by area, but
        // its RGB output alone exceeds the admission limit.
        let group: Vec<_> = (0..16)
            .map(|i| {
                (
                    i,
                    CropRect {
                        x: (i as u32 / 2) * 700,
                        y: 0,
                        width: 700,
                        height: 2000,
                    },
                )
            })
            .collect();
        let mut rejected = Vec::new();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let jobs = pool
            .install(|| {
                plan_detail_group(
                    &group,
                    CropRect::pixels,
                    &AtomicBool::new(false),
                    |_, rect| {
                        let result = spatial.tile_job(
                            rect,
                            &engine,
                            false,
                            TileAdmission::Bounded {
                                max_render_bytes: TILE_SCRATCH_BUDGET_BYTES,
                                may_share_negative: false,
                            },
                        );
                        if matches!(result, Err(DiffusionError::WindowTooLarge)) {
                            rejected.push(rect);
                        }
                        result.map(|(job, _)| job)
                    },
                )
            })
            .unwrap();
        assert_eq!(rejected.first(), Some(&CropRect::full(dims[0], dims[1])));
        assert!(jobs.len() > 1);
        assert_eq!(
            jobs.iter()
                .flat_map(|(group, _)| group.iter().map(|&(i, _)| i))
                .collect::<Vec<_>>(),
            (0..16).collect::<Vec<_>>()
        );
    }

    fn camera_uses_ols(job: &TileJob) -> bool {
        let super::super::plan::ScanSource::Negative(negative) = job.source else {
            panic!("expected a camera-only tile")
        };
        let camera = negative.camera.unwrap();
        assert!(!camera.is_multiscale());
        camera.uses_ols()
    }

    #[test]
    fn detail_leaves_recover_the_100mp_camera_strategy_inversion() {
        use crate::engine::{
            DiffusionFilterFamily::*, DiffusionFilterSettings, Settings, SpatialSettings,
        };
        let dims = [11327, 8736];
        let pixel_um = 35_000.0 / f64::from(dims[0]);
        let limit = TILE_SCRATCH_BUDGET_BYTES;
        let first = CropRect {
            x: 4500,
            y: 4000,
            width: 258,
            height: 258,
        };
        let second = CropRect {
            x: first.x + 256,
            ..first
        };
        let pair = [(1, first), (0, second)];
        let cancel = AtomicBool::new(false);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(6)
            .build()
            .unwrap();
        pool.install(|| {
            for (family, radius, already_ols) in [
                (CineBloom, 4367, true),
                (BlackProMist, 2460, false),
                (Glimmerglass, 1683, false),
            ] {
                let engine = Engine::new(Settings {
                    spatial: SpatialSettings {
                        camera_diffusion: DiffusionFilterSettings {
                            enabled: true,
                            family,
                            strength: 0.75,
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                    ..Default::default()
                })
                .unwrap();
                let plan = SpatialTilePlan::new_preview(
                    SampleGrid {
                        native_dims: dims,
                        origin: SpatialOrigin::default(),
                        stride: 1,
                    },
                    pixel_um,
                    &engine,
                    true,
                );
                assert_eq!(plan.camera_exact_pad(), radius);
                let ordinary = plan.tile_job(
                    first,
                    &engine,
                    false,
                    TileAdmission::Bounded {
                        max_render_bytes: limit,
                        may_share_negative: true,
                    },
                );
                if already_ols {
                    assert!(camera_uses_ols(&ordinary.unwrap().0));
                } else {
                    assert!(
                        matches!(ordinary, Err(DiffusionError::WindowTooLarge)),
                        "{family:?}"
                    );
                }
                assert!(camera_uses_ols(
                    &plan.detail_leaf_job(first, &engine, limit, true).unwrap()
                ));

                let pad = plan.viewport_padding_hint(&engine, limit).total;
                let jobs = plan_spatial_detail_group(
                    &pair,
                    |r| r.padded(pad, (dims[0], dims[1])).pixels(),
                    &cancel,
                    plan,
                    &engine,
                    limit,
                    true,
                )
                .unwrap();
                assert_eq!(jobs.len(), if already_ols { 1 } else { 2 }, "{family:?}");
                assert!(jobs.iter().all(|(_, job)| camera_uses_ols(job)));
                assert_eq!(
                    jobs.iter()
                        .flat_map(|(group, _)| group.iter().map(|(i, _)| *i))
                        .collect::<Vec<_>>(),
                    [1, 0]
                );
            }
        });
    }

    #[test]
    fn a_detail_union_splits_into_direct_leaves_even_when_union_ols_would_fit() {
        use crate::engine::{
            DiffusionFilterFamily, DiffusionFilterSettings, Settings, SpatialSettings,
        };
        let dims = [4096, 3072];
        let engine = Engine::new(Settings {
            spatial: SpatialSettings {
                camera_diffusion: DiffusionFilterSettings {
                    enabled: true,
                    family: DiffusionFilterFamily::CineBloom,
                    strength: 0.75,
                    halo_warmth: -0.85,
                    ..Default::default()
                },
                ..Default::default()
            },
            ..Default::default()
        })
        .unwrap();
        let plan = SpatialTilePlan::new_preview(
            SampleGrid {
                native_dims: dims,
                origin: SpatialOrigin::default(),
                stride: 1,
            },
            25.0,
            &engine,
            false,
        );
        let first = CropRect {
            x: 1600,
            y: 1200,
            width: 258,
            height: 258,
        };
        let second = CropRect {
            x: first.x + 256,
            ..first
        };
        let union = first.union(second);
        let group = [(0, first), (1, second)];
        let area = |rect: CropRect| {
            rect.padded(plan.camera_exact_pad(), (dims[0], dims[1]))
                .pixels()
        };
        assert!(area(union) * 4 <= (area(first) + area(second)) * 3);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        pool.install(|| {
            let (preferred, peak) = plan
                .tile_job(
                    union,
                    &engine,
                    false,
                    TileAdmission::Bounded {
                        max_render_bytes: TILE_SCRATCH_BUDGET_BYTES,
                        may_share_negative: false,
                    },
                )
                .unwrap();
            assert!(!camera_uses_ols(&preferred));
            // The union alone misses by one byte after charging the extra raster.
            let scratch_limit = peak.render_peak_bytes + union.pixels() * 4 - 1;
            let union_limit = detail_scratch_limit(scratch_limit, group.len(), union).unwrap();
            assert!(camera_uses_ols(
                &plan
                    .detail_leaf_job(union, &engine, union_limit, false)
                    .unwrap()
            ));
            let jobs = plan_spatial_detail_group(
                &group,
                area,
                &AtomicBool::new(false),
                plan,
                &engine,
                scratch_limit,
                false,
            )
            .unwrap();
            assert_eq!(jobs.len(), 2);
            for ((leaf, job), expected) in jobs.iter().zip(group) {
                assert_eq!(*leaf, &[expected]);
                assert!(!camera_uses_ols(job));
            }
        });
    }

    #[test]
    fn non_size_errors_do_not_retry_a_merged_detail_group() {
        let rect = CropRect::full(258, 258);
        let group = [(0, rect), (1, rect)];
        let cancelled = AtomicBool::new(false);
        for error in [
            DiffusionError::Cancelled,
            DiffusionError::OutOfBudget,
            DiffusionError::SourceIo(io::Error::other("source read failed")),
            DiffusionError::InvalidPlan,
        ] {
            let mut attempts = Vec::new();
            let mut failure = Some(error);
            let result = plan_detail_group(&group, CropRect::pixels, &cancelled, |group, _| {
                attempts.push(group.len());
                failure.take().map_or(Ok(()), Err)
            });
            assert!(result.is_err());
            assert_eq!(attempts, [2]);
        }
    }
}
