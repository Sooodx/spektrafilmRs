use super::cache::{PreviewNegativeKey, ThumbnailKey, cached};
use super::*;

const MAX_CACHED_PREVIEW_PIXELS: u64 = 800 * 800;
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

pub(crate) struct Preview<'e, G> {
    engine: Option<&'e Engine>,
    input: Input<G>,
}

impl<'e, G: PixelGrid> Preview<'e, G> {
    pub(crate) fn bind(engine: Option<&'e Engine>, grid: G) -> Result<Self, RenderError> {
        Ok(Self {
            engine,
            input: Input::bind(grid)?,
        })
    }

    pub(crate) fn overview(
        &self,
        max_side: u32,
        cache: Option<&PreviewCache>,
        cancelled: &AtomicBool,
    ) -> Result<RgbaImage, RenderError> {
        self.render_overview(max_side, None, cache, cancelled, display_pixel)
    }

    pub(crate) fn overview_rgb16(
        &self,
        max_side: u32,
        color_space: OutputColorSpace,
        cache: Option<&PreviewCache>,
        cancelled: &AtomicBool,
    ) -> Result<Raster<Rgb<u16>>, RenderError> {
        check_cancelled(cancelled)?;
        let engine = self.engine.ok_or(RenderError::MissingEngine)?;
        let transform = engine.output_transform(color_space, true);
        self.render_overview(max_side, Some(&transform), cache, cancelled, |rgb| {
            Rgb16.map(rgb)
        })
    }

    pub(crate) fn region(
        &self,
        request: PreviewRegion,
        cache: Option<&PreviewCache>,
        cancelled: &AtomicBool,
    ) -> Result<RgbaImage, RenderError> {
        check_cancelled(cancelled)?;
        self.validate_region(request)?;
        let rendered = self
            .render_region(request, cache, cancelled)
            .map_err(detail_render_error)?;
        check_cancelled(cancelled)?;
        Ok(rendered)
    }

    pub(crate) fn regions(
        &self,
        requests: &[PreviewRegion],
        cache: Option<&PreviewCache>,
        cancelled: &AtomicBool,
    ) -> Result<Vec<RgbaImage>, RenderError> {
        check_cancelled(cancelled)?;
        for &request in requests {
            check_cancelled(cancelled)?;
            self.validate_region(request)?;
        }
        let rendered = self
            .render_regions(requests, cache, cancelled)
            .map_err(detail_render_error)?;
        check_cancelled(cancelled)?;
        Ok(rendered)
    }

    pub(crate) fn prefers_batch(&self, stride: u32, tile_side: u32) -> bool {
        let Some(engine) = self.engine else {
            return false;
        };
        if stride == 0
            || tile_side == 0
            || !(self.input.info.pixel_um * f64::from(stride)).is_finite()
        {
            return false;
        }
        let plan = SpatialTilePlan::new_preview(
            self.input.sampling(stride),
            self.input.info.pixel_um,
            engine,
            true,
        );
        plan.total_pad() >= tile_side / 2
            || (engine.spatial.has_active_camera_diffusion() && plan.camera_pad >= tile_side / 8)
            || (engine.has_active_enlarger_diffusion() && plan.enlarger_pad >= tile_side / 8)
    }

    fn validate_region(&self, request: PreviewRegion) -> Result<(), RenderError> {
        if request.stride == 0
            || !(self.input.info.pixel_um * f64::from(request.stride)).is_finite()
        {
            return Err(RenderError::InvalidInput("预览采样步长无效"));
        }
        output_bytes::<Rgba<u8>>(request.width, request.height)?;
        if self
            .engine
            .is_some_and(|e| e.has_spatial_effects() || e.unsharp_mask().is_some())
        {
            let (w, h) = self.input.sampling(request.stride).dimensions();
            output_bytes::<Rgb<f64>>(w, h)?;
        }
        Ok(())
    }

    fn render_overview<P: Pixel<Subpixel: Send>>(
        &self,
        max_side: u32,
        output: Option<&OutputTransform>,
        cache: Option<&PreviewCache>,
        cancelled: &AtomicBool,
        quantize: impl Fn(Channels) -> P + Sync,
    ) -> Result<Raster<P>, RenderError> {
        check_cancelled(cancelled)?;
        let info = self.input.info;
        let [w, h] = info.dims;
        let native_side = w.max(h);
        let max_side = max_side.clamp(1, native_side);
        let (width, height) = CropRect::full(w, h).thumbnail_dimensions(max_side);
        output_bytes::<P>(width, height)?;
        let needs_spatial = self
            .engine
            .is_some_and(|e| e.has_spatial_effects() || e.unsharp_mask().is_some());
        let pixel_um = info.pixel_um * (f64::from(native_side) / f64::from(width.max(height)));
        if !pixel_um.is_finite() {
            return Err(RenderError::InvalidInput("像素物理尺寸无效"));
        }
        let layout = ThumbnailKey {
            dims: info.dims,
            origin: info.origin,
            view_tag: info.view_tag,
            max_side,
        };
        let develop = |rgb| match (self.engine, output) {
            (Some(engine), Some(transform)) => {
                engine.print_negative_with_output(engine.develop_negative(rgb), None, transform)
            }
            (Some(engine), None) => engine.pixel(rgb),
            (None, _) => rgb.map(encode_srgb),
        };
        let native = max_side == native_side;
        let thumbnail = || {
            cached(cache.map(|c| &c.thumbnail), layout, cancelled, || {
                super::super::sampling::downsample_linear(
                    [width, height],
                    info.dims,
                    cancelled,
                    |x, y| self.input.grid.sample(x, y),
                )
            })
        };
        let rendered = if native && !needs_spatial {
            render_pixels(width, height, cancelled, |x, y| {
                quantize(develop(self.input.grid.sample(x, y)))
            })
        } else if let Some(engine) = self.engine.filter(|_| {
            needs_spatial || u64::from(width) * u64::from(height) <= MAX_CACHED_PREVIEW_PIXELS
        }) {
            output_bytes::<Rgb<f64>>(width, height)?;
            let slot = cache
                .filter(|_| u64::from(width) * u64::from(height) <= MAX_CACHED_PREVIEW_PIXELS)
                .map(|c| &c.overview);
            let film_spatial = engine.has_active_film_spatial_effects();
            let key = PreviewNegativeKey {
                layout,
                pixel_um_bits: if film_spatial { pixel_um.to_bits() } else { 0 },
                negative: engine.negative_key(),
            };
            let densities = cached(slot, key, cancelled, || {
                let mut pixels = if native {
                    self.input.sample_grid(
                        self.input.sampling(1),
                        CropRect::full(width, height),
                        cancelled,
                    )?
                } else {
                    let thumbnail = thumbnail()?;
                    let mut pixels = vec![[0.0; 3]; thumbnail.as_raw().len() / 3];
                    pixels
                        .par_chunks_mut(256)
                        .zip(thumbnail.as_raw().par_chunks(256 * 3))
                        .try_for_each(|(out, input)| {
                            check_cancelled(cancelled)?;
                            for (dst, rgb) in out.iter_mut().zip(input.as_chunks::<3>().0) {
                                let rgb = rgb.map(f64::from);
                                *dst = if film_spatial {
                                    rgb
                                } else {
                                    engine.develop_negative(rgb)
                                };
                            }
                            Ok::<_, ()>(())
                        })
                        .ok()?;
                    pixels
                };
                // For a resized non-spatial negative, the copy from f32 already developed it.
                if native || film_spatial {
                    engine.develop_negative_in_place_cancellable(
                        &mut pixels,
                        width as usize,
                        height as usize,
                        pixel_um,
                        info.origin,
                        cancelled,
                    )?;
                }
                Some(pixels)
            })
            .ok_or(RenderError::Cancelled)?;
            render_preview_densities(
                (engine, output),
                info,
                (width, height),
                pixel_um,
                densities,
                cancelled,
                quantize,
            )
        } else {
            output_bytes::<Rgb<f32>>(width, height)?;
            let thumbnail = thumbnail().ok_or(RenderError::Cancelled)?;
            render_pixels(width, height, cancelled, |x, y| {
                quantize(develop(thumbnail[(x, y)].0.map(f64::from)))
            })
        };
        rendered.ok_or(RenderError::Cancelled)
    }

    fn render_region(
        &self,
        region: PreviewRegion,
        cache: Option<&PreviewCache>,
        cancelled: &AtomicBool,
    ) -> Result<RgbaImage, DiffusionError> {
        let grid = self.input.sampling(region.stride);
        let dims = grid.dimensions();
        let Some(interior) = region.interior(dims) else {
            return Ok(RgbaImage::new(region.width, region.height));
        };
        if let Some(engine) = self
            .engine
            .filter(|e| e.has_spatial_effects() || e.unsharp_mask().is_some())
        {
            let plan = SpatialTilePlan::new_preview(
                grid,
                self.input.info.pixel_um,
                engine,
                cache.is_some(),
            );
            return self.render_spatial_preview(plan, interior, region, engine, cache, cancelled);
        }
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
        cache: Option<&PreviewCache>,
        cancelled: &AtomicBool,
    ) -> Result<Vec<RgbaImage>, DiffusionError> {
        check_cancelled(cancelled)?;
        let spatial = self
            .engine
            .filter(|e| e.has_spatial_effects() || e.unsharp_mask().is_some());
        let Some(engine) = spatial
            .filter(|_| regions.len() > 1 && regions.iter().all(|r| r.stride == regions[0].stride))
        else {
            return regions
                .iter()
                .map(|&r| self.render_region(r, cache, cancelled))
                .collect();
        };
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

        let pad = plan.total_pad();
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
            render_detail_group(group, padded_pixels, cancelled, |group, union| {
                if let [(i, rect)] = group {
                    images[*i] = Some(self.render_spatial_preview(
                        plan,
                        *rect,
                        regions[*i],
                        engine,
                        cache,
                        cancelled,
                    )?);
                    return Ok(());
                }
                let union_region = PreviewRegion {
                    x: i64::from(union.x),
                    y: i64::from(union.y),
                    width: union.width,
                    height: union.height,
                    stride: grid.stride,
                };
                let rendered = self.render_spatial_preview(
                    plan,
                    union,
                    union_region,
                    engine,
                    cache,
                    cancelled,
                )?;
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
                Ok(())
            })?;
        }
        images
            .into_iter()
            .map(|image| image.ok_or(DiffusionError::RenderFailed))
            .collect()
    }

    fn render_spatial_preview(
        &self,
        plan: SpatialTilePlan,
        interior: CropRect,
        region: PreviewRegion,
        engine: &Engine,
        cache: Option<&PreviewCache>,
        cancelled: &AtomicBool,
    ) -> Result<RgbaImage, DiffusionError> {
        let dims = plan.grid.dimensions();
        let scan_rect = interior.padded(plan.scan_pad, dims);
        let tile = self.input.develop_spatial_tile(
            plan,
            scan_rect,
            plan.scan_source(scan_rect, engine, false),
            engine,
            cancelled,
            cache,
            &mut TileSampleCaches::default(),
            None,
        )?;
        if let Some(mask) = plan.unsharp {
            let pixels = tile
                .sharpen(interior, mask, engine, None, cancelled)
                .ok_or_else(|| DiffusionError::missing_result(cancelled))?;
            return render_display(region.width, region.height, cancelled, |x, y| {
                let (x, y) = region.coordinate(x, y, dims);
                encode_scan(pixels[interior.pixel_index(x, y)])
            })
            .ok_or_else(|| DiffusionError::missing_result(cancelled));
        }
        render_display(region.width, region.height, cancelled, |x, y| {
            let (x, y) = region.coordinate(x, y, dims);
            tile.render(engine, x, y)
        })
        .ok_or_else(|| DiffusionError::missing_result(cancelled))
    }
}

fn detail_render_error(error: DiffusionError) -> RenderError {
    match error {
        DiffusionError::Cancelled => RenderError::Cancelled,
        _ => RenderError::PreviewFailed,
    }
}

fn render_detail_group(
    group: &[(usize, CropRect)],
    padded_pixels: impl Fn(CropRect) -> u64,
    cancelled: &AtomicBool,
    mut render: impl FnMut(&[(usize, CropRect)], CropRect) -> Result<(), DiffusionError>,
) -> Result<(), DiffusionError> {
    let mut groups = vec![group];
    while let Some(group) = groups.pop() {
        check_cancelled(cancelled)?;
        let Some((&(_, first), rest)) = group.split_first() else {
            continue;
        };
        if rest.is_empty() {
            render(group, first)?;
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
            match render(group, union) {
                Ok(()) => continue,
                // Shared quota refusals and other failures are not window-size failures.
                Err(DiffusionError::WindowTooLarge) => {}
                Err(error) => return Err(error),
            }
        }
        let (left, right) = group.split_at(group.len() / 2);
        groups.extend([right, left]);
    }
    Ok(())
}

fn render_preview_densities<P: Pixel<Subpixel: Send>>(
    (engine, transform): (&Engine, Option<&OutputTransform>),
    info: GridInfo,
    (width, height): (u32, u32),
    pixel_um: f64,
    densities: Arc<Vec<[f64; 3]>>,
    cancelled: &AtomicBool,
    quantize: impl Fn([f64; 3]) -> P + Sync,
) -> Option<ImageBuffer<P, Vec<P::Subpixel>>> {
    if cancelled.load(Ordering::Relaxed) {
        return None;
    }
    let glare = engine.print_glare_field_cancellable(
        info.origin,
        [width, height],
        0..width,
        0..height,
        cancelled,
    )?;
    let stage = if engine.has_active_enlarger_diffusion() {
        SpatialTileStage::PrintRaw(engine.expose_and_diffuse_print_owned_cancellable(
            densities,
            [0, 0, width, height],
            [0, 0, width, height],
            [width, height],
            pixel_um,
            DiffusionBudget::EXPORT_TILE,
            cancelled,
        )?)
    } else {
        SpatialTileStage::Negative(densities)
    };
    let rect = CropRect::full(width, height);
    let tile = SpatialTile { rect, stage, glare };
    if let Some((sigma, amount)) = engine.unsharp_mask() {
        let scale = f64::from(width.max(height)) / f64::from(info.dims[0].max(info.dims[1]));
        let pixels = tile.sharpen(rect, (sigma * scale, amount), engine, transform, cancelled)?;
        return render_pixels(width, height, cancelled, |x, y| {
            let pixel = pixels[rect.pixel_index(x, y)];
            quantize(match transform {
                Some(transform) => transform.encode_rgb(pixel),
                None => encode_scan(pixel),
            })
        });
    }
    render_pixels(width, height, cancelled, |x, y| {
        quantize(match transform {
            Some(transform) => tile.export_pixel(engine, transform, x, y),
            None => tile.render(engine, x, y),
        })
    })
}

fn render_linear_display(
    width: u32,
    height: u32,
    engine: Option<&Engine>,
    cancelled: &AtomicBool,
    sample: impl Fn(u32, u32) -> [f64; 3] + Sync,
) -> Option<RgbaImage> {
    render_display(width, height, cancelled, |x, y| {
        let rgb = sample(x, y);
        match engine {
            Some(engine) => engine.pixel(rgb),
            None => rgb.map(encode_srgb),
        }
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

    #[test]
    fn only_window_size_rejection_splits_a_merged_detail_group() {
        let rect = CropRect::full(258, 258);
        let group = [(0, rect), (1, rect)];
        let cancelled = AtomicBool::new(false);
        for error in [
            DiffusionError::Cancelled,
            DiffusionError::OutOfBudget,
            DiffusionError::InvalidPlan,
        ] {
            let mut attempts = Vec::new();
            let mut failure = Some(error);
            let result = render_detail_group(&group, CropRect::pixels, &cancelled, |group, _| {
                attempts.push(group.len());
                failure.take().map_or(Ok(()), Err)
            });
            assert!(result.is_err());
            assert_eq!(attempts, [2]);
        }

        let mut attempts = Vec::new();
        render_detail_group(&group, CropRect::pixels, &cancelled, |group, _| {
            attempts.push((group[0].0, group.len()));
            if group.len() > 1 {
                Err(DiffusionError::WindowTooLarge)
            } else {
                Ok(())
            }
        })
        .unwrap();
        assert_eq!(attempts, [(0, 2), (0, 1), (1, 1)]);

        let mut attempts = 0;
        let result = render_detail_group(&group, CropRect::pixels, &cancelled, |_, _| {
            attempts += 1;
            Err(DiffusionError::WindowTooLarge)
        });
        assert!(matches!(result, Err(DiffusionError::WindowTooLarge)));
        assert_eq!(attempts, 2, "a rejected singleton is terminal");
    }
}
