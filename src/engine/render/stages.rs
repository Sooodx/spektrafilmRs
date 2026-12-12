//! Physical stages shared by sampled frames and spatial tiles.
use super::*;
use crate::engine::{OutputStage, inhibitor, interpolate_at, map_pixels};
use std::ops::Range;

impl Engine {
    /// Develop contiguous scene RGB in place, without cropping (Overview and print L1).
    #[allow(clippy::too_many_arguments)]
    pub(in crate::engine) fn develop_negative_in_place(
        &self,
        pixels: &mut [Channels],
        width: usize,
        height: usize,
        pixel_size_um: f64,
        origin: SpatialOrigin,
        camera: Option<InPlaceDiffusionPlan>,
        cancelled: &AtomicBool,
    ) -> Option<()> {
        check_cancelled(cancelled).ok()?;
        assert_eq!(width.checked_mul(height), Some(pixels.len()));
        if pixels.is_empty() || !self.has_active_film_spatial_effects() {
            return map_pixels(pixels, cancelled, |pixel| self.develop_negative(pixel));
        }
        self.map_film_raw_exposure_in_place(pixels, cancelled)?;
        assert!(pixel_size_um.is_finite() && pixel_size_um > 0.0);
        if let Some(camera) = camera {
            camera.execute_in_place(pixels, cancelled, &mut |_| {})?;
        }
        spatial::apply_cancellable(
            pixels,
            width,
            height,
            self.spatial,
            self.film,
            pixel_size_um,
            cancelled,
        )?;
        if self.spatial.has_active_dir_diffusion() {
            map_pixels(pixels, cancelled, |pixel| self.film_raw_to_log(pixel))?;
            self.diffuse_negative_density_cancellable(
                pixels,
                width,
                height,
                pixel_size_um,
                cancelled,
            )?;
        } else {
            map_pixels(pixels, cancelled, |pixel| {
                self.negative_density(self.film_raw_to_log(pixel))
            })?;
        }
        if let Some(grain) = &self.grain {
            grain.apply_cancellable(
                pixels,
                width,
                height,
                pixel_size_um,
                origin,
                self.effect_seed(),
                cancelled,
            )?;
        }
        check_cancelled(cancelled).ok()
    }

    /// Input is linear film raw after exposure and any planned camera diffusion.
    /// Run scatter and halation, DIR development and grain, progressively cropping
    /// the pixels that cover `padded` down to the requested `interior`.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::engine) fn develop_post_camera_tile(
        &self,
        mut pixels: Vec<Channels>,
        padded: CropRect,
        interior: CropRect,
        pixel_size_um: f64,
        grid_origin: SpatialOrigin,
        cancelled: &AtomicBool,
        report: &mut dyn FnMut(f64),
    ) -> Option<Vec<Channels>> {
        check_cancelled(cancelled).ok()?;
        assert_eq!(padded.pixels(), pixels.len() as u64);
        if pixels.is_empty() {
            return Some(pixels);
        }
        let grain_pad = self
            .grain
            .as_ref()
            .map_or(0, |grain| grain.padding_px(pixel_size_um));
        // Expand in padded-local coordinates so all four edges are clipped to the input.
        let local = CropRect {
            x: interior.x - padded.x,
            y: interior.y - padded.y,
            ..interior
        }
        .padded(grain_pad, (padded.width, padded.height));
        let grain_rect = CropRect {
            x: padded.x + local.x,
            y: padded.y + local.y,
            ..local
        };

        spatial::apply_cancellable(
            &mut pixels,
            padded.width as usize,
            padded.height as usize,
            self.spatial,
            self.film,
            pixel_size_um,
            cancelled,
        )?;
        if self.spatial.has_active_halation() || self.spatial.has_active_scatter() {
            report(0.35);
        }

        // Stage 2: log exposure + DIR coupler development (point-wise or diffused).
        if self.spatial.has_active_dir_diffusion() {
            // Keep the full developed window for the recursive DIR filter.
            // Cropping the halation/scatter halo first moves the filter boundary inward.
            map_pixels(&mut pixels, cancelled, |pixel| self.film_raw_to_log(pixel))?;
            self.diffuse_negative_density_cancellable(
                &mut pixels,
                padded.width as usize,
                padded.height as usize,
                pixel_size_um,
                cancelled,
            )?;
        }
        pixels = crop_channels(pixels, padded, grain_rect, cancelled)?;
        if !self.spatial.has_active_dir_diffusion() {
            map_pixels(&mut pixels, cancelled, |pixel| {
                self.negative_density(self.film_raw_to_log(pixel))
            })?;
        }
        report(0.70);

        // Stage 3: film grain & dye clouds.
        if let Some(grain) = &self.grain {
            let origin = SpatialOrigin {
                x: grid_origin.x + grain_rect.x * grid_origin.coord_step,
                y: grid_origin.y + grain_rect.y * grid_origin.coord_step,
                coord_step: grid_origin.coord_step,
            };
            grain.apply_cancellable(
                &mut pixels,
                grain_rect.width as usize,
                grain_rect.height as usize,
                pixel_size_um,
                origin,
                self.effect_seed(),
                cancelled,
            )?;
            report(0.95);
        }

        // Final crop to the requested interior rectangle.
        crop_channels(pixels, grain_rect, interior, cancelled)
    }

    pub(in crate::engine) fn diffuse_negative_density_cancellable(
        &self,
        log_raw: &mut [Channels],
        width: usize,
        height: usize,
        pixel_um: f64,
        cancelled: &AtomicBool,
    ) -> Option<()> {
        check_cancelled(cancelled).ok()?;
        const CHUNK: usize = 256;
        let mut silver = vec![[0.0; 3]; log_raw.len()];
        silver
            .par_chunks_mut(CHUNK)
            .zip(log_raw.par_chunks(CHUNK))
            .try_for_each(|(out, input)| {
                check_cancelled(cancelled)?;
                for (out, &pixel) in out.iter_mut().zip(input) {
                    *out = self.silver_density(pixel);
                }
                Ok::<_, ()>(())
            })
            .ok()?;
        let mut correction = vec![0.0; log_raw.len()];
        let scale = self.spatial.dir_diffusion_scale / pixel_um;
        for c in 0..3 {
            correction
                .par_chunks_mut(CHUNK)
                .zip(silver.par_chunks(CHUNK))
                .try_for_each(|(out, input)| {
                    check_cancelled(cancelled)?;
                    for (out, &pixel) in out.iter_mut().zip(input) {
                        *out = inhibitor(&self.film.couplers, pixel, c);
                    }
                    Ok::<_, ()>(())
                })
                .ok()?;
            let diffused = spatial::diffuse_dir_correction_cancellable(
                &mut correction,
                width,
                height,
                scale,
                cancelled,
            )?;
            log_raw
                .par_chunks_mut(CHUNK)
                .zip(diffused.par_chunks(CHUNK))
                .try_for_each(|(pixels, values)| {
                    check_cancelled(cancelled)?;
                    for (pixel, &value) in pixels.iter_mut().zip(values) {
                        pixel[c] = interpolate_at(
                            &self.film_curve_before_couplers,
                            pixel[c] - value,
                            0,
                            c + 1,
                        );
                    }
                    Ok::<_, ()>(())
                })
                .ok()?;
        }
        check_cancelled(cancelled).ok()
    }

    pub(in crate::engine) fn print_glare_field_cancellable(
        &self,
        grid_origin: SpatialOrigin,
        grid_size: [u32; 2],
        x: Range<u32>,
        y: Range<u32>,
        cancelled: &AtomicBool,
    ) -> Option<Option<GlareField>> {
        check_cancelled(cancelled).ok()?;
        if self.has_active_print_glare() {
            GlareField::new_cancellable(
                self.spatial,
                self.effect_seed,
                grid_origin,
                grid_size,
                x,
                y,
                cancelled,
            )
            .map(Some)
        } else {
            Some(None)
        }
    }

    /// Expose a developed negative tile through the enlarger, apply enlarger diffusion
    /// on the linear paper irradiance before log10/paper development, and crop to `interior`.
    fn expose_and_diffuse_print_cancellable_with_plan(
        &self,
        densities: &[Channels],
        padded: CropRect,
        interior: CropRect,
        enlarger: InPlaceDiffusionPlan,
        cancelled: &AtomicBool,
        report: &mut dyn FnMut(f64),
    ) -> Option<Vec<Channels>> {
        check_cancelled(cancelled).ok()?;
        let OutputStage::Print { printer, .. } = &self.output else {
            return None;
        };
        assert_eq!(padded.pixels(), densities.len() as u64);
        let mut raw = vec![[0.0; 3]; densities.len()];
        raw.par_chunks_mut(256)
            .zip(densities.par_chunks(256))
            .try_for_each(|(out, input)| {
                check_cancelled(cancelled)?;
                for (dst, &density) in out.iter_mut().zip(input) {
                    *dst = printer.print_linear_exposure(density);
                }
                Ok::<_, ()>(())
            })
            .ok()?;
        diffuse_print(raw, padded, interior, enlarger, cancelled, report)
    }

    pub(super) fn expose_and_diffuse_print_owned_with_plan(
        &self,
        densities: Arc<Vec<Channels>>,
        padded: CropRect,
        interior: CropRect,
        enlarger: InPlaceDiffusionPlan,
        cancelled: &AtomicBool,
        report: &mut dyn FnMut(f64),
    ) -> Option<Vec<Channels>> {
        match Arc::try_unwrap(densities) {
            Ok(mut raw) => {
                check_cancelled(cancelled).ok()?;
                assert_eq!(padded.pixels(), raw.len() as u64);
                self.map_print_linear_exposure_in_place(&mut raw, cancelled)?;
                diffuse_print(raw, padded, interior, enlarger, cancelled, report)
            }
            Err(shared) => self.expose_and_diffuse_print_cancellable_with_plan(
                &shared, padded, interior, enlarger, cancelled, report,
            ),
        }
    }
}

fn diffuse_print(
    mut raw: Vec<Channels>,
    padded: CropRect,
    interior: CropRect,
    enlarger: InPlaceDiffusionPlan,
    cancelled: &AtomicBool,
    report: &mut dyn FnMut(f64),
) -> Option<Vec<Channels>> {
    report(0.1);
    enlarger.execute_in_place(&mut raw, cancelled, &mut |fraction| {
        report(0.1 + 0.85 * fraction)
    })?;
    if padded == interior {
        return Some(raw);
    }
    crop_channels(raw, padded, interior, cancelled)
}

pub(super) fn crop_channels(
    pixels: Vec<Channels>,
    padded: CropRect,
    interior: CropRect,
    cancelled: &AtomicBool,
) -> Option<Vec<Channels>> {
    check_cancelled(cancelled).ok()?;
    assert_eq!(padded.pixels(), pixels.len() as u64);
    if padded == interior {
        return Some(pixels);
    }
    let mut cropped = Vec::with_capacity(interior.pixels() as usize);
    for y in interior.y..interior.y + interior.height {
        check_cancelled(cancelled).ok()?;
        let start = padded.pixel_index(interior.x, y);
        cropped.extend_from_slice(&pixels[start..start + interior.width as usize]);
    }
    Some(cropped)
}
