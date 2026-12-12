//! Development-stage grain and dye clouds, following Python spektrafilm 3bb2c2d.

use rayon::prelude::*;
use std::{array, sync::atomic::AtomicBool};

use super::{
    Channels, Curve, FilmCalibration, SpatialOrigin, SpatialSettings, check_cancelled, read_f32,
    rng::Rng,
    spatial::{filter_padding, gaussian_filter_2d_channel_cancellable, zip_pixels_mut},
};

const BASE_PARTICLE_AREA_UM2: f64 = 0.2;
const PARTICLE_SCALE: Channels = [1.6, 1.6, 3.2];
const PARTICLE_SCALE_LAYERS: [f64; 3] = [2.0, 1.0, 0.5];
const DENSITY_MIN: Channels = [0.03, 0.03, 0.03];
const UNIFORMITY: Channels = [0.97, 0.99, 0.97];
const BLUR_DYE_CLOUDS_UM: f64 = 1.0;
const MICRO_STRUCTURE: (f64, f64) = (0.2, 30.0);
const PARTICLE_STREAM: u8 = 0;
const MICRO_STRUCTURE_STREAM: u8 = 1;

pub(super) struct Grain {
    model: GrainModel,
    particle_area_um2: f64,
    blur: f64,
}

enum GrainModel {
    Single(Channels),
    Sublayers(Box<[LayerCurve; 3]>),
}

struct LayerCurve {
    rows: Curve,
    sign: f64,
    maxima: [f64; 3],
    fractions: [f64; 3],
}

#[derive(Clone, Copy)]
struct ParticleModel {
    max: f64,
    count: f64,
    optical_density: f64,
    uniformity: f64,
}

impl Grain {
    pub(super) fn new(
        settings: SpatialSettings,
        film: &FilmCalibration,
        film_curve: &Curve,
        film_maxima: Channels,
    ) -> Self {
        let model = if settings.grain_sublayers {
            GrainModel::Sublayers(Box::new(array::from_fn(|c| {
                LayerCurve::new(film, film_curve, c)
            })))
        } else {
            GrainModel::Single(film_maxima)
        };
        Self {
            model,
            particle_area_um2: BASE_PARTICLE_AREA_UM2 * settings.grain_size,
            blur: settings.grain_blur,
        }
    }

    pub(super) fn padding_px(&self, pixel_um: f64) -> u32 {
        let final_padding = filter_padding(self.blur);
        let GrainModel::Sublayers(curves) = &self.model else {
            return final_padding;
        };
        let area_ratio = pixel_um.powi(2) / self.particle_area_um2;
        let cloud_padding = curves
            .iter()
            .enumerate()
            .flat_map(|(c, curve)| curve.particles(area_ratio, c))
            .map(|(particle, _)| filter_padding(particle.cloud_sigma()))
            .max()
            .unwrap_or(0);
        let micro_padding = micro_structure(pixel_um).map_or(0, |(_, blur)| filter_padding(blur));
        cloud_padding
            .saturating_add(micro_padding)
            .saturating_add(final_padding)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply_cancellable(
        &self,
        density: &mut [Channels],
        width: usize,
        height: usize,
        pixel_um: f64,
        origin: SpatialOrigin,
        seed: u64,
        cancelled: &AtomicBool,
    ) -> Option<()> {
        if density.is_empty() {
            return check_cancelled(cancelled).ok();
        }
        let area_ratio = pixel_um.powi(2) / self.particle_area_um2;

        for c in 0..3 {
            check_cancelled(cancelled).ok()?;
            let mut channel = match &self.model {
                GrainModel::Single(maxima) => {
                    let particles = ParticleModel::new(
                        maxima[c] + DENSITY_MIN[c],
                        area_ratio / PARTICLE_SCALE[c],
                        UNIFORMITY[c],
                    );
                    let mut out = vec![0.0; density.len()];
                    out.par_chunks_exact_mut(width)
                        .zip(density.par_chunks_exact(width))
                        .enumerate()
                        .try_for_each(|(row_y, (out_row, in_row))| {
                            check_cancelled(cancelled)?;
                            let y = origin.y + row_y as u32 * origin.coord_step;
                            for (col_x, (dst, pixel)) in out_row.iter_mut().zip(in_row).enumerate()
                            {
                                let x = origin.x + col_x as u32 * origin.coord_step;
                                let mut rng = Rng::new(seed, x, y, c as u8, 0, PARTICLE_STREAM);
                                *dst = particles.develop(pixel[c] + DENSITY_MIN[c], &mut rng);
                            }
                            Ok::<_, ()>(())
                        })
                        .ok()?;
                    out
                }
                GrainModel::Sublayers(curves) => {
                    let curve = &curves[c];
                    let models = curve.particles(area_ratio, c);
                    let mut first = vec![0.0; density.len()];
                    let mut second = vec![0.0; density.len()];
                    let mut third = vec![0.0; density.len()];
                    first
                        .par_chunks_exact_mut(width)
                        .zip(second.par_chunks_exact_mut(width))
                        .zip(third.par_chunks_exact_mut(width))
                        .zip(density.par_chunks_exact(width))
                        .enumerate()
                        .try_for_each(|(row_y, (((r0, r1), r2), in_row))| {
                            check_cancelled(cancelled)?;
                            let y = origin.y + row_y as u32 * origin.coord_step;
                            for col_x in 0..width {
                                let x = origin.x + col_x as u32 * origin.coord_step;
                                let split = curve.split(in_row[col_x][c]);
                                let mut rng0 = Rng::new(seed, x, y, c as u8, 0, PARTICLE_STREAM);
                                r0[col_x] = models[0].0.develop(split[0] + models[0].1, &mut rng0);
                                let mut rng1 = Rng::new(seed, x, y, c as u8, 1, PARTICLE_STREAM);
                                r1[col_x] = models[1].0.develop(split[1] + models[1].1, &mut rng1);
                                let mut rng2 = Rng::new(seed, x, y, c as u8, 2, PARTICLE_STREAM);
                                r2[col_x] = models[2].0.develop(split[2] + models[2].1, &mut rng2);
                            }
                            Ok::<_, ()>(())
                        })
                        .ok()?;
                    let mut channel = gaussian_filter_2d_channel_cancellable(
                        &first,
                        width,
                        height,
                        models[0].0.cloud_sigma(),
                        cancelled,
                    )?;
                    drop(first);
                    for (layer, (particle, _)) in [second, third].into_iter().zip(&models[1..]) {
                        let filtered = gaussian_filter_2d_channel_cancellable(
                            &layer,
                            width,
                            height,
                            particle.cloud_sigma(),
                            cancelled,
                        )?;
                        zip_pixels_mut(&mut channel, &filtered, cancelled, |sum, &value| {
                            *sum += value;
                        })?;
                    }
                    if let Some((sigma, blur)) = micro_structure(pixel_um) {
                        let mut clumping = vec![0.0; density.len()];
                        clumping
                            .par_chunks_exact_mut(width)
                            .enumerate()
                            .try_for_each(|(row_y, out_row)| {
                                check_cancelled(cancelled)?;
                                let y = origin.y + row_y as u32 * origin.coord_step;
                                for (col_x, dst) in out_row.iter_mut().enumerate() {
                                    let x = origin.x + col_x as u32 * origin.coord_step;
                                    *dst = Rng::new(seed, x, y, c as u8, 0, MICRO_STRUCTURE_STREAM)
                                        .sample_lognormal_from_mean_std(1.0, sigma);
                                }
                                Ok::<_, ()>(())
                            })
                            .ok()?;
                        if blur > 0.0 {
                            clumping = gaussian_filter_2d_channel_cancellable(
                                &clumping, width, height, blur, cancelled,
                            )?;
                        }
                        zip_pixels_mut(&mut channel, &clumping, cancelled, |sample, &factor| {
                            *sample *= factor;
                        })?;
                    }
                    channel
                }
            };
            channel.par_chunks_mut(4096).try_for_each(|chunk| {
                check_cancelled(cancelled).ok()?;
                for value in chunk {
                    *value -= DENSITY_MIN[c];
                }
                Some(())
            })?;
            if self.blur > 0.0 {
                channel = gaussian_filter_2d_channel_cancellable(
                    &channel, width, height, self.blur, cancelled,
                )?;
            }
            zip_pixels_mut(density, &channel, cancelled, |pixel, &value| {
                pixel[c] = value
            })?;
        }
        check_cancelled(cancelled).ok()
    }
}

impl LayerCurve {
    fn new(film: &FilmCalibration, film_curve: &Curve, c: usize) -> Self {
        let sign = if film.positive { -1.0 } else { 1.0 };
        let mut maxima: [f64; 3] = [0.0; 3];
        let rows = array::from_fn(|i| {
            let mut row = [sign * film_curve[i][c + 1], 0.0, 0.0, 0.0];
            for (sl, maximum) in maxima.iter_mut().enumerate() {
                let density = read_f32(film.density_curves_layers, (i * 3 + sl) * 3 + c);
                row[sl + 1] = density;
                *maximum = maximum.max(density);
            }
            row
        });
        let total: f64 = maxima.iter().sum();
        let fractions = maxima.map(|max| max / total);
        Self {
            rows,
            sign,
            maxima,
            fractions,
        }
    }

    fn split(&self, density: f64) -> [f64; 3] {
        let x = self.sign * density;
        let [first, .., last] = &self.rows;
        if x <= first[0] {
            return [first[1], first[2], first[3]];
        }
        if x >= last[0] {
            return [last[1], last[2], last[3]];
        }

        // Match Python's searchsorted(side="right") even where the calibrated
        // total density curves have small endpoint reversals.
        let mut lo = 0;
        let mut hi = self.rows.len();
        while lo < hi {
            let mid = (lo + hi) / 2;
            if x < self.rows[mid][0] {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        let low = self.rows[lo - 1];
        let high = self.rows[lo];
        let weight = (x - low[0]) / (high[0] - low[0]);
        array::from_fn(|sl| low[sl + 1] + weight * (high[sl + 1] - low[sl + 1]))
    }

    fn particles(&self, area_ratio: f64, c: usize) -> [(ParticleModel, f64); 3] {
        array::from_fn(|sl| {
            let fraction = self.fractions[sl];
            let minimum = fraction * DENSITY_MIN[c];
            let count = area_ratio * fraction / (PARTICLE_SCALE[c] * PARTICLE_SCALE_LAYERS[sl]);
            let model = ParticleModel::new(self.maxima[sl] + minimum, count, UNIFORMITY[c]);
            (model, minimum)
        })
    }
}

impl ParticleModel {
    fn new(max: f64, count: f64, uniformity: f64) -> Self {
        Self {
            max,
            count,
            optical_density: max / count,
            uniformity,
        }
    }

    fn develop(self, density: f64, rng: &mut Rng) -> f64 {
        let p = (density / self.max).clamp(1e-6, 1.0 - 1e-6);
        let saturation = 1.0 - p * self.uniformity * (1.0 - 1e-6);
        let seeds = rng.sample_poisson(self.count / saturation);
        let developed = rng.sample_binomial(seeds, p);
        developed as f64 * self.optical_density * saturation
    }

    fn cloud_sigma(self) -> f64 {
        BLUR_DYE_CLOUDS_UM * self.optical_density.sqrt()
    }
}

fn micro_structure(pixel_um: f64) -> Option<(f64, f64)> {
    let sigma = MICRO_STRUCTURE.1 * 0.001 / pixel_um;
    let blur = MICRO_STRUCTURE.0 / pixel_um;
    (sigma > 0.05).then_some((sigma, if blur > 0.4 { blur } else { 0.0 }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{Engine, FILM_INFOS, Settings, tests::patch_stats};

    const SIDE: usize = 512;

    #[test]
    fn empty_grain_field_respects_cancellation() {
        let grain = Grain {
            model: GrainModel::Single([1.0; 3]),
            particle_area_um2: BASE_PARTICLE_AREA_UM2,
            blur: 0.0,
        };
        for cancelled in [false, true] {
            let result = grain.apply_cancellable(
                &mut [],
                0,
                0,
                1.0,
                SpatialOrigin::default(),
                0,
                &AtomicBool::new(cancelled),
            );
            assert_eq!(result, (!cancelled).then_some(()));
        }
    }

    #[test]
    fn uniform_patches_match_python_grain_statistics() {
        let mut last_case = None;
        let mut data = Vec::new();
        let mut case_count = 0;
        let mut channel_count = 0;
        let mut max_delta = [0.0_f64; 4];
        for line in include_str!("reference_grain_stats.csv").lines().skip(1) {
            let fields: Vec<_> = line.split(',').collect();
            let [
                id,
                sublayers,
                level,
                pixel_um,
                channel,
                mean,
                std,
                rho_x,
                rho_y,
            ] = fields[..]
            else {
                panic!("Invalid grain reference row: {line}");
            };
            let case = (id, sublayers, level, pixel_um);
            if last_case != Some(case) {
                let film = FILM_INFOS.iter().position(|film| film.id == id).unwrap();
                let engine = Engine::new_with_seed(
                    Settings {
                        film,
                        spatial: SpatialSettings {
                            grain_enabled: true,
                            grain_sublayers: sublayers == "1",
                            ..SpatialSettings::default()
                        },
                        ..Settings::default()
                    },
                    0x1234_5678_9abc_def0,
                )
                .unwrap();
                data = vec![[level.parse::<f64>().unwrap(); 3]; SIDE * SIDE];
                engine
                    .grain
                    .as_ref()
                    .unwrap()
                    .apply_cancellable(
                        &mut data,
                        SIDE,
                        SIDE,
                        pixel_um.parse().unwrap(),
                        SpatialOrigin::default(),
                        engine.effect_seed(),
                        &AtomicBool::new(false),
                    )
                    .unwrap();
                last_case = Some(case);
                case_count += 1;
            }
            let channel: usize = channel.parse().unwrap();
            let actual = patch_stats(&data, channel, SIDE);
            let expected = [mean, std, rho_x, rho_y].map(|v| v.parse::<f64>().unwrap());
            let [mean, std, rho_x, rho_y] = actual;
            let [py_mean, py_std, py_rho_x, py_rho_y] = expected;
            println!(
                "grain_stats,{id},{sublayers},{level},{pixel_um},{channel},{mean:.16e},{py_mean:.16e},{std:.16e},{py_std:.16e},{rho_x:.16e},{py_rho_x:.16e},{rho_y:.16e},{py_rho_y:.16e}"
            );
            let micro = pixel_um == "0.4";
            // Stronger spatial correlation in the micro-structure patch reduces
            // the effective sample count for its mean and standard deviation.
            let tolerance = if micro {
                [0.05 * py_std, 0.04 * py_std, 0.012, 0.012]
            } else {
                [0.025 * py_std, 0.02 * py_std, 0.012, 0.012]
            };
            for i in 0..4 {
                let delta = (actual[i] - expected[i]).abs();
                max_delta[i] = max_delta[i].max(delta);
                assert!(
                    delta <= tolerance[i],
                    "{case:?} channel {channel}, metric {i}: {} vs {} (delta {delta}, tolerance {})",
                    actual[i],
                    expected[i],
                    tolerance[i]
                );
            }
            channel_count += 1;
        }
        assert_eq!((case_count, channel_count), (13, 39));
        let [mean, std, rho_x, rho_y] = max_delta;
        println!(
            "Grain stat maximum absolute differences: mean {mean:.16e}, std {std:.16e}, rho_x {rho_x:.16e}, rho_y {rho_y:.16e}"
        );
    }
}
