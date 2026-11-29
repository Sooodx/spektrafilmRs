//! Spatial filters and effects, following Python spektrafilm 3bb2c2d.

use rayon::prelude::*;
use std::ops::Range;

use super::{
    Channels, FilmCalibration, SpatialOrigin, SpatialSettings,
    rng::{GLARE_STREAM, Rng},
};

const FIR_SIGMA_LIMIT: f64 = 3.0;
const EXPONENTIAL_FIT: [(f64, f64); 3] = [(0.1633, 0.5360), (0.6496, 1.5236), (0.1870, 2.7684)];
const SCATTER_CORE_UM: Channels = [2.2, 2.0, 1.6];
const SCATTER_TAIL_UM: Channels = [9.3, 9.7, 9.1];
const SCATTER_TAIL_WEIGHT: Channels = [0.78, 0.65, 0.67];
const BOUNCE_WEIGHTS: Channels = [4.0 / 7.0, 2.0 / 7.0, 1.0 / 7.0];
const DIR_DIFFUSION_SIZE_UM: f64 = 20.0;
const DIR_DIFFUSION_TAIL_UM: f64 = 200.0;
const DIR_DIFFUSION_TAIL_WEIGHT: f64 = 0.06;
const GLARE_BLUR_PX: f64 = 0.5;

fn fir_radius(sigma: f64) -> usize {
    (3.0 * sigma + 0.5).floor() as usize
}

pub(super) fn filter_padding(sigma: f64) -> u32 {
    filter_padding_weighted(sigma, 1.0)
}

fn filter_padding_weighted(sigma: f64, weight: f64) -> u32 {
    if sigma < FIR_SIGMA_LIMIT {
        fir_radius(sigma) as u32
    } else {
        // The recursive boundary transient decays approximately exponentially.
        // Low-weight components can reach the same error budget in fewer pixels.
        let k = ((weight.max(1e-6) / 1e-6).ln() / 1.14).clamp(6.0, 12.0);
        (k * sigma).ceil() as u32
    }
}

pub(super) fn padding_px(settings: SpatialSettings, film: &FilmCalibration, pixel_um: f64) -> u32 {
    let mut padding = 0;
    for c in 0..3 {
        let mut channel_padding = 0_u32;
        if settings.has_active_scatter() {
            let core = SCATTER_CORE_UM[c] * settings.scatter_scale / pixel_um;
            let tail = SCATTER_TAIL_UM[c] * settings.scatter_scale / pixel_um;
            channel_padding = EXPONENTIAL_FIT
                .iter()
                .map(|&(_, ratio)| filter_padding(tail * ratio))
                .fold(filter_padding(core), u32::max);
        }
        if settings.has_active_halation() && film.halation_strength[c] > 0.0 {
            let sigma = film.halation_first_sigma_um[c] * settings.halation_scale / pixel_um;
            channel_padding =
                channel_padding.saturating_add(filter_padding(sigma * 3.0_f64.sqrt()));
        }
        padding = padding.max(channel_padding);
    }
    padding
}

pub(super) fn dir_diffusion_padding_px(settings: SpatialSettings, pixel_um: f64) -> u32 {
    if !settings.has_active_dir_diffusion() {
        return 0;
    }
    let scale = settings.dir_diffusion_scale / pixel_um;
    let core = filter_padding_weighted(
        DIR_DIFFUSION_SIZE_UM * scale,
        1.0 - DIR_DIFFUSION_TAIL_WEIGHT,
    );
    let tail = DIR_DIFFUSION_TAIL_UM * scale;
    EXPONENTIAL_FIT
        .into_iter()
        .map(|(weight, ratio)| {
            filter_padding_weighted(tail * ratio, DIR_DIFFUSION_TAIL_WEIGHT * weight)
        })
        .fold(core, u32::max)
}

pub(super) fn diffuse_dir_correction(
    correction: &mut [f64],
    width: usize,
    height: usize,
    scale: f64,
) -> Vec<f64> {
    // Filter deviations around a constant so recursive round-off cannot
    // accumulate on the constant part of the inhibitor in flat patches.
    let baseline = correction[0];
    for value in correction.iter_mut() {
        *value -= baseline;
    }
    let mut core =
        gaussian_filter_2d_channel(correction, width, height, DIR_DIFFUSION_SIZE_UM * scale);
    let tail =
        exponential_filter_2d_channel(correction, width, height, DIR_DIFFUSION_TAIL_UM * scale);
    let tail_baseline = baseline
        * EXPONENTIAL_FIT
            .iter()
            .map(|(weight, _)| weight)
            .sum::<f64>();
    for (core, tail) in core.iter_mut().zip(tail) {
        *core = (1.0 - DIR_DIFFUSION_TAIL_WEIGHT) * (*core + baseline)
            + DIR_DIFFUSION_TAIL_WEIGHT * (tail + tail_baseline);
    }
    core
}

pub(crate) struct GlareField {
    x: u32,
    y: u32,
    width: usize,
    amounts: Vec<f64>,
}

impl GlareField {
    pub(super) fn new(
        settings: SpatialSettings,
        seed: u64,
        origin: SpatialOrigin,
        [grid_width, grid_height]: [u32; 2],
        x: Range<u32>,
        y: Range<u32>,
    ) -> Self {
        let pad = filter_padding(GLARE_BLUR_PX);
        let left = x.start.saturating_sub(pad);
        let top = y.start.saturating_sub(pad);
        let right = x.end.saturating_add(pad).min(grid_width);
        let bottom = y.end.saturating_add(pad).min(grid_height);
        let padded_width = (right - left) as usize;
        let padded_height = (bottom - top) as usize;
        let mean = settings.print_glare_percent;
        let std = settings.print_glare_roughness * mean;
        let mut samples = Vec::with_capacity(padded_width * padded_height);
        for sy in top..bottom {
            let sample_y = origin.y + sy * origin.coord_step;
            for sx in left..right {
                let sample_x = origin.x + sx * origin.coord_step;
                samples.push(
                    Rng::new(seed, sample_x, sample_y, 0, 0, GLARE_STREAM)
                        .sample_lognormal_from_mean_std(mean, std),
                );
            }
        }
        let filtered =
            gaussian_filter_2d_channel(&samples, padded_width, padded_height, GLARE_BLUR_PX);
        let width = x.len();
        let amounts = (y.clone())
            .flat_map(|row| {
                let start = (row - top) as usize * padded_width + (x.start - left) as usize;
                filtered[start..start + width].iter().map(|v| v / 100.0)
            })
            .collect();
        Self {
            x: x.start,
            y: y.start,
            width,
            amounts,
        }
    }

    pub(crate) fn amount(&self, x: u32, y: u32) -> f64 {
        self.amounts[(y - self.y) as usize * self.width + (x - self.x) as usize]
    }
}

pub(super) fn apply(
    raw: &mut [Channels],
    width: usize,
    height: usize,
    settings: SpatialSettings,
    film: &FilmCalibration,
    pixel_um: f64,
) {
    let scatter = settings.has_active_scatter();
    let halation = settings.has_active_halation();
    if !scatter && !halation {
        return;
    }
    let mut channel = Vec::with_capacity(raw.len());
    for c in 0..3 {
        let strength = film.halation_strength[c] * settings.halation_amount;
        if !scatter && (!halation || strength <= 0.0) {
            continue;
        }
        channel.clear();
        channel.extend(raw.iter().map(|pixel| pixel[c]));
        if scatter {
            let core_um = SCATTER_CORE_UM[c] * settings.scatter_scale;
            let tail_um = SCATTER_TAIL_UM[c] * settings.scatter_scale;
            let tail_weight = SCATTER_TAIL_WEIGHT[c];
            let tail = exponential_filter_2d_channel(&channel, width, height, tail_um / pixel_um);
            let core = gaussian_filter_2d_channel(&channel, width, height, core_um / pixel_um);
            for ((raw, core), tail) in channel.iter_mut().zip(core).zip(tail) {
                let scattered = (1.0 - tail_weight) * core + tail_weight * tail;
                *raw = (1.0 - settings.scatter_amount) * *raw + settings.scatter_amount * scattered;
            }
        }
        if halation && strength > 0.0 {
            let sigma = film.halation_first_sigma_um[c] * settings.halation_scale / pixel_um;
            let halo = gaussian_mixture(
                &channel,
                width,
                height,
                BOUNCE_WEIGHTS
                    .into_iter()
                    .enumerate()
                    .map(|(k, weight)| (weight, sigma * ((k + 1) as f64).sqrt())),
            );
            for (raw, halo) in channel.iter_mut().zip(halo) {
                *raw = (*raw + strength * halo) / (1.0 + strength);
            }
        }
        for (pixel, value) in raw.iter_mut().zip(&channel) {
            pixel[c] = *value;
        }
    }
}

fn exponential_filter_2d_channel(
    data: &[f64],
    width: usize,
    height: usize,
    decay_constant: f64,
) -> Vec<f64> {
    gaussian_mixture(
        data,
        width,
        height,
        EXPONENTIAL_FIT.map(|(weight, ratio)| (weight, ratio * decay_constant)),
    )
}

fn gaussian_mixture(
    data: &[f64],
    width: usize,
    height: usize,
    components: impl IntoIterator<Item = (f64, f64)>,
) -> Vec<f64> {
    let mut components = components.into_iter();
    let (weight, sigma) = components
        .next()
        .expect("a Gaussian mixture has components");
    let mut result = gaussian_filter_2d_channel(data, width, height, sigma);
    for value in &mut result {
        *value *= weight;
    }
    for (weight, sigma) in components {
        let filtered = gaussian_filter_2d_channel(data, width, height, sigma);
        for (sum, value) in result.iter_mut().zip(filtered) {
            *sum += weight * value;
        }
    }
    result
}

pub(super) fn gaussian_filter_2d_channel(
    data: &[f64],
    width: usize,
    height: usize,
    sigma: f64,
) -> Vec<f64> {
    if data.is_empty() || sigma <= 0.0 {
        return data.to_vec();
    }
    if sigma < FIR_SIGMA_LIMIT {
        fir_filter(data, width, height, sigma)
    } else {
        yvv_filter(data, width, sigma)
    }
}

fn reflect(i: isize, n: usize) -> usize {
    let n = n as isize;
    let i = i.rem_euclid(2 * n);
    if i < n {
        i as usize
    } else {
        (2 * n - 1 - i) as usize
    }
}

fn fir_filter(data: &[f64], width: usize, height: usize, sigma: f64) -> Vec<f64> {
    let radius = fir_radius(sigma);
    if radius == 0 {
        return data.to_vec();
    }
    let mut kernel: Vec<_> = (0..=2 * radius)
        .map(|k| {
            let distance = (k as f64 - radius as f64) / sigma;
            (-0.5 * distance * distance).exp()
        })
        .collect();
    let total: f64 = kernel.iter().sum();
    for weight in &mut kernel {
        *weight /= total;
    }

    // Finish both passes one row at a time. Adjacent vertical samples are
    // contiguous, and the intermediate row stays in cache for the second pass.
    let mut output = vec![0.0; data.len()];
    output
        .par_chunks_exact_mut(width)
        .enumerate()
        .for_each_init(
            || vec![0.0; width],
            |vertical, (y, out)| {
                vertical.fill(0.0);
                for (k, &weight) in kernel.iter().enumerate() {
                    let row = reflect(y as isize + k as isize - radius as isize, height);
                    for (sum, pixel) in vertical.iter_mut().zip(&data[row * width..][..width]) {
                        *sum += pixel * weight;
                    }
                }
                for (x, pixel) in out.iter_mut().enumerate() {
                    *pixel = if x >= radius && x + radius < width {
                        vertical[x - radius..]
                            .iter()
                            .zip(&kernel)
                            .map(|(sample, weight)| sample * weight)
                            .sum()
                    } else {
                        kernel
                            .iter()
                            .enumerate()
                            .map(|(k, weight)| {
                                vertical[reflect(x as isize + k as isize - radius as isize, width)]
                                    * weight
                            })
                            .sum()
                    };
                }
            },
        );
    output
}

struct Yvv {
    gain: f64,
    feedback: Channels,
}

impl Yvv {
    fn new(sigma: f64) -> Self {
        // This path is dispatched at sigma >= 3, above the 2.5 breakpoint.
        let q = 0.98711 * sigma - 0.96330;
        let q2 = q * q;
        let q3 = q2 * q;
        let b0 = 1.57825 + 2.44413 * q + 1.4281 * q2 + 0.422205 * q3;
        let b1 = 2.44413 * q + 2.85619 * q2 + 1.26661 * q3;
        let b2 = -(1.4281 * q2 + 1.26661 * q3);
        let b3 = 0.422205 * q3;
        Self {
            gain: 1.0 - (b1 + b2 + b3) / b0,
            feedback: [b1 / b0, b2 / b0, b3 / b0],
        }
    }

    fn step(&self, value: &mut f64, state: &mut Channels) {
        let [b1, b2, b3] = self.feedback;
        let [s1, s2, s3] = *state;
        *value = self.gain * *value + b1 * s1 + b2 * s2 + b3 * s3;
        *state = [*value, s1, s2];
    }
}

fn yvv_filter(data: &[f64], width: usize, sigma: f64) -> Vec<f64> {
    let coeffs = Yvv::new(sigma);
    let mut output = data.to_vec();
    output.par_chunks_exact_mut(width).for_each(|row| {
        let mut state = [row[0]; 3];
        for sample in row.iter_mut() {
            coeffs.step(sample, &mut state);
        }
        state = [row[width - 1]; 3];
        for sample in row.iter_mut().rev() {
            coeffs.step(sample, &mut state);
        }
    });

    let mut states: Vec<_> = output[..width].iter().map(|&value| [value; 3]).collect();
    for row in output.chunks_exact_mut(width) {
        for (sample, state) in row.iter_mut().zip(&mut states) {
            coeffs.step(sample, state);
        }
    }
    let last_row = output.len() - width;
    for (state, &value) in states.iter_mut().zip(&output[last_row..]) {
        *state = [value; 3];
    }
    for row in output.chunks_exact_mut(width).rev() {
        for (sample, state) in row.iter_mut().zip(&mut states) {
            coeffs.step(sample, state);
        }
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{FILM_CALIBRATIONS, FILM_INFOS};

    #[test]
    fn python_spatial_reference_matches_on_hdr_edge() {
        const WIDTH: usize = 53;
        const HEIGHT: usize = 31;
        let input: Vec<_> = (0..HEIGHT)
            .flat_map(|y| {
                (0..WIDTH).map(move |x| {
                    let level = if x + y / 4 < 28 { 4.0 } else { 0.02 };
                    [level, level * 0.75, level * 0.5]
                })
            })
            .collect();
        let mut last_case = None;
        let mut case_count = 0;
        let mut sample_count = 0;
        let mut filtered = Vec::new();
        let mut max_error = 0.0_f64;
        for line in include_str!("reference_spatial.csv").lines().skip(1) {
            let fields = line.split(',').collect::<Vec<_>>();
            let [stock, pixel_size, halation, scatter, x, y, r, g, b] = fields[..] else {
                panic!("Invalid spatial reference row: {line}");
            };
            let case = (stock, pixel_size, halation, scatter);
            if last_case != Some(case) {
                let film = FILM_INFOS.iter().position(|film| film.id == stock).unwrap();
                let settings = SpatialSettings {
                    halation_enabled: halation == "1",
                    halation_amount: 1.7,
                    scatter_enabled: scatter == "1",
                    scatter_amount: 0.72,
                    scatter_scale: 1.3,
                    ..SpatialSettings::default()
                };
                filtered.clone_from(&input);
                apply(
                    &mut filtered,
                    WIDTH,
                    HEIGHT,
                    settings,
                    &FILM_CALIBRATIONS[film],
                    pixel_size.parse().unwrap(),
                );
                last_case = Some(case);
                case_count += 1;
            }
            let x: usize = x.parse().unwrap();
            let y: usize = y.parse().unwrap();
            let expected = [r, g, b].map(|value| value.parse::<f64>().unwrap());
            for (actual, expected) in filtered[y * WIDTH + x].into_iter().zip(expected) {
                let error = (actual - expected).abs();
                max_error = max_error.max(error);
                sample_count += 1;
                assert!(
                    error <= 1e-11,
                    "{case:?} ({x}, {y}): {actual} != {expected}"
                );
            }
        }
        assert_eq!((case_count, sample_count), (10, 1620));
        println!(
            "Python spatial reference: {case_count} cases, {sample_count} channels, max absolute error {max_error:.16e}"
        );
    }
}
