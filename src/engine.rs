//! Deterministic simulation of a colour negative, optical print, and paper scan.

mod calibration;
mod gamut;
#[cfg(test)]
mod tests;

use std::array;
use std::f64::consts::LN_10;

use calibration::{
    COUPLERS, ENLARGER, FILM_CALIBRATIONS, NEUTRAL_FILTERS, PAPER_CALIBRATIONS,
    SRGB_ENCODING_MATRIX,
};
use gamut::ScanGamut;

pub const FILMS: [&str; 2] = ["Kodak Portra 400", "Fujifilm Pro 400H"];
pub const PAPERS: [&str; 2] = ["Kodak Portra Endura", "Fujifilm Crystal Archive Type II"];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub film: usize,
    pub paper: usize,
    pub camera_ev: f64,
    pub print_ev: f64,
    /// Apply camera exposure to the reference gray used for print normalization.
    pub print_exposure_compensation: bool,
    /// Yellow filter shift from the selected pair's neutral point, in Kodak CC.
    pub yellow: f64,
    /// Magenta filter shift from the selected pair's neutral point, in Kodak CC.
    pub magenta: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            film: 0,
            paper: 0,
            camera_ev: 0.0,
            print_ev: 0.0,
            print_exposure_compensation: true,
            yellow: 0.0,
            magenta: 0.0,
        }
    }
}

type Channels = [f64; 3];
type Matrix = [Channels; 3];
type Curve = [[f64; 4]; 256];

const TC_SIZE: usize = 192;
const TC_BYTES: usize = TC_SIZE * TC_SIZE * 3 * size_of::<f32>();
const EXPOSURE_FLOOR: f64 = 1e-10;

struct FilmCalibration {
    tc_lut: &'static [u8; TC_BYTES],
    input_to_xyz: Matrix,
    curve: &'static Curve,
    dyes: &'static [(usize, [f64; 4])],
}

struct PaperCalibration {
    scan_to_srgb: Matrix,
    curve: &'static Curve,
    sensitivity: &'static [Channels; 81],
    scan_bands: &'static [([f64; 4], Channels)],
}

struct SpectralBand {
    dyes: Channels,
    weights: Channels,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct NegativeKey {
    film: usize,
    camera_scale_bits: u64,
}

pub struct Engine {
    film_index: usize,
    film: &'static FilmCalibration,
    paper: &'static PaperCalibration,
    camera_scale: f64,
    print_scale: f64,
    print_normalization: f64,
    film_curve: Curve,
    film_curve_before_couplers: Curve,
    enlarger: Vec<SpectralBand>,
    scanner: Vec<SpectralBand>,
    scan_gamut: ScanGamut,
}

impl Engine {
    pub fn new(settings: Settings) -> Result<Self, String> {
        let film = FILM_CALIBRATIONS
            .get(settings.film)
            .ok_or_else(|| format!("Unknown film index {}", settings.film))?;
        let paper = PAPER_CALIBRATIONS
            .get(settings.paper)
            .ok_or_else(|| format!("Unknown paper index {}", settings.paper))?;

        let camera_scale = settings.camera_ev.exp2();
        let print_scale = settings.print_ev.exp2();
        if ![camera_scale, print_scale]
            .into_iter()
            .all(|value| value.is_finite() && value > 0.0)
        {
            return Err("Camera or print exposure is outside the supported range".into());
        }

        if !settings.magenta.is_finite() || !settings.yellow.is_finite() {
            return Err("Enlarger filter shifts must be finite".into());
        }
        let [cyan, magenta, yellow] = NEUTRAL_FILTERS[settings.film][settings.paper];
        let filter_transmission = [cyan, magenta + settings.magenta, yellow + settings.yellow]
            .map(|cc| (-cc * LN_10 / 100.0).exp());
        if !filter_transmission
            .into_iter()
            .all(|value| value.is_finite())
        {
            return Err("Enlarger filter shift is outside the supported range".into());
        }
        let enlarger = film
            .dyes
            .iter()
            .map(|&(index, dyes)| {
                let [lamp, cyan, magenta, yellow] = ENLARGER[index];
                let filter = [cyan, magenta, yellow];
                let transmission = (0..3)
                    .map(|c| 1.0 - (1.0 - filter[c]) * (1.0 - filter_transmission[c]))
                    .product::<f64>();
                SpectralBand::new(dyes, paper.sensitivity[index], lamp * transmission)
            })
            .collect::<Vec<_>>();

        // Normalize around 18.4% gray using the stock curve before per-pixel
        // DIR development. Compensation applies camera EV to the reference gray.
        let midgray_scale = if settings.print_exposure_compensation {
            camera_scale
        } else {
            1.0
        };
        let midgray_raw = film.raw([0.184 * midgray_scale; 3]);
        let midgray_density = interpolate(film.curve, midgray_raw.map(log_exposure));
        let midgray_print = integrate(&enlarger, midgray_density);
        let mean_log = midgray_print.map(|raw| raw.max(EXPOSURE_FLOOR).ln());
        let print_normalization = (-(mean_log[0] + mean_log[1] + mean_log[2]) / 3.0).exp();
        if !print_normalization.is_finite()
            || print_normalization == 0.0
            || !enlarger.iter().all(SpectralBand::has_finite_weights)
        {
            return Err("Enlarger exposure is outside the supported range".into());
        }

        let scanner = paper
            .scan_bands
            .iter()
            .map(|&(dyes, weights)| SpectralBand::new(dyes, weights, 1.0))
            .collect();
        let (film_curve, film_curve_before_couplers) = film_curves(film.curve);

        Ok(Self {
            film_index: settings.film,
            film,
            paper,
            camera_scale,
            print_scale,
            print_normalization,
            film_curve,
            film_curve_before_couplers,
            enlarger,
            scanner,
            scan_gamut: ScanGamut::new(),
        })
    }

    /// Process linear sRGB primaries and return unquantized sRGB-encoded components.
    pub fn pixel(&self, linear_srgb: [f64; 3]) -> [f64; 3] {
        self.print_negative(self.develop_negative(linear_srgb))
    }

    pub(crate) fn negative_key(&self) -> NegativeKey {
        // The film calibration determines both development curves. Out of all
        // the remaining settings, only camera scale affects develop_negative.
        NegativeKey {
            film: self.film_index,
            camera_scale_bits: self.camera_scale.to_bits(),
        }
    }

    pub(crate) fn develop_negative(&self, linear_srgb: Channels) -> Channels {
        self.negative_density(self.film_log_exposure(linear_srgb))
    }

    pub(crate) fn print_negative(&self, negative: Channels) -> Channels {
        encode_scan(self.linear_print(negative))
    }

    fn linear_print(&self, negative: Channels) -> Channels {
        self.scan_gamut.compress(self.scan_negative(negative))
    }

    fn scan_negative(&self, negative: Channels) -> Channels {
        let print_log = self.print_log_exposure(negative);
        self.scan(self.paper_density(print_log))
    }

    fn film_log_exposure(&self, linear_srgb: Channels) -> Channels {
        self.film
            .raw(linear_srgb)
            .map(|raw| log_exposure(raw * self.camera_scale))
    }

    fn negative_density(&self, film_log: Channels) -> Channels {
        let nominal = interpolate(&self.film_curve, film_log);
        let corrected = array::from_fn(|c| film_log[c] - inhibitor(nominal, c));
        interpolate(&self.film_curve_before_couplers, corrected)
    }

    fn print_log_exposure(&self, negative: Channels) -> Channels {
        integrate(&self.enlarger, negative).map(|raw| {
            let normalized = (raw * self.print_normalization).max(0.0) + EXPOSURE_FLOOR;
            log_exposure(normalized * self.print_scale)
        })
    }

    fn paper_density(&self, print_log: Channels) -> Channels {
        interpolate(self.paper.curve, print_log)
    }

    fn scan(&self, paper: Channels) -> Channels {
        let xyz = integrate(&self.scanner, paper).map(|value| value.max(0.0) + EXPOSURE_FLOOR);
        matrix_vector(&self.paper.scan_to_srgb, xyz)
    }
}

impl FilmCalibration {
    fn raw(&self, linear_srgb: Channels) -> Channels {
        let xyz = matrix_vector(&self.input_to_xyz, linear_srgb);
        let brightness = xyz[0] + xyz[1] + xyz[2];
        if !brightness.is_finite() || brightness <= 0.0 {
            return [0.0; 3];
        }
        let x = xyz[0] / brightness.max(EXPOSURE_FLOOR);
        let y = xyz[1] / brightness.max(EXPOSURE_FLOOR);
        // Hanatos maps the CIE xy triangle to a square before interpolation.
        let one_minus_x = 1.0 - x;
        let u = (one_minus_x * one_minus_x).clamp(0.0, 1.0);
        let v = (y / one_minus_x.max(EXPOSURE_FLOOR)).clamp(0.0, 1.0);
        self.interpolate_tc(u, v).map(|raw| raw * brightness)
    }

    fn interpolate_tc(&self, u: f64, v: f64) -> Channels {
        let x = cubic_samples(u);
        let y = cubic_samples(v);
        let mut raw = [0.0; 3];
        let mut weight_sum = 0.0;
        for (i, wx) in x {
            for (j, wy) in y {
                let weight = wx * wy;
                weight_sum += weight;
                let sample = (i * TC_SIZE + j) * 3;
                for (channel, value) in raw.iter_mut().enumerate() {
                    *value += weight * read_f32(self.tc_lut, sample + channel);
                }
            }
        }
        raw.map(|value| value / weight_sum)
    }
}

fn cubic_samples(coordinate: f64) -> [(usize, f64); 4] {
    let coordinate = coordinate * (TC_SIZE - 1) as f64;
    let base = (coordinate as usize).min(TC_SIZE - 2);
    let fraction = coordinate - base as f64;
    array::from_fn(|i| {
        let index = (base + i) as isize - 1;
        let last = (TC_SIZE - 1) as isize;
        let reflected = if index > last {
            2 * last - index
        } else {
            index.abs()
        };
        (
            reflected as usize,
            mitchell_netravali(fraction + 1.0 - i as f64),
        )
    })
}

// Mitchell–Netravali with B = C = 1/3.
fn mitchell_netravali(offset: f64) -> f64 {
    let x = offset.abs();
    if x < 1.0 {
        ((7.0 * x - 12.0) * x * x + 16.0 / 3.0) / 6.0
    } else if x < 2.0 {
        (((-7.0 / 3.0 * x + 12.0) * x - 20.0) * x + 32.0 / 3.0) / 6.0
    } else {
        0.0
    }
}

fn film_curves(stock: &Curve) -> (Curve, Curve) {
    let mut minima = [f64::INFINITY; 3];
    for row in stock {
        for c in 0..3 {
            minima[c] = minima[c].min(row[c + 1]);
        }
    }
    let nominal =
        stock.map(|[exposure, c, m, y]| [exposure, c - minima[0], m - minima[1], y - minima[2]]);
    let mut before = nominal;
    for c in 0..3 {
        let shifted = nominal.map(|[x, cyan, magenta, yellow]| {
            [
                x - inhibitor([cyan, magenta, yellow], c),
                [cyan, magenta, yellow][c],
            ]
        });
        for row in &mut before {
            row[c + 1] = interpolate_at(&shifted, row[0], 0, 1);
        }
    }
    (nominal, before)
}

fn inhibitor(density: Channels, receiver: usize) -> f64 {
    density[0] * COUPLERS[0][receiver]
        + density[1] * COUPLERS[1][receiver]
        + density[2] * COUPLERS[2][receiver]
}

fn interpolate(curve: &Curve, exposure: Channels) -> Channels {
    array::from_fn(|c| interpolate_at(curve, exposure[c], 0, c + 1))
}

fn interpolate_at<const C: usize>(rows: &[[f64; C]], x: f64, axis: usize, channel: usize) -> f64 {
    let index = rows.partition_point(|row| row[axis] <= x);
    if index == 0 {
        return rows[0][channel];
    }
    if index == rows.len() {
        return rows[index - 1][channel];
    }
    let lo = rows[index - 1];
    let hi = rows[index];
    lo[channel] + (hi[channel] - lo[channel]) * ((x - lo[axis]) / (hi[axis] - lo[axis]))
}

impl SpectralBand {
    fn new([cyan, magenta, yellow, base]: [f64; 4], response: Channels, light: f64) -> Self {
        // The unexposed base density is constant and can be folded into the
        // integration weights once when settings change.
        let incident = light * (-base * LN_10).exp();
        Self {
            dyes: [cyan, magenta, yellow],
            weights: response.map(|weight| incident * weight),
        }
    }

    fn has_finite_weights(&self) -> bool {
        self.weights.into_iter().all(f64::is_finite)
    }
}

fn integrate(bands: &[SpectralBand], density: Channels) -> Channels {
    let mut sum = [0.0; 3];
    for band in bands {
        let transmitted = (-LN_10 * dot(band.dyes, density)).exp();
        for (total, weight) in sum.iter_mut().zip(band.weights) {
            *total += weight * transmitted;
        }
    }
    sum
}

fn log_exposure(raw: f64) -> f64 {
    (raw.max(0.0) + EXPOSURE_FLOOR).log10()
}

fn dot([a, b, c]: Channels, [x, y, z]: Channels) -> f64 {
    a * x + b * y + c * z
}

fn matrix_vector(matrix: &Matrix, values: Channels) -> Channels {
    matrix.map(|row| dot(row, values))
}

fn read_f32(table: &[u8], index: usize) -> f64 {
    let start = index * size_of::<f32>();
    f32::from_le_bytes(table[start..start + size_of::<f32>()].try_into().unwrap()) as f64
}

fn encode_scan(linear: Channels) -> Channels {
    // The reference encodes through its published sRGB matrices, whose rounded
    // coefficients compose to a near-identity matrix.
    matrix_vector(&SRGB_ENCODING_MATRIX, linear).map(encode_srgb)
}

pub(crate) fn encode_srgb(linear: f64) -> f64 {
    if linear <= 0.003_130_8 {
        12.92 * linear
    } else {
        1.055 * linear.powf(1.0 / 2.4) - 0.055
    }
}
