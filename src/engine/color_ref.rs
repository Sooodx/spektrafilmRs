use super::{
    Channels, FilmCalibration, OutputColorSpace, OutputStage, ScannerSettings, interpolate,
    interpolate_at, matrix_vector, scan_xyz,
};
use std::array;

const MIDGRAY: f64 = 0.184;

#[derive(Clone, Copy)]
pub(super) struct Correction {
    slope: f64,
    offset: f64,
}

impl Correction {
    pub(super) fn apply(self, xyz: Channels) -> Channels {
        let y = xyz[1];
        let corrected = (self.slope * y + self.offset).clamp(0.0, 1.0);
        let scale = corrected / (y + 1e-10);
        xyz.map(|v| v * scale)
    }
}

pub(super) fn calculate(
    settings: ScannerSettings,
    film: &FilmCalibration,
    output: &OutputStage,
) -> Result<(Correction, f64), String> {
    // The reference uses stock densities before the minima subtraction and DIR development.
    let film_maxima = array::from_fn(|c| {
        film.curve
            .iter()
            .map(|row| row[c + 1])
            .fold(f64::NEG_INFINITY, f64::max)
    });
    let (correction, exposure_scale) = match output {
        OutputStage::Print { printer, scanner } => {
            let paper = printer.paper;
            let curve = array::from_fn::<_, 256, _>(|i| {
                let [c, m, y] = paper.raw_curve[i];
                [paper.curve[i][0], c, m, y]
            });
            let black = interpolate(&curve, printer.enlarger_log_raw([-0.03; 3]));
            let white = interpolate(&curve, printer.enlarger_log_raw(film_maxima));
            let (correction, midgray) =
                fit(settings, scan_xyz(scanner, black), scan_xyz(scanner, white))?;
            let scale = exposure_correction(&curve, paper.base_density_mean, midgray, 1.0);
            (correction, scale)
        }
        OutputStage::DirectScan { scanner } => {
            let (correction, midgray) = fit(
                settings,
                scan_xyz(scanner, film_maxima),
                scan_xyz(scanner, [0.0; 3]),
            )?;
            let scale = exposure_correction(film.curve, film.base_density_mean, midgray, -1.0);
            (correction, scale.recip())
        }
    };
    if !exposure_scale.is_finite() || exposure_scale <= 0.0 {
        return Err("扫描黑白校正的曝光系数必须是有限正数".into());
    }
    Ok((correction, exposure_scale))
}

fn fit(
    settings: ScannerSettings,
    black_xyz: Channels,
    white_xyz: Channels,
) -> Result<(Correction, f64), String> {
    let y_black = black_xyz[1];
    let y_white = white_xyz[1];
    let black = if settings.black_correction {
        decode_srgb(settings.black_level)
    } else {
        y_black
    };
    let white = if settings.white_correction {
        decode_srgb(settings.white_level)
    } else {
        y_white
    };
    let slope = (white - black) / (y_white - y_black + 1e-10);
    // Lowering the black point can legitimately produce a negative offset.
    let offset = black - slope * y_black;
    let midgray = (MIDGRAY - offset) / slope;
    if !slope.is_finite()
        || slope <= 0.0
        || !offset.is_finite()
        || !midgray.is_finite()
        || midgray <= 0.0
    {
        return Err("扫描黑白校正的斜率和中灰参考必须是有限正数，偏移量必须有限".into());
    }
    Ok((Correction { slope, offset }, midgray))
}

fn exposure_correction(
    curve: &[[f64; 4]; 256],
    base_density_mean: f64,
    midgray: f64,
    direction: f64,
) -> f64 {
    let average = curve.map(|[exposure, c, m, y]| [direction * ((c + m + y) / 3.0), exposure]);
    let exposure_at = |luminance: f64| {
        let density = direction * (-luminance.log10() - base_density_mean);
        direction * interpolate_at(&average, density, 0, 1)
    };
    10.0_f64.powf(exposure_at(midgray) - exposure_at(MIDGRAY))
}

fn decode_srgb(value: f64) -> f64 {
    let linear = if value <= 0.04045 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    };
    // colour.RGB_to_RGB also applies the rounded sRGB matrix round trip.
    let matrix = &OutputColorSpace::Srgb.calibration().encoding_matrix;
    matrix_vector(matrix, [linear; 3]).iter().sum::<f64>() / 3.0
}
