use super::{calibration::SRGB_TO_XYZ, dot};
use std::f64::consts::{PI, SQRT_2};

const MID_GRAY: f64 = 0.184;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MeteringMethod {
    #[default]
    CenterWeighted,
    Average,
    Median,
    Partial,
    Matrix,
    MultiZone,
    HighlightWeighted,
}

impl MeteringMethod {
    pub const ALL: [Self; 7] = [
        Self::CenterWeighted,
        Self::Average,
        Self::Median,
        Self::Partial,
        Self::Matrix,
        Self::MultiZone,
        Self::HighlightWeighted,
    ];

    pub const fn id(self) -> &'static str {
        match self {
            Self::CenterWeighted => "center-weighted",
            Self::Average => "average",
            Self::Median => "median",
            Self::Partial => "partial",
            Self::Matrix => "matrix",
            Self::MultiZone => "multi-zone",
            Self::HighlightWeighted => "highlight-weighted",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::CenterWeighted => "中心加权",
            Self::Average => "全图平均",
            Self::Median => "中位数",
            Self::Partial => "局部 15%",
            Self::Matrix => "矩阵 5×5",
            Self::MultiZone => "多区测光",
            Self::HighlightWeighted => "高光加权",
        }
    }
}

fn linear_srgb_luminance(rgb: [f64; 3]) -> f64 {
    dot(SRGB_TO_XYZ[1], rgb)
}

/// Measures exposure compensation from row-major linear sRGB samples.
pub fn measure_auto_exposure_ev(
    linear_srgb: &[[f64; 3]],
    width: usize,
    height: usize,
    method: MeteringMethod,
) -> f64 {
    if linear_srgb.is_empty() || width.checked_mul(height) != Some(linear_srgb.len()) {
        return 0.0;
    }
    let mut luminance: Vec<_> = linear_srgb
        .iter()
        .copied()
        .map(linear_srgb_luminance)
        .collect();
    // Keep the reference gray exactly neutral even after summing a large frame.
    if luminance.iter().all(|&value| value == MID_GRAY) {
        return 0.0;
    }
    let measured = match method {
        MeteringMethod::CenterWeighted => center_weighted(&luminance, width, height),
        MeteringMethod::Average => mean(&luminance),
        MeteringMethod::Median => median(&mut luminance),
        MeteringMethod::Partial => partial(&luminance, width, height),
        MeteringMethod::Matrix => matrix(&luminance, width, height),
        MeteringMethod::MultiZone => multi_zone(&luminance, width, height),
        MeteringMethod::HighlightWeighted => highlight_weighted(&luminance),
    };
    let exposure = measured / MID_GRAY;
    if !exposure.is_finite() || exposure <= 0.0 {
        return 0.0;
    }
    let ev = -exposure.log2();
    let scale = ev.exp2();
    if ev.is_finite() && scale.is_finite() && scale > 0.0 {
        ev + 0.0
    } else {
        0.0
    }
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

fn median(values: &mut Vec<f64>) -> f64 {
    values.retain(|value| value.is_finite());
    values.sort_unstable_by(f64::total_cmp);
    let middle = values.len() / 2;
    match values.len() {
        0 => 0.0,
        n if n.is_multiple_of(2) => values[middle - 1].midpoint(values[middle]),
        _ => values[middle],
    }
}

fn normalized_offsets(width: usize, height: usize) -> impl Iterator<Item = (f64, f64)> {
    let longest = width.max(height) as f64;
    let norm_x = width as f64 / longest;
    let norm_y = height as f64 / longest;
    (0..height).flat_map(move |row| {
        let y = (row as f64 / height as f64 - 0.5) * norm_y;
        (0..width).map(move |col| {
            let x = (col as f64 / width as f64 - 0.5) * norm_x;
            (x, y)
        })
    })
}

fn radii(width: usize, height: usize) -> impl Iterator<Item = f64> {
    // Match NumPy's square-and-root rounding at the edges of the metering rings.
    normalized_offsets(width, height).map(|(x, y)| (x * x + y * y).sqrt())
}

fn weighted_sum(samples: impl Iterator<Item = (f64, f64)>) -> (f64, f64) {
    samples.fold((0.0, 0.0), |(sum, total), (value, weight)| {
        (sum + value * weight, total + weight)
    })
}

fn center_weighted(luminance: &[f64], width: usize, height: usize) -> f64 {
    let sigma = 0.2;
    let weights = normalized_offsets(width, height)
        .map(|(x, y)| (-(x * x + y * y) / (2.0 * (sigma * sigma))).exp());
    let (sum, total) = weighted_sum(luminance.iter().copied().zip(weights));
    sum / total
}

fn partial(luminance: &[f64], width: usize, height: usize) -> f64 {
    let (sum, count) = luminance
        .iter()
        .zip(radii(width, height))
        .filter(|&(_, radius)| radius < 0.15)
        .fold((0.0, 0_usize), |(sum, count), (value, _)| {
            (sum + value, count + 1)
        });
    if count > 0 {
        sum / count as f64
    } else {
        mean(luminance)
    }
}

fn matrix(luminance: &[f64], width: usize, height: usize) -> f64 {
    const SIDE: usize = 5;
    let (cell_w, cell_h) = (width / SIDE, height / SIDE);
    if cell_w == 0 || cell_h == 0 {
        return mean(luminance);
    }
    let mut sum = 0.0;
    let mut total = 0.0;
    for row in 0..SIDE {
        let dy = (row as f64 - 2.0) / 2.0;
        let rows = &luminance[row * cell_h * width..(row + 1) * cell_h * width];
        for col in 0..SIDE {
            let dx = (col as f64 - 2.0) / 2.0;
            let distance = dx.hypot(dy) / SQRT_2;
            let weight = 0.5 * (1.0 + (PI * distance).cos());
            let left = col * cell_w;
            let cell_sum = rows
                .chunks_exact(width)
                .flat_map(|row| &row[left..left + cell_w])
                .sum::<f64>();
            sum += (cell_sum / (cell_w * cell_h) as f64) * weight;
            total += weight;
        }
    }
    sum / total
}

fn multi_zone(luminance: &[f64], width: usize, height: usize) -> f64 {
    let rings = [(0.00..0.05, 0.50), (0.05..0.25, 0.30), (0.25..0.50, 0.20)];
    let mut sums = [0.0; 3];
    let mut counts = [0_usize; 3];
    for (&value, radius) in luminance.iter().zip(radii(width, height)) {
        if let Some(index) = rings.iter().position(|(range, _)| range.contains(&radius)) {
            sums[index] += value;
            counts[index] += 1;
        }
    }
    let mut sum = 0.0;
    let mut total = 0.0;
    for ((_, weight), (sum_y, count)) in rings.into_iter().zip(sums.into_iter().zip(counts)) {
        if count > 0 {
            sum += weight * (sum_y / count as f64);
            total += weight;
        }
    }
    if total > 0.0 {
        sum / total
    } else {
        mean(luminance)
    }
}

fn highlight_weighted(luminance: &[f64]) -> f64 {
    let (sum, total) = weighted_sum(luminance.iter().map(|&value| (value, value * value)));
    if total < 1e-12 {
        mean(luminance)
    } else {
        sum / total
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type Pixel = fn(usize, usize, usize, usize) -> [f64; 3];

    fn bright_center(x: usize, y: usize, width: usize, height: usize) -> [f64; 3] {
        let dx = x.abs_diff(width / 2);
        let dy = y.abs_diff(height / 2);
        if dx * dx + dy * dy < 7 * 7 {
            [0.81, 1.23, 0.42]
        } else {
            [0.014 + ((x + 2 * y) % 11) as f64 * 0.001, 0.03, 0.02]
        }
    }

    #[test]
    fn all_methods_match_python_reference() {
        // Generated with Python spektrafilm 3bb2c2d, colour 0.4.7, and NumPy 2.5.4:
        // measure_autoexposure_ev(image, color_space='sRGB', apply_cctf_decoding=False,
        //                         method=method_id.replace('-', '_')).
        let cases = [
            (
                "mid-gray",
                12,
                8,
                (|_, _, _, _| [0.184; 3]) as Pixel,
                [
                    -0.0,
                    1.6017132519074588e-16,
                    -0.0,
                    -0.0,
                    -3.203426503814917e-16,
                    -0.0,
                    1.6017132519074588e-16,
                ],
            ),
            (
                "dark",
                19,
                13,
                |x, y, _, _| [0.015, 0.008 + ((x + y) % 5) as f64 * 0.002, 0.021],
                [
                    3.791506087910038,
                    3.7909246836311508,
                    3.791553311918541,
                    3.7220721597677047,
                    3.7932496371568263,
                    3.8732393615801146,
                    3.727461310182396,
                ],
            ),
            (
                "bright-center landscape",
                43,
                31,
                bright_center,
                [
                    -0.8632464644951462,
                    0.3766089281875321,
                    2.760575391176437,
                    -2.544822753180181,
                    -0.9736749055458596,
                    -1.8657493258697668,
                    -2.549099588346978,
                ],
            ),
            (
                "bright-center portrait",
                31,
                43,
                bright_center,
                [
                    -0.8633670169142307,
                    0.3764839217667737,
                    2.760575391176437,
                    -2.5448365754535685,
                    -0.9737841379076646,
                    -1.8657599793621231,
                    -2.549092439048932,
                ],
            ),
            (
                "HDR highlights",
                23,
                19,
                |x, y, w, h| {
                    let value = if (x, y) == (1, 1) || (x, y) == (w - 5, h - 3) {
                        4.0
                    } else {
                        0.02
                    };
                    [value; 3]
                },
                [
                    2.89650625766292,
                    2.267490943308835,
                    3.2016338611696504,
                    3.2016338611696504,
                    3.20163386116965,
                    2.999049920913383,
                    -4.4344381477135,
                ],
            ),
            (
                "extended RGB",
                12,
                10,
                |x, y, _, _| {
                    [
                        [-0.25, 0.12, 1.7],
                        [1.8, -0.14, 0.20],
                        [0.04, 0.08, -0.55],
                        [-0.3, -0.15, -0.10],
                        [0.10, 0.85, -0.20],
                        [2.4, 0.62, 4.0],
                        [0.0, 0.14, -0.20],
                    ][(x + 2 * y) % 7]
                },
                [
                    -0.7975793559798919,
                    -0.8113152498940224,
                    0.2435892958647259,
                    -0.5121474767593995,
                    -0.7975807096250771,
                    -0.0241713705722057,
                    -2.504795473933775,
                ],
            ),
            (
                "highlight at the outer ring boundary",
                34,
                28,
                |x, y, _, _| [if (x, y) == (2, 6) { 4.0 } else { 0.02 }; 3],
                [
                    3.156549969484388,
                    2.9277795063453635,
                    3.2016338611696504,
                    3.201633861169651,
                    3.0744352694552712,
                    3.108524456778169,
                    -4.4084951367010605,
                ],
            ),
            ("black", 11, 9, |_, _, _, _| [0.0; 3], [0.0; 7]),
            (
                "highlight weight fallback",
                8,
                6,
                |x, y, _, _| [(1 + (x + 2 * y) % 8) as f64 * 1e-9; 3],
                [
                    25.284804758477446,
                    25.285205523938874,
                    25.285205523938874,
                    25.870168024660032,
                    25.149123502496188,
                    25.57770289894731,
                    25.285205523938874,
                ],
            ),
        ];
        let comparison_count = cases.len() * MeteringMethod::ALL.len();
        let mut max_error = 0.0_f64;
        for (name, width, height, pixel, expected) in cases {
            let samples: Vec<_> = (0..height)
                .flat_map(|y| (0..width).map(move |x| pixel(x, y, width, height)))
                .collect();
            let actual = MeteringMethod::ALL
                .map(|method| measure_auto_exposure_ev(&samples, width, height, method));
            for ((method, actual), expected) in
                MeteringMethod::ALL.into_iter().zip(actual).zip(expected)
            {
                let error = (actual - expected).abs();
                assert!(
                    error <= 1e-6,
                    "{name}, {}: {actual} vs {expected}",
                    method.id()
                );
                max_error = max_error.max(error);
            }
            match name {
                "mid-gray" | "black" => assert_eq!(actual.map(f64::to_bits), [0; 7]),
                "dark" => assert!(actual.into_iter().all(|ev| ev > 0.0)),
                "HDR highlights" => {
                    let [center_weighted, average, _, _, _, _, highlight_weighted] = actual;
                    assert!(highlight_weighted < center_weighted.min(average));
                }
                _ => {}
            }
        }
        println!(
            "Maximum absolute error across {comparison_count} Python reference comparisons: {max_error:e} EV"
        );
    }

    #[test]
    fn invalid_exposures_and_empty_frames_return_neutral_ev() {
        for method in MeteringMethod::ALL {
            for (samples, width, height) in [
                (&[][..], 0, 8),
                (&[][..], 8, 0),
                (&[[0.3; 3]][..], 2, 1),
                (&[[-1.0; 3]][..], 1, 1),
                (&[[f64::INFINITY; 3]][..], 1, 1),
                (&[[f64::NAN; 3]][..], 1, 1),
            ] {
                assert_eq!(
                    measure_auto_exposure_ev(samples, width, height, method).to_bits(),
                    0
                );
            }
        }
    }

    #[test]
    fn tiny_frames_and_even_median_have_defined_results() {
        let samples = [[0.04; 3], [0.12; 3]];
        let average = measure_auto_exposure_ev(&samples, 2, 1, MeteringMethod::Average);
        for method in [MeteringMethod::Matrix, MeteringMethod::Median] {
            assert_eq!(measure_auto_exposure_ev(&samples, 2, 1, method), average);
        }
        let single_pixel = [[0.12; 3]];
        let average = measure_auto_exposure_ev(&single_pixel, 1, 1, MeteringMethod::Average);
        for method in [MeteringMethod::Partial, MeteringMethod::MultiZone] {
            assert_eq!(
                measure_auto_exposure_ev(&single_pixel, 1, 1, method),
                average
            );
        }
        let samples = [[f64::NAN; 3], samples[0], samples[1], [f64::INFINITY; 3]];
        assert_eq!(
            measure_auto_exposure_ev(&samples, 4, 1, MeteringMethod::Median),
            measure_auto_exposure_ev(&samples[1..3], 2, 1, MeteringMethod::Median),
        );
    }
}
