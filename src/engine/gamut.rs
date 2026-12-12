use std::f64::consts::{PI, TAU};

use super::{Channels, Matrix, OutputCalibration, OutputColorSpace, matrix_vector, read_f32};

const CAM16: Matrix = [
    [0.401_288, 0.650_173, -0.051_461],
    [-0.250_268, 1.204_414, 0.045_854],
    [-0.002_079, 0.048_952, 0.953_127],
];
const CAM16_INVERSE: Matrix = [
    [
        1.862_067_855_087_233,
        -1.011_254_630_531_685,
        0.149_186_775_444_451_8,
    ],
    [
        0.387_526_543_236_137_2,
        0.621_447_441_931_475_3,
        -0.008_973_985_167_612_52,
    ],
    [
        -0.015_841_498_849_333_86,
        -0.034_122_938_028_515_57,
        1.049_964_436_877_85,
    ],
];

const LIGHTNESS_SAMPLES: usize = 64;
const HUE_SAMPLES: usize = 720;
pub(super) type BoundaryTable = [u8; LIGHTNESS_SAMPLES * HUE_SAMPLES * size_of::<f32>()];

/// CAM16-UCS under the reference's fixed viewing conditions.
/// Signed powers retain the scan's behavior on below-black values.
pub(super) struct ScanGamut {
    calibration: &'static OutputCalibration,
    cone_scale: Channels,
    inverse_cone_scale: Channels,
    induction: f64,
    lightness_exponent: f64,
    chroma_factor: f64,
    white_response: f64,
    eccentricity_scale: f64,
    eccentricity_direction: [f64; 2],
}

struct Hue {
    radians: f64,
    cos: f64,
    sin: f64,
    eccentricity: f64,
}

impl ScanGamut {
    pub(super) fn new(color_space: OutputColorSpace) -> Self {
        let calibration = color_space.calibration();
        let adapting_luminance: f64 = 64.0;
        let background: f64 = 0.2;
        let k = (5.0 * adapting_luminance + 1.0).recip();
        let k4 = k.powi(4);
        let luminance_adaptation = 0.2 * k4 * (5.0 * adapting_luminance)
            + 0.1 * (1.0 - k4).powi(2) * (5.0 * adapting_luminance).cbrt();
        let degree = 1.0 - ((-adapting_luminance - 42.0) / 92.0).exp() / 3.6;
        let adaptation =
            matrix_vector(&CAM16, calibration.white_xyz).map(|cone| degree / cone + 1.0 - degree);
        let cone_scale = adaptation.map(|factor| luminance_adaptation * factor);
        let induction = 0.725 / background.powf(0.2);
        let (sin, cos) = 2.0_f64.sin_cos();
        let mut view = Self {
            calibration,
            cone_scale,
            inverse_cone_scale: cone_scale.map(f64::recip),
            induction,
            lightness_exponent: 0.69 * (1.48 + background.sqrt()),
            chroma_factor: (1.64 - 0.29_f64.powf(background)).powf(0.73)
                * luminance_adaptation.powf(0.25),
            white_response: 0.0,
            eccentricity_scale: (50_000.0 / 13.0) * induction,
            eccentricity_direction: [cos, -sin],
        };
        view.white_response = view.achromatic(view.cone_responses(calibration.white_xyz));
        view
    }

    #[inline]
    pub(super) fn compress(&self, rgb: Channels) -> Channels {
        let xyz = matrix_vector(&self.calibration.rgb_to_xyz, rgb);
        let (j, chroma, hue) = self.to_ucs(self.cone_responses(xyz));
        // The diffuse white J' is 100 under these viewing conditions.
        let lightness = 100.0 * reinhard(j / 100.0, 0.7, 1.0, 2.2);
        let chroma = if chroma.is_finite() {
            let boundary = chroma_boundary(
                self.calibration.boundary,
                lightness,
                hue.radians,
                [1.0, 110.0],
            );
            boundary * reinhard(chroma / boundary, 0.0, 1.0, 6.0)
        } else {
            chroma
        };
        let xyz = self.ucs_to_xyz(lightness, chroma, hue);
        matrix_vector(&self.calibration.xyz_to_rgb, xyz)
    }

    fn cone_responses(&self, xyz: Channels) -> Channels {
        let cones = matrix_vector(&CAM16, xyz);
        std::array::from_fn(|c| {
            let cone = cones[c] * self.cone_scale[c];
            let response = cone.abs().powf(0.42);
            400.0 * response.copysign(cone) / (27.13 + response) + 0.1
        })
    }

    fn achromatic(&self, [r, g, b]: Channels) -> f64 {
        (2.0 * r + g + b / 20.0 - 0.305) * self.induction
    }

    fn to_ucs(&self, [r, g, b]: Channels) -> (f64, f64, Hue) {
        let lightness = 100.0
            * signed_power(
                sdiv(self.achromatic([r, g, b]), self.white_response),
                self.lightness_exponent,
            );
        let a = r - 12.0 * g / 11.0 + b / 11.0;
        let b_opponent = (r + g - 2.0 * b) / 9.0;
        let radians = b_opponent.atan2(a);
        // The compressed cone responses bound the opponent coordinates to
        // small values. Their norm also gives the direction for the inverse.
        let radius = (a * a + b_opponent * b_opponent).sqrt();
        let [cos, sin] = if radius == 0.0 {
            let (sin, cos) = radians.sin_cos();
            [cos, sin]
        } else {
            [a / radius, b_opponent / radius]
        };
        // cos(h + 2) from the opponent direction and the fixed phase shift.
        let mut hue = Hue {
            radians,
            cos,
            sin,
            eccentricity: self.eccentricity(cos, sin),
        };
        let t = sdiv(hue.eccentricity * radius, r + g + 1.05 * b);
        let j_root = (lightness.abs() / 100.0).sqrt().copysign(lightness);
        let colourfulness = signed_power(t, 0.9) * j_root * self.chroma_factor;
        let mp = (0.0228 * colourfulness).ln_1p() / 0.0228;
        // A negative M' reverses the UCS opponent vector. Both the boundary
        // lookup and the inverse CAM16 conversion use the new direction.
        if mp < 0.0 && mp.is_finite() {
            hue = Hue {
                radians: if radians > 0.0 {
                    radians - PI
                } else {
                    radians + PI
                },
                cos: -cos,
                sin: -sin,
                eccentricity: self.eccentricity(-cos, -sin),
            };
        }
        (1.7 * lightness / (1.0 + 0.007 * lightness), mp.abs(), hue)
    }

    fn eccentricity(&self, cos: f64, sin: f64) -> f64 {
        let [cos_2, neg_sin_2] = self.eccentricity_direction;
        self.eccentricity_scale * (0.25 * (cos * cos_2 + sin * neg_sin_2) + 0.95)
    }

    fn ucs_to_xyz(&self, lightness: f64, chroma: f64, hue: Hue) -> Channels {
        let j = lightness / (1.7 - 0.007 * lightness);
        let achromatic =
            self.white_response * signed_power(j / 100.0, self.lightness_exponent.recip());
        let p2 = achromatic / self.induction + 0.305;
        let [a, b] = self.inverse_opponents(chroma, hue, j, p2);
        let compressed = [
            (460.0 * p2 + 451.0 * a + 288.0 * b) / 1403.0,
            (460.0 * p2 - 891.0 * a - 261.0 * b) / 1403.0,
            (460.0 * p2 - 220.0 * a - 6300.0 * b) / 1403.0,
        ];
        let cones = std::array::from_fn(|c| {
            let value = compressed[c] - 0.1;
            let inverse = 27.13 * value.abs() / (400.0 - value.abs());
            // The inverse ratio itself can be negative beyond a magnitude of 400.
            signed_power(inverse, 1.0 / 0.42) * 1.0_f64.copysign(value) * self.inverse_cone_scale[c]
        });
        matrix_vector(&CAM16_INVERSE, cones)
    }

    fn inverse_opponents(&self, chroma: f64, hue: Hue, j: f64, p2: f64) -> [f64; 2] {
        // An undefined UCS hue leaves both CAM16 opponent coordinates zero.
        if !chroma.is_finite() || !hue.cos.is_finite() || !hue.sin.is_finite() {
            return [0.0; 2];
        }
        let m = (0.0228 * chroma).exp_m1() / 0.0228;
        let t = signed_power(
            m / ((j.max(f64::EPSILON) / 100.0).sqrt() * self.chroma_factor),
            1.0 / 0.9,
        );
        if t == 0.0 || !t.is_finite() {
            return [0.0; 2];
        }
        // Solve for the CAM16 opponent radius along the hue.
        let radius = sdiv(
            23.0 * p2 * t,
            23.0 * hue.eccentricity + t * (11.0 * hue.cos + 108.0 * hue.sin),
        );
        [radius * hue.cos, radius * hue.sin]
    }
}

fn sdiv(a: f64, b: f64) -> f64 {
    let quotient = a / b;
    if quotient.is_finite() { quotient } else { 0.0 }
}

pub(super) fn signed_power(x: f64, power: f64) -> f64 {
    x.abs().powf(power).copysign(x)
}

fn reinhard(distance: f64, threshold: f64, limit: f64, power: f64) -> f64 {
    if distance <= threshold {
        return distance;
    }
    let range = limit - threshold;
    let x = (distance - threshold) / range;
    threshold + range * x / (1.0 + x.powf(power)).powf(power.recip())
}

fn chroma_boundary(table: &BoundaryTable, lightness: f64, hue: f64, [min, max]: [f64; 2]) -> f64 {
    if !lightness.is_finite() || !hue.is_finite() {
        return 1e-9;
    }
    let l_index = (lightness.clamp(min, max) - min) * (LIGHTNESS_SAMPLES - 1) as f64 / (max - min);
    let l = (l_index as usize).min(LIGHTNESS_SAMPLES - 2);
    let l_fraction = l_index - l as f64;

    let h_index = (hue + PI) * HUE_SAMPLES as f64 / TAU;
    let (h, h_fraction) = if (0.0..HUE_SAMPLES as f64).contains(&h_index) {
        let h = h_index as usize;
        (h, h_index - h as f64)
    } else {
        // Wrap only the integer part so an index just below zero keeps its fraction.
        let floor = h_index.floor();
        (
            floor.rem_euclid(HUE_SAMPLES as f64) as usize,
            h_index - floor,
        )
    };
    let h_next = (h + 1) % HUE_SAMPLES;

    let sample = |l, h| read_f32(table, l * HUE_SAMPLES + h);
    let lower = lerp(sample(l, h), sample(l, h_next), h_fraction);
    let upper = lerp(sample(l + 1, h), sample(l + 1, h_next), h_fraction);
    lerp(lower, upper, l_fraction).max(1e-9)
}

fn lerp(lo: f64, hi: f64, fraction: f64) -> f64 {
    lo + (hi - lo) * fraction
}

/// Output mapping used to create the stored Python print snapshots at ac16d86.
#[cfg(test)]
pub(super) fn historical_baseline(rgb: Channels) -> Channels {
    use super::calibration::{
        OKLAB_LAB_TO_LMS, OKLAB_LMS_TO_LAB, OKLAB_LMS_TO_XYZ, SRGB_TO_XYZ, XYZ_TO_OKLAB_LMS,
        XYZ_TO_SRGB,
    };

    const BOUNDARY: &BoundaryTable = include_bytes!("srgb_oklch_baseline_boundary.f32le");

    let xyz = matrix_vector(&SRGB_TO_XYZ, rgb);
    let lms = matrix_vector(&XYZ_TO_OKLAB_LMS, xyz).map(f64::cbrt);
    let [lightness, a, b] = matrix_vector(&OKLAB_LMS_TO_LAB, lms);
    let lightness = reinhard(lightness, 0.7, 1.0, 2.2);
    let lightness = 1.0 - reinhard(1.0 - lightness, 0.7, 1.0, 2.2);
    let chroma = a.hypot(b);
    let hue = b.atan2(a);
    let boundary = chroma_boundary(BOUNDARY, lightness, hue, [0.02, 1.0]);
    let chroma = boundary * reinhard(chroma / boundary, 0.0, 1.0, 6.0);
    let lms = matrix_vector(
        &OKLAB_LAB_TO_LMS,
        [lightness, chroma * hue.cos(), chroma * hue.sin()],
    );
    let xyz = matrix_vector(&OKLAB_LMS_TO_XYZ, lms.map(|value| value.powi(3)));
    matrix_vector(&XYZ_TO_SRGB, xyz)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cam16ucs_matches_colour_science_for_extended_rgb() {
        // Linear output from colour-science 0.4.7 via spektrafilm's CAM16-UCS
        // compressor with chroma knee (0, 1, 6) and lightness knee (0.7, 1, 2.2).
        let fixture = include_str!("reference_cam16ucs_edges.csv");
        let gamuts = OutputColorSpace::ALL.map(ScanGamut::new);
        let mut counts = [0; OutputColorSpace::ALL.len()];
        for row in fixture.lines().skip(1) {
            let mut columns = row.split(',');
            let space = columns.next().unwrap();
            let index = OutputColorSpace::ALL
                .iter()
                .position(|color_space| color_space.id() == space)
                .unwrap();
            let mut rgb =
                || std::array::from_fn(|_| columns.next().unwrap().parse::<f64>().unwrap());
            let input = rgb();
            let expected: Channels = rgb();
            assert!(columns.next().is_none(), "{row}");
            let actual = gamuts[index].compress(input);
            for (actual, expected) in actual.into_iter().zip(expected) {
                assert!(
                    (actual - expected).abs() <= 1e-10 + 1e-9 * expected.abs(),
                    "{space} {input:?}: expected {expected:e}, got {actual:e}",
                );
            }
            counts[index] += 1;
        }
        assert_eq!(counts, [27; OutputColorSpace::ALL.len()]);
    }

    #[test]
    fn cam16_forward_uses_safe_division_at_zero_denominator() {
        let gamut = ScanGamut::new(OutputColorSpace::Srgb);
        let g = -1.0_f64;
        // Equal and opposite responses give an exact zero denominator with
        // a nonzero opponent radius. Adjacent values must still divide.
        let (lightness, chroma, _) = gamut.to_ucs([1.0, g, 0.0]);
        assert!(lightness > 0.0);
        assert_eq!(chroma, 0.0);
        let (_, chroma, _) = gamut.to_ucs([1.0, g.next_up(), 0.0]);
        assert!(chroma.is_finite() && chroma > 0.0);
        let (_, chroma, _) = gamut.to_ucs([1.0, g.next_down(), 0.0]);
        assert!(!chroma.is_finite());
        assert_eq!(sdiv(0.0, 0.0), 0.0);
        assert_eq!(sdiv(f64::MAX, f64::MIN_POSITIVE), 0.0);
    }

    #[test]
    fn cam16_negative_mp_flips_the_polar_hue_and_inverse_eccentricity() {
        let gamut = ScanGamut::new(OutputColorSpace::Srgb);
        let [r, g, b] = [0.06, 0.061, 0.065];
        let (lightness, chroma, hue) = gamut.to_ucs([r, g, b]);
        let a = r - 12.0 * g / 11.0 + b / 11.0;
        let opponent_b = (r + g - 2.0 * b) / 9.0;
        let original_hue = opponent_b.atan2(a);
        assert!(lightness < 0.0 && chroma.is_finite() && chroma > 0.0);
        assert_eq!(hue.radians, original_hue + PI);
        assert!((hue.cos + original_hue.cos()).abs() < 1e-15);
        assert!((hue.sin + original_hue.sin()).abs() < 1e-15);
        let expected = gamut.eccentricity_scale * (0.25 * (hue.radians + 2.0).cos() + 0.95);
        assert!((hue.eccentricity - expected).abs() < 1e-12);
    }

    #[test]
    fn cam16_undefined_chroma_preserves_compressed_lightness() {
        for space in OutputColorSpace::ALL {
            let gamut = ScanGamut::new(space);
            let rgb = [-0.05, 0.01, 0.03];
            let xyz = matrix_vector(&gamut.calibration.rgb_to_xyz, rgb);
            let (lightness, chroma, hue) = gamut.to_ucs(gamut.cone_responses(xyz));
            assert!(lightness < 0.0 && !chroma.is_finite(), "{space:?}");
            let lightness = 100.0 * reinhard(lightness / 100.0, 0.7, 1.0, 2.2);
            let expected = gamut.ucs_to_xyz(lightness, 0.0, hue);
            assert!(
                expected
                    .iter()
                    .all(|value| value.is_finite() && *value < 0.0)
            );
            assert_eq!(
                gamut.compress(rgb),
                matrix_vector(&gamut.calibration.xyz_to_rgb, expected),
                "{space:?}",
            );
        }
    }

    #[test]
    fn cam16_inverse_opponents_fall_back_at_invalid_hue_and_divisor() {
        let mut gamut = ScanGamut::new(OutputColorSpace::Srgb);
        let chroma = 1.0_f64;
        // At J = 100, this chosen factor makes t = 1 so the fused radius
        // denominator is exactly 23 * (11 / 23) - 11 = 0.
        gamut.chroma_factor = (0.0228 * chroma).exp_m1() / 0.0228;
        let hue = || Hue {
            radians: PI,
            cos: -1.0,
            sin: 0.0,
            eccentricity: 11.0 / 23.0,
        };
        let inverse = |chroma, hue| gamut.inverse_opponents(chroma, hue, 100.0, 1.0);
        for chroma in [0.0, chroma, f64::NAN, f64::INFINITY, f64::MAX] {
            assert_eq!(inverse(chroma, hue()), [0.0; 2]);
        }
        assert_eq!(
            inverse(
                chroma,
                Hue {
                    sin: f64::NAN,
                    ..hue()
                }
            ),
            [0.0; 2],
        );
        assert_eq!(
            inverse(
                chroma,
                Hue {
                    cos: f64::INFINITY,
                    ..hue()
                }
            ),
            [0.0; 2],
        );
    }

    #[test]
    fn cam16_chroma_boundary_wraps_and_interpolates_hue() {
        let mut table = [0; size_of::<BoundaryTable>()];
        for (h, sample) in [(0, 1.0_f32), (HUE_SAMPLES / 2, 2.0), (HUE_SAMPLES - 1, 4.0)] {
            let start = h * size_of::<f32>();
            table[start..start + size_of::<f32>()].copy_from_slice(&sample.to_le_bytes());
        }
        let lookup = |lightness, hue| chroma_boundary(&table, lightness, hue, [1.0, 110.0]);
        for hue in [-PI, PI] {
            assert_eq!(lookup(1.0, hue), 1.0);
        }
        for hue in [-0.0, 0.0] {
            assert_eq!(lookup(1.0, hue), 2.0);
        }
        let below_seam = (-PI).next_down();
        let fraction = 1.0 + (below_seam + PI) * HUE_SAMPLES as f64 / TAU;
        assert_eq!(lookup(1.0, below_seam), lerp(4.0, 1.0, fraction));
        assert!(lookup(1.0, below_seam) > 1.0);
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(lookup(invalid, 0.0), 1e-9);
            assert_eq!(lookup(1.0, invalid), 1e-9);
        }
    }

    #[test]
    fn cam16ucs_extended_rgb_sweep_is_finite() {
        let gamuts = OutputColorSpace::ALL.map(ScanGamut::new);
        let mut state = 73669_u64;
        let mut unit = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 11) as f64 / (1_u64 << 53) as f64
        };
        for sample in 0..4500 {
            let rgb = match sample {
                0..3000 => std::array::from_fn(|_| 2.2 * unit() - 0.2),
                3000..4000 => {
                    let weights: Channels = std::array::from_fn(|_| unit().powi(12));
                    let scale = (0.7 + 3.3 * unit()) / weights.iter().sum::<f64>();
                    let offset = 0.25 * unit();
                    weights.map(|weight| weight * scale - offset)
                }
                4000..4250 => std::array::from_fn(|_| 8.0 * unit() - 4.0),
                _ => {
                    let scale = 10.0_f64.powf(12.0 * unit());
                    std::array::from_fn(|_| (2.0 * unit() - 1.0) * scale)
                }
            };
            for (space, gamut) in OutputColorSpace::ALL.iter().zip(&gamuts) {
                let actual = gamut.compress(rgb);
                assert!(
                    actual.iter().all(|value| value.is_finite()),
                    "{space:?} {rgb:?} produced {actual:?}",
                );
            }
        }
    }
}
