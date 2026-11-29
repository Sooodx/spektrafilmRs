use super::RawWhiteBalance;

type Channels = [f64; 3];
type Matrix = [Channels; 3];

const DAYLIGHT_K: u16 = 6504;
const TUNGSTEN_K: u16 = 2850;

// Colour 0.4.7 ACES2065-1 matrices and CAT02-adapted AP0 (D60) to linear sRGB (D65).
const ACES_TO_XYZ: Matrix = [
    [0.9525523959, 0.0, 0.0000936786],
    [0.3439664498, 0.728166097, -0.0721325464],
    [0.0, 0.0, 1.0088251844],
];
const XYZ_TO_ACES: Matrix = [
    [1.0498110175, 0.0, -0.0000974845],
    [-0.4959030231, 1.3733130458, 0.0982400361],
    [0.0, 0.0, 0.9912520182],
];
const ACES_TO_SRGB: Matrix = [
    [2.521649429843304, -1.13688855422226, -0.384917593194445],
    [-0.275213551244026, 1.369705151026325, -0.094392450776520],
    [-0.015925010090464, -0.147806368110800, 1.163805815942431],
];
const XYZ_TO_CAT02: Matrix = [
    [0.7328, 0.4296, -0.1624],
    [-0.7036, 1.6975, 0.0061],
    [0.0030, 0.0136, 0.9834],
];
const CAT02_TO_XYZ: Matrix = [
    [1.096123820835514, -0.278869000218287, 0.182745179382773],
    [0.454369041975359, 0.473533154307412, 0.072097803717229],
    [-0.009627608738429, -0.005698031216113, 1.015325639954543],
];

#[inline]
pub(super) fn transform(matrix: Matrix, [r, g, b]: Channels) -> Channels {
    matrix.map(|row| row[0] * r + row[1] * g + row[2] * b)
}

fn temperature_xyz(kelvin: u16) -> Channels {
    let t = 1000.0 / f64::from(kelvin);
    let (x, y) = if kelvin < 4000 {
        // Kang (2002), over the supported 2500–3999 K portion of its Planckian locus.
        let x = ((-0.2661239 * t - 0.2343589) * t + 0.8776956) * t + 0.179910;
        let y = ((-0.9549476 * x - 1.37418593) * x + 2.09137015) * x - 0.16748867;
        (x, y)
    } else {
        // CIE D-series daylight locus, with its two temperature ranges.
        let x = if kelvin <= 7000 {
            ((-4.607 * t + 2.9678) * t + 0.09911) * t + 0.244063
        } else {
            ((-2.0064 * t + 1.9018) * t + 0.24748) * t + 0.23704
        };
        (x, (-3.0 * x + 2.87) * x - 0.275)
    };
    [x / y, 1.0, (1.0 - x - y) / y]
}

pub(super) fn working_transform(white_balance: RawWhiteBalance) -> Result<Matrix, String> {
    let (kelvin, tint) = match white_balance {
        RawWhiteBalance::Camera | RawWhiteBalance::Daylight => return Ok(ACES_TO_SRGB),
        RawWhiteBalance::Tungsten => (TUNGSTEN_K, 0),
        RawWhiteBalance::Custom { kelvin, tint } => {
            if !(2500..=10000).contains(&kelvin) || !(-100..=100).contains(&tint) {
                return Err("RAW 自定义白平衡需要 2500–10000 K 色温和 −100 至 100 色调".into());
            }
            (kelvin, tint)
        }
    };
    let green = 1.0 + f64::from(tint) / 1000.0;
    let source = transform(XYZ_TO_CAT02, temperature_xyz(kelvin));
    let target = transform(XYZ_TO_CAT02, temperature_xyz(DAYLIGHT_K));
    let adaptation: Channels = std::array::from_fn(|i| target[i] / source[i]);

    // Compose CAT02 adaptation in ACES, ACES green tint, then conversion to sRGB.
    let columns: [Channels; 3] = std::array::from_fn(|column| {
        let mut aces = [0.0; 3];
        aces[column] = 1.0;
        if kelvin != DAYLIGHT_K {
            let xyz = transform(ACES_TO_XYZ, aces);
            let mut cone = transform(XYZ_TO_CAT02, xyz);
            for (value, scale) in cone.iter_mut().zip(adaptation) {
                *value *= scale;
            }
            aces = transform(XYZ_TO_ACES, transform(CAT02_TO_XYZ, cone));
        }
        aces[1] *= green;
        transform(ACES_TO_SRGB, aces)
    });
    Ok(std::array::from_fn(|row| columns.map(|column| column[row])))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn white_point_and_tint_match_python_aces_reference() {
        // Reference vectors from raw_file_processor.py at 3bb2c2d and Colour 0.4.7.
        let aces = [0.24_f32, 0.52, 0.15].map(f64::from);
        let daylight = [-0.043723818, 0.632036533, 0.093889568];
        for (balance, expected) in [
            (RawWhiteBalance::Camera, daylight),
            (RawWhiteBalance::Daylight, daylight),
            (
                RawWhiteBalance::Tungsten,
                [-0.350223391, 0.727601768, 0.440839575],
            ),
            (
                RawWhiteBalance::Custom {
                    kelvin: 5200,
                    tint: -70,
                },
                [-0.053193950, 0.590517065, 0.145111465],
            ),
            (
                RawWhiteBalance::Custom {
                    kelvin: 2500,
                    tint: -100,
                },
                [-0.362395545, 0.676117965, 0.616043541],
            ),
            (
                RawWhiteBalance::Custom {
                    kelvin: 10000,
                    tint: 100,
                },
                [-0.040240096, 0.699068284, 0.039197095],
            ),
            (
                RawWhiteBalance::Custom {
                    kelvin: 6504,
                    tint: 100,
                },
                [-0.102842007, 0.703261182, 0.086203639],
            ),
        ] {
            let actual = transform(working_transform(balance).unwrap(), aces);
            for (value, target) in actual.into_iter().zip(expected) {
                // Python rounds to float32 after adaptation and tinting.
                assert!((value - target).abs() < 2e-7, "{balance:?}: {actual:?}");
            }
        }
        assert!(transform(ACES_TO_SRGB, [1.0, 0.0, 0.0])[0] > 1.0);
    }
}
