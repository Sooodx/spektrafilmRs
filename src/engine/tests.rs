use std::{
    collections::{BTreeMap, BTreeSet},
    sync::atomic::AtomicBool,
};

use super::{
    Channels, Engine, FILM_CALIBRATIONS, FILM_INFOS, FilmKind, OUTPUT_CALIBRATIONS,
    OutputColorSpace, OutputPath, OutputStage, PAPER_CALIBRATIONS, PAPER_INFOS, PreflashSettings,
    PrintCurveMorphSettings, Printer, ScannerSettings, Settings, SpatialOrigin, SpatialSettings,
    apply_unsharp_mask_cancellable, encode_scan, encode_srgb,
    gamut::{ScanGamut, historical_baseline},
    inhibitor, interpolate, log_exposure, matrix_vector, scan_xyz,
};

const REFERENCE: &str = include_str!("reference_pixels.csv");
const UNCOMPENSATED_REFERENCE: &str = include_str!("reference_pixels_no_print_compensation.csv");
const MATERIALS_REFERENCE: &str = include_str!("reference_pixels_materials.csv");
const CATALOG_REFERENCE: &str = include_str!("reference_pixels_catalog.csv");
const OUTPUT_SPACES_REFERENCE: &str = include_str!("reference_output_spaces.csv");
const BASELINES: [&str; 5] = [
    "film_raw_portra_endura_gray_ramp16",
    "negative_density_portra_endura_gray_ramp16",
    "print_rgb_portra_endura_gray_ramp16",
    "print_rgb_fuji_crystal_gray_ramp16",
    "print_rgb_portra_endura_green_patch8",
];
const ABS_TOLERANCE: f64 = 1e-6;
const REL_TOLERANCE: f64 = 1.5e-3;

#[test]
fn scanner_black_white_matches_python() {
    let mut active = None;
    let mut engines = None;
    let mut max_error = 0.0_f64;
    let fixture = include_str!("reference_scanner_bw.csv");
    for row in fixture.lines().skip(1) {
        let columns: Vec<_> = row.split(',').collect();
        let case = &columns[..12];
        let number = |i: usize| columns[i].parse::<f64>().unwrap();
        if active.as_deref() != Some(case) {
            let settings = Settings {
                film: columns[0].parse().unwrap(),
                paper: columns[1].parse().unwrap(),
                output_path: if columns[2] == "1" {
                    OutputPath::DirectScan
                } else {
                    OutputPath::Print
                },
                camera_ev: number(3),
                print_ev: number(4),
                preflash: PreflashSettings {
                    exposure: number(5),
                    yellow: number(6),
                    magenta: number(7),
                },
                scanner: ScannerSettings {
                    white_correction: columns[8] == "1",
                    black_correction: columns[9] == "1",
                    white_level: number(10),
                    black_level: number(11),
                    ..ScannerSettings::default()
                },
                ..Settings::default()
            };
            let baseline = (settings.output_path == OutputPath::DirectScan && settings.film == 0)
                .then(|| {
                    Engine::new(Settings {
                        scanner: ScannerSettings::default(),
                        ..settings
                    })
                    .unwrap()
                });
            engines = Some((Engine::new(settings).unwrap(), baseline));
            active = Some(case.to_vec());
        }
        let input = [number(13), number(14), number(15)];
        let sample = |engine: &Engine| match columns[12] {
            "film_log" => engine.film_log_exposure(input),
            "print_log" => {
                let OutputStage::Print { printer, .. } = &engine.output else {
                    panic!("Expected a printer");
                };
                printer.print_log_exposure(engine.develop_negative(input))
            }
            "linear" => engine.linear_output(engine.develop_negative(input), None),
            stage => panic!("Unknown stage {stage}"),
        };
        let (engine, baseline) = engines.as_ref().unwrap();
        let actual = sample(engine);
        if let Some(baseline) = baseline {
            assert_eq!(actual.map(f64::to_bits), sample(baseline).map(f64::to_bits));
        }
        for (i, value) in actual.into_iter().enumerate() {
            let error = (value - number(16 + i)).abs();
            assert!(error <= 1e-6, "{row}: {actual:?} error {error:.16e}");
            max_error = max_error.max(error);
        }
    }
    assert_eq!(fixture.lines().count() - 1, 512);
    println!("Scanner black/white Python max error {max_error:.16e}");
}

#[test]
fn scanner_unsharp_matches_python_in_linear_and_encoded_output_spaces() {
    const WIDTH: usize = 13;
    const HEIGHT: usize = 9;
    let fixture = include_str!("reference_unsharp.csv");
    let rows: Vec<_> = fixture.lines().skip(1).collect();
    let mut max_error = 0.0_f64;
    assert_eq!(rows.len(), 4 * WIDTH * HEIGHT);
    for case in rows.as_chunks::<{ WIDTH * HEIGHT }>().0 {
        let samples: Vec<Vec<_>> = case.iter().map(|row| row.split(',').collect()).collect();
        let [space, sigma, amount] = &samples[0][..3] else {
            unreachable!();
        };
        let space = OutputColorSpace::ALL
            .into_iter()
            .find(|color_space| color_space.id() == *space)
            .unwrap();
        let mut pixels: Vec<Channels> = samples
            .iter()
            .enumerate()
            .map(|(i, row)| {
                assert_eq!(&row[..3], &samples[0][..3]);
                assert_eq!(row[3].parse::<usize>().unwrap(), i % WIDTH);
                assert_eq!(row[4].parse::<usize>().unwrap(), i / WIDTH);
                std::array::from_fn(|c| row[5 + c].parse().unwrap())
            })
            .collect();
        apply_unsharp_mask_cancellable(
            &mut pixels,
            WIDTH,
            HEIGHT,
            sigma.parse().unwrap(),
            amount.parse().unwrap(),
            &AtomicBool::new(false),
        )
        .unwrap();
        let output = super::OutputTransform::new(space, true);
        for (linear, row) in pixels.into_iter().zip(samples) {
            for (i, value) in linear
                .into_iter()
                .chain(output.encode_rgb(linear))
                .enumerate()
            {
                let error = (value - row[8 + i].parse::<f64>().unwrap()).abs();
                assert!(error <= 1e-10, "{row:?}: {error:.16e}");
                max_error = max_error.max(error);
            }
        }
    }
    println!("Scanner unsharp Python max error {max_error:.16e}");
}

#[test]
fn dir_diffusion_matches_python_hdr_edges() {
    const WIDTH: usize = 151;
    const HEIGHT: usize = 19;
    let log_raw: Vec<_> = (0..HEIGHT)
        .flat_map(|y| {
            (0..WIDTH).map(move |x| {
                let level = if x + y / 4 < 76 { 4.0 } else { 0.02 };
                [1.0, 0.75, 0.5].map(|channel| log_exposure(level * channel))
            })
        })
        .collect();
    let mut active = None;
    let mut densities = Vec::new();
    let mut samples = 0;
    let mut cases = 0;
    let mut max_error = 0.0_f64;
    for row in include_str!("reference_dir_diffusion.csv").lines().skip(1) {
        let columns: Vec<_> = row.split(',').collect();
        let [id, pixel_um, scale, x, y, c, m, y_density] = columns[..] else {
            panic!("Invalid DIR reference row: {row}");
        };
        let case = (id, pixel_um, scale);
        if active != Some(case) {
            let engine = Engine::new(Settings {
                film: FILM_INFOS.iter().position(|film| film.id == id).unwrap(),
                spatial: SpatialSettings {
                    dir_diffusion_enabled: true,
                    dir_diffusion_scale: scale.parse().unwrap(),
                    ..SpatialSettings::default()
                },
                ..Settings::default()
            })
            .unwrap();
            densities.clone_from(&log_raw);
            engine
                .diffuse_negative_density_cancellable(
                    &mut densities,
                    WIDTH,
                    HEIGHT,
                    pixel_um.parse().unwrap(),
                    &AtomicBool::new(false),
                )
                .unwrap();
            let edge = 76 - (HEIGHT / 2) / 4 + (HEIGHT / 2) * WIDTH;
            let local = engine.negative_density(log_raw[edge]);
            assert!(
                densities[edge]
                    .into_iter()
                    .zip(local)
                    .any(|(a, b)| (a - b).abs() > 1e-4)
            );
            active = Some(case);
            cases += 1;
        }
        let index = y.parse::<usize>().unwrap() * WIDTH + x.parse::<usize>().unwrap();
        for (a, b) in densities[index].into_iter().zip([c, m, y_density]) {
            let error = (a - b.parse::<f64>().unwrap()).abs();
            assert!(error <= 1e-10, "{row}: {error:.16e}");
            max_error = max_error.max(error);
            samples += 1;
        }
    }
    assert_eq!((cases, samples), (6, 3150));
    println!("DIR diffusion Python HDR-edge max error ({samples} components): {max_error:.16e}");
}

#[test]
fn dir_diffusion_uniform_patches_match_the_python_kernel_gain() {
    const SIDE: usize = 97;
    // Python's rounded exponential fit sums to 0.9999. Verify uniform
    // midtones against the resulting constant inhibitor, including borders.
    const KERNEL_GAIN: f64 = 0.94 + 0.06 * (0.1633 + 0.6496 + 0.1870);
    let mut max_error = 0.0_f64;
    let mut max_shift = 0.0_f64;
    let mut max_clamped_shift = 0.0_f64;
    for film in [0, 4] {
        let engine = Engine::new(Settings {
            film,
            ..Settings::default()
        })
        .unwrap();
        for log in [[-12.0; 3], [-1.4, -1.1, -0.8], [-0.3, 0.0, 0.3], [12.0; 3]] {
            let silver = engine.silver_density(log);
            let local = engine.negative_density(log);
            let expected = interpolate(
                &engine.film_curve_before_couplers,
                std::array::from_fn(|c| {
                    log[c] - KERNEL_GAIN * inhibitor(&engine.film.couplers, silver, c)
                }),
            );
            for pixel_um in [25.0, 4.25] {
                let mut patch = vec![log; SIDE * SIDE];
                engine
                    .diffuse_negative_density_cancellable(
                        &mut patch,
                        SIDE,
                        SIDE,
                        pixel_um,
                        &AtomicBool::new(false),
                    )
                    .unwrap();
                for pixel in patch {
                    for c in 0..3 {
                        max_error = max_error.max((pixel[c] - expected[c]).abs());
                        let shift = (pixel[c] - local[c]).abs();
                        if log[0].abs() == 12.0 {
                            max_clamped_shift = max_clamped_shift.max(shift);
                        } else {
                            max_shift = max_shift.max(shift);
                        }
                    }
                }
            }
        }
    }
    assert!(max_error <= 1e-12, "{max_error:.16e}");
    assert!(max_clamped_shift <= 1e-12, "{max_clamped_shift:.16e}");
    println!(
        "DIR uniform density max error against kernel gain: {max_error:.16e}; diffusion on/off shift: clamped {max_clamped_shift:.16e}, midtones {max_shift:.16e}"
    );
}

fn lag_one(data: &[Channels], channel: usize, side: usize, dx: usize, dy: usize) -> f64 {
    let mut sums = [0.0; 5];
    for y in 0..side - dy {
        for x in 0..side - dx {
            let a = data[y * side + x][channel];
            let b = data[(y + dy) * side + x + dx][channel];
            for (sum, value) in sums.iter_mut().zip([a, b, a * a, b * b, a * b]) {
                *sum += value;
            }
        }
    }
    let n = ((side - dx) * (side - dy)) as f64;
    let [a, b, aa, bb, ab] = sums;
    (ab - a * b / n) / ((aa - a * a / n) * (bb - b * b / n)).sqrt()
}

pub(super) fn patch_stats(data: &[Channels], channel: usize, side: usize) -> [f64; 4] {
    let n = data.len() as f64;
    let mean = data.iter().map(|pixel| pixel[channel]).sum::<f64>() / n;
    let variance = data
        .iter()
        .map(|pixel| (pixel[channel] - mean).powi(2))
        .sum::<f64>()
        / n;
    [
        mean,
        variance.sqrt(),
        lag_one(data, channel, side, 1, 0),
        lag_one(data, channel, side, 0, 1),
    ]
}

#[test]
fn print_glare_matches_python_dark_patch_statistics() {
    let mut active = None;
    let mut patch = Vec::new();
    let mut max_error = [0.0_f64; 4];
    let mut samples = 0;
    for row in include_str!("reference_glare_stats.csv").lines().skip(1) {
        let columns: Vec<_> = row.split(',').collect();
        let [
            id,
            percent,
            roughness,
            side,
            channel,
            mean,
            std,
            rho_x,
            rho_y,
        ] = columns[..]
        else {
            panic!("Invalid glare reference row: {row}");
        };
        let side: u32 = side.parse().unwrap();
        if active != Some(id) {
            let engine = Engine::new_with_seed(
                Settings {
                    paper: PAPER_INFOS.iter().position(|paper| paper.id == id).unwrap(),
                    print_ev: 4.0,
                    spatial: SpatialSettings {
                        print_glare_enabled: true,
                        print_glare_percent: percent.parse().unwrap(),
                        print_glare_roughness: roughness.parse().unwrap(),
                        ..SpatialSettings::default()
                    },
                    ..Settings::default()
                },
                0x1234_5678_9abc_def0,
            )
            .unwrap();
            let OutputStage::Print { printer, scanner } = &engine.output else {
                unreachable!()
            };
            let negative = engine.develop_negative([0.0; 3]);
            let base = scan_xyz(
                scanner,
                printer.paper_density(printer.print_log_exposure(negative)),
            );
            assert!(base[1] < 0.02, "{base:?}");
            let glare = engine
                .print_glare_field_cancellable(
                    SpatialOrigin::default(),
                    [side; 2],
                    0..side,
                    0..side,
                    &AtomicBool::new(false),
                )
                .unwrap()
                .unwrap();
            let amount = glare.amount(0, 0);
            let expected = matrix_vector(
                &OUTPUT_CALIBRATIONS[0].viewing_xyz_to_rgb
                    [printer.paper.viewing_illuminant as usize],
                printer.paper.add_glare(base, amount),
            );
            assert_eq!(engine.scan_negative(negative, Some(amount)), expected);
            assert_ne!(
                engine.print_negative_with_glare(negative, Some(amount)),
                engine.print_negative(negative)
            );
            patch = (0..side)
                .flat_map(|y| {
                    let glare = &glare;
                    (0..side).map(move |x| {
                        let xyz = printer.paper.add_glare(base, glare.amount(x, y));
                        std::array::from_fn(|c| xyz[c] - base[c])
                    })
                })
                .collect();
            active = Some(id);
        }
        let actual = patch_stats(&patch, channel.parse().unwrap(), side as usize);
        let expected = [mean, std, rho_x, rho_y].map(|v| v.parse::<f64>().unwrap());
        let tolerance = [0.015 * expected[1], 0.02 * expected[1], 0.008, 0.008];
        for i in 0..4 {
            let error = (actual[i] - expected[i]).abs();
            assert!(
                error <= tolerance[i],
                "{row}, metric {i}: {} vs {} (error {error:.16e})",
                actual[i],
                expected[i]
            );
            max_error[i] = max_error[i].max(error);
        }
        let [mean, std, rho_x, rho_y] = actual;
        println!(
            "Glare Rust XYZ stats {id} channel {channel}: mean {mean:.16e}, std {std:.16e}, rho_x {rho_x:.16e}, rho_y {rho_y:.16e}"
        );
        samples += 1;
    }
    assert_eq!(samples, 6);
    let [mean, std, rho_x, rho_y] = max_error;
    println!(
        "Glare XYZ maximum Python differences: mean {mean:.16e}, std {std:.16e}, rho_x {rho_x:.16e}, rho_y {rho_y:.16e}"
    );
}

#[derive(Default)]
struct Errors {
    samples: usize,
    max_absolute: f64,
    max_tolerance_fraction: f64,
    worst: String,
}

fn reference_errors(
    reference: &'static str,
    default_compensation: bool,
    use_case: impl Fn(&str) -> bool,
) -> BTreeMap<(&'static str, &'static str), Errors> {
    let mut results = BTreeMap::<_, Errors>::new();
    let mut active = None;
    for row in reference.lines().skip(1) {
        let columns: Vec<_> = row.split(',').collect();
        let [
            case,
            film,
            paper,
            camera_ev,
            print_ev,
            yellow,
            magenta,
            stage,
            r,
            g,
            b,
            a0,
            a1,
            a2,
            extra @ ..,
        ] = columns.as_slice()
        else {
            panic!("Invalid reference row: {row}");
        };
        if !use_case(case) {
            continue;
        }

        let (output_path, print_exposure_compensation) = match extra {
            [] => (OutputPath::Print, default_compensation),
            ["print", compensated] => (OutputPath::Print, compensated.parse().unwrap()),
            ["direct-scan", compensated] => (OutputPath::DirectScan, compensated.parse().unwrap()),
            _ => panic!("Invalid reference row: {row}"),
        };
        let number = |value: &str| value.parse::<f64>().unwrap();
        let settings_key = (
            [*film, *paper, *camera_ev, *print_ev, *yellow, *magenta],
            output_path,
            print_exposure_compensation,
        );
        if active.as_ref().is_none_or(|(key, _)| *key != settings_key) {
            let settings = Settings {
                film: film.parse().unwrap(),
                paper: paper.parse().unwrap(),
                output_path,
                camera_ev: number(camera_ev),
                print_ev: number(print_ev),
                print_exposure_compensation,
                yellow: number(yellow),
                magenta: number(magenta),
                ..Settings::default()
            };
            active = Some((settings_key, Engine::new(settings).unwrap()));
        }
        let engine = &active.as_ref().unwrap().1;
        let input = [*r, *g, *b].map(number);
        let actual = reference_stage(engine, input, stage);
        let expected = [*a0, *a1, *a2].map(number);
        let errors = results.entry((*case, *stage)).or_default();
        errors.samples += 1;
        for (channel, (actual, expected)) in actual.into_iter().zip(expected).enumerate() {
            assert!(
                actual.is_finite() && expected.is_finite(),
                "{case}/{stage}: non-finite channel {channel} at {input:?}"
            );
            let error = (actual - expected).abs();
            let fraction = error / (ABS_TOLERANCE + REL_TOLERANCE * expected.abs());
            errors.max_absolute = errors.max_absolute.max(error);
            if fraction > errors.max_tolerance_fraction {
                errors.max_tolerance_fraction = fraction;
                errors.worst = format!(
                    "channel {channel} at {input:?}: expected {expected:.10e}, got {actual:.10e}"
                );
            }
        }
    }
    results
}

fn reference_stage(engine: &Engine, input: Channels, stage: &str) -> Channels {
    if stage == "encoded" {
        return engine.pixel(input);
    }
    let film_log = engine.film_log_exposure(input);
    if stage == "film_log" {
        return film_log;
    }
    let negative = engine.negative_density(film_log);
    match stage {
        "negative" => negative,
        "output" => engine.linear_output(negative, None),
        "baseline_encoded" => {
            encode_scan(historical_baseline(engine.scan_negative(negative, None)))
        }
        "baseline_linear" => historical_baseline(engine.scan_negative(negative, None)),
        "print_log" => printer(engine).print_log_exposure(negative),
        "paper" => {
            let printer = printer(engine);
            printer.paper_density(printer.print_log_exposure(negative))
        }
        _ => panic!("Unknown reference stage: {stage}"),
    }
}

#[test]
fn advanced_printing_matches_pinned_python() {
    let mut active = None;
    let mut counts = BTreeMap::new();
    let mut max_error = 0.0_f64;
    let mut worst = "";
    for row in include_str!("reference_print_advanced.csv").lines().skip(1) {
        let columns: Vec<_> = row.split(',').collect();
        let [
            case,
            film,
            paper,
            camera_ev,
            print_ev,
            yellow,
            magenta,
            compensated,
            preflash_exposure,
            preflash_yellow,
            preflash_magenta,
            gamma,
            fast,
            slow,
            red,
            green,
            blue,
            exhaustion,
            stage,
            r,
            g,
            b,
            a0,
            a1,
            a2,
        ] = columns.as_slice()
        else {
            panic!("Invalid advanced print reference row: {row}");
        };
        let number = |value: &str| value.parse::<f64>().unwrap();
        if active.as_ref().is_none_or(|(previous, _)| previous != case) {
            let engine = Engine::new(Settings {
                film: film.parse().unwrap(),
                paper: paper.parse().unwrap(),
                camera_ev: number(camera_ev),
                print_ev: number(print_ev),
                yellow: number(yellow),
                magenta: number(magenta),
                print_exposure_compensation: compensated.parse().unwrap(),
                preflash: PreflashSettings {
                    exposure: number(preflash_exposure),
                    yellow: number(preflash_yellow),
                    magenta: number(preflash_magenta),
                },
                print_curve_morph: PrintCurveMorphSettings {
                    gamma_factor: number(gamma),
                    gamma_factor_fast: number(fast),
                    gamma_factor_slow: number(slow),
                    gamma_factor_red: number(red),
                    gamma_factor_green: number(green),
                    gamma_factor_blue: number(blue),
                    developer_exhaustion: number(exhaustion),
                },
                ..Settings::default()
            })
            .unwrap();
            active = Some((*case, engine));
        }
        let engine = &active.as_ref().unwrap().1;
        let actual = reference_stage(engine, [*r, *g, *b].map(number), stage);
        let expected = [*a0, *a1, *a2].map(number);
        for (actual, expected) in actual.into_iter().zip(expected) {
            assert!(actual.is_finite() && expected.is_finite(), "{row}");
            let error = (actual - expected).abs();
            if error > max_error {
                max_error = error;
                worst = row;
            }
        }
        *counts.entry((*case, *stage)).or_insert(0) += 1;
    }
    assert_eq!(counts.len(), 8 * 4);
    assert!(counts.values().all(|&count| count == 12));
    eprintln!("Advanced print Python reference maximum absolute error: {max_error:e}");
    assert!(max_error <= 1e-7, "{max_error:e}: {worst}");
}

#[test]
fn inactive_preflash_and_default_morph_preserve_print_stages_bit_for_bit() {
    use super::{EXPOSURE_FLOOR, integrate};

    for film in 0..FILM_INFOS.len() {
        for paper in 0..PAPER_INFOS.len() {
            let engine = Engine::new(Settings {
                film,
                paper,
                print_ev: 0.5,
                yellow: 12.5,
                magenta: -21.0,
                preflash: PreflashSettings {
                    exposure: 0.0,
                    yellow: 50.0,
                    magenta: -50.0,
                },
                ..Settings::default()
            })
            .unwrap();
            let printer = printer(&engine);
            assert_eq!(printer.raw_preflash.map(f64::to_bits), [0; 3]);
            assert!(std::ptr::eq(
                printer.paper_curve.as_ref(),
                printer.paper.curve.as_slice()
            ));
            for negative in [[-0.05; 3], [0.0; 3], [0.45, 0.20, 0.11], [1.0; 3]] {
                let previous_log = integrate(&printer.enlarger, negative).map(|raw| {
                    let normalized = (raw * printer.print_normalization).max(0.0) + EXPOSURE_FLOOR;
                    log_exposure(normalized * printer.print_scale)
                });
                let actual_log = printer.print_log_exposure(negative);
                assert_eq!(actual_log.map(f64::to_bits), previous_log.map(f64::to_bits));
                assert_eq!(
                    printer.paper_density(actual_log).map(f64::to_bits),
                    interpolate(printer.paper.curve, previous_log).map(f64::to_bits)
                );
            }
        }
    }
}

#[test]
fn output_spaces_match_python_reference() {
    let mut engines = BTreeMap::new();
    let mut samples = BTreeMap::new();
    let mut max_error = 0.0_f64;
    let mut worst = "";
    for row in OUTPUT_SPACES_REFERENCE.lines().skip(1) {
        let columns: Vec<_> = row.split(',').collect();
        let [
            path,
            film,
            paper,
            space,
            encoded,
            r,
            g,
            b,
            out_r,
            out_g,
            out_b,
        ] = columns.as_slice()
        else {
            panic!("Invalid output reference row: {row}");
        };
        let output_path = match *path {
            "print" => OutputPath::Print,
            "direct-scan" => OutputPath::DirectScan,
            _ => panic!("Invalid output reference path: {path}"),
        };
        let color_space = OutputColorSpace::ALL
            .into_iter()
            .find(|space_id| space_id.id() == *space)
            .unwrap();
        let encoded = encoded.parse().unwrap();
        let engine = engines.entry((*path, *film, *paper)).or_insert_with(|| {
            Engine::new(Settings {
                output_path,
                film: film.parse().unwrap(),
                paper: paper.parse().unwrap(),
                ..Settings::default()
            })
            .unwrap()
        });
        let number = |v: &str| v.parse::<f64>().unwrap();
        let input = [*r, *g, *b].map(number);
        let expected = [*out_r, *out_g, *out_b].map(number);
        let actual = engine.pixel_in(input, color_space, encoded);
        if color_space == OutputColorSpace::Srgb && encoded {
            assert_eq!(actual, engine.pixel(input));
        }
        for (actual, expected) in actual.into_iter().zip(expected) {
            assert!(actual.is_finite(), "{row}: {actual}");
            let error = (actual - expected).abs();
            if error > max_error {
                max_error = error;
                worst = row;
            }
        }
        *samples
            .entry((*path, *film, *paper, *space, encoded))
            .or_insert(0) += 1;
    }
    assert_eq!(engines.len(), 4);
    assert_eq!(samples.len(), 4 * 5 * 2);
    assert!(samples.values().all(|&count| count == 12));
    eprintln!("Wide-gamut Python reference maximum absolute error: {max_error:e}");
    assert!(max_error <= 1e-6, "{max_error:e}: {worst}");
}

fn printer(engine: &Engine) -> &Printer {
    let OutputStage::Print { printer, .. } = &engine.output else {
        panic!("Expected a print stage");
    };
    printer
}

fn check_errors(results: BTreeMap<(&str, &str), Errors>) {
    let mut failures = Vec::new();
    for ((case, stage), errors) in results {
        let summary = format!(
            "{case}/{stage} ({} pixels): max abs {:.3e}, max tolerance fraction {:.3e}",
            errors.samples, errors.max_absolute, errors.max_tolerance_fraction,
        );
        if errors.max_tolerance_fraction > 1.0 {
            failures.push(format!("{summary} ({})", errors.worst));
        }
        println!("{summary}");
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn matches_original_baselines() {
    let results = reference_errors(REFERENCE, true, |case| BASELINES.contains(&case));
    assert_eq!(results.len(), 8);
    assert_eq!(
        results.values().map(|errors| errors.samples).sum::<usize>(),
        98
    );
    check_errors(results);
}

#[test]
fn matches_pinned_python_prints_at_original_inputs() {
    let results = reference_errors(REFERENCE, true, |case| case.ends_with("_current"));
    assert_eq!(results.len(), 6);
    assert_eq!(
        results.values().map(|errors| errors.samples).sum::<usize>(),
        66
    );
    check_errors(results);
}

#[test]
fn matches_python_stages_with_cross_materials_and_adjustments() {
    let results = reference_errors(REFERENCE, true, |case| {
        !BASELINES.contains(&case) && !case.ends_with("_current")
    });
    assert_eq!(results.len(), 42);
    assert!(results.values().all(|errors| errors.samples == 12));
    check_errors(results);
}

#[test]
fn matches_python_stages_with_print_exposure_compensation_off() {
    let results = reference_errors(UNCOMPENSATED_REFERENCE, false, |_| true);
    assert_eq!(results.len(), 12);
    assert!(results.values().all(|errors| errors.samples == 12));
    check_errors(results);
}

#[test]
fn matches_python_stages_for_direct_scans_and_new_materials() {
    let results = reference_errors(MATERIALS_REFERENCE, true, |_| true);
    assert_eq!(results.len(), 38);
    assert_eq!(
        results.values().map(|errors| errors.samples).sum::<usize>(),
        576
    );
    for (&(case, stage), errors) in &results {
        let inputs = match case {
            "provia_100f_direct_scan" | "vision3_500t_2383_adjusted" => 24,
            _ => 12,
        };
        assert_eq!(errors.samples, inputs, "{case}/{stage}");
    }
    let max_absolute = results
        .values()
        .map(|errors| errors.max_absolute)
        .fold(0.0, f64::max);
    check_errors(results);
    assert!(max_absolute <= ABS_TOLERANCE, "max abs {max_absolute:.3e}");
}

#[test]
fn catalog_ids_and_calibrations_agree() {
    assert_eq!(FILM_INFOS.len(), FILM_CALIBRATIONS.len());
    assert_eq!(PAPER_INFOS.len(), PAPER_CALIBRATIONS.len());

    let mut ids = BTreeSet::new();
    for id in FILM_INFOS
        .iter()
        .map(|info| info.id)
        .chain(PAPER_INFOS.iter().map(|info| info.id))
    {
        assert!(
            id.split('-').all(|word| {
                !word.is_empty()
                    && word
                        .bytes()
                        .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit())
            }),
            "Invalid material ID: {id:?}"
        );
        assert!(ids.insert(id), "Duplicate material ID: {id}");
    }

    for (info, calibration) in FILM_INFOS.iter().zip(&FILM_CALIBRATIONS) {
        assert_eq!(
            info.kind == FilmKind::Positive,
            calibration.positive,
            "{}",
            info.id
        );
    }
}

#[test]
fn matches_python_stages_across_the_full_catalog() {
    let mut stages_by_film: [_; FILM_INFOS.len()] = std::array::from_fn(|_| BTreeSet::new());
    let mut printed_papers = [false; PAPER_INFOS.len()];
    for row in CATALOG_REFERENCE.lines().skip(1) {
        let columns: Vec<_> = row.split(',').collect();
        let film: usize = columns[1].parse().unwrap();
        let paper: usize = columns[2].parse().unwrap();
        let stage = columns[7];
        let expected_path = match FILM_INFOS[film].kind {
            FilmKind::Negative => "print",
            FilmKind::Positive => "direct-scan",
        };
        assert_eq!(columns[14], expected_path, "{row}");
        stages_by_film[film].insert(stage);
        if stage == "paper" {
            printed_papers[paper] = true;
        }
    }
    for (info, stages) in FILM_INFOS.iter().zip(stages_by_film) {
        let mut expected = BTreeSet::from(["film_log", "negative", "output", "encoded"]);
        if info.kind == FilmKind::Negative {
            expected.extend(["print_log", "paper"]);
        }
        assert_eq!(stages, expected, "{}", info.id);
    }
    for (info, covered) in PAPER_INFOS.iter().zip(printed_papers) {
        assert!(covered, "Missing print reference for {}", info.id);
    }

    let results = reference_errors(CATALOG_REFERENCE, true, |_| true);
    let mut max_absolute = 0.0_f64;
    for ((case, stage), errors) in results {
        assert_eq!(errors.samples, 6, "{case}/{stage}");
        assert!(
            errors.max_absolute <= ABS_TOLERANCE,
            "{case}/{stage}: max abs {:.9e}",
            errors.max_absolute
        );
        max_absolute = max_absolute.max(errors.max_absolute);
    }
    println!(
        "Catalog ({} films, {} print stocks): max abs {max_absolute:.9e}",
        FILM_INFOS.len(),
        PAPER_INFOS.len()
    );
}

#[test]
fn srgb_encoding_preserves_the_breakpoint_and_extended_values() {
    let breakpoint = 0.003_130_8_f64;
    for linear in [-2.0, -0.0, 0.0, breakpoint.next_down(), breakpoint] {
        assert_eq!(encode_srgb(linear).to_bits(), (12.92 * linear).to_bits());
    }
    assert_eq!(
        encode_srgb(breakpoint.next_up()),
        1.055 * breakpoint.next_up().powf(1.0 / 2.4) - 0.055
    );
    assert!((encode_srgb(2.0) - 1.353_256_046_149_386_3).abs() < 1e-15);
}

#[test]
fn scan_gamut_matches_python_for_black_and_extended_colors() {
    let gamut = ScanGamut::new(OutputColorSpace::Srgb);
    assert_eq!(gamut.compress([0.0; 3]), [0.0; 3]);

    // Direct linear sRGB probes from the Python CAM16-UCS output compressor.
    let probes: [(Channels, Channels); 5] = [
        (
            [1e-16; 3],
            [
                1.000_014_900_131_05e-16,
                1.000_054_049_962_30e-16,
                1.000_015_849_998_94e-16,
            ],
        ),
        (
            [1e-8, 1e-9, -5e-10],
            [
                9.999_905_819_999_86e-9,
                1.000_260_990_000_05e-9,
                -4.999_860_55e-10,
            ],
        ),
        (
            [16.0, 1.6, 0.05],
            [
                1.000_095_426_948_51,
                0.943_861_988_732_023,
                0.928_293_254_805_117,
            ],
        ),
        (
            [-0.25, 0.5, 1.2],
            [
                0.019_807_147_074_886_7,
                0.446_766_602_590_422,
                0.775_200_708_972_800,
            ],
        ),
        (
            [-0.01, -0.02, -0.03],
            [
                -0.129_102_441_773_325,
                0.007_184_850_743_577_61,
                0.079_540_465_254_696_6,
            ],
        ),
    ];
    for (input, expected) in probes {
        for (actual, expected) in gamut.compress(input).into_iter().zip(expected) {
            let tolerance = 2e-12 * (expected.abs() + 1e-12);
            assert!(
                (actual - expected).abs() <= tolerance,
                "{input:?}: expected {expected:.16e}, got {actual:.16e}"
            );
        }
    }
}

#[test]
fn print_exposure_compensation_defaults_on_and_has_no_effect_at_zero_camera_ev() {
    assert!(Settings::default().print_exposure_compensation);
    for film in 0..super::FILM_INFOS.len() {
        for paper in 0..super::PAPER_INFOS.len() {
            let settings = Settings {
                film,
                paper,
                print_ev: 0.5,
                yellow: 12.5,
                magenta: -21.0,
                ..Settings::default()
            };
            let compensated = Engine::new(settings).unwrap();
            let uncompensated = Engine::new(Settings {
                print_exposure_compensation: false,
                ..settings
            })
            .unwrap();
            for input in [[0.01; 3], [0.184; 3], [0.45, 0.20, 0.11], [1.0; 3]] {
                assert_eq!(compensated.pixel(input), uncompensated.pixel(input));
            }
        }
    }
}

#[test]
fn camera_and_print_stops_apply_at_their_respective_stages() {
    let original = Engine::new(Settings::default()).unwrap();
    let camera = Engine::new(Settings {
        camera_ev: 1.0,
        ..Settings::default()
    })
    .unwrap();
    let printed = Engine::new(Settings {
        print_ev: 1.0,
        ..Settings::default()
    })
    .unwrap();

    let input = [0.184; 3];
    let film_log = original.film_log_exposure(input);
    let negative = original.negative_density(film_log);
    assert_eq!(
        printed.negative_density(printed.film_log_exposure(input)),
        negative
    );
    for (before, after) in film_log.into_iter().zip(camera.film_log_exposure(input)) {
        assert!((after - before - 2.0_f64.log10()).abs() < 1e-9);
    }
    for (before, after) in printer(&original)
        .print_log_exposure(negative)
        .into_iter()
        .zip(printer(&printed).print_log_exposure(negative))
    {
        assert!((after - before - 2.0_f64.log10()).abs() < 1e-9);
    }
}

#[test]
fn rejects_invalid_material_and_adjustments() {
    for settings in [
        Settings {
            film: super::FILM_INFOS.len(),
            ..Settings::default()
        },
        Settings {
            paper: super::PAPER_INFOS.len(),
            ..Settings::default()
        },
        Settings {
            camera_ev: f64::NAN,
            ..Settings::default()
        },
        Settings {
            print_ev: f64::INFINITY,
            ..Settings::default()
        },
        Settings {
            yellow: f64::NAN,
            ..Settings::default()
        },
        Settings {
            magenta: f64::NEG_INFINITY,
            ..Settings::default()
        },
        Settings {
            yellow: f64::INFINITY,
            ..Settings::default()
        },
    ] {
        assert!(Engine::new(settings).is_err());
    }
}

#[test]
fn direct_scan_validates_only_film_and_camera_settings() {
    let scan = Settings {
        output_path: OutputPath::DirectScan,
        ..Settings::default()
    };
    let invalid_print = Settings {
        paper: usize::MAX,
        print_ev: f64::NAN,
        print_exposure_compensation: false,
        yellow: f64::INFINITY,
        magenta: f64::NEG_INFINITY,
        preflash: PreflashSettings {
            exposure: f64::NAN,
            yellow: 51.0,
            magenta: -51.0,
        },
        print_curve_morph: PrintCurveMorphSettings {
            gamma_factor: f64::INFINITY,
            developer_exhaustion: -0.01,
            ..PrintCurveMorphSettings::default()
        },
        ..scan
    };
    let input = [0.45, 0.20, 0.11];
    assert_eq!(
        Engine::new(scan).unwrap().pixel(input),
        Engine::new(invalid_print).unwrap().pixel(input)
    );
    assert!(
        Engine::new(Settings {
            film: usize::MAX,
            ..scan
        })
        .is_err()
    );
    assert!(
        Engine::new(Settings {
            camera_ev: f64::INFINITY,
            ..scan
        })
        .is_err()
    );
}

#[test]
fn catalog_halation_priors_match_film_metadata() {
    use super::{AntihalationLevel, MaterialUse};

    let weak: Vec<_> = FILM_INFOS
        .iter()
        .filter(|info| info.antihalation == AntihalationLevel::Weak)
        .map(|info| info.id)
        .collect();
    assert_eq!(
        weak,
        [
            "kodak-gold-200",
            "kodak-ultramax-400",
            "fujifilm-c200",
            "fujifilm-xtra-400",
            "kodak-kodachrome-64"
        ]
    );

    for (info, film) in FILM_INFOS.iter().zip(&FILM_CALIBRATIONS) {
        assert_eq!(
            film.halation_first_sigma_um,
            match info.use_kind {
                MaterialUse::Still => [65.0; 3],
                MaterialUse::Cine => [50.0; 3],
            },
            "{}",
            info.id
        );
        assert_eq!(
            film.halation_strength,
            match info.antihalation {
                AntihalationLevel::Strong => [0.015, 0.005, 0.0],
                AntihalationLevel::Weak => [0.08, 0.02, 0.0],
            },
            "{}",
            info.id
        );
    }
}

#[test]
fn diffusion_filters_match_python_camera_and_enlarger_stages() {
    use super::{DiffusionFilterFamily, DiffusionFilterSettings};

    const WIDTH: usize = 96;
    const HEIGHT: usize = 72;
    let mut scene = vec![[0.0; 3]; WIDTH * HEIGHT];
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            scene[y * WIDTH + x] = [
                (if x < 48 { 0.04 } else { 0.42 }) + 0.002 * y as f64,
                (if y < 36 { 0.28 } else { 0.06 }) + 0.002 * x as f64,
                (if x < 36 && y < 44 { 0.36 } else { 0.05 }) + 0.001 * (x + y) as f64,
            ];
        }
    }
    for y in 35..38 {
        for x in 47..50 {
            scene[y * WIDTH + x] = [10.0, 8.5, 7.2];
        }
    }
    for y in 3..6 {
        for x in 4..7 {
            scene[y * WIDTH + x] = [7.5, 6.2, 5.4];
        }
    }
    for y in 66..69 {
        for x in 88..91 {
            scene[y * WIDTH + x] = [6.5, 7.8, 9.0];
        }
    }
    for y in 16..24 {
        for x in 62..70 {
            scene[y * WIDTH + x] = [0.0005, 0.0005, 0.0005];
        }
    }

    let parse_family = |name: &str| match name {
        "glimmerglass" => Some(DiffusionFilterFamily::Glimmerglass),
        "black_pro_mist" => Some(DiffusionFilterFamily::BlackProMist),
        "pro_mist" => Some(DiffusionFilterFamily::ProMist),
        "cinebloom" => Some(DiffusionFilterFamily::CineBloom),
        "none" => None,
        other => panic!("unknown diffusion family {other}"),
    };

    let fixture = include_str!("reference_diffusion.csv");
    let cancelled = AtomicBool::new(false);
    let mut active_case = None;
    let mut output_buf: Vec<Channels> = Vec::new();
    let mut cases = 0;
    let mut samples = 0;
    let mut max_error = 0.0_f64;

    for row in fixture.lines().skip(1) {
        let cols: Vec<_> = row.split(',').collect();
        let case_id = cols[0];
        if active_case != Some(case_id) {
            let scan_film = cols[1] == "1";
            let format_mm: f64 = cols[2].parse().unwrap();
            let camera_diffusion = match parse_family(cols[3]) {
                Some(family) => DiffusionFilterSettings {
                    enabled: true,
                    family,
                    strength: cols[4].parse().unwrap(),
                    spatial_scale: cols[5].parse().unwrap(),
                    halo_warmth: cols[6].parse().unwrap(),
                },
                None => DiffusionFilterSettings::default(),
            };
            let enlarger_diffusion = match parse_family(cols[7]) {
                Some(family) => DiffusionFilterSettings {
                    enabled: true,
                    family,
                    strength: cols[8].parse().unwrap(),
                    spatial_scale: cols[9].parse().unwrap(),
                    halo_warmth: cols[10].parse().unwrap(),
                },
                None => DiffusionFilterSettings::default(),
            };
            let engine = Engine::new(Settings {
                output_path: if scan_film {
                    OutputPath::DirectScan
                } else {
                    OutputPath::Print
                },
                spatial: SpatialSettings {
                    film_format_mm: format_mm,
                    camera_diffusion,
                    enlarger_diffusion,
                    ..SpatialSettings::default()
                },
                ..Settings::default()
            })
            .unwrap();
            let pixel_um = format_mm * 1000.0 / WIDTH.max(HEIGHT) as f64;
            let mut densities = scene.clone();
            engine
                .develop_negative_in_place_cancellable(
                    &mut densities,
                    WIDTH,
                    HEIGHT,
                    pixel_um,
                    SpatialOrigin::default(),
                    &cancelled,
                )
                .unwrap();
            output_buf = if engine.has_active_enlarger_diffusion() {
                let raw = engine
                    .expose_and_diffuse_print_cancellable(
                        &densities,
                        [0, 0, WIDTH as u32, HEIGHT as u32],
                        [0, 0, WIDTH as u32, HEIGHT as u32],
                        [WIDTH as u32, HEIGHT as u32],
                        pixel_um,
                        &cancelled,
                    )
                    .unwrap();
                raw.into_iter()
                    .map(|p| engine.linear_output_from_print_raw(p, None))
                    .collect()
            } else {
                densities
                    .into_iter()
                    .map(|d| engine.linear_output(d, None))
                    .collect()
            };
            let baseline = Engine::new(Settings {
                output_path: if scan_film {
                    OutputPath::DirectScan
                } else {
                    OutputPath::Print
                },
                ..Settings::default()
            })
            .unwrap();
            let shift = output_buf
                .iter()
                .zip(&scene)
                .map(|(actual, &src)| {
                    let off = baseline.linear_output(baseline.develop_negative(src), None);
                    (0..3)
                        .map(|c| (actual[c] - off[c]).abs())
                        .fold(0.0_f64, f64::max)
                })
                .fold(0.0_f64, f64::max);
            assert!(shift > 0.02, "{case_id} diffusion shift too small: {shift}");
            active_case = Some(case_id);
            cases += 1;
        }
        let x: usize = cols[11].parse().unwrap();
        let y: usize = cols[12].parse().unwrap();
        let actual = output_buf[y * WIDTH + x];
        for c in 0..3 {
            let expected: f64 = cols[13 + c].parse().unwrap();
            let err = (actual[c] - expected).abs();
            assert!(
                err <= 1e-6,
                "{case_id} ({x},{y}) ch{c}: got {} expected {expected} err {err:.3e}",
                actual[c]
            );
            max_error = max_error.max(err);
            samples += 1;
        }
    }
    assert_eq!((cases, samples), (6, 252));
    println!("Diffusion filters Python max error ({samples} components): {max_error:.16e}");
}

#[test]
fn auto_exposure_scales_scene_input_without_print_compensation_cancellation() {
    assert!(Settings::default().auto_exposure.enabled);
    assert!(Settings::default().print_exposure_compensation);

    // Upstream FilmingStage.auto_exposure multiplies the linear scene by 2**autoexposure_ev
    // before film sampling, while print_exposure_compensation only compensates camera_ev.
    // Therefore a scene 2.5 EV darker with auto_exposure_ev=+2.5 must match an unshifted
    // scene across both print_exposure_compensation states and non-zero camera_ev.
    let shift_ev: f64 = 2.5;
    let dark_factor = (-shift_ev).exp2();
    let scene = [0.22, 0.17, 0.13];
    let dark_scene = scene.map(|c| c * dark_factor);

    for comp in [true, false] {
        for camera_ev in [-1.0, 0.0, 1.25] {
            for output_path in [OutputPath::Print, OutputPath::DirectScan] {
                let settings = Settings {
                    output_path,
                    camera_ev,
                    print_exposure_compensation: comp,
                    ..Settings::default()
                };
                let reference = Engine::new_with_exposure(settings, 0, 0.0).unwrap();
                let lifted = Engine::new_with_exposure(settings, 0, shift_ev).unwrap();
                let unlifted = reference.pixel(dark_scene);
                let expected = reference.pixel(scene);
                let actual = lifted.pixel(dark_scene);

                for c in 0..3 {
                    assert!(
                        (actual[c] - expected[c]).abs() < 1e-12,
                        "comp={comp} camera_ev={camera_ev} path={output_path:?} ch{c}: got {} expected {}",
                        actual[c],
                        expected[c]
                    );
                }
                // Confirm auto-exposure actually brightened the dark print instead of being cancelled.
                if output_path == OutputPath::Print {
                    let lifted_luma = actual.iter().sum::<f64>() / 3.0;
                    let unlifted_luma = unlifted.iter().sum::<f64>() / 3.0;
                    assert!(
                        lifted_luma > unlifted_luma + 0.15,
                        "comp={comp} camera_ev={camera_ev}: lifted={lifted_luma:.4} unlifted={unlifted_luma:.4}"
                    );
                }
                assert!(reference.negative_key() != lifted.negative_key());
            }
        }
    }

    // Spatial development paths (full buffer and tiled) must match point-wise auto-exposure.
    let spatial_settings = Settings {
        camera_ev: 0.5,
        print_exposure_compensation: true,
        spatial: SpatialSettings {
            halation_enabled: true,
            ..SpatialSettings::default()
        },
        ..Settings::default()
    };
    let ref_spatial = Engine::new_with_exposure(spatial_settings, 7, 0.0).unwrap();
    let lifted_spatial = Engine::new_with_exposure(spatial_settings, 7, shift_ev).unwrap();
    let bright_buf = vec![scene; 16];
    let dark_buf = vec![dark_scene; 16];
    let expected_neg = ref_spatial.develop_negative_buffer(&bright_buf, 4, 4, 20.0);
    let actual_neg = lifted_spatial.develop_negative_buffer(&dark_buf, 4, 4, 20.0);
    for (a, e) in actual_neg.iter().zip(&expected_neg) {
        for c in 0..3 {
            assert!((a[c] - e[c]).abs() < 1e-12);
        }
    }
    let tile_neg = lifted_spatial
        .develop_negative_tile_cancellable(
            dark_buf,
            [0, 0, 4, 4],
            [0, 0, 4, 4],
            [4, 4],
            20.0,
            SpatialOrigin::default(),
            &std::sync::atomic::AtomicBool::new(false),
        )
        .unwrap();
    for (a, e) in tile_neg.iter().zip(&expected_neg) {
        for c in 0..3 {
            assert!((a[c] - e[c]).abs() < 1e-12);
        }
    }
}

#[test]
fn exposure_controls_reject_values_outside_supported_ev_range() {
    let settings = Settings::default();
    for ev in [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        512.01,
        -512.01,
        1023.0,
        -1023.0,
    ] {
        assert_eq!(
            Engine::new_with_exposure(settings, 0, ev).err().as_deref(),
            Some("Auto exposure is outside the supported range"),
        );
        assert_eq!(
            Engine::new(Settings {
                camera_ev: ev,
                ..settings
            })
            .err()
            .as_deref(),
            Some("Camera exposure is outside the supported range"),
        );
        assert_eq!(
            Engine::new(Settings {
                print_ev: ev,
                ..settings
            })
            .err()
            .as_deref(),
            Some("Print exposure is outside the supported range"),
        );
    }

    for ev in [-512.0, 512.0] {
        let settings = Settings {
            camera_ev: ev,
            print_ev: ev,
            ..settings
        };
        assert!(Engine::new_with_exposure(settings, 0, ev).is_ok());
    }
}

#[test]
fn extreme_finite_highlights_reach_maximum_film_density() {
    use super::{DiffusionFilterFamily, DiffusionFilterSettings};

    for (camera_ev, auto_ev, scene) in [
        (500.0, 0.0, [4.0; 3]),
        (0.0, 500.0, [4.0; 3]),
        (512.0, 512.0, [1e200; 3]),
        (20.0, 0.0, [1e305; 3]),
        (0.0, 20.0, [1e305; 3]),
        (0.0, 0.0, [f64::MAX; 3]),
    ] {
        let settings = Settings {
            camera_ev,
            ..Settings::default()
        };
        let engine = Engine::new_with_exposure(settings, 0, auto_ev).unwrap();
        let log = engine.film_log_exposure(scene);
        assert!(log.into_iter().all(f64::is_finite), "{log:?}");
        let maximum = engine.negative_density([f64::MAX.log10(); 3]);
        assert_ne!(maximum, engine.develop_negative([0.0; 3]));
        assert_eq!(engine.develop_negative(scene), maximum);

        // Ensure spatial stages (2D FFT camera diffusion, halation, scatter, DIR)
        // never overflow saturated highlights into inf/NaN.
        let spatial_engine = Engine::new_with_exposure(
            Settings {
                camera_ev,
                spatial: SpatialSettings {
                    camera_diffusion: DiffusionFilterSettings {
                        enabled: true,
                        family: DiffusionFilterFamily::BlackProMist,
                        strength: 0.75,
                        spatial_scale: 1.0,
                        halo_warmth: 0.25,
                    },
                    halation_enabled: true,
                    scatter_enabled: true,
                    dir_diffusion_enabled: true,
                    ..SpatialSettings::default()
                },
                ..Settings::default()
            },
            0,
            auto_ev,
        )
        .unwrap();
        let patch = vec![scene; 16];
        let developed = spatial_engine.develop_negative_buffer(&patch, 4, 4, 20.0);
        assert!(
            developed.iter().flatten().all(|v| v.is_finite()),
            "non-finite spatial output for camera_ev={camera_ev}, auto_ev={auto_ev}: {developed:?}"
        );
        for pixel in developed {
            for c in 0..3 {
                assert!((pixel[c] - maximum[c]).abs() < 1e-9);
            }
        }
    }
}

#[test]
fn bypass_and_direct_scan_guard_optical_diffusion_helpers() {
    use super::{DiffusionFilterFamily, DiffusionFilterSettings};

    let active_filter = DiffusionFilterSettings {
        enabled: true,
        family: DiffusionFilterFamily::BlackProMist,
        strength: 0.75,
        spatial_scale: 1.0,
        halo_warmth: 0.25,
    };
    let dims = [64, 48];
    let pixel_um = 40.0;
    let budget = 2 * 1024_u64.pow(3);
    let cancelled = AtomicBool::new(false);

    // When `spatial.bypass` is true, enabled camera and enlarger filters must be inert.
    let bypassed = Engine::new(Settings {
        output_path: OutputPath::Print,
        spatial: SpatialSettings {
            bypass: true,
            camera_diffusion: active_filter,
            enlarger_diffusion: active_filter,
            ..SpatialSettings::default()
        },
        ..Settings::default()
    })
    .unwrap();
    assert_eq!(
        bypassed.full_frame_diffusion_export_steps(dims, pixel_um, budget),
        None
    );
    assert_eq!(
        bypassed.camera_diffusion_progress_steps(dims, dims, pixel_um),
        1
    );
    assert_eq!(
        bypassed.enlarger_diffusion_progress_steps(dims, dims, pixel_um),
        1
    );
    let mut raw = vec![[0.2, 0.3, 0.4]; (dims[0] * dims[1]) as usize];
    raw[0] = [5.0, 4.0, 3.0];
    let original = raw.clone();
    let mut cam_steps = 0;
    bypassed
        .apply_full_frame_camera_diffusion(&mut raw, dims, pixel_um, &cancelled, &mut || {
            cam_steps += 1;
        })
        .unwrap();
    assert_eq!(cam_steps, 0);
    assert_eq!(raw, original);

    let mut densities = vec![[0.6, 0.5, 0.4]; (dims[0] * dims[1]) as usize];
    densities[0] = [0.1, 0.2, 0.3];
    let expected_linear: Vec<_> = densities
        .iter()
        .map(|&d| bypassed.print_linear_exposure(d).unwrap())
        .collect();
    let mut enlarger_steps = 0;
    bypassed
        .apply_full_frame_enlarger_diffusion(
            &mut densities,
            dims,
            pixel_um,
            &cancelled,
            &mut || {
                enlarger_steps += 1;
            },
        )
        .unwrap();
    assert_eq!(enlarger_steps, 1);
    assert_eq!(densities, expected_linear);

    // In DirectScan mode, enlarger diffusion is inactive even when enabled.
    let direct_scan_enlarger = Engine::new(Settings {
        output_path: OutputPath::DirectScan,
        spatial: SpatialSettings {
            enlarger_diffusion: active_filter,
            ..SpatialSettings::default()
        },
        ..Settings::default()
    })
    .unwrap();
    assert_eq!(
        direct_scan_enlarger.full_frame_diffusion_export_steps(dims, pixel_um, budget),
        None
    );
    assert_eq!(
        direct_scan_enlarger.enlarger_diffusion_progress_steps(dims, dims, pixel_um),
        1
    );
    assert!(
        direct_scan_enlarger
            .apply_full_frame_enlarger_diffusion(
                &mut densities,
                dims,
                pixel_um,
                &cancelled,
                &mut || {}
            )
            .is_none()
    );

    let direct_scan_bypassed = Engine::new(Settings {
        output_path: OutputPath::DirectScan,
        spatial: SpatialSettings {
            bypass: true,
            camera_diffusion: active_filter,
            enlarger_diffusion: active_filter,
            ..SpatialSettings::default()
        },
        ..Settings::default()
    })
    .unwrap();
    assert_eq!(
        direct_scan_bypassed.full_frame_diffusion_export_steps(dims, pixel_um, budget),
        None
    );
}
