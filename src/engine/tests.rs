use std::collections::{BTreeMap, BTreeSet};

use super::{
    Channels, Engine, FILM_CALIBRATIONS, FILM_INFOS, FilmKind, OutputPath, OutputStage,
    PAPER_CALIBRATIONS, PAPER_INFOS, Printer, Settings, encode_scan, encode_srgb,
    gamut::{ScanGamut, historical_baseline},
};

const REFERENCE: &str = include_str!("reference_pixels.csv");
const UNCOMPENSATED_REFERENCE: &str = include_str!("reference_pixels_no_print_compensation.csv");
const MATERIALS_REFERENCE: &str = include_str!("reference_pixels_materials.csv");
const CATALOG_REFERENCE: &str = include_str!("reference_pixels_catalog.csv");
const BASELINES: [&str; 5] = [
    "film_raw_portra_endura_gray_ramp16",
    "negative_density_portra_endura_gray_ramp16",
    "print_rgb_portra_endura_gray_ramp16",
    "print_rgb_fuji_crystal_gray_ramp16",
    "print_rgb_portra_endura_green_patch8",
];
const ABS_TOLERANCE: f64 = 1e-6;
const REL_TOLERANCE: f64 = 1.5e-3;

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
                spatial: super::SpatialSettings::default(),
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
        "output" => engine.linear_output(negative),
        "baseline_encoded" => encode_scan(historical_baseline(engine.scan_negative(negative))),
        "baseline_linear" => historical_baseline(engine.scan_negative(negative)),
        "print_log" => printer(engine).print_log_exposure(negative),
        "paper" => {
            let printer = printer(engine);
            printer.paper_density(printer.print_log_exposure(negative))
        }
        _ => panic!("Unknown reference stage: {stage}"),
    }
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
    let gamut = ScanGamut::new();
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
