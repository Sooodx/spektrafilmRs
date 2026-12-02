use super::*;
use crate::{engine::SpatialSettings, photo::CropRect};
use image::{
    DynamicImage, ExtendedColorType, ImageDecoder, ImageEncoder, Rgb, RgbImage,
    codecs::{jpeg::JpegDecoder, png::PngEncoder, tiff::TiffDecoder},
    metadata::Orientation,
};
use moxcms::{ColorProfile, DataColorSpace};
use std::{fs::File, io::BufReader};

fn parse_args(args: &[&str]) -> Result<Invocation, String> {
    parse(args.iter().map(OsString::from))
}

fn batch_options(args: &[&str]) -> BatchOptions {
    match parse_args(args).unwrap() {
        Invocation::Cli(Command::Batch(options)) => options,
        other => panic!("expected batch, got {other:?}"),
    }
}

#[test]
fn dispatches_gui_paths_help_and_version() {
    assert!(matches!(parse_args(&[]), Ok(Invocation::Gui(None))));
    for (args, expected) in [
        (&["one.dng"][..], "one.dng"),
        (&["--", "-photo.png"][..], "-photo.png"),
        (&["--", "batch"][..], "batch"),
        (&["--", "help"][..], "help"),
    ] {
        assert!(
            matches!(parse_args(args), Ok(Invocation::Gui(Some(path))) if path == Path::new(expected))
        );
    }
    for flag in ["-h", "--help", "help"] {
        assert!(matches!(
            parse_args(&[flag]),
            Ok(Invocation::Cli(Command::Help))
        ));
    }
    for flag in ["-V", "--version"] {
        assert!(matches!(
            parse_args(&[flag]),
            Ok(Invocation::Cli(Command::Version))
        ));
    }
    for flag in ["-h", "--help"] {
        assert!(matches!(
            parse_args(&["batch", flag]),
            Ok(Invocation::Cli(Command::BatchHelp))
        ));
    }
    for args in [
        &["--"][..],
        &["--bad"][..],
        &["a.png", "b.png"][..],
        &["batch"][..],
        &["batch", "--"][..],
    ] {
        assert!(parse_args(args).is_err(), "{args:?}");
    }
}

#[test]
fn parses_batch_flags_and_preserves_paths_and_explicit_empty_suffix() {
    let parsed = batch_options(&[
        "batch",
        "-p",
        "recipe.spektrafilm-preset.json",
        "--output-dir=some dir",
        "-f=TiFf32F",
        "-c",
        "DISPLAY-P3",
        "--input-encoding=LINEAR-PROPHOTO",
        "--raw-wb",
        "5500:-15",
        "--auto-exposure=MULTIZONE",
        "--seed",
        "0XAB34",
        "--suffix",
        "",
        "-r",
        "--overwrite",
        "-j=3",
        "a.dng",
        "--",
        "-b.png",
        "--help",
    ]);
    assert_eq!(
        parsed.inputs,
        [PathBuf::from("a.dng"), "-b.png".into(), "--help".into()]
    );
    assert_eq!(
        parsed.preset.as_deref(),
        Some(Path::new("recipe.spektrafilm-preset.json"))
    );
    assert_eq!(parsed.output_dir.as_deref(), Some(Path::new("some dir")));
    assert_eq!(parsed.format, ExportFormat::Tiff32F);
    assert_eq!(parsed.color_space, OutputColorSpace::DisplayP3);
    assert_eq!(parsed.input_encoding, Some(InputEncoding::LinearProPhoto));
    assert_eq!(
        parsed.raw_wb,
        Some(RawWhiteBalance::Custom {
            kelvin: 5500,
            tint: -15
        })
    );
    assert_eq!(
        parsed.auto_exposure,
        Some(AutoExposureSettings {
            enabled: true,
            method: MeteringMethod::MultiZone,
        })
    );
    assert_eq!(parsed.seed, Some(0xab34));
    assert_eq!(parsed.suffix.as_deref(), Some(OsStr::new("")));
    assert!(parsed.recursive && parsed.overwrite);
    assert_eq!(parsed.jobs, Some(3));

    let parsed = batch_options(&[
        "batch",
        "--preset=recipe",
        "-o",
        "out",
        "--format",
        "JPG",
        "--color-space=PROPHOTO-RGB",
        "--input-encoding",
        "linear-srgb",
        "--raw-wb=5500:-15",
        "--auto-exposure",
        "CENTER-WEIGHTED",
        "--seed=18446744073709551615",
        "--suffix=-finished.raw",
        "--recursive",
        "--jobs",
        "1",
        "a.png",
    ]);
    assert_eq!(parsed.preset.as_deref(), Some(Path::new("recipe")));
    assert_eq!(parsed.output_dir.as_deref(), Some(Path::new("out")));
    assert_eq!(parsed.format, ExportFormat::Jpeg);
    assert_eq!(parsed.color_space, OutputColorSpace::ProPhotoRgb);
    assert_eq!(parsed.input_encoding, Some(InputEncoding::LinearSrgb));
    assert_eq!(
        parsed.raw_wb,
        Some(RawWhiteBalance::Custom {
            kelvin: 5500,
            tint: -15
        })
    );
    assert_eq!(
        parsed.auto_exposure,
        Some(AutoExposureSettings {
            enabled: true,
            method: MeteringMethod::CenterWeighted,
        })
    );
    assert_eq!(
        batch_options(&["batch", "--auto-exposure=OFF", "a.png"]).auto_exposure,
        Some(AutoExposureSettings::off())
    );
    assert_eq!(parsed.seed, Some(u64::MAX));
    assert_eq!(parsed.suffix.as_deref(), Some(OsStr::new("-finished.raw")));
    assert!(parsed.recursive);
    assert!(!parsed.overwrite);
    assert_eq!(parsed.jobs, Some(1));
}

#[test]
fn validates_batch_values_and_record_conflicts() {
    for bad in [
        "--no-such-option",
        "--recursive=yes",
        "--overwrite=1",
        "--preset=",
        "--output-dir=",
        "--format=png",
        "--color-space=linear",
        "--input-encoding=p3",
        "--raw-wb=2499",
        "--raw-wb=10001",
        "--raw-wb=5500:-101",
        "--raw-wb=5500:101",
        "--raw-wb=5500:",
        "--auto-exposure=auto",
        "--seed=18446744073709551616",
        "--seed=0x",
        "--jobs=0",
        "--jobs=-1",
        "--suffix=foo/bar",
    ] {
        assert!(parse_args(&["batch", bad, "a.png"]).is_err(), "{bad}");
    }
    for flag in [
        "--preset=recipe.json",
        "--input-encoding=srgb",
        "--raw-wb=camera",
        "--auto-exposure=matrix",
        "--seed=0",
    ] {
        let error = parse_args(&["batch", flag, "a.png", "b.SPEKTRAFILM.JSON"]).unwrap_err();
        assert!(error.contains("完整的单图配方"), "{flag}: {error}");
    }
    let parsed = batch_options(&[
        "batch",
        "-o",
        "out",
        "-f",
        "tiff16",
        "-c",
        "rec2020",
        "--suffix",
        "-finished",
        "--overwrite",
        "-j",
        "2",
        "b.SPEKTRAFILM.JSON",
    ]);
    assert_eq!(parsed.format, ExportFormat::Tiff16);
    assert_eq!(parsed.color_space, OutputColorSpace::Rec2020);
    assert!(
        parse_args(&["batch", "b.SPEKTRAFILM-PRESET.JSON"])
            .unwrap_err()
            .contains("--preset")
    );
}

fn settings_with_grain() -> Settings {
    Settings {
        camera_ev: 0.7,
        print_ev: -0.35,
        spatial: SpatialSettings {
            grain_enabled: true,
            print_glare_enabled: true,
            ..SpatialSettings::default()
        },
        ..Settings::default()
    }
}

fn write_png(path: &Path, tagged: bool) {
    let image = RgbImage::from_fn(29, 23, |x, y| {
        Rgb([
            22 + x as u8 * 7,
            18 + y as u8 * 9,
            40 + ((x + y) % 13) as u8 * 13,
        ])
    });
    let mut encoder = PngEncoder::new(File::create(path).unwrap());
    if tagged {
        encoder
            .set_icc_profile(ColorProfile::new_srgb().encode().unwrap())
            .unwrap();
    }
    encoder
        .write_image(image.as_raw(), 29, 23, ExtendedColorType::Rgb8)
        .unwrap();
}

fn run_export(options: &[&str], input: &Path, output_dir: &Path) {
    let mut args = vec![OsString::from("batch")];
    args.extend(options.iter().map(OsString::from));
    args.extend([OsString::from("-o"), output_dir.into(), input.into()]);
    let Invocation::Cli(Command::Batch(batch)) = parse(args).unwrap() else {
        panic!("expected batch");
    };
    assert_eq!(batch.run(), Ok(true));
}

fn direct_export(
    photo: &Photo,
    path: &Path,
    parameters: EditParameters,
    format: ExportFormat,
    space: OutputColorSpace,
) {
    let auto_exposure_ev = if parameters.settings.auto_exposure.enabled {
        photo
            .measure_auto_exposure(
                parameters.rotation,
                parameters.crop,
                parameters.settings.auto_exposure.method,
            )
            .unwrap()
    } else {
        0.0
    };
    let engine = Engine::new_with_exposure(
        parameters.settings,
        parameters.effect_seed,
        auto_exposure_ev,
    )
    .unwrap();
    photo
        .export(
            path,
            &engine,
            format,
            space,
            parameters.rotation,
            parameters.crop,
            false,
            &ExportProgress::default(),
        )
        .unwrap();
}

fn assert_export_matches(actual: &Path, expected: &Path, format: ExportFormat, size: (u32, u32)) {
    if format == ExportFormat::Exr {
        assert_eq!(fs::read(actual).unwrap(), fs::read(expected).unwrap());
        let metadata = exr::meta::MetaData::read_from_file(actual, true).unwrap();
        let layer_size = metadata.headers[0].layer_size;
        assert_eq!(
            (layer_size.width() as u32, layer_size.height() as u32),
            size
        );
        return;
    }
    let decode = |path: &Path| {
        let file = BufReader::new(File::open(path).unwrap());
        let mut decoder: Box<dyn ImageDecoder> = if format == ExportFormat::Jpeg {
            Box::new(JpegDecoder::new(file).unwrap())
        } else {
            Box::new(TiffDecoder::new(file).unwrap())
        };
        assert_eq!(decoder.dimensions(), size);
        assert_eq!(decoder.orientation().unwrap(), Orientation::NoTransforms);
        let profile =
            ColorProfile::new_from_slice(&decoder.icc_profile().unwrap().unwrap()).unwrap();
        assert_eq!(profile.color_space, DataColorSpace::Rgb);
        (DynamicImage::from_decoder(decoder).unwrap(), profile)
    };
    let (actual, actual_profile) = decode(actual);
    let (expected, expected_profile) = decode(expected);
    assert_eq!(actual.color(), expected.color());
    assert!(actual == expected, "decoded pixels differ for {format:?}");
    assert_eq!(
        actual_profile.colorant_matrix().v,
        expected_profile.colorant_matrix().v
    );
    assert_eq!(actual_profile.red_trc, expected_profile.red_trc);
    assert_eq!(actual_profile.green_trc, expected_profile.green_trc);
    assert_eq!(actual_profile.blue_trc, expected_profile.blue_trc);
}

#[test]
fn batch_matches_direct_export_for_presets_metering_and_all_formats() {
    let directory = tempfile::tempdir().unwrap();
    let dir = directory.path();
    let path = dir.join("photo.png");
    write_png(&path, true);
    let preset_path = dir.join("film.spektrafilm-preset.json");
    let mut settings = settings_with_grain();
    EditPreset {
        settings,
        raw_white_balance: Some(RawWhiteBalance::Tungsten),
    }
    .write(&preset_path, None, false)
    .unwrap();

    // The tagged PNG is sRGB even when the CLI requests a linear ProPhoto fallback.
    // CLI --auto-exposure overrides auto-exposure without overwriting preset camera_ev.
    let photo = Photo::open(&path, InputEncoding::Srgb).unwrap();
    settings.auto_exposure = AutoExposureSettings {
        enabled: true,
        method: MeteringMethod::HighlightWeighted,
    };
    let parameters = EditParameters {
        settings,
        input: EditInput::Raster(InputEncoding::Srgb),
        rotation: Rotation::None,
        crop: None,
        effect_seed: 0xbeef,
    };
    for format in ExportFormat::ALL {
        for space in [OutputColorSpace::DisplayP3, OutputColorSpace::ProPhotoRgb] {
            let actual_dir = dir.join(format!("{}-{}", format.id(), space.id()));
            run_export(
                &[
                    "--preset",
                    preset_path.to_str().unwrap(),
                    "--input-encoding=linear-prophoto",
                    "--raw-wb=5500:-15",
                    "--seed=0xbeef",
                    "--auto-exposure=highlight-weighted",
                    "--format",
                    format.id(),
                    "--color-space",
                    space.id(),
                    "--jobs=2",
                ],
                &path,
                &actual_dir,
            );
            let actual = actual_dir.join(format!("photo.{}", format.extension()));
            let expected = actual_dir.join(format!("reference.{}", format.extension()));
            direct_export(&photo, &expected, parameters, format, space);
            assert_export_matches(&actual, &expected, format, (29, 23));
        }
    }
}

#[test]
fn batch_matches_direct_export_for_record_rotation_crop_and_seed() {
    let directory = tempfile::tempdir().unwrap();
    let dir = directory.path();
    let source = dir.join("photo.png");
    write_png(&source, false);
    let record_path = dir.join("retouch.SPEKTRAFILM.JSON");
    let parameters = EditParameters {
        settings: settings_with_grain(),
        input: EditInput::Raster(InputEncoding::LinearSrgb),
        rotation: Rotation::Cw90,
        crop: Some(CropRect {
            x: 3,
            y: 6,
            width: 17,
            height: 19,
        }),
        effect_seed: 2436,
    };
    EditRecord {
        source: source.clone(),
        parameters,
    }
    .write(&record_path, false)
    .unwrap();
    let photo = Photo::open(&source, InputEncoding::LinearSrgb).unwrap();
    let format = ExportFormat::Tiff32F;
    let space = OutputColorSpace::ProPhotoRgb;
    run_export(&["-f", format.id(), "-c", space.id()], &record_path, dir);
    let expected = dir.join("reference.tiff");
    direct_export(&photo, &expected, parameters, format, space);
    assert_export_matches(&dir.join("retouch.tiff"), &expected, format, (17, 19));

    let nameless = dir.join(".spektrafilm.json");
    EditRecord { source, parameters }
        .write(&nameless, false)
        .unwrap();
    let Invocation::Cli(Command::Batch(batch)) = parse([
        OsString::from("batch"),
        OsString::from("-o"),
        dir.into(),
        nameless.into(),
    ])
    .unwrap() else {
        panic!("expected batch");
    };
    assert_eq!(batch.run(), Ok(false));
    assert!(!dir.join(".tiff").exists());
    assert!(!dir.join(".spektrafilm.tiff").exists());
}

#[test]
fn batch_matches_direct_raw_export_when_fixture_is_available() {
    let Some(source) = std::env::var_os("SPEKTRAFILM_RAW_FIXTURES")
        .map(PathBuf::from)
        .map(|path| path.join("ricoh-portrait.DNG"))
        .filter(|path| path.is_file())
    else {
        return;
    };
    let directory = tempfile::tempdir().unwrap();
    let dir = directory.path();
    let preset_path = dir.join("film.spektrafilm-preset.json");
    let settings = Settings {
        print_ev: 0.3,
        ..Settings::default()
    };
    EditPreset {
        settings,
        raw_white_balance: Some(RawWhiteBalance::Daylight),
    }
    .write(&preset_path, None, false)
    .unwrap();
    for (name, override_arg, balance) in [
        ("preset", None, RawWhiteBalance::Daylight),
        (
            "override",
            Some("--raw-wb=5500:-15"),
            RawWhiteBalance::Custom {
                kelvin: 5500,
                tint: -15,
            },
        ),
    ] {
        let mut args = vec!["--preset", preset_path.to_str().unwrap(), "--suffix", name];
        args.extend(override_arg);
        run_export(&args, &source, dir);
        let photo = Photo::open_with_raw(&source, InputEncoding::Srgb, balance).unwrap();
        let parameters = EditParameters {
            settings,
            input: EditInput::Raw(balance),
            rotation: Rotation::None,
            crop: None,
            effect_seed: 0,
        };
        let expected = dir.join(format!("reference-{name}.tiff"));
        direct_export(
            &photo,
            &expected,
            parameters,
            ExportFormat::Tiff16,
            OutputColorSpace::Srgb,
        );
        assert_export_matches(
            &dir.join(format!("ricoh-portrait{name}.tiff")),
            &expected,
            ExportFormat::Tiff16,
            (photo.width(), photo.height()),
        );
    }
}

#[test]
fn batch_auto_exposure_brightens_dark_photo_with_print_compensation_and_supports_off() {
    let directory = tempfile::tempdir().unwrap();
    let dir = directory.path();
    let path = dir.join("dark.png");
    let dark = RgbImage::from_fn(24, 18, |_, _| Rgb([36, 36, 36]));
    dark.save(&path).unwrap();

    let auto_dir = dir.join("auto");
    let off_dir = dir.join("off");
    run_export(&["-f", "jpeg"], &path, &auto_dir);
    run_export(&["-f", "jpeg", "--auto-exposure=off"], &path, &off_dir);

    let auto_img = image::open(auto_dir.join("dark.jpg")).unwrap().into_rgb8();
    let off_img = image::open(off_dir.join("dark.jpg")).unwrap().into_rgb8();
    let mean_luma = |img: &RgbImage| -> f64 {
        img.pixels()
            .map(|p| f64::from(p.0[0]) + f64::from(p.0[1]) + f64::from(p.0[2]))
            .sum::<f64>()
            / (img.pixels().len() as f64 * 3.0)
    };
    let auto_luma = mean_luma(&auto_img);
    let off_luma = mean_luma(&off_img);
    assert!(
        auto_luma > off_luma + 40.0,
        "default auto-exposure should lift a dark photo even with print_exposure_compensation=true (auto={auto_luma:.1}, off={off_luma:.1})"
    );
}
