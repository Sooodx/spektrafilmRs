use super::*;
use std::fs;

#[test]
fn routes_supported_extensions_and_reports_raw_errors() {
    for path in [
        "image.dng",
        "image.DnG",
        "image.cr2",
        "image.CR2",
        "image.rw2",
        "image.Rw2",
    ] {
        assert!(is_raw_path(Path::new(path)));
    }
    for path in [
        "image",
        "image.DNG.tif",
        "image.RW2.tiff",
        "image.nef",
        "image.jpg",
    ] {
        assert!(!is_raw_path(Path::new(path)));
    }

    let dir = tempfile::tempdir().unwrap();
    let raw = dir.path().join("broken.DNG");
    let error = |path: &Path, balance| {
        Photo::open_with_raw(path, InputEncoding::Srgb, balance)
            .err()
            .unwrap()
    };
    assert!(error(&raw, RawWhiteBalance::Camera).contains("无法解码 RAW"));
    for (kelvin, tint) in [(2499, 0), (10001, 0), (6504, -101), (6504, 101)] {
        assert!(error(&raw, RawWhiteBalance::Custom { kelvin, tint }).contains("2500–10000 K"));
    }
    fs::write(&raw, b"not a DNG file").unwrap();
    assert!(error(&raw, RawWhiteBalance::Daylight).contains("无法解码 RAW"));
    let cr2 = dir.path().join("renamed.CR2");
    fs::rename(&raw, &cr2).unwrap();
    assert!(error(&cr2, RawWhiteBalance::Camera).contains("Canon CR2 扩展名不符"));

    let unicode_raw = dir.path().join("中文样片.DNG");
    assert!(error(&unicode_raw, RawWhiteBalance::Camera).contains("无法解码 RAW"));
    assert!(error(Path::new("bad\0name.dng"), RawWhiteBalance::Camera).contains("包含空字节"));
}

#[test]
fn rw2_rejects_tiff_and_other_raw_headers() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("renamed.RW2");
    image::RgbImage::new(8, 8)
        .save_with_format(&path, ImageFormat::Tiff)
        .unwrap();
    let error = || Photo::open(&path, InputEncoding::Srgb).err().unwrap();
    assert!(error().contains("Panasonic RW2 扩展名不符"));

    for prefix in [
        b"II\x2a\x00\x10\x00\x00\x00CR\x02\x00".as_slice(),
        b"II\x55\x00\x08\x00\x00\x00\x22\x00", // Older Panasonic RAW
        b"II\x55\x00\x18\x00\x00\x00",         // Missing the RW2/RWL signature
    ] {
        let mut header = [0; 24];
        header[..prefix.len()].copy_from_slice(prefix);
        fs::write(&path, header).unwrap();
        assert!(error().contains("Panasonic RW2 扩展名不符"));
    }

    fs::write(&path, b"II\x55\x00").unwrap();
    assert!(error().contains("无法读取 Panasonic RW2 文件"));
}

#[test]
#[ignore = "requires the CC0 RAW fixtures in SPEKTRAFILM_RAW_FIXTURES"]
fn real_raw_matches_python_reference() {
    let fixtures = std::env::var_os("SPEKTRAFILM_RAW_FIXTURES").unwrap();
    assert_raw_reference(
        Path::new(&fixtures),
        &[
            ("color-target.CR2", (5634, 3752), "EOS 5D Mark II"),
            ("ricoh-portrait.DNG", (2748, 3672), "GXR S10"),
        ],
        &[
            ("camera", RawWhiteBalance::Camera),
            ("daylight", RawWhiteBalance::Daylight),
            ("tungsten", RawWhiteBalance::Tungsten),
            (
                "custom",
                RawWhiteBalance::Custom {
                    kelvin: 5200,
                    tint: -70,
                },
            ),
        ],
    );
}

#[test]
#[ignore = "requires the CC0 raw.pixls.us samples 1569, 4096 and 3755 in SPEKTRAFILM_RW2_FIXTURES"]
fn real_rw2_matches_python_reference() {
    let fixtures = std::env::var_os("SPEKTRAFILM_RW2_FIXTURES").unwrap();
    assert_raw_reference(
        Path::new(&fixtures),
        &[
            ("dmc-gx80.RW2", (4608, 3464), "DMC-GX80"),
            ("dc-s5.Rw2", (6024, 4016), "DC-S5"),
            // EXIF orientation 8 rotates the landscape sensor image counterclockwise.
            ("dmc-fz70.rw2", (3472, 4624), "DMC-FZ70"),
        ],
        &[
            ("camera", RawWhiteBalance::Camera),
            ("daylight", RawWhiteBalance::Daylight),
        ],
    );
}

fn assert_raw_reference(
    fixtures: &Path,
    samples: &[(&str, (u32, u32), &str)],
    modes: &[(&str, RawWhiteBalance)],
) {
    use crate::engine::Settings;

    let dir = tempfile::tempdir().unwrap();
    let tiff = dir.path().join("print.tiff");
    let engine = Engine::new(Settings::default()).unwrap();
    // Python 3bb2c2d, rawpy 0.26.1 / LibRaw 0.22.0 and Colour 0.4.7.
    let reference = include_str!("raw_reference.csv");
    for &(name, size, model) in samples {
        let path = fixtures.join(name);
        for &(mode, balance) in modes {
            let photo = if balance == RawWhiteBalance::Camera {
                Photo::open(&path, InputEncoding::Srgb)
            } else {
                Photo::open_with_raw(&path, InputEncoding::LinearProPhoto, balance)
            }
            .unwrap();
            assert_eq!((photo.width(), photo.height()), size);
            assert!(matches!(photo.input_color, InputColor::RawAces));
            assert_eq!(photo.bits_per_channel, 16);
            let metadata = photo.raw_metadata().unwrap();
            assert_eq!(metadata.camera_model.as_deref(), Some(model));
            assert!(!metadata.camera_wb_fallback);
            assert_raw_exif(&photo, name, model);

            let export = (balance == RawWhiteBalance::Camera).then(|| {
                let progress = ExportProgress::default();
                photo
                    .export(
                        &tiff,
                        &engine,
                        ExportFormat::Tiff16,
                        OutputColorSpace::Srgb,
                        Rotation::None,
                        None,
                        true,
                        &progress,
                    )
                    .unwrap();
                assert_eq!(progress.rows(), size.1);
                assert_eq!(
                    PhotoExif::read(std::io::BufReader::new(fs::File::open(&tiff).unwrap()))
                        .as_ref(),
                    Some(&photo.exif),
                );
                let mut decoder = image::codecs::tiff::TiffDecoder::new(std::io::BufReader::new(
                    fs::File::open(&tiff).unwrap(),
                ))
                .unwrap();
                assert!(decoder.icc_profile().unwrap().is_some());
                assert_eq!(
                    decoder.orientation().unwrap(),
                    image::metadata::Orientation::NoTransforms
                );
                let DynamicImage::ImageRgb16(image) = DynamicImage::from_decoder(decoder).unwrap()
                else {
                    panic!("expected RGB16 TIFF");
                };
                assert_eq!(image.dimensions(), size);
                image
            });

            let mut count = 0;
            for row in reference.lines().skip(1) {
                let columns: Vec<_> = row.split(',').collect();
                let [image, wb, patch, x, y, r, g, b, pr, pg, pb] = columns[..] else {
                    panic!("invalid reference row: {row}");
                };
                if image != name || wb != mode {
                    continue;
                }
                count += 1;
                let point = (x.parse().unwrap(), y.parse().unwrap());
                let linear = photo.linear[point].0.map(f64::from);
                let parse = |value: &str| value.parse::<f64>().unwrap();
                let expected = [r, g, b].map(parse);
                let print_expected = [pr, pg, pb].map(parse);
                let print = export.as_ref().map_or_else(
                    || engine.pixel(linear),
                    |export| export[point].0.map(|value| f64::from(value) / 65535.0),
                );
                for channel in 0..3 {
                    assert!(
                        (linear[channel] - expected[channel]).abs() < 5e-7,
                        "{name} {mode} {patch} at {point:?}: {linear:?} vs {expected:?}"
                    );
                    assert!(
                        (print[channel] - print_expected[channel]).abs() < 1.0 / 65535.0,
                        "{name} {mode} {patch} at {point:?}: {print:?} vs {print_expected:?}"
                    );
                }
            }
            assert!(count > 0, "missing reference for {name} {mode}");
        }
    }
}

fn assert_raw_exif(photo: &Photo, name: &str, model: &str) {
    let (make, iso, shutter, aperture, focal_length) = match name {
        "color-target.CR2" => ("Canon", 100, 1.6, 80, 500),
        "ricoh-portrait.DNG" => ("Ricoh", 100, 1.0 / 217.0, 63, 153),
        "dmc-gx80.RW2" => ("Panasonic", 200, 1.0 / 500.0, 35, 140),
        "dc-s5.Rw2" => ("Panasonic", 640, 1.0 / 20.0, 80, 600),
        "dmc-fz70.rw2" => ("Panasonic", 100, 1.0 / 100.0, 71, 95),
        _ => panic!("unexpected RAW fixture {name}"),
    };
    let exif = &photo.exif;
    assert_eq!(exif.make.as_deref(), Some(make));
    assert_eq!(exif.model.as_deref(), Some(model));
    assert_eq!(exif.iso, Some(iso));
    assert_eq!(exif.f_number, Some((aperture, 10)));
    assert_eq!(exif.focal_length, Some((focal_length, 10)));
    let (n, d) = exif.exposure_time.unwrap();
    assert!((f64::from(n) / f64::from(d) - shutter).abs() < 2e-6);
    let date = exif.date_time_original.as_deref().unwrap();
    assert_eq!(date.len(), 19);
    assert_eq!(&date[4..5], ":");
    assert_eq!(&date[10..11], " ");
    assert!(
        photo
            .exif_summary()
            .unwrap()
            .contains(&format!("ISO {iso}"))
    );
    if name == "color-target.CR2" {
        assert_eq!(exif.lens_model.as_deref(), Some("EF 50mm f/1.8 STM"));
    }
}

#[test]
#[ignore = "requires the Ricoh DNG fixture with its AsShotNeutral tag removed"]
fn missing_camera_white_balance_uses_daylight_and_reports_fallback() {
    let dir = std::env::var_os("SPEKTRAFILM_RAW_FIXTURES").unwrap();
    let path = Path::new(&dir).join("ricoh-portrait-no-camera-wb.DNG");
    let camera = Photo::open(&path, InputEncoding::Srgb).unwrap();
    let daylight =
        Photo::open_with_raw(&path, InputEncoding::Srgb, RawWhiteBalance::Daylight).unwrap();
    assert!(camera.raw_metadata().unwrap().camera_wb_fallback);
    assert!(!daylight.raw_metadata().unwrap().camera_wb_fallback);
    assert_eq!(camera.linear, daylight.linear);
}
