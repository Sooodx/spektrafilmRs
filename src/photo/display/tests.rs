use super::*;
use crate::{
    engine::{Engine, OutputColorSpace, Settings},
    photo::{ExportFormat, ExportProgress, InputColor, InputEncoding, Photo, Rotation},
};
use image::{
    DynamicImage, ImageDecoder, Rgb, Rgb32FImage, Rgba,
    codecs::{jpeg::JpegDecoder, tiff::TiffDecoder},
};
use moxcms::ProfileText;
use std::io::BufReader;

#[test]
fn srgb_profile_preserves_rgba_to_one_code_value() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<DisplayProfile>();

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("monitor.icc");
    let mut profile = ColorProfile::new_srgb();
    profile.description = Some(ProfileText::PlainString("  Test   Monitor  ".into()));
    fs::write(&path, profile.encode().unwrap()).unwrap();
    let display = DisplayProfile::load(&path).unwrap();
    assert_eq!(display.name(), "Test Monitor");
    assert_eq!(display.path(), path);

    let original = RgbaImage::from_fn(129, 67, |x, y| {
        Rgba([(x * 3) as u8, (y * 5) as u8, (x + y) as u8, (x * y) as u8])
    });
    let mut image = original.clone();
    display.apply_rgba(&mut image);
    for (source, result) in original.pixels().zip(image.pixels()) {
        assert_eq!(result[3], source[3]);
        assert!((0..3).all(|channel| result[channel].abs_diff(source[channel]) <= 1));
    }
}

#[test]
fn display_p3_changes_canvas_and_leaves_export_bytes_identical() {
    let directory = tempfile::tempdir().unwrap();
    let mut p3 = ColorProfile::new_display_p3();
    p3.description = None;
    let path = directory.path().join("wide-gamut.icm");
    let profile_bytes = p3.encode().unwrap();
    fs::write(&path, &profile_bytes).unwrap();
    assert_eq!(DisplayProfile::load(&path).unwrap().name(), "wide-gamut");
    let display = DisplayProfile::from_icc_bytes(&profile_bytes, "P3").unwrap();
    let photo = Photo::from_raster(
        Rgb32FImage::from_pixel(11, 7, Rgb([1.0, 0.0, 0.0])),
        InputColor::Assumed(InputEncoding::LinearSrgb),
        32,
    );
    let engine = Engine::new(Settings::default()).unwrap();
    let formats = [
        ExportFormat::Jpeg,
        ExportFormat::Tiff16,
        ExportFormat::Tiff32F,
    ];
    let export = |format: ExportFormat| {
        let path = directory
            .path()
            .join(format!("export.{}", format.extension()));
        photo
            .export(
                &path,
                &engine,
                format,
                OutputColorSpace::Srgb,
                Rotation::None,
                None,
                true,
                &ExportProgress::default(),
            )
            .unwrap();
        let file = BufReader::new(File::open(&path).unwrap());
        let mut decoder: Box<dyn ImageDecoder> = match format {
            ExportFormat::Jpeg => Box::new(JpegDecoder::new(file).unwrap()),
            ExportFormat::Tiff16 | ExportFormat::Tiff32F => {
                Box::new(TiffDecoder::new(file).unwrap())
            }
            ExportFormat::Exr => unreachable!(),
        };
        let mut icc = decoder.icc_profile().unwrap().unwrap();
        // Zero the 12-byte ICC header creation timestamp so exports spanning a second boundary match.
        if icc.len() >= 36 {
            icc[24..36].fill(0);
        }
        let exif = decoder.exif_metadata().unwrap();
        let pixels = DynamicImage::from_decoder(decoder).unwrap();
        (pixels, icc, exif)
    };
    let before = formats.map(export);

    let mut preview = photo.preview(11, None);
    assert_eq!(preview[(0, 0)].0, [255, 0, 0, 255]);
    display.apply_rgba(&mut preview);
    let result = preview[(0, 0)];
    let expected = [234, 51, 35];
    assert!((0..3).all(|channel| result[channel].abs_diff(expected[channel]) <= 2));
    assert_eq!(result[3], 255);

    let after = formats.map(export);
    for (
        format,
        ((after_pixels, after_icc, after_exif), (before_pixels, before_icc, before_exif)),
    ) in formats.into_iter().zip(after.into_iter().zip(before))
    {
        assert!(
            after_pixels == before_pixels,
            "pixels differ for {format:?}"
        );
        assert_eq!(after_icc, before_icc, "ICC differs for {format:?}");
        assert_eq!(after_exif, before_exif, "EXIF differs for {format:?}");
    }
}

#[test]
fn rejects_empty_oversized_corrupt_and_non_rgb_profile_files() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("monitor.icc");
    let error = || DisplayProfile::load(&path).err().unwrap();
    assert!(error().contains("无法读取显示器 ICC 文件"));
    fs::write(&path, []).unwrap();
    assert!(error().contains("文件为空"));
    File::options()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(MAX_DISPLAY_ICC_BYTES + 1)
        .unwrap();
    assert!(error().contains("16 MiB"));
    fs::write(&path, b"invalid profile").unwrap();
    assert!(error().contains("无效的显示器 ICC 配置"));
    let gray = ColorProfile::new_gray_with_gamma(2.2);
    fs::write(&path, gray.encode().unwrap()).unwrap();
    assert_eq!(error(), "显示器配置必须是 RGB ICC 文件");
    assert!(
        DisplayProfile::load(dir.path())
            .err()
            .unwrap()
            .contains("普通文件")
    );
}
