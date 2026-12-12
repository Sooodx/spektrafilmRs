use super::*;
use crate::engine::render::cgroup_available_memory_from;
use crate::engine::{OutputPath, ScannerSettings, Settings, SpatialSettings, encode_srgb};
use image::{
    ExtendedColorType,
    codecs::{png::PngEncoder, tiff::TiffEncoder},
};

fn preview_photo() -> Photo {
    Photo {
        linear: Rgb32FImage::from_fn(43, 31, |x, y| {
            Rgb([
                x as f32 / 27.0,
                y as f32 / 24.0 - 0.15,
                ((x + y) % 7) as f32 / 7.0,
            ])
        }),
        preview_cache: PreviewCache::default(),
        raw_metadata: None,
        exif: PhotoExif::default(),
        input_color: InputColor::Assumed(InputEncoding::LinearSrgb),
        bits_per_channel: 16,
    }
}

#[test]
fn export_progress_prefers_render_reports_and_falls_back_to_encoded_rows() {
    let progress = ExportProgress::default();
    assert_eq!(progress.progress_per_mille(100), 0);
    progress.rows.store(35, Ordering::Relaxed);
    assert_eq!(progress.progress_per_mille(100), 349);
    progress.rows.store(100, Ordering::Relaxed);
    assert_eq!(progress.progress_per_mille(100), 1000);

    let progress = ExportProgress::default();
    for ((per_mille, rows_completed), expected) in [
        ((0, 0), (0, 0)),
        ((321, 0), (321, 0)),
        ((999, 100), (999, 100)),
        ((900, 40), (999, 100)),
        ((1000, 100), (1000, 100)),
    ] {
        progress.report_render(ProgressUpdate {
            per_mille,
            rows_completed,
        });
        assert_eq!(
            (progress.progress_per_mille(100), progress.rows()),
            expected
        );
    }
}

#[test]
fn auto_exposure_uses_the_active_crop() {
    let mut photo = preview_photo();
    photo.linear = Rgb32FImage::from_fn(50, 17, |x, _| Rgb([if x < 25 { 0.72 } else { 0.025 }; 3]));
    let left = CropRect::full(25, 17);
    let right = CropRect { x: 25, ..left };
    let measure = |crop| {
        photo.measure_auto_exposure(Rotation::None, Some(crop), MeteringMethod::CenterWeighted)
    };
    assert!(measure(left).unwrap() < 0.0);
    assert!(measure(right).unwrap() > 0.0);
    assert!(measure(CropRect { x: 26, ..right }).is_err());
    assert!(measure(CropRect { width: 0, ..left }).is_err());
    assert!(
        photo
            .measure_auto_exposure(Rotation::Cw90, Some(right), MeteringMethod::CenterWeighted)
            .is_err()
    );
}

#[test]
fn auto_exposure_matches_an_independently_rotated_photo() {
    let photo = preview_photo();
    let crop = CropRect {
        x: 7,
        y: 3,
        width: 19,
        height: 21,
    };
    for (rotation, linear) in [
        (Rotation::Cw90, image::imageops::rotate90(&photo.linear)),
        (Rotation::R180, image::imageops::rotate180(&photo.linear)),
        (Rotation::Cw270, image::imageops::rotate270(&photo.linear)),
    ] {
        for rect in [crop, CropRect::full(linear.width(), linear.height())] {
            let cropped =
                image::imageops::crop_imm(&linear, rect.x, rect.y, rect.width, rect.height)
                    .to_image();
            let samples: Vec<_> = cropped.pixels().map(|p| p.0.map(f64::from)).collect();
            for method in MeteringMethod::ALL {
                let expected = measure_auto_exposure_ev(
                    &samples,
                    rect.width as usize,
                    rect.height as usize,
                    method,
                );
                let actual = photo
                    .measure_auto_exposure(rotation, Some(rect), method)
                    .unwrap();
                assert_eq!(actual, expected, "{rotation:?}, {rect:?}, {method:?}");
            }
        }
    }
}

#[test]
fn auto_exposure_downsamples_only_the_active_crop() {
    let mut photo = preview_photo();
    let crop = CropRect {
        x: 80,
        y: 32,
        width: 512,
        height: 256,
    };
    let pixel = |x, y| Rgb([((x + 3 * y) % 13) as f32 / 14.0; 3]);
    photo.linear = Rgb32FImage::from_fn(900, 362, |x, y| {
        if (crop.x..crop.x + crop.width).contains(&x) && (crop.y..crop.y + crop.height).contains(&y)
        {
            pixel((x - crop.x) / 2, (y - crop.y) / 2)
        } else {
            Rgb([3.0; 3])
        }
    });
    let expected = Rgb32FImage::from_fn(256, 128, pixel);
    let samples: Vec<_> = expected.pixels().map(|p| p.0.map(f64::from)).collect();
    let method = MeteringMethod::Partial;
    assert_eq!(
        photo
            .measure_auto_exposure(Rotation::None, Some(crop), method)
            .unwrap(),
        measure_auto_exposure_ev(&samples, 256, 128, method),
    );
}

#[test]
fn rotation_maps_asymmetric_pixels_and_crops_in_both_directions() {
    let image = image::GrayImage::from_raw(3, 2, vec![0, 1, 2, 3, 4, 5]).unwrap();
    let crop = CropRect {
        x: 1,
        y: 0,
        width: 2,
        height: 1,
    };
    assert_eq!(
        crop.rotate_cw(3, 2),
        CropRect {
            x: 1,
            y: 1,
            width: 1,
            height: 2
        }
    );
    assert_eq!(
        crop.rotate_ccw(3, 2),
        CropRect {
            x: 0,
            y: 0,
            width: 1,
            height: 2
        }
    );
    for (rotation, expected) in [
        (Rotation::None, [0, 1, 2, 3, 4, 5]),
        (Rotation::Cw90, [3, 0, 4, 1, 5, 2]),
        (Rotation::R180, [5, 4, 3, 2, 1, 0]),
        (Rotation::Cw270, [2, 5, 1, 4, 0, 3]),
    ] {
        let (width, height) = rotation.dimensions(3, 2);
        for y in 0..height {
            for x in 0..width {
                let source = rotation.source_pixel(x, y, 3, 2);
                assert_eq!(image[source][0], expected[(y * width + x) as usize]);
            }
        }
        assert_eq!(rotation.rotate_cw().rotate_ccw(), rotation);
        assert_eq!(rotation.rotate_ccw().rotate_cw(), rotation);
    }
    assert_eq!(crop.rotate_cw(3, 2).rotate_ccw(2, 3), crop);
    assert_eq!(crop.rotate_ccw(3, 2).rotate_cw(2, 3), crop);
}

#[test]
fn rotated_previews_regions_and_exports_match_physically_rotated_input() {
    let photo = preview_photo();
    let engine = Engine::new(Settings::default()).unwrap();
    let cancelled = AtomicBool::new(false);
    let directory = tempfile::tempdir().unwrap();
    let crop = CropRect {
        x: 4,
        y: 5,
        width: 23,
        height: 21,
    };

    for (rotation, linear) in [
        (Rotation::None, photo.linear.clone()),
        (Rotation::Cw90, image::imageops::rotate90(&photo.linear)),
        (Rotation::R180, image::imageops::rotate180(&photo.linear)),
        (Rotation::Cw270, image::imageops::rotate270(&photo.linear)),
    ] {
        let mut reference = preview_photo();
        reference.linear = linear;
        assert_eq!(
            photo.rotated_dimensions(rotation),
            (reference.width(), reference.height())
        );
        for max_side in [100, 13] {
            for engine in [None, Some(&engine)] {
                let actual =
                    photo.preview_cancellable(max_side, rotation, Some(crop), engine, &cancelled);
                let expected = reference.preview_cancellable(
                    max_side,
                    Rotation::None,
                    Some(crop),
                    engine,
                    &cancelled,
                );
                assert_eq!(
                    actual.unwrap(),
                    expected.unwrap(),
                    "{rotation:?}, {max_side}"
                );
            }
        }
        for stride in [1, 3] {
            let region = PreviewRegion {
                x: -1,
                y: 2,
                width: 25,
                height: 22,
                stride,
            };
            let actual =
                photo.preview_region(rotation, Some(crop), region, Some(&engine), &cancelled);
            let expected = reference.preview_region(
                Rotation::None,
                Some(crop),
                region,
                Some(&engine),
                &cancelled,
            );
            assert_eq!(
                actual.unwrap(),
                expected.unwrap(),
                "{rotation:?}, stride {stride}"
            );
        }
        for format in [ExportFormat::Tiff16, ExportFormat::Jpeg] {
            let actual = directory
                .path()
                .join("actual")
                .with_extension(format.extension());
            let expected = directory
                .path()
                .join("expected")
                .with_extension(format.extension());
            let progress = ExportProgress::default();
            photo
                .export(
                    &actual,
                    &engine,
                    format,
                    OutputColorSpace::Srgb,
                    rotation,
                    Some(crop),
                    true,
                    &progress,
                )
                .unwrap();
            assert_eq!(progress.rows(), crop.height);
            reference
                .export(
                    &expected,
                    &engine,
                    format,
                    OutputColorSpace::Srgb,
                    Rotation::None,
                    Some(crop),
                    true,
                    &ExportProgress::default(),
                )
                .unwrap();
            // Compare decoded pixels, since ICC metadata includes a creation timestamp.
            assert_eq!(
                image::open(actual).unwrap(),
                image::open(expected).unwrap(),
                "{rotation:?}"
            );
        }
    }

    let crop = Some(CropRect {
        x: 5,
        y: 31,
        width: 17,
        height: 12,
    });
    assert!(
        photo
            .preview_cancellable(100, Rotation::None, crop, None, &cancelled)
            .is_none()
    );
    assert_eq!(
        photo
            .preview_cancellable(100, Rotation::Cw90, crop, None, &cancelled)
            .unwrap()
            .dimensions(),
        (17, 12)
    );
}

#[test]
fn cancelled_spatial_previews_skip_sampling_and_cached_development() {
    let photo = preview_photo();
    let engine = Engine::new(Settings {
        spatial: SpatialSettings {
            halation_enabled: true,
            scatter_enabled: true,
            dir_diffusion_enabled: true,
            grain_enabled: true,
            print_glare_enabled: true,
            ..SpatialSettings::default()
        },
        ..Settings::default()
    })
    .unwrap();
    let cancelled = AtomicBool::new(true);
    let region = PreviewRegion {
        x: 0,
        y: 0,
        width: 12,
        height: 11,
        stride: 1,
    };
    assert!(
        photo
            .preview_cancellable(19, Rotation::Cw90, None, Some(&engine), &cancelled)
            .is_none()
    );
    assert!(
        photo
            .preview_region(Rotation::Cw90, None, region, Some(&engine), &cancelled)
            .is_none()
    );
}

#[test]
fn rotated_glare_only_overview_preserves_native_resolution() {
    let photo = preview_photo();
    let engine = Engine::new(Settings {
        spatial: SpatialSettings {
            print_glare_enabled: true,
            ..SpatialSettings::default()
        },
        ..Settings::default()
    })
    .unwrap();
    let rotation = Rotation::Cw270;
    let cancelled = AtomicBool::new(false);
    let crop = CropRect {
        x: 2,
        y: 7,
        width: 21,
        height: 23,
    };
    let region = PreviewRegion {
        x: 0,
        y: 0,
        width: crop.width,
        height: crop.height,
        stride: 1,
    };
    let overview = photo
        .preview_cancellable(800, rotation, Some(crop), Some(&engine), &cancelled)
        .unwrap();
    let region = photo
        .preview_region(rotation, Some(crop), region, Some(&engine), &cancelled)
        .unwrap();
    assert_eq!(overview, region);
}

#[test]
fn whole_preview_cache_is_local_to_each_decoded_input() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("input.png");
    let other_path = dir.path().join("other.png");
    image::RgbImage::from_pixel(9, 5, Rgb([128, 217, 31]))
        .save(&path)
        .unwrap();
    image::RgbImage::from_pixel(9, 5, Rgb([31, 166, 194]))
        .save(&other_path)
        .unwrap();
    let engine = Engine::new(Settings::default()).unwrap();
    let srgb = Photo::open(&path, InputEncoding::Srgb).unwrap();
    let srgb_preview = srgb.preview(6, Some(&engine));
    for photo in [
        Photo::open(&path, InputEncoding::LinearSrgb).unwrap(),
        Photo::open(&other_path, InputEncoding::Srgb).unwrap(),
    ] {
        assert_ne!(photo.preview(6, Some(&engine)), srgb_preview);
    }
}

#[test]
fn native_region_matches_full_render_including_source_edges() {
    let photo = Photo {
        linear: Rgb32FImage::from_fn(19, 13, |x, y| {
            Rgb([x as f32 / 19.0, y as f32 / 13.0, ((x + y) % 7) as f32 / 7.0])
        }),
        preview_cache: PreviewCache::default(),
        raw_metadata: None,
        exif: PhotoExif::default(),
        input_color: InputColor::Assumed(InputEncoding::LinearSrgb),
        bits_per_channel: 16,
    };
    let engine = Engine::new(Settings {
        print_ev: 0.75,
        ..Settings::default()
    })
    .unwrap();
    let rendered = render_target(
        &photo,
        Rotation::None,
        photo.rotated_full_rect(Rotation::None),
        &engine,
        ExportTarget::rgb8(OutputColorSpace::Srgb),
    );
    let original = photo.preview(19, None);
    let whole_print = photo.preview(19, Some(&engine));
    let cancelled = AtomicBool::new(false);
    for (x, y) in [(-1, -1), (7, 4), (13, 8)] {
        let region = PreviewRegion {
            x,
            y,
            width: 8,
            height: 7,
            stride: 1,
        };
        let source_tile = photo
            .preview_region(Rotation::None, None, region, None, &cancelled)
            .unwrap();
        let print_tile = photo
            .preview_region(Rotation::None, None, region, Some(&engine), &cancelled)
            .unwrap();
        for (dx, dy, pixel) in source_tile.enumerate_pixels() {
            let sx = (x + i64::from(dx)).clamp(0, 18) as u32;
            let sy = (y + i64::from(dy)).clamp(0, 12) as u32;
            assert_eq!(*pixel, original[(sx, sy)]);
            assert_eq!(print_tile[(dx, dy)], whole_print[(sx, sy)]);
            assert_eq!(&print_tile[(dx, dy)].0[..3], &rendered[(sx, sy)].0);
        }
    }
    cancelled.store(true, Ordering::Relaxed);
    let region = PreviewRegion {
        x: 0,
        y: 0,
        width: 8,
        height: 7,
        stride: 1,
    };
    assert!(
        photo
            .preview_region(Rotation::None, None, region, Some(&engine), &cancelled)
            .is_none()
    );
    assert!(
        photo
            .preview_cancellable(19, Rotation::None, None, Some(&engine), &cancelled)
            .is_none()
    );
}

#[test]
fn subnative_region_averages_linear_pixels_and_repeats_partial_edges() {
    let photo = Photo {
        linear: Rgb32FImage::from_fn(5, 3, |x, y| Rgb([(x + y) as f32 / 8.0; 3])),
        preview_cache: PreviewCache::default(),
        raw_metadata: None,
        exif: PhotoExif::default(),
        input_color: InputColor::Assumed(InputEncoding::LinearSrgb),
        bits_per_channel: 16,
    };
    let tile = photo
        .preview_region(
            Rotation::None,
            None,
            PreviewRegion {
                x: 1,
                y: 0,
                width: 3,
                height: 3,
                stride: 2,
            },
            None,
            &AtomicBool::new(false),
        )
        .unwrap();
    let encoded = |value| (encode_srgb(value) * 255.0).round() as u8;
    assert_eq!(tile[(0, 0)][0], encoded(3.0 / 8.0));
    assert_eq!(tile[(1, 1)][0], encoded(6.0 / 8.0));
    assert_eq!(tile[(1, 1)], tile[(2, 2)]);
}

#[test]
fn crop_validation_checks_dimensions_origin_and_overflow() {
    let full = CropRect::full(12, 8);
    assert_eq!(full.validate_for(12, 8), Ok(None));
    let crop = CropRect {
        x: 2,
        y: 3,
        width: 10,
        height: 5,
    };
    assert_eq!(crop.validate_for(12, 8), Ok(Some(crop)));
    for bad in [
        CropRect { width: 0, ..crop },
        CropRect { height: 0, ..crop },
    ] {
        assert_eq!(
            bad.validate_for(12, 8),
            Err("裁切区域宽高必须大于 0".into())
        );
    }
    for bad in [
        CropRect { x: 3, ..crop },
        CropRect { y: 4, ..crop },
        CropRect {
            x: u32::MAX,
            ..crop
        },
        CropRect {
            y: u32::MAX,
            ..crop
        },
    ] {
        assert_eq!(bad.validate_for(12, 8), Err("裁切区域超出原图范围".into()));
    }
    assert_eq!(
        CropRect::full(u32::MAX, u32::MAX).validate_for(u32::MAX, u32::MAX),
        Ok(None)
    );
}

#[test]
fn cropped_native_tile_and_export_use_the_same_pixels() {
    let photo = preview_photo();
    let crop = CropRect {
        x: 6,
        y: 4,
        width: 11,
        height: 7,
    };
    let engine = Engine::new(Settings::default()).unwrap();
    let cancelled = AtomicBool::new(false);
    let region = PreviewRegion {
        x: 0,
        y: 0,
        width: crop.width,
        height: crop.height,
        stride: 1,
    };
    let tile = photo
        .preview_region(
            Rotation::None,
            Some(crop),
            region,
            Some(&engine),
            &cancelled,
        )
        .unwrap();
    let overview = photo
        .preview_cancellable(100, Rotation::None, Some(crop), Some(&engine), &cancelled)
        .unwrap();
    assert_eq!(tile, overview);
    let directory = tempfile::tempdir().unwrap();
    for format in [ExportFormat::Tiff16, ExportFormat::Jpeg] {
        let path = directory
            .path()
            .join("print")
            .with_extension(format.extension());
        let progress = ExportProgress::default();
        photo
            .export(
                &path,
                &engine,
                format,
                OutputColorSpace::Srgb,
                Rotation::None,
                Some(crop),
                false,
                &progress,
            )
            .unwrap();
        let saved = image::open(path).unwrap();
        assert_eq!((saved.width(), saved.height()), (crop.width, crop.height));
        assert_eq!(progress.rows(), crop.height);
        if format == ExportFormat::Tiff16 {
            let rgb = saved.into_rgb16();
            for (x, y, pixel) in rgb.enumerate_pixels() {
                let original = photo.linear[(crop.x + x, crop.y + y)].0.map(f64::from);
                let print = engine.pixel(original).map(|v| v.clamp(0.0, 1.0));
                assert_eq!(
                    pixel.0,
                    print.map(|v| (65535.0 * v.clamp(0., 1.)).round() as u16)
                );
                assert_eq!(
                    &tile[(x, y)].0[..3],
                    &pixel.0.map(|v| ((u32::from(v) + 128) / 257) as u8)
                );
            }
        }
    }
}

fn spatial_hdr_photo(source_width: u32) -> (Photo, CropRect) {
    let mut photo = preview_photo();
    let crop = CropRect {
        x: 11,
        y: 3,
        width: 1040,
        height: 25,
    };
    photo.linear = Rgb32FImage::from_fn(source_width, 35, |x, y| {
        if !(crop.x..crop.x + crop.width).contains(&x)
            || !(crop.y..crop.y + crop.height).contains(&y)
        {
            return Rgb([50.0, 0.0, 20.0]);
        }
        let seam = if y % 11 < 5 { 256 } else { 512 };
        if x - crop.x < seam + y % 5 - 2 {
            Rgb([4.0, 3.0, 2.0])
        } else {
            Rgb([0.02, 0.027, 0.013])
        }
    });
    (photo, crop)
}

pub(super) fn render_target<Q: crate::engine::render::PixelMap>(
    photo: &Photo,
    rotation: Rotation,
    crop: CropRect,
    engine: &Engine,
    target: ExportTarget<Q>,
) -> ImageBuffer<Q::Pixel, Vec<<Q::Pixel as image::Pixel>::Subpixel>> {
    let dir = tempfile::tempdir().unwrap();
    Export::bind(engine, photo.grid(rotation, crop, Some(engine)))
        .unwrap()
        .render(
            target,
            ExportResources {
                memory_headroom: Some(0),
                scratch_dir: dir.path(),
            },
            &AtomicBool::new(false),
            &|_| {},
        )
        .unwrap()
}

fn check_spatial_hdr_tiles(
    photo: &Photo,
    rotation: Rotation,
    crop: CropRect,
    engine: &Engine,
    case: &str,
) {
    let cancelled = AtomicBool::new(false);
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("edge.tif");
    let progress = ExportProgress::default();
    photo
        .export(
            &path,
            engine,
            ExportFormat::Tiff16,
            OutputColorSpace::Srgb,
            rotation,
            Some(crop),
            true,
            &progress,
        )
        .unwrap();
    assert_eq!(progress.rows(), crop.height);
    let tiff = image::open(path).unwrap().into_rgb16();
    let overview = photo
        .preview_cancellable(crop.width, rotation, Some(crop), Some(engine), &cancelled)
        .unwrap();
    let mut max_8bit_error = 0;
    for x in (0..crop.width).step_by(256) {
        let width = 256.min(crop.width - x);
        let region = PreviewRegion {
            x: i64::from(x) - 1,
            y: -1,
            width: width + 2,
            height: crop.height + 2,
            stride: 1,
        };
        let tile = photo
            .preview_region(rotation, Some(crop), region, Some(engine), &cancelled)
            .unwrap();
        for (tx, ty, pixel) in tile.enumerate_pixels() {
            let px = (x + tx).saturating_sub(1).min(crop.width - 1);
            let py = ty.saturating_sub(1).min(crop.height - 1);
            let exported = tiff[(px, py)].0.map(|v| ((u32::from(v) + 128) / 257) as u8);
            assert_eq!(pixel, overview.get_pixel(px, py));
            for (tile, output) in pixel.0.into_iter().zip(exported) {
                max_8bit_error = max_8bit_error.max(tile.abs_diff(output));
            }
        }
    }
    assert_eq!(max_8bit_error, 0, "{case}");
}

#[test]
fn scanner_unsharp_tiles_and_float_files_match_rotated_render() {
    use exr::prelude::read_first_rgba_layer_from_file;

    let cancelled = AtomicBool::new(false);
    let directory = tempfile::tempdir().unwrap();
    let rotation = Rotation::Cw90;
    for (spatial, width, height) in [(false, 1040, 27), (true, 27, 1040)] {
        let crop = CropRect {
            x: 3,
            y: 5,
            width,
            height,
        };
        let mut photo = preview_photo();
        photo.linear = Rgb32FImage::from_fn(height + 9, width + 8, |x, y| {
            let (along, across) = if spatial { (x, y) } else { (width + 7 - y, x) };
            let edge = if across % 11 < 5 { 259 } else { 514 };
            if along < edge + across % 5 {
                Rgb([1.1, 0.7, 0.22])
            } else {
                Rgb([0.02, 0.027, 0.013])
            }
        });
        let sigma = if spatial { 3.5 } else { 5.0 };
        let amount = if spatial { 1.2 } else { 3.0 };
        let engine = Engine::new(Settings {
            film: if spatial { 4 } else { 0 },
            output_path: if spatial {
                OutputPath::DirectScan
            } else {
                OutputPath::Print
            },
            scanner: ScannerSettings {
                white_correction: spatial,
                black_correction: spatial,
                unsharp_enabled: true,
                unsharp_sigma: sigma,
                unsharp_amount: amount,
                ..ScannerSettings::default()
            },
            spatial: SpatialSettings {
                halation_enabled: spatial,
                film_format_mm: 65.0,
                ..SpatialSettings::default()
            },
            ..Settings::default()
        })
        .unwrap();
        let preview = photo
            .preview_cancellable(1040, rotation, Some(crop), Some(&engine), &cancelled)
            .unwrap();
        for y in (0..height).step_by(256) {
            for x in (0..width).step_by(256) {
                let region = PreviewRegion {
                    x: i64::from(x),
                    y: i64::from(y),
                    width: 256.min(width - x),
                    height: 256.min(height - y),
                    stride: 1,
                };
                let tile = photo
                    .preview_region(rotation, Some(crop), region, Some(&engine), &cancelled)
                    .unwrap();
                for (tx, ty, pixel) in tile.enumerate_pixels() {
                    assert_eq!(pixel, preview.get_pixel(x + tx, y + ty));
                }
            }
        }

        let space = OutputColorSpace::DisplayP3;
        let expected = render_target(
            &photo,
            rotation,
            crop,
            &engine,
            ExportTarget::linear_rgb32f(space),
        );

        for format in [ExportFormat::Tiff32F, ExportFormat::Exr] {
            let path = directory
                .path()
                .join(format!("{spatial}.{}", format.extension()));
            photo
                .export(
                    &path,
                    &engine,
                    format,
                    space,
                    rotation,
                    Some(crop),
                    false,
                    &ExportProgress::default(),
                )
                .unwrap();
            let decoded = if format == ExportFormat::Exr {
                read_first_rgba_layer_from_file(
                    &path,
                    |size, _| Rgb32FImage::new(size.width() as u32, size.height() as u32),
                    |image, pos, (r, g, b, _): (f32, f32, f32, f32)| {
                        image.put_pixel(pos.x() as u32, pos.y() as u32, Rgb([r, g, b]));
                    },
                )
                .unwrap()
                .layer_data
                .channel_data
                .pixels
            } else {
                image::open(path).unwrap().into_rgb32f()
            };
            assert_eq!(decoded.dimensions(), (width, height));
            assert_eq!(decoded, expected);
        }
    }
}

#[test]
fn rotated_spatial_tiles_match_cropped_tiff_without_seams() {
    let (mut photo, crop) = spatial_hdr_photo(1080);
    photo.linear = image::imageops::rotate90(&photo.linear);
    let engine = Engine::new_with_seed(
        Settings {
            film: 10,
            spatial: SpatialSettings {
                film_format_mm: 20.0,
                halation_enabled: true,
                halation_amount: 2.0,
                grain_enabled: true,
                print_glare_enabled: true,
                ..SpatialSettings::default()
            },
            ..Settings::default()
        },
        117,
    )
    .unwrap();

    for (rotation, case) in [(Rotation::Cw90, "90°"), (Rotation::Cw270, "270°")] {
        check_spatial_hdr_tiles(&photo, rotation, crop, &engine, case);
    }
}

#[test]
fn batch_three_hdr_tiles_match_cropped_full_frame_and_tiff_export() {
    let (photo, crop) = spatial_hdr_photo(1080);
    for (dir_diffusion_enabled, print_glare_enabled, other_effects, case) in [
        (true, false, false, "DIR diffusion"),
        (false, true, false, "Print glare"),
        (true, true, true, "All five spatial effects"),
    ] {
        let engine = Engine::new_with_seed(
            Settings {
                film: 10,
                camera_ev: 0.4,
                spatial: SpatialSettings {
                    film_format_mm: 20.0,
                    halation_enabled: other_effects,
                    halation_amount: 4.0,
                    halation_scale: 1.3,
                    scatter_enabled: other_effects,
                    scatter_amount: 0.8,
                    scatter_scale: 3.0,
                    grain_enabled: other_effects,
                    grain_sublayers: true,
                    dir_diffusion_enabled,
                    print_glare_enabled,
                    print_glare_percent: 0.15,
                    ..SpatialSettings::default()
                },
                ..Settings::default()
            },
            0x1234_5678_9abc_def0,
        )
        .unwrap();
        check_spatial_hdr_tiles(&photo, Rotation::None, crop, &engine, case);
    }
}

#[test]
fn spatial_hdr_tiles_match_cropped_full_frame_and_tiff_export() {
    let (photo, crop) = spatial_hdr_photo(1080);
    for (film_format_mm, halation_scale) in [(120.0, 2.0), (20.0, 1.3)] {
        let engine = Engine::new(Settings {
            film: 10,
            camera_ev: 0.4,
            spatial: SpatialSettings {
                film_format_mm,
                halation_enabled: true,
                halation_amount: 4.0,
                halation_scale,
                scatter_enabled: true,
                scatter_amount: 0.8,
                scatter_scale: 3.0,
                ..SpatialSettings::default()
            },
            ..Settings::default()
        })
        .unwrap();
        check_spatial_hdr_tiles(&photo, Rotation::None, crop, &engine, "HDR filming effects");
    }
}

#[test]
fn grain_hdr_tiles_match_cropped_full_frame_and_tiff_export() {
    for (source_width, film_format_mm, grain_sublayers, filming, case) in [
        (1080, 35.0, false, false, "Single-layer grain"),
        (20_000, 8.0, true, false, "Dye clouds and micro-structure"),
        (1080, 20.0, true, true, "Dye clouds, halation and scatter"),
    ] {
        let (photo, crop) = spatial_hdr_photo(source_width);
        let engine = Engine::new_with_seed(
            Settings {
                film: 10,
                camera_ev: 0.4,
                spatial: SpatialSettings {
                    film_format_mm,
                    halation_enabled: filming,
                    halation_amount: 4.0,
                    halation_scale: 1.3,
                    scatter_enabled: filming,
                    scatter_amount: 0.8,
                    scatter_scale: 3.0,
                    grain_enabled: true,
                    grain_sublayers,
                    ..SpatialSettings::default()
                },
                ..Settings::default()
            },
            0x1234_5678_9abc_def0,
        )
        .unwrap();
        check_spatial_hdr_tiles(&photo, Rotation::None, crop, &engine, case);
    }
}

#[test]
fn spatial_export_is_bit_exact_across_runs_and_thread_counts() {
    let (photo, crop) = spatial_hdr_photo(1080);
    let spatial = SpatialSettings {
        grain_enabled: true,
        halation_enabled: true,
        scatter_enabled: true,
        dir_diffusion_enabled: true,
        print_glare_enabled: true,
        ..SpatialSettings::default()
    };
    let settings = Settings {
        spatial,
        ..Settings::default()
    };
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let four = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let render = |pool: &rayon::ThreadPool, engine: &Engine| {
        pool.install(|| {
            render_target(
                &photo,
                Rotation::None,
                crop,
                engine,
                ExportTarget::linear_rgb32f(OutputColorSpace::Srgb),
            )
        })
    };
    let engine = Engine::new_with_seed(settings, 41).unwrap();
    let reference = render(&one, &engine);
    assert_eq!(reference, render(&one, &engine));
    assert_eq!(reference, render(&four, &engine));
    assert_ne!(
        reference,
        render(&four, &Engine::new_with_seed(settings, 42).unwrap())
    );

    let settings = Settings {
        spatial: SpatialSettings {
            grain_enabled: false,
            print_glare_enabled: false,
            ..spatial
        },
        ..settings
    };
    let baseline = Engine::new(settings).unwrap();
    let inactive = Engine::new_with_seed(settings, u64::MAX).unwrap();
    assert_eq!(render(&one, &baseline), render(&four, &inactive));
    println!(
        "All five effects determinism: {} float RGB components per render",
        reference.len()
    );
}

#[test]
fn direct_scan_ignores_glare_in_preview_regions_and_export() {
    let photo = preview_photo();
    let crop = CropRect {
        x: 3,
        y: 4,
        width: 32,
        height: 24,
    };
    let region = PreviewRegion {
        x: -1,
        y: 0,
        width: 20,
        height: 13,
        stride: 2,
    };
    let cancelled = AtomicBool::new(false);
    let settings = Settings {
        output_path: OutputPath::DirectScan,
        ..Settings::default()
    };
    let spatial = SpatialSettings {
        print_glare_enabled: true,
        print_glare_percent: 1.0,
        ..SpatialSettings::default()
    };
    let off = Engine::new(settings).unwrap();
    let on = Engine::new(Settings {
        spatial,
        ..settings
    })
    .unwrap();
    assert!(spatial.has_active_effects());
    for max_side in [23, 43] {
        let render = |engine| {
            photo
                .preview_cancellable(
                    max_side,
                    Rotation::None,
                    Some(crop),
                    Some(engine),
                    &cancelled,
                )
                .unwrap()
        };
        assert_eq!(render(&off), render(&on));
    }
    let tile = |engine| {
        photo
            .preview_region(Rotation::None, Some(crop), region, Some(engine), &cancelled)
            .unwrap()
    };
    assert_eq!(tile(&off), tile(&on));
    let export = |engine| {
        render_target(
            &photo,
            Rotation::None,
            crop,
            engine,
            ExportTarget::linear_rgb32f(OutputColorSpace::Srgb),
        )
    };
    assert_eq!(export(&off), export(&on));
}

#[test]
fn bypass_and_inactive_spatial_settings_keep_baseline_pixels() {
    let photo = preview_photo();
    let crop = CropRect {
        x: 2,
        y: 3,
        width: 30,
        height: 15,
    };
    let region = PreviewRegion {
        x: -1,
        y: 2,
        width: 31,
        height: 18,
        stride: 1,
    };
    let cancelled = AtomicBool::new(false);
    let baseline = Engine::new(Settings::default()).unwrap();
    let baseline_tile = photo
        .preview_region(
            Rotation::None,
            Some(crop),
            region,
            Some(&baseline),
            &cancelled,
        )
        .unwrap();
    let baseline_export = render_target(
        &photo,
        Rotation::None,
        crop,
        &baseline,
        ExportTarget::rgb16(OutputColorSpace::Srgb),
    );
    for spatial in [
        SpatialSettings::default(),
        SpatialSettings {
            film_format_mm: 120.0,
            halation_amount: 5.0,
            scatter_scale: 3.0,
            grain_size: 3.5,
            grain_blur: 1.5,
            grain_sublayers: false,
            ..SpatialSettings::default()
        },
        SpatialSettings {
            bypass: true,
            halation_enabled: true,
            scatter_enabled: true,
            grain_enabled: true,
            dir_diffusion_enabled: true,
            print_glare_enabled: true,
            ..SpatialSettings::default()
        },
    ] {
        let engine = Engine::new_with_seed(
            Settings {
                spatial,
                ..Settings::default()
            },
            0xfedc_ba98_7654_3210,
        )
        .unwrap();
        for max_side in [23, 40] {
            let expected = photo
                .preview_cancellable(
                    max_side,
                    Rotation::None,
                    Some(crop),
                    Some(&baseline),
                    &cancelled,
                )
                .unwrap();
            assert_eq!(
                photo
                    .preview_cancellable(
                        max_side,
                        Rotation::None,
                        Some(crop),
                        Some(&engine),
                        &cancelled
                    )
                    .unwrap(),
                expected
            );
        }
        assert_eq!(
            photo
                .preview_region(
                    Rotation::None,
                    Some(crop),
                    region,
                    Some(&engine),
                    &cancelled
                )
                .unwrap(),
            baseline_tile
        );
        assert_eq!(
            render_target(
                &photo,
                Rotation::None,
                crop,
                &engine,
                ExportTarget::rgb16(OutputColorSpace::Srgb)
            ),
            baseline_export,
        );
    }
}

#[test]
fn cropped_overview_and_strided_tile_do_not_sample_outside_the_crop() {
    let mut photo = preview_photo();
    let crop = CropRect {
        x: 3,
        y: 7,
        width: 7,
        height: 5,
    };
    let inside = Rgb([0.04, 0.18, 0.32]);
    photo.linear = Rgb32FImage::from_fn(13, 14, |x, y| {
        if (crop.x..crop.x + crop.width).contains(&x) && (crop.y..crop.y + crop.height).contains(&y)
        {
            inside
        } else {
            Rgb([4.0, 3.0, 2.0])
        }
    });
    let expected = inside
        .0
        .map(|v| (255.0 * encode_srgb(f64::from(v))).round() as u8);
    let cancelled = AtomicBool::new(false);
    for side in [3, 7] {
        let overview = photo
            .preview_cancellable(side, Rotation::None, Some(crop), None, &cancelled)
            .unwrap();
        assert_eq!(
            overview.dimensions(),
            if side == 3 { (3, 2) } else { (7, 5) }
        );
        assert!(overview.pixels().all(|p| p.0[..3] == expected));
    }
    let tile = photo
        .preview_region(
            Rotation::None,
            Some(crop),
            PreviewRegion {
                x: -2,
                y: -2,
                width: 8,
                height: 6,
                stride: 3,
            },
            None,
            &cancelled,
        )
        .unwrap();
    assert!(tile.pixels().all(|p| p.0[..3] == expected));
    let tile = photo
        .preview_region(
            Rotation::None,
            Some(crop),
            PreviewRegion {
                x: i64::MAX,
                y: i64::MAX,
                width: 2,
                height: 2,
                stride: 4,
            },
            None,
            &cancelled,
        )
        .unwrap();
    assert!(tile.pixels().all(|p| p.0[..3] == expected));
}

#[test]
fn cropped_density_cache_distinguishes_offsets_and_the_full_frame() {
    let photo = preview_photo();
    let engine = Engine::new(Settings::default()).unwrap();
    let cancelled = AtomicBool::new(false);
    let first = Some(CropRect {
        x: 1,
        y: 1,
        width: 15,
        height: 11,
    });
    let second = first.map(|rect| CropRect { x: 18, ..rect });
    let render = |crop| {
        photo
            .preview_cancellable(9, Rotation::None, crop, Some(&engine), &cancelled)
            .unwrap()
    };
    let first_render = render(first);
    assert_eq!(render(first), first_render);

    let second_render = render(second);
    assert_ne!(second_render, first_render);
    let full = render(None);
    assert_ne!(full, second_render);
    assert_eq!(render(first), first_render);
    assert_eq!(render(second), second_render);
    assert_eq!(render(Some(photo.rotated_full_rect(Rotation::None))), full);
}

#[test]
fn jpeg_size_limit_uses_crop_dimensions() {
    let mut photo = preview_photo();
    photo.linear = Rgb32FImage::from_pixel(65536, 1, Rgb([0.12, 0.26, 0.40]));
    let engine = Engine::new(Settings::default()).unwrap();
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("wide.jpg");
    assert_eq!(
        photo.export(
            &path,
            &engine,
            ExportFormat::Jpeg,
            OutputColorSpace::Srgb,
            Rotation::None,
            None,
            false,
            &ExportProgress::default()
        ),
        Err("JPEG 的宽和高不能超过 65535 像素".into()),
    );
    let crop = CropRect {
        x: 65530,
        y: 0,
        width: 6,
        height: 1,
    };
    let progress = ExportProgress::default();
    photo
        .export(
            &path,
            &engine,
            ExportFormat::Jpeg,
            OutputColorSpace::Srgb,
            Rotation::None,
            Some(crop),
            false,
            &progress,
        )
        .unwrap();
    let saved = image::open(path).unwrap();
    assert_eq!((saved.width(), saved.height()), (6, 1));
    assert_eq!(progress.rows(), 1);
}

#[test]
fn untagged_input_keeps_extended_linear_values_and_decodes_srgb_once() {
    let mut gray = Rgb32FImage::from_pixel(2, 2, Rgb([0.5; 3]));
    convert_input(&mut gray, InputEncoding::Srgb, None).unwrap();
    assert!((gray[(1, 1)][0] - 0.21404114).abs() < 1e-6);
    let mut wide = Rgb32FImage::from_pixel(1, 1, Rgb([1.0, 0.0, 0.0]));
    convert_input(&mut wide, InputEncoding::LinearProPhoto, None).unwrap();
    assert!(wide[(0, 0)][0] > 2.0 && wide[(0, 0)][1] < 0.);
}

#[test]
fn tagged_srgb_takes_precedence_over_manual_assumption() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tagged.png");
    let icc = ColorProfile::new_srgb().encode().unwrap();
    let mut encoder = PngEncoder::new(std::fs::File::create(&path).unwrap());
    encoder.set_icc_profile(icc).unwrap();
    let samples = [128, 217, 31];
    encoder
        .write_image(&samples, 1, 1, ExtendedColorType::Rgb8)
        .unwrap();
    let photo = Photo::open(&path, InputEncoding::LinearProPhoto).unwrap();
    assert_eq!(photo.bits_per_channel, 8);
    assert!(matches!(
        photo.input_color,
        InputColor::Embedded { linear: false, .. }
    ));
    for (value, encoded) in photo.linear[(0, 0)].0.into_iter().zip(samples) {
        let expected = decode_srgb(f32::from(encoded) / 255.);
        assert!((value - expected).abs() < 1.5e-4, "{value} != {expected}");
    }
    assert_eq!(photo.preview(1, None)[(0, 0)].0, [128, 217, 31, 255]);
}

#[test]
fn labels_gamma_one_icc_curves_as_linear_only_for_all_three_channels() {
    for (blue_gamma, expected) in [(0x0100, "ICC 线性"), (0x0200, "ICC 配置曲线")] {
        let mut profile = ColorProfile::new_pro_photo_rgb();
        profile.cicp = None;
        profile.red_trc = Some(ToneReprCurve::Lut(vec![0x0100]));
        profile.green_trc = profile.red_trc.clone();
        profile.blue_trc = Some(ToneReprCurve::Lut(vec![blue_gamma]));
        let icc = profile.encode().unwrap();
        let mut rgb = Rgb32FImage::from_pixel(1, 1, Rgb([0.5; 3]));
        let color = convert_input(&mut rgb, InputEncoding::Srgb, Some(&icc)).unwrap();
        assert!(color.label().ends_with(expected), "{}", color.label());
    }
}

#[test]
fn tagged_linear_prophoto_preserves_out_of_gamut_values() {
    let mut profile = ColorProfile::new_pro_photo_rgb();
    let curve = Some(ToneReprCurve::Parametric(vec![1.]));
    profile.red_trc = curve.clone();
    profile.green_trc = curve.clone();
    profile.blue_trc = curve;
    profile.cicp = None;
    let icc = profile.encode().unwrap();
    let mut rgb = Rgb32FImage::from_pixel(1, 1, Rgb([1., 0., 0.]));
    let color = convert_input(&mut rgb, InputEncoding::Srgb, Some(&icc)).unwrap();
    assert!(matches!(color, InputColor::Embedded { linear: true, .. }));
    assert!(
        rgb[(0, 0)][0] > 1. && rgb[(0, 0)][1] < 0.,
        "{:?}",
        rgb[(0, 0)]
    );
}

#[test]
fn rejects_bad_icc_unsupported_icc_and_corrupt_input() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bad.tif");
    let gray_icc = ColorProfile::new_gray_with_gamma(2.2).encode().unwrap();
    for (icc, message) in [
        (vec![0; 128], "无效的 ICC 配置"),
        (gray_icc, "目前仅支持 RGB ICC 配置"),
    ] {
        let mut encoder = TiffEncoder::new(std::fs::File::create(&path).unwrap());
        encoder.set_icc_profile(icc).unwrap();
        encoder
            .write_image(&[255; 3], 1, 1, ExtendedColorType::Rgb8)
            .unwrap();
        let error = Photo::open(&path, InputEncoding::Srgb)
            .err()
            .expect("bad ICC accepted");
        assert!(error.contains(message), "{error}");
    }
    std::fs::write(&path, b"corrupt TIFF").unwrap();
    assert!(Photo::open(&path, InputEncoding::Srgb).is_err());
}

#[test]
fn encoded_and_linear_tiffs_agree_to_quantization() {
    let dir = tempfile::tempdir().unwrap();
    let mut linearized = Vec::new();
    let ramp = [0.0, 0.001, 0.02, 0.18, 0.53, 1.0];
    for encoding in [InputEncoding::LinearSrgb, InputEncoding::Srgb] {
        let path = dir.path().join("ramp.tif");
        let samples: Vec<u16> = ramp
            .into_iter()
            .map(|value| {
                let value = if encoding == InputEncoding::Srgb {
                    encode_srgb(value)
                } else {
                    value
                };
                (65535. * value).round() as u16
            })
            .collect();
        let image = DynamicImage::ImageLuma16(
            ImageBuffer::from_raw(ramp.len() as u32, 1, samples).unwrap(),
        );
        image.save(&path).unwrap();
        let photo = Photo::open(&path, encoding).unwrap();
        assert_eq!(photo.bits_per_channel, 16);
        linearized.push(photo.linear);
    }
    for (linear, encoded) in linearized[0].pixels().zip(linearized[1].pixels()) {
        assert!(
            (linear[0] - encoded[0]).abs() <= 2.5e-5,
            "{linear:?} != {encoded:?}"
        );
    }
}

#[test]
fn full_resolution_export_agrees_with_preview_and_can_be_reopened() {
    let photo = Photo {
        linear: ImageBuffer::from_pixel(4, 2, Rgb([0.18, 0.32, 0.12])),
        preview_cache: PreviewCache::default(),
        raw_metadata: None,
        exif: PhotoExif::default(),
        input_color: InputColor::Assumed(InputEncoding::LinearSrgb),
        bits_per_channel: 16,
    };
    let engine = Engine::new(Settings::default()).unwrap();
    let preview = photo.preview(2, Some(&engine));
    assert_eq!(preview.dimensions(), (2, 1));
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("print.tif");
    let progress = ExportProgress::default();
    photo
        .export(
            &path,
            &engine,
            ExportFormat::Tiff16,
            OutputColorSpace::Srgb,
            Rotation::None,
            None,
            true,
            &progress,
        )
        .unwrap();
    assert_eq!(progress.rows(), 2);
    assert_eq!(image::open(&path).unwrap().color(), image::ColorType::Rgb16);
    let reopened = Photo::open(&path, InputEncoding::LinearSrgb).unwrap();
    assert!(matches!(reopened.input_color, InputColor::Embedded { .. }));
    assert_eq!((reopened.width(), reopened.height()), (4, 2));
    let output = reopened.preview(4, None);
    for i in 0..3 {
        assert!(
            output[(3, 1)][i].abs_diff(preview[(1, 0)][i]) <= 1,
            "output {:?}, preview {:?}, decoded {:?}, stored {:?}",
            output[(3, 1)],
            preview[(1, 0)],
            reopened.linear[(0, 0)],
            image::open(&path).unwrap().into_rgb16()[(0, 0)]
        );
    }

    let jpeg = dir.path().join("print.JPEG");
    photo
        .export(
            &jpeg,
            &engine,
            ExportFormat::Jpeg,
            OutputColorSpace::Srgb,
            Rotation::None,
            None,
            true,
            &ExportProgress::default(),
        )
        .unwrap();
    let reopened = Photo::open(&jpeg, InputEncoding::LinearSrgb).unwrap();
    assert_eq!(
        (
            reopened.width(),
            reopened.height(),
            reopened.bits_per_channel
        ),
        (4, 2, 8)
    );
    assert!(matches!(reopened.input_color, InputColor::Embedded { .. }));
    let output = reopened.preview(4, None);
    for channel in 0..3 {
        assert!(output[(3, 1)][channel].abs_diff(preview[(1, 0)][channel]) <= 3);
    }

    let target = dir.path().join("existing.tif");
    let existing = b"keep existing file";
    std::fs::write(&target, existing).unwrap();
    assert!(
        photo
            .export(
                &target,
                &engine,
                ExportFormat::Jpeg,
                OutputColorSpace::Srgb,
                Rotation::None,
                None,
                true,
                &ExportProgress::default()
            )
            .is_err()
    );
    let cancelled = ExportProgress::default();
    cancelled.cancel();
    assert_eq!(
        photo.export(
            &target,
            &engine,
            ExportFormat::Tiff16,
            OutputColorSpace::Srgb,
            Rotation::None,
            None,
            true,
            &cancelled
        ),
        Err(CANCELLED.into())
    );
    assert!(
        photo
            .export(
                &target,
                &engine,
                ExportFormat::Tiff16,
                OutputColorSpace::Srgb,
                Rotation::None,
                None,
                false,
                &ExportProgress::default()
            )
            .is_err()
    );
    assert_eq!(std::fs::read(&target).unwrap(), existing);
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 3);
}

#[test]
fn all_export_formats_and_spaces_round_trip_a_rotated_crop() {
    use exr::prelude::{Compression, MetaData, SampleType, read_first_rgba_layer_from_file};

    let mut photo = preview_photo();
    photo.linear = Rgb32FImage::from_fn(43, 31, |x, y| {
        Rgb([0.12 + x as f32 / 91., 0.13 + y as f32 / 107., 0.26])
    });
    let rotation = Rotation::Cw90;
    let crop = CropRect {
        x: 3,
        y: 5,
        width: 24,
        height: 32,
    };
    let directory = tempfile::tempdir().unwrap();
    for (spatial, unsharp) in [(false, false), (true, false), (true, true)] {
        let engine = Engine::new_with_seed(
            Settings {
                spatial: SpatialSettings {
                    halation_enabled: spatial,
                    print_glare_enabled: spatial,
                    print_glare_percent: 0.5,
                    ..SpatialSettings::default()
                },
                scanner: ScannerSettings {
                    unsharp_enabled: unsharp,
                    ..ScannerSettings::default()
                },
                ..Settings::default()
            },
            14,
        )
        .unwrap();
        for space in OutputColorSpace::ALL {
            let expected_linear = render_target(
                &photo,
                rotation,
                crop,
                &engine,
                ExportTarget::linear_rgb32f(space),
            );
            let expected_encoded = photo
                .render_cell_cancellable(
                    crop.width.max(crop.height),
                    rotation,
                    Some(crop),
                    &engine,
                    space,
                    &AtomicBool::new(false),
                )
                .unwrap();
            let mut round_trips = Vec::new();
            for format in ExportFormat::ALL {
                let path = directory.path().join(format!(
                    "{}-{}-{spatial}-{unsharp}.{}",
                    space.id(),
                    format.id(),
                    format.extension(),
                ));
                let progress = ExportProgress::default();
                photo
                    .export(
                        &path,
                        &engine,
                        format,
                        space,
                        rotation,
                        Some(crop),
                        false,
                        &progress,
                    )
                    .unwrap();
                assert_eq!(progress.rows(), crop.height);
                let reopened = Photo::open(&path, InputEncoding::Srgb).unwrap();
                assert_eq!(reopened.linear.dimensions(), (crop.width, crop.height));
                assert!(matches!(
                    reopened.input_color,
                    InputColor::Embedded { linear, .. } if linear == format.is_linear()
                ));
                if format == ExportFormat::Exr {
                    let metadata = MetaData::read_from_file(&path, true).unwrap();
                    assert_eq!(metadata.headers.len(), 1);
                    let header = &metadata.headers[0];
                    assert_eq!(header.compression, Compression::ZIP16);
                    assert_eq!(header.channels.list.len(), 3);
                    assert_eq!(header.channels.uniform_sample_type, Some(SampleType::F32));
                    let tag = header.shared_attributes.chromaticities.unwrap();
                    let xy = [tag.red, tag.green, tag.blue, tag.white];
                    assert_eq!(
                        xy.map(|p| [p.x(), p.y()]),
                        space.chromaticities().map(|p| p.map(|v| v as f32))
                    );
                    let decoded = read_first_rgba_layer_from_file(
                        &path,
                        |size, _| Rgb32FImage::new(size.width() as u32, size.height() as u32),
                        |image, pos, (r, g, b, _): (f32, f32, f32, f32)| {
                            image.put_pixel(pos.x() as u32, pos.y() as u32, Rgb([r, g, b]));
                        },
                    )
                    .unwrap();
                    assert_eq!(decoded.layer_data.channel_data.pixels, expected_linear);
                    assert_eq!(reopened.bits_per_channel, 32);
                    assert_eq!(
                        reopened.input_color.label(),
                        format!("OpenEXR · {} · 线性", space.label())
                    );
                } else {
                    let file = std::io::BufReader::new(std::fs::File::open(&path).unwrap());
                    let mut decoder: Box<dyn ImageDecoder> = if format == ExportFormat::Jpeg {
                        Box::new(image::codecs::jpeg::JpegDecoder::new(file).unwrap())
                    } else {
                        Box::new(image::codecs::tiff::TiffDecoder::new(file).unwrap())
                    };
                    let icc = decoder.icc_profile().unwrap().unwrap();
                    let profile = ColorProfile::new_from_slice(&icc).unwrap();
                    let expected_profile = output_profile(space, format.is_linear());
                    let actual_colorants = profile.colorant_matrix().v;
                    let expected_colorants = expected_profile.colorant_matrix().v;
                    for (actual, expected) in actual_colorants
                        .into_iter()
                        .flatten()
                        .zip(expected_colorants.into_iter().flatten())
                    {
                        assert!(
                            (actual - expected).abs() < 1.6e-5,
                            "{space:?}: {actual} != {expected}"
                        );
                    }
                    if format.is_linear() || space == OutputColorSpace::DisplayP3 {
                        assert!(profile.cicp.is_none());
                    }
                    let bits = match format {
                        ExportFormat::Tiff16 => {
                            assert_eq!(decoder.color_type(), image::ColorType::Rgb16);
                            let decoded = DynamicImage::from_decoder(decoder).unwrap().into_rgb16();
                            for (x, y, pixel) in decoded.enumerate_pixels() {
                                let expected = expected_encoded[(x, y)].0;
                                assert!(
                                    pixel
                                        .0
                                        .into_iter()
                                        .zip(expected)
                                        .all(|(a, b)| a.abs_diff(b) <= 1)
                                );
                            }
                            16
                        }
                        ExportFormat::Tiff32F => {
                            assert_eq!(decoder.color_type(), image::ColorType::Rgb32F);
                            for curve in [profile.red_trc, profile.green_trc, profile.blue_trc] {
                                assert!(
                                    matches!(curve, Some(ToneReprCurve::Lut(ref lut)) if lut.is_empty())
                                );
                            }
                            let decoded =
                                DynamicImage::from_decoder(decoder).unwrap().into_rgb32f();
                            assert_eq!(decoded, expected_linear);
                            32
                        }
                        ExportFormat::Jpeg => {
                            assert_eq!(decoder.color_type(), image::ColorType::Rgb8);
                            8
                        }
                        ExportFormat::Exr => unreachable!(),
                    };
                    assert_eq!(reopened.bits_per_channel, bits);
                }
                round_trips.push((format, reopened.linear));
            }

            let (_, linear_tiff) = round_trips
                .iter()
                .find(|(format, _)| *format == ExportFormat::Tiff32F)
                .unwrap();
            for (format, reopened) in &round_trips {
                let error = linear_tiff
                    .as_raw()
                    .iter()
                    .zip(reopened.as_raw())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                let limit = match format {
                    ExportFormat::Jpeg if unsharp => 0.04,
                    ExportFormat::Jpeg => 0.028,
                    ExportFormat::Tiff16 | ExportFormat::Exr => 2e-4,
                    ExportFormat::Tiff32F => 0.0,
                };
                assert!(
                    error <= limit,
                    "{space:?} {format:?}, spatial={spatial}, unsharp={unsharp}: {error:e}"
                );
            }
        }
    }
}

#[test]
fn encoded_prophoto_and_rec2020_icc_decode_the_expected_curves() {
    for (space, samples, encode_fn) in [
        (
            OutputColorSpace::ProPhotoRgb,
            [0.00025, 0.001, 0.0019, 0.002, 0.003, 0.18, 0.6],
            (|v: f32| {
                if v < 1.0 / 512.0 {
                    16.0 * v
                } else {
                    v.powf(1.0 / 1.8)
                }
            }) as fn(f32) -> f32,
        ),
        (
            OutputColorSpace::Rec2020,
            [0.001, 0.01, 0.0179, 0.0181, 0.022, 0.18, 0.6],
            |v| {
                if v < 0.018 {
                    4.5 * v
                } else {
                    1.099 * v.powf(0.45) - 0.099
                }
            },
        ),
    ] {
        let icc = output_profile(space, false).encode().unwrap();
        let source = ColorProfile::new_from_slice(&icc).unwrap();
        let target =
            ColorProfile::new_from_slice(&output_profile(space, true).encode().unwrap()).unwrap();
        let transform = source
            .create_transform_f32(
                Layout::Rgb,
                &target,
                Layout::Rgb,
                TransformOptions::default(),
            )
            .unwrap();
        let encoded: Vec<_> = samples.iter().flat_map(|&v| [encode_fn(v); 3]).collect();
        let mut decoded = vec![0.0; encoded.len()];
        transform.transform(&encoded, &mut decoded).unwrap();
        for (actual, expected) in decoded
            .into_iter()
            .zip(samples.into_iter().flat_map(|v| [v; 3]))
        {
            assert!(
                (actual - expected).abs() < 4e-5,
                "{space:?}: {actual} != {expected}"
            );
        }
    }
}

#[test]
fn openexr_chromaticities_convert_extended_values_to_linear_srgb() {
    use exr::meta::attribute::Chromaticities;
    use exr::prelude::{Image, SpecificChannels, Vec2, WritableImage};

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("input.EXR");
    let value = [-0.025_f32, 0.3, 1.25];
    // Independent colour-science Bradford conversion using f32 header coordinates.
    let expected = [
        value,
        [-0.098_105_55, 0.313_668_52, 1.349_742],
        [-0.154_465_6, 0.3, 1.290_782_5],
        [-0.308_866_98, 0.332_546_98, 1.368_692_2],
        [-0.652_565_9, 0.371_588_47, 1.406_516_8],
        [-0.333_237_47, 0.332_312_43, 1.403_124_8],
    ];
    let cases = OutputColorSpace::ALL
        .into_iter()
        .map(|space| (space.chromaticities(), space.label()))
        .chain([(
            [
                [0.713, 0.293],
                [0.165, 0.83],
                [0.128, 0.044],
                [0.32168, 0.33767],
            ],
            "自定义原色",
        )]);
    for ((xy, name), expected) in cases.zip(expected) {
        let [r, g, b] = value;
        let mut image = Image::from_channels((1, 1), SpecificChannels::rgb(move |_| (r, g, b)));
        let [red, green, blue, white] = xy.map(|[x, y]| Vec2(x as f32, y as f32));
        image.attributes.chromaticities = Some(Chromaticities {
            red,
            green,
            blue,
            white,
        });
        image.write().to_file(&path).unwrap();
        let photo = Photo::open(&path, InputEncoding::LinearProPhoto).unwrap();
        assert_eq!(photo.bits_per_channel, 32);
        assert_eq!(
            photo.input_color.label(),
            format!("OpenEXR · {name} · 线性")
        );
        for (actual, expected) in photo.linear[(0, 0)].0.into_iter().zip(expected) {
            assert!(
                (actual - expected).abs() < 2e-7,
                "{name}: {actual} != {expected}"
            );
        }
    }
}

#[test]
fn openexr_half_and_untagged_import_and_invalid_samples() {
    use exr::prelude::{f16, write_rgba_file};

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("untagged.data");
    let expected = [-0.0625, 0.375, 1.75];
    let [r, g, b] = expected.map(f16::from_f32);
    write_rgba_file(&path, 2, 1, |_, _| (r, g, b, f16::ONE)).unwrap();
    let photo = Photo::open(&path, InputEncoding::Srgb).unwrap();
    assert_eq!(photo.bits_per_channel, 16);
    assert_eq!(photo.linear[(1, 0)].0, expected);
    assert_eq!(photo.input_color.label(), "OpenEXR · 默认 Rec.709 · 线性");

    for (samples, error) in [
        ([0.25, 0.3, 1.0, 0.999], TRANSPARENT_INPUT),
        ([f32::NAN, 0.3, 1.0, 1.0], NON_FINITE_INPUT),
        ([0.25, f32::INFINITY, 1.0, 1.0], NON_FINITE_INPUT),
        ([0.25, 0.3, 1.0, f32::NEG_INFINITY], NON_FINITE_INPUT),
    ] {
        let [r, g, b, a] = samples;
        write_rgba_file(&path, 1, 1, |_, _| (r, g, b, a)).unwrap();
        assert_eq!(
            Photo::open(&path, InputEncoding::Srgb).err().as_deref(),
            Some(error)
        );
    }
}

#[test]
fn openexr_rejects_duplicate_chunk_offsets_that_hide_pixels() {
    use exr::{
        meta::MetaData,
        prelude::{Encoding, Image, SpecificChannels, Vec2, WritableImage},
    };

    let mut bytes = Cursor::new(Vec::new());
    let image = Image::from_encoded_channels(
        (5, 32),
        Encoding::SMALL_LOSSLESS,
        SpecificChannels::rgba(|Vec2(_, y)| {
            let alpha = if y < 16 { 1.0_f32 } else { 0.5 };
            (0.25_f32, 0.5_f32, 2.0_f32, alpha)
        }),
    );
    image.write().to_buffered(&mut bytes).unwrap();
    bytes.set_position(0);
    let metadata = MetaData::read_from_buffered(&mut bytes, false).unwrap();
    assert_eq!(metadata.headers[0].chunk_count, 2);
    let offset_table = bytes.position() as usize;
    let mut bytes = bytes.into_inner();

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("duplicate.exr");
    std::fs::write(&path, &bytes).unwrap();
    assert_eq!(
        Photo::open(&path, InputEncoding::Srgb).err().as_deref(),
        Some(TRANSPARENT_INPUT)
    );

    // Redirect the second ZIP scanline block to the valid first block.
    bytes.copy_within(offset_table..offset_table + 8, offset_table + 8);
    std::fs::write(&path, bytes).unwrap();
    assert_eq!(
        Photo::open(&path, InputEncoding::Srgb).err().as_deref(),
        Some("OpenEXR 像素块不完整或存在重复覆盖")
    );
}

#[test]
fn opaque_float_tiff_preserves_extended_values_and_rejects_invalid_samples() {
    use image::Rgba;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("float.tiff");
    let save = |value: [f32; 4]| {
        let mut encoder = TiffEncoder::new(std::fs::File::create(&path).unwrap());
        encoder
            .set_icc_profile(
                output_profile(OutputColorSpace::DisplayP3, true)
                    .encode()
                    .unwrap(),
            )
            .unwrap();
        DynamicImage::ImageRgba32F(ImageBuffer::from_pixel(2, 1, Rgba(value)))
            .write_with_encoder(encoder)
            .unwrap();
    };
    save([-0.025, 0.3, 1.25, 1.0]);
    let photo = Photo::open(&path, InputEncoding::Srgb).unwrap();
    assert_eq!(photo.bits_per_channel, 32);
    assert_eq!(photo.input_color.label(), "Display P3 (linear) · ICC 线性");
    let expected = [-0.098_105_55, 0.313_668_52, 1.349_742];
    for (actual, expected) in photo.linear[(1, 0)].0.into_iter().zip(expected) {
        assert!((actual - expected).abs() < 2e-4, "{actual} != {expected}");
    }
    for (value, error) in [
        ([0.0, 0.1, 0.2, 0.5], TRANSPARENT_INPUT),
        ([0.0, f32::NAN, 0.2, 1.0], NON_FINITE_INPUT),
        ([0.0, 0.1, f32::INFINITY, 1.0], NON_FINITE_INPUT),
        ([0.0, 0.1, 0.2, f32::NAN], NON_FINITE_INPUT),
    ] {
        save(value);
        assert_eq!(
            Photo::open(&path, InputEncoding::Srgb).err().as_deref(),
            Some(error)
        );
    }
}

#[test]
fn float_export_is_atomic_with_cancellation_and_no_clobber() {
    let photo = preview_photo();
    let engine = Engine::new(Settings::default()).unwrap();
    let dir = tempfile::tempdir().unwrap();
    for format in [ExportFormat::Tiff32F, ExportFormat::Exr] {
        let path = dir
            .path()
            .join("existing")
            .with_extension(format.extension());
        std::fs::write(&path, b"existing file").unwrap();
        let export = |replace, progress| {
            photo.export(
                &path,
                &engine,
                format,
                OutputColorSpace::Rec2020,
                Rotation::None,
                None,
                replace,
                progress,
            )
        };
        let cancelled = ExportProgress::default();
        cancelled.cancel();
        assert_eq!(export(true, &cancelled), Err(CANCELLED.into()));
        assert_eq!(cancelled.rows(), 0);
        let progress = ExportProgress::default();
        assert!(export(false, &progress).is_err());
        assert_eq!(progress.rows(), photo.height());
        assert_eq!(std::fs::read(&path).unwrap(), b"existing file");
        export(true, &ExportProgress::default()).unwrap();
        assert_eq!(
            Photo::open(&path, InputEncoding::Srgb)
                .unwrap()
                .bits_per_channel,
            32
        );
    }
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 2);
}

#[test]
fn cancelling_diffusion_export_after_work_starts_preserves_target() {
    use crate::engine::{DiffusionFilterFamily, DiffusionFilterSettings};
    use std::time::{Duration, Instant};

    let photo = Photo::from_raster(
        Rgb32FImage::from_pixel(2600, 1800, Rgb([0.2, 0.3, 0.4])),
        InputColor::Assumed(InputEncoding::LinearSrgb),
        32,
    );
    let engine = Engine::new(Settings {
        spatial: SpatialSettings {
            camera_diffusion: DiffusionFilterSettings {
                enabled: true,
                family: DiffusionFilterFamily::CineBloom,
                strength: 0.5,
                spatial_scale: 0.65,
                halo_warmth: 0.2,
            },
            halation_enabled: true,
            ..SpatialSettings::default()
        },
        ..Settings::default()
    })
    .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let target = dir.path().join("existing.tif");
    std::fs::write(&target, b"existing file").unwrap();
    let progress = ExportProgress::default();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    std::thread::scope(|scope| {
        let export = scope.spawn(|| {
            pool.install(|| {
                photo.export(
                    &target,
                    &engine,
                    ExportFormat::Tiff16,
                    OutputColorSpace::Srgb,
                    Rotation::None,
                    None,
                    true,
                    &progress,
                )
            })
        });
        let deadline = Instant::now() + Duration::from_secs(10);
        while progress.progress_per_mille(photo.height()) == 0
            && !export.is_finished()
            && Instant::now() < deadline
        {
            std::thread::sleep(Duration::from_millis(2));
        }
        let before_cancel = progress.progress_per_mille(photo.height());
        let rows_before_cancel = progress.rows();
        progress.cancel();
        assert_eq!(export.join().unwrap(), Err(CANCELLED.into()));
        assert!((1..1000).contains(&before_cancel));
        assert_eq!(rows_before_cancel, 0);
    });
    assert_eq!(std::fs::read(&target).unwrap(), b"existing file");
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
}

#[test]
fn cancelling_during_encoding_discards_each_export() {
    struct CancelOnWrite<'a> {
        file: &'a mut File,
        progress: &'a ExportProgress,
    }

    impl Write for CancelOnWrite<'_> {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            assert!(
                !self.progress.is_cancelled(),
                "wrote again after cancellation"
            );
            self.progress.cancel();
            self.file.write(bytes)
        }

        fn flush(&mut self) -> io::Result<()> {
            self.file.flush()
        }
    }

    impl Seek for CancelOnWrite<'_> {
        fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
            self.file.seek(position)
        }
    }

    let photo = preview_photo();
    let engine = Engine::new(Settings::default()).unwrap();
    let dir = tempfile::tempdir().unwrap();
    for format in ExportFormat::ALL {
        let path = dir
            .path()
            .join("cancelled")
            .with_extension(format.extension());
        let progress = ExportProgress::default();
        let result = persist_export(
            &WriteTarget::resolve(&path).unwrap(),
            true,
            &progress,
            || panic!("cancelled export reached the commit callback"),
            |file, directory| {
                photo.write_export(
                    CancelOnWrite {
                        file,
                        progress: &progress,
                    },
                    directory,
                    &engine,
                    format,
                    OutputColorSpace::Srgb,
                    Rotation::None,
                    CropRect::full(photo.width(), photo.height()),
                    &progress,
                )
            },
        );
        assert_eq!(progress.rows(), photo.height(), "{format:?}");
        assert_eq!(
            result.err().map(String::from).as_deref(),
            Some(CANCELLED),
            "{format:?}"
        );
        assert!(!path.exists(), "{format:?}");
        assert_eq!(
            std::fs::read_dir(dir.path()).unwrap().count(),
            0,
            "{format:?}"
        );
    }
}

#[test]
fn batched_detail_matches_individual_tiles_with_all_spatial_stages_and_gutters() {
    use crate::engine::{DiffusionFilterFamily, DiffusionFilterSettings};

    let photo = Photo::from_raster(
        Rgb32FImage::from_fn(1044, 1555, |x, y| {
            let bright = if x % 233 < 4 && y % 177 < 7 {
                5.0
            } else {
                0.01
            };
            Rgb([
                bright + (x % 147) as f32 * 0.003,
                bright + (y % 159) as f32 * 0.002,
                bright + ((x ^ y) % 83) as f32 * 0.004,
            ])
        }),
        InputColor::Assumed(InputEncoding::LinearSrgb),
        32,
    );
    let crop = Some(CropRect {
        x: 7,
        y: 9,
        width: 1536,
        height: 1024,
    });
    let rotation = Rotation::Cw90;
    let regions = (0..2)
        .flat_map(|y| {
            (0..3).map(move |x| PreviewRegion {
                x: x * 256 - 1,
                y: y * 256 - 1,
                width: 258,
                height: 258,
                stride: 2,
            })
        })
        .rev()
        .collect::<Vec<_>>();
    let engine = Engine::new_with_seed(
        Settings {
            film: 10,
            spatial: SpatialSettings {
                camera_diffusion: DiffusionFilterSettings {
                    enabled: true,
                    family: DiffusionFilterFamily::BlackProMist,
                    strength: 0.75,
                    spatial_scale: 0.37,
                    halo_warmth: 0.3,
                },
                enlarger_diffusion: DiffusionFilterSettings {
                    enabled: true,
                    family: DiffusionFilterFamily::CineBloom,
                    strength: 0.5,
                    spatial_scale: 0.25,
                    halo_warmth: -0.2,
                },
                halation_enabled: true,
                halation_amount: 4.0,
                scatter_enabled: true,
                grain_enabled: true,
                dir_diffusion_enabled: true,
                print_glare_enabled: true,
                print_glare_percent: 0.15,
                ..SpatialSettings::default()
            },
            scanner: ScannerSettings {
                unsharp_enabled: true,
                unsharp_sigma: 2.0,
                unsharp_amount: 0.8,
                ..ScannerSettings::default()
            },
            ..Settings::default()
        },
        42,
    )
    .unwrap();
    let cancelled = AtomicBool::new(false);
    let batch = photo
        .preview_regions_batch(rotation, crop, &regions, Some(&engine), &cancelled)
        .unwrap();
    assert_eq!(batch.len(), 6);
    for (&region, actual) in regions.iter().zip(batch) {
        let expected = photo
            .preview_region(rotation, crop, region, Some(&engine), &cancelled)
            .unwrap();
        assert_eq!(actual.dimensions(), (258, 258));
        assert!(actual == expected, "tile at ({}, {})", region.x, region.y);
    }
}

#[test]
fn camera_diffusion_renders_sixty_visible_native_tiles() {
    use crate::engine::{DiffusionFilterFamily, DiffusionFilterSettings};

    let photo = Photo::from_raster(
        Rgb32FImage::from_pixel(6000, 4000, Rgb([0.18; 3])),
        InputColor::Assumed(InputEncoding::LinearSrgb),
        32,
    );
    let settings = Settings {
        spatial: SpatialSettings {
            camera_diffusion: DiffusionFilterSettings {
                enabled: true,
                family: DiffusionFilterFamily::BlackProMist,
                strength: 0.75,
                spatial_scale: 1.0,
                halo_warmth: 0.0,
            },
            ..SpatialSettings::default()
        },
        ..Settings::default()
    };
    let engine = Engine::new_with_seed(settings, 42).unwrap();
    let regions = (3..9)
        .flat_map(|y| {
            (5..15).map(move |x| PreviewRegion {
                x: x * 256 - 1,
                y: y * 256 - 1,
                width: 258,
                height: 258,
                stride: 1,
            })
        })
        .collect::<Vec<_>>();
    assert!(photo.prefers_preview_batch(
        Rotation::None,
        photo.rotated_full_rect(Rotation::None),
        1,
        &engine,
        256
    ));
    // OLS scratch depends on the Rayon thread count; retain the over-budget case on CI.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(12)
        .build()
        .unwrap();
    let images = pool
        .install(|| {
            photo.preview_regions_batch(
                Rotation::None,
                None,
                &regions,
                Some(&engine),
                &AtomicBool::new(false),
            )
        })
        .expect("1:1 detail must make progress beyond 0/60");
    assert_eq!(images.len(), 60);
    assert!(images.iter().all(|image| image.dimensions() == (258, 258)));
}

#[test]
#[ignore = "release-mode rendering benchmark"]
fn optical_diffusion_preview_timings() {
    use crate::engine::{DiffusionFilterFamily, DiffusionFilterSettings};
    use std::time::Instant;

    let make_photo = |width, height| {
        let linear = Rgb32FImage::from_fn(width, height, |x, y| {
            let v = if (x % 331) < 9 && (y % 227) < 9 {
                4.0
            } else {
                0.08
            };
            Rgb([
                v + 0.0003 * (x % 641) as f32,
                v + 0.0006 * (y % 353) as f32,
                v,
            ])
        });
        Photo::from_raster(linear, InputColor::Assumed(InputEncoding::LinearSrgb), 32)
    };
    let photo = make_photo(6000, 4000);
    let viewport = make_photo(2000, 1333);
    let cancelled = AtomicBool::new(false);
    let fit_regions = (0..4)
        .flat_map(|y| {
            (0..6).map(move |x| PreviewRegion {
                x: i64::from(x * 256) - 1,
                y: i64::from(y * 256) - 1,
                width: 256.min(1500 - x * 256) + 2,
                height: 256.min(1000 - y * 256) + 2,
                stride: 4,
            })
        })
        .collect::<Vec<_>>();

    for family in [
        DiffusionFilterFamily::BlackProMist,
        DiffusionFilterFamily::CineBloom,
    ] {
        let settings = Settings {
            spatial: SpatialSettings {
                camera_diffusion: DiffusionFilterSettings {
                    enabled: true,
                    family,
                    strength: 0.75,
                    spatial_scale: 1.0,
                    halo_warmth: 0.0,
                },
                ..SpatialSettings::default()
            },
            ..Settings::default()
        };
        let engine = Engine::new_with_seed(settings, 42).unwrap();

        let start = Instant::now();
        let overview = photo
            .preview_cancellable(800, Rotation::None, None, Some(&engine), &cancelled)
            .unwrap();
        let overview_ms = start.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(overview.dimensions(), (800, 533));

        let start = Instant::now();
        let fit = photo
            .preview_regions_batch(
                Rotation::None,
                None,
                &fit_regions,
                Some(&engine),
                &cancelled,
            )
            .unwrap();
        let fit_ms = start.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(fit.len(), 24);

        let start = Instant::now();
        let region = PreviewRegion {
            x: 0,
            y: 0,
            width: 2000,
            height: 1333,
            stride: 1,
        };
        let image = viewport
            .preview_region(Rotation::None, None, region, Some(&engine), &cancelled)
            .unwrap();
        let viewport_ms = start.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(image.dimensions(), (2000, 1333));
        println!(
            "{family:?}: overview {overview_ms:.3} ms, 24 fit tiles {fit_ms:.3} ms, viewport {viewport_ms:.3} ms"
        );
    }

    // 1:1 zoomed-in 1280x800 viewport benchmark on 24MP (6000x4000):
    // compare baseline (no diffusion), cold zoom, pan, strength edit, and exact uncached path.
    let no_diff = Engine::new_with_seed(Settings::default(), 42).unwrap();
    let zoom_a = PreviewRegion {
        x: 2000,
        y: 1500,
        width: 1280,
        height: 800,
        stride: 1,
    };
    let zoom_b = PreviewRegion {
        x: 2300,
        y: 1700,
        width: 1280,
        height: 800,
        stride: 1,
    };

    let t = Instant::now();
    let _ = photo
        .preview_region(Rotation::None, None, zoom_a, Some(&no_diff), &cancelled)
        .unwrap();
    let base_ms = t.elapsed().as_secs_f64() * 1000.0;

    let cine = |strength| {
        Engine::new_with_seed(
            Settings {
                spatial: SpatialSettings {
                    camera_diffusion: DiffusionFilterSettings {
                        enabled: true,
                        family: DiffusionFilterFamily::CineBloom,
                        strength,
                        spatial_scale: 1.0,
                        halo_warmth: 0.35,
                    },
                    ..SpatialSettings::default()
                },
                ..Settings::default()
            },
            42,
        )
        .unwrap()
    };
    let fresh_photo = make_photo(6000, 4000);
    let e1 = cine(0.75);
    let e2 = cine(1.25);

    let t = Instant::now();
    let _ = fresh_photo
        .preview_region(Rotation::None, None, zoom_a, Some(&e1), &cancelled)
        .unwrap();
    let cold_ms = t.elapsed().as_secs_f64() * 1000.0;

    let t = Instant::now();
    let _ = fresh_photo
        .preview_region(Rotation::None, None, zoom_b, Some(&e1), &cancelled)
        .unwrap();
    let pan_ms = t.elapsed().as_secs_f64() * 1000.0;

    let t = Instant::now();
    let _ = fresh_photo
        .preview_region(Rotation::None, None, zoom_b, Some(&e2), &cancelled)
        .unwrap();
    let strength_ms = t.elapsed().as_secs_f64() * 1000.0;

    let t = Instant::now();
    let _ = fresh_photo
        .preview_session(Rotation::None, None, Some(&e1))
        .unwrap()
        .region(zoom_a, None, &cancelled)
        .unwrap();
    let exact_uncached_ms = t.elapsed().as_secs_f64() * 1000.0;

    println!(
        "24MP 1:1 1280x800 CineBloom: no_diff={base_ms:.1} ms | multiscale cold={cold_ms:.1} ms, pan={pan_ms:.1} ms, strength={strength_ms:.1} ms | exact_f32_uncached={exact_uncached_ms:.1} ms"
    );

    // Enlarger-only and dual (camera + enlarger) 1:1 benchmarks on 24MP.
    let enl = |cam: bool, strength: f64| {
        Engine::new_with_seed(
            Settings {
                spatial: SpatialSettings {
                    camera_diffusion: DiffusionFilterSettings {
                        enabled: cam,
                        family: DiffusionFilterFamily::BlackProMist,
                        strength: 0.75,
                        spatial_scale: 1.0,
                        halo_warmth: 0.3,
                    },
                    enlarger_diffusion: DiffusionFilterSettings {
                        enabled: true,
                        family: DiffusionFilterFamily::CineBloom,
                        strength,
                        spatial_scale: 1.0,
                        halo_warmth: -0.25,
                    },
                    ..SpatialSettings::default()
                },
                ..Settings::default()
            },
            42,
        )
        .unwrap()
    };

    let enl_photo = make_photo(6000, 4000);
    let enl1 = enl(false, 0.75);
    let enl2 = enl(false, 1.25);
    let t = Instant::now();
    let _ = enl_photo
        .preview_region(Rotation::None, None, zoom_a, Some(&enl1), &cancelled)
        .unwrap();
    let enl_cold_ms = t.elapsed().as_secs_f64() * 1000.0;
    let t = Instant::now();
    let _ = enl_photo
        .preview_region(Rotation::None, None, zoom_b, Some(&enl1), &cancelled)
        .unwrap();
    let enl_pan_ms = t.elapsed().as_secs_f64() * 1000.0;
    let t = Instant::now();
    let _ = enl_photo
        .preview_region(Rotation::None, None, zoom_b, Some(&enl2), &cancelled)
        .unwrap();
    let enl_strength_ms = t.elapsed().as_secs_f64() * 1000.0;
    println!(
        "24MP 1:1 1280x800 Enlarger CineBloom: cold={enl_cold_ms:.1} ms, pan={enl_pan_ms:.1} ms, strength={enl_strength_ms:.1} ms"
    );

    let dual_photo = make_photo(6000, 4000);
    let dual1 = enl(true, 0.75);
    let t = Instant::now();
    let _ = dual_photo
        .preview_region(Rotation::None, None, zoom_a, Some(&dual1), &cancelled)
        .unwrap();
    let dual_cold_ms = t.elapsed().as_secs_f64() * 1000.0;
    let t = Instant::now();
    let _ = dual_photo
        .preview_region(Rotation::None, None, zoom_b, Some(&dual1), &cancelled)
        .unwrap();
    let dual_pan_ms = t.elapsed().as_secs_f64() * 1000.0;
    println!(
        "24MP 1:1 1280x800 Dual (Cam BPM + Enl CineBloom): cold={dual_cold_ms:.1} ms, pan={dual_pan_ms:.1} ms"
    );
}
#[test]
fn cgroup_available_memory_accounts_for_reclaimable_file_cache_and_ancestors() {
    let dir = tempfile::tempdir().unwrap();
    let v2_root = dir.path().join("cgroup2");
    let v1_root = dir.path().join("cgroup1_mem");
    let gib = 1024_u64.pow(3);

    // 1. v2 with `memory.max = "max"` keeps the host MemAvailable unchanged.
    let v2_leaf = v2_root.join("user.slice/app.scope");
    std::fs::create_dir_all(&v2_leaf).unwrap();
    std::fs::write(v2_root.join("memory.max"), "max\n").unwrap();
    std::fs::write(v2_root.join("user.slice/memory.max"), "max\n").unwrap();
    std::fs::write(v2_leaf.join("memory.max"), "max\n").unwrap();
    assert_eq!(
        cgroup_available_memory_from(16 * gib, "0::/user.slice/app.scope\n", &v2_root, &v1_root),
        Some(16 * gib)
    );

    // 2. v2 finite limit with reclaimable `inactive_file` page cache.
    std::fs::write(v2_leaf.join("memory.max"), format!("{}\n", 4 * gib)).unwrap();
    std::fs::write(
        v2_leaf.join("memory.current"),
        format!("{}\n", 3 * gib + 512 * 1024 * 1024),
    )
    .unwrap();
    std::fs::write(
        v2_leaf.join("memory.stat"),
        format!("anon {}\ninactive_file {}\n", gib, 2 * gib),
    )
    .unwrap();
    // Working set = 3.5 GiB - 2.0 GiB = 1.5 GiB => headroom = 2.5 GiB.
    assert_eq!(
        cgroup_available_memory_from(16 * gib, "0::/user.slice/app.scope\n", &v2_root, &v1_root),
        Some(2 * gib + 512 * 1024 * 1024)
    );
    // Still capped by host MemAvailable when host has less than cgroup headroom.
    assert_eq!(
        cgroup_available_memory_from(gib, "0::/user.slice/app.scope\n", &v2_root, &v1_root),
        Some(gib)
    );

    // 3. v2 stricter ancestor limit overrides looser child headroom.
    std::fs::write(
        v2_root.join("user.slice/memory.max"),
        format!("{}\n", 2 * gib),
    )
    .unwrap();
    std::fs::write(
        v2_root.join("user.slice/memory.current"),
        format!("{}\n", gib + 512 * 1024 * 1024),
    )
    .unwrap();
    // No memory.stat on ancestor -> reclaimable defaults to 0 => 0.5 GiB headroom.
    assert_eq!(
        cgroup_available_memory_from(16 * gib, "0::/user.slice/app.scope\n", &v2_root, &v1_root),
        Some(512 * 1024 * 1024)
    );

    // 4. v1 memory controller with `total_inactive_file` and unlimited ancestor.
    let v1_leaf = v1_root.join("container/worker");
    std::fs::create_dir_all(&v1_leaf).unwrap();
    std::fs::write(
        v1_root.join("container/memory.limit_in_bytes"),
        "9223372036854771712\n",
    )
    .unwrap();
    std::fs::write(
        v1_root.join("container/memory.usage_in_bytes"),
        format!("{}\n", 3 * gib),
    )
    .unwrap();
    std::fs::write(
        v1_leaf.join("memory.limit_in_bytes"),
        format!("{}\n", 4 * gib),
    )
    .unwrap();
    std::fs::write(
        v1_leaf.join("memory.usage_in_bytes"),
        format!("{}\n", 3 * gib),
    )
    .unwrap();
    std::fs::write(
        v1_leaf.join("memory.stat"),
        format!("cache {}\ntotal_inactive_file {}\n", 2 * gib, gib),
    )
    .unwrap();
    // Working set = 3 GiB - 1 GiB = 2 GiB => headroom = 2 GiB.
    assert_eq!(
        cgroup_available_memory_from(
            16 * gib,
            "4:cpu,cpuacct:/container/worker\n7:memory:/container/worker\n",
            &v2_root,
            &v1_root,
        ),
        Some(2 * gib)
    );
}
