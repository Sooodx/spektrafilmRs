use super::*;
use crate::engine::{
    OutputPath, PreflashSettings, PrintCurveMorphSettings, ScannerSettings, Settings,
    SpatialSettings,
};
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
        thumbnail: Mutex::new(None),
        preview_negatives: Mutex::default(),
        detail_negatives: Mutex::default(),
        raw_metadata: None,
        exif: PhotoExif::default(),
        input_color: InputColor::Assumed(InputEncoding::LinearSrgb),
        bits_per_channel: 16,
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
fn auto_exposure_downsamples_the_crop_without_replacing_the_overview_thumbnail() {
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
    let cancelled = AtomicBool::new(false);
    let thumbnail = photo
        .downsample(
            800,
            Rotation::None,
            None,
            photo.rotated_full_rect(Rotation::None),
            &cancelled,
        )
        .unwrap();

    let expected = Rgb32FImage::from_fn(256, 128, pixel);
    let samples: Vec<_> = expected.pixels().map(|p| p.0.map(f64::from)).collect();
    let method = MeteringMethod::Partial;
    assert_eq!(
        photo
            .measure_auto_exposure(Rotation::None, Some(crop), method)
            .unwrap(),
        measure_auto_exposure_ev(&samples, 256, 128, method),
    );
    let cache = photo.thumbnail.lock().unwrap();
    let cached = cache.as_ref().unwrap();
    assert_eq!(cached.max_side, 800);
    assert_eq!(cached.rotation, Rotation::None);
    assert_eq!(cached.crop, None);
    assert!(Arc::ptr_eq(&thumbnail, &cached.image));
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
    assert!(photo.thumbnail.lock().unwrap().is_none());
    assert!(photo.preview_negatives.lock().unwrap().ready.is_none());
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

fn check_preview(photo: &Photo, max_side: u32, engine: &Engine) -> RgbaImage {
    let rendered = photo.preview(max_side, Some(engine));
    let (width, height) = photo
        .rotated_full_rect(Rotation::None)
        .thumbnail_dimensions(max_side);
    let input = photo
        .downsample(
            max_side,
            Rotation::None,
            None,
            photo.rotated_full_rect(Rotation::None),
            &AtomicBool::new(false),
        )
        .unwrap();
    let cancel = AtomicBool::new(false);
    let expected = render_linear_display(width, height, Some(engine), &cancel, |x, y| {
        input[(x, y)].0.map(f64::from)
    })
    .unwrap();
    assert_eq!(rendered, expected);
    rendered
}

fn cached_negatives(photo: &Photo) -> Arc<Vec<[f64; 3]>> {
    photo
        .preview_negatives
        .lock()
        .unwrap()
        .ready
        .as_ref()
        .unwrap()
        .densities
        .clone()
}

#[test]
fn whole_preview_reuses_exact_densities_for_each_print_adjustment() {
    let photo = preview_photo();
    let base = Settings {
        camera_ev: 0.875,
        ..Settings::default()
    };
    let engine = Engine::new(base).unwrap();
    let max_side = 23;
    let original = check_preview(&photo, max_side, &engine);
    let densities = cached_negatives(&photo);
    let input = photo
        .downsample(
            max_side,
            Rotation::None,
            None,
            photo.rotated_full_rect(Rotation::None),
            &AtomicBool::new(false),
        )
        .unwrap();
    assert_eq!(densities.len(), input.pixels().len());
    for (&density, rgb) in densities.iter().zip(input.pixels()) {
        let expected = engine.develop_negative(rgb.0.map(f64::from));
        assert_eq!(density.map(f64::to_bits), expected.map(f64::to_bits));
    }

    for settings in [
        Settings { paper: 1, ..base },
        Settings {
            print_ev: 0.75,
            ..base
        },
        Settings {
            yellow: 11.,
            ..base
        },
        Settings {
            magenta: -13.,
            ..base
        },
        Settings {
            print_exposure_compensation: false,
            ..base
        },
        Settings {
            preflash: PreflashSettings {
                exposure: 0.02,
                yellow: 12.0,
                magenta: -8.0,
            },
            ..base
        },
        Settings {
            print_curve_morph: PrintCurveMorphSettings {
                gamma_factor: 1.18,
                developer_exhaustion: 0.45,
                ..Default::default()
            },
            ..base
        },
    ] {
        let edited = Engine::new(settings).unwrap();
        assert_ne!(check_preview(&photo, max_side, &edited), original);
        assert!(Arc::ptr_eq(&densities, &cached_negatives(&photo)));
    }
}

#[test]
fn whole_preview_reuses_film_density_across_output_paths() {
    let photo = preview_photo();
    let print_settings = Settings {
        film: 4,
        paper: 2,
        camera_ev: 0.875,
        print_ev: -0.5,
        yellow: 8.0,
        magenta: -12.0,
        ..Settings::default()
    };
    let print = Engine::new(print_settings).unwrap();
    let scan = Engine::new(Settings {
        output_path: OutputPath::DirectScan,
        ..print_settings
    })
    .unwrap();
    let max_side = 23;
    let printed = check_preview(&photo, max_side, &print);
    let densities = cached_negatives(&photo);

    assert_ne!(check_preview(&photo, max_side, &scan), printed);
    assert!(Arc::ptr_eq(&densities, &cached_negatives(&photo)));
    assert_eq!(check_preview(&photo, max_side, &print), printed);
    assert!(Arc::ptr_eq(&densities, &cached_negatives(&photo)));
}

#[test]
fn scanner_adjustments_only_invalidate_preview_negatives_when_filming_changes() {
    let mut photo = preview_photo();
    photo.linear = Rgb32FImage::from_fn(960, 17, |x, y| {
        let red = if x % 25 < 6 { 0.04 } else { 0.6 };
        Rgb([red, 0.06 + y as f32 * 0.02, 0.29])
    });
    let bw = ScannerSettings {
        white_correction: true,
        black_correction: true,
        white_level: 0.96,
        black_level: 0.02,
        ..ScannerSettings::default()
    };
    let baseline = Settings::default();
    let render = |settings| photo.preview(800, Some(&Engine::new(settings).unwrap()));
    let original = render(baseline);
    let cached = cached_negatives(&photo);
    assert_eq!(original.width(), 800);
    let corrected = render(Settings {
        scanner: bw,
        ..baseline
    });
    assert_ne!(corrected, original);
    assert!(Arc::ptr_eq(&cached, &cached_negatives(&photo)));

    let unsharp = ScannerSettings {
        unsharp_enabled: true,
        ..bw
    };
    let mut previous = corrected;
    for scanner in [
        unsharp,
        ScannerSettings {
            unsharp_sigma: 1.4,
            ..unsharp
        },
        ScannerSettings {
            unsharp_sigma: 1.4,
            unsharp_amount: 1.2,
            ..unsharp
        },
        bw,
    ] {
        let rendered = render(Settings {
            scanner,
            ..baseline
        });
        assert_ne!(rendered, previous);
        assert!(Arc::ptr_eq(&cached, &cached_negatives(&photo)));
        previous = rendered;
    }

    let positive = Settings {
        film: 4,
        output_path: OutputPath::DirectScan,
        ..baseline
    };
    let scan = render(positive);
    let cached = cached_negatives(&photo);
    assert_ne!(
        render(Settings {
            scanner: bw,
            ..positive
        }),
        scan
    );
    assert!(!Arc::ptr_eq(&cached, &cached_negatives(&photo)));
}

#[test]
fn scanner_unsharp_uses_the_overview_and_stride_sampling_scales() {
    let photo = preview_photo();
    let rotation = Rotation::Cw270;
    let crop = CropRect {
        x: 3,
        y: 4,
        width: 23,
        height: 33,
    };
    let cancelled = AtomicBool::new(false);
    let engine = Engine::new(Settings {
        scanner: ScannerSettings {
            unsharp_enabled: true,
            unsharp_sigma: 3.5,
            unsharp_amount: 1.2,
            ..ScannerSettings::default()
        },
        ..Settings::default()
    })
    .unwrap();
    let expected = |width, height, sigma, source: Vec<[f64; 3]>| {
        let mut pixels: Vec<_> = source
            .into_iter()
            .map(|input| engine.linear_output(engine.develop_negative(input), None))
            .collect();
        apply_unsharp_mask_cancellable(
            &mut pixels,
            width as usize,
            height as usize,
            sigma,
            1.2,
            &cancelled,
        )
        .unwrap();
        render_display(width, height, &cancelled, |x, y| {
            encode_scan(pixels[(y * width + x) as usize])
        })
        .unwrap()
    };
    let max_side = 23;
    let overview = photo
        .preview_cancellable(max_side, rotation, Some(crop), Some(&engine), &cancelled)
        .unwrap();
    let thumbnail = photo
        .downsample_uncached(max_side, rotation, crop, &cancelled)
        .unwrap();
    assert_eq!(
        overview,
        expected(
            thumbnail.width(),
            thumbnail.height(),
            3.5 * (23.0 / 33.0),
            thumbnail.pixels().map(|rgb| rgb.0.map(f64::from)).collect(),
        )
    );

    let grid = SampleGrid {
        rotation,
        crop,
        stride: 3,
    };
    let (width, height) = grid.dimensions();
    let source = photo
        .sample_grid(grid, CropRect::full(width, height), &cancelled)
        .unwrap();
    let strided = expected(width, height, 3.5 / 3.0, source);
    let region = PreviewRegion {
        x: -2,
        y: 3,
        width: 10,
        height: 8,
        stride: 3,
    };
    let preview = photo
        .preview_region(rotation, Some(crop), region, Some(&engine), &cancelled)
        .unwrap();
    for (x, y, pixel) in preview.enumerate_pixels() {
        let sx = x.saturating_sub(2).min(width - 1);
        let sy = (y + 3).min(height - 1);
        assert_eq!(pixel, strided.get_pixel(sx, sy));
    }
}

#[test]
fn whole_preview_rebuilds_for_film_camera_exposure_and_size() {
    let photo = preview_photo();
    let mut settings = Settings::default();
    let mut previous = None;
    for (max_side, film, camera_ev) in [(23, 0, 0.), (23, 1, 0.), (23, 1, 1.), (17, 1, 1.)] {
        settings.film = film;
        settings.camera_ev = camera_ev;
        let rendered = check_preview(&photo, max_side, &Engine::new(settings).unwrap());
        let densities = cached_negatives(&photo);
        assert_eq!(densities.len(), rendered.pixels().len());
        if let Some(old) = previous.replace(densities.clone()) {
            assert!(!Arc::ptr_eq(&densities, &old));
        }
    }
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
    let srgb_preview = check_preview(&srgb, 6, &engine);
    for photo in [
        Photo::open(&path, InputEncoding::LinearSrgb).unwrap(),
        Photo::open(&other_path, InputEncoding::Srgb).unwrap(),
    ] {
        assert!(photo.preview_negatives.lock().unwrap().ready.is_none());
        assert_ne!(check_preview(&photo, 6, &engine), srgb_preview);
    }
}

#[test]
fn whole_preview_rejects_stale_or_cancelled_cache_writes_and_retries_same_key() {
    let photo = preview_photo();
    let original = Engine::new(Settings::default()).unwrap();
    let edited = Engine::new(Settings {
        camera_ev: 1.0,
        ..Settings::default()
    })
    .unwrap();
    let max_side = 23;
    let ready = check_preview(&photo, max_side, &original);
    let original_densities = cached_negatives(&photo);
    let original_key = PreviewNegativeKey {
        max_side,
        rotation: Rotation::None,
        crop: None,
        negative: original.negative_key(),
    };
    let edited_key = PreviewNegativeKey {
        max_side,
        rotation: Rotation::None,
        crop: None,
        negative: edited.negative_key(),
    };
    let cancelled = AtomicBool::new(false);
    {
        let mut cache = photo.preview_negatives.lock().unwrap();
        assert!(cache.lookup(edited_key).is_none());
        assert!(cache.lookup(original_key).is_some());
        cache.publish(edited_key, &original_densities, &cancelled);
        assert!(cache.lookup(edited_key).is_none());
        cancelled.store(true, Ordering::Relaxed);
        cache.publish(edited_key, &original_densities, &cancelled);
        assert!(cache.lookup(edited_key).is_none());
    }
    for engine in [&original, &edited] {
        assert!(
            photo
                .preview_cancellable(max_side, Rotation::None, None, Some(engine), &cancelled)
                .is_none()
        );
    }
    assert!(Arc::ptr_eq(&cached_negatives(&photo), &original_densities));
    assert_eq!(check_preview(&photo, max_side, &original), ready);
    assert_ne!(check_preview(&photo, max_side, &edited), ready);
    assert!(!Arc::ptr_eq(&cached_negatives(&photo), &original_densities));
}

#[test]
fn native_region_matches_full_render_including_source_edges() {
    let photo = Photo {
        linear: Rgb32FImage::from_fn(19, 13, |x, y| {
            Rgb([x as f32 / 19.0, y as f32 / 13.0, ((x + y) % 7) as f32 / 7.0])
        }),
        thumbnail: Mutex::new(None),
        preview_negatives: Mutex::default(),
        detail_negatives: Mutex::default(),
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
    let rendered = photo
        .render_export(
            Rotation::None,
            photo.rotated_full_rect(Rotation::None),
            &engine,
            &engine.output_transform(OutputColorSpace::Srgb, true),
            &ExportProgress::default(),
            &std::env::temp_dir(),
            |v| (v.clamp(0., 1.) * 255.0).round() as u8,
        )
        .unwrap();
    let original = photo.preview(19, None);
    let whole_print = photo.preview(19, Some(&engine));
    assert!(photo.preview_negatives.lock().unwrap().ready.is_none());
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
    assert!(photo.preview_negatives.lock().unwrap().ready.is_none());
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
        thumbnail: Mutex::new(None),
        preview_negatives: Mutex::default(),
        detail_negatives: Mutex::default(),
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

fn check_spatial_hdr_tiles(
    photo: &Photo,
    rotation: Rotation,
    crop: CropRect,
    engine: &Engine,
    case: &str,
) {
    let grid = SampleGrid {
        rotation,
        crop,
        stride: 1,
    };
    let grid_rect = CropRect::full(crop.width, crop.height);
    let source = photo
        .sample_grid(grid, grid_rect, &AtomicBool::new(false))
        .unwrap();
    let cancelled = AtomicBool::new(false);
    let directory = tempfile::tempdir().unwrap();
    let pixel_um = photo.full_pixel_size_um(engine);
    let pad = engine.spatial_padding_px(pixel_um, [crop.width, crop.height]);
    assert!(pad < crop.width - 512, "{pad}");
    assert_eq!(pad > 0, engine.has_active_film_spatial_effects());
    let densities = engine.develop_negative_buffer_at(
        &source,
        crop.width as usize,
        crop.height as usize,
        pixel_um,
        SpatialOrigin {
            x: crop.x,
            y: crop.y,
            coord_step: 1,
        },
    );
    let mut unquantized = vec![0.0; source.len() * 3];
    let progress = ExportProgress::default();
    photo
        .render_spatial_export(
            grid,
            engine,
            &engine.output_transform(OutputColorSpace::Srgb, true),
            &progress,
            &std::env::temp_dir(),
            &|value| value.clamp(0.0, 1.0),
            &mut unquantized,
        )
        .unwrap();
    assert_eq!(progress.rows(), crop.height);
    let glare = grid.print_glare(engine, grid_rect, &cancelled).unwrap();
    let full_frame_error = densities
        .iter()
        .enumerate()
        .flat_map(|(p, &density)| {
            let x = p as u32 % crop.width;
            let y = p as u32 / crop.width;
            engine
                .print_negative_with_glare(density, glare.as_ref().map(|field| field.amount(x, y)))
        })
        .zip(unquantized)
        .map(|(full, tiled)| (full.clamp(0.0, 1.0) - tiled).abs())
        .fold(0.0_f64, f64::max);
    assert!(full_frame_error <= 1e-6, "{full_frame_error:e}");
    if pad == 0 {
        assert_eq!(full_frame_error, 0.0);
    }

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
    let mut compared = 0;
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
                compared += 1;
            }
        }
    }
    assert_eq!(max_8bit_error, 0);
    println!(
        "{case}, {pixel_um:.6} µm/px, padding {pad} px, {compared} RGB samples: TIFF 8-bit max error {max_8bit_error}, untiled max error {full_frame_error:.16e}"
    );
}

#[test]
fn scanner_unsharp_tiles_and_float_files_match_rotated_untiled_frames() {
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
        let pixel_um = photo.full_pixel_size_um(&engine);
        let pad = engine.spatial_padding_px(pixel_um, [crop.width, crop.height]);
        assert_eq!(pad > 0, spatial);
        assert!(pad + engine.unsharp_padding_px(sigma) < 256);

        let grid = SampleGrid {
            rotation,
            crop,
            stride: 1,
        };
        let rect = CropRect::full(width, height);
        let source = photo.sample_grid(grid, rect, &cancelled).unwrap();
        let densities = engine.develop_negative_buffer_at(
            &source,
            width as usize,
            height as usize,
            pixel_um,
            grid.origin(0, 0),
        );
        let sharpen = |mut pixels: Vec<[f64; 3]>| {
            apply_unsharp_mask_cancellable(
                &mut pixels,
                width as usize,
                height as usize,
                sigma,
                amount,
                &cancelled,
            )
            .unwrap();
            pixels
        };
        let srgb = sharpen(
            densities
                .iter()
                .map(|&density| engine.linear_output(density, None))
                .collect(),
        );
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
                    let rgb = encode_scan(srgb[rect.pixel_index(x + tx, y + ty)])
                        .map(|v| (255.0 * v.clamp(0.0, 1.0)).round() as u8);
                    assert_eq!(pixel.0, [rgb[0], rgb[1], rgb[2], 255]);
                    assert_eq!(pixel, preview.get_pixel(x + tx, y + ty));
                }
            }
        }

        let space = OutputColorSpace::DisplayP3;
        let transform = engine.output_transform(space, false);
        let expected: Vec<_> = sharpen(
            densities
                .iter()
                .map(|&density| engine.linear_output_in(density, None, &transform))
                .collect(),
        )
        .into_iter()
        .flatten()
        .collect();
        let mut tiled = vec![0.0; expected.len()];
        photo
            .render_spatial_export(
                grid,
                &engine,
                &transform,
                &ExportProgress::default(),
                &std::env::temp_dir(),
                &|v| v,
                &mut tiled,
            )
            .unwrap();
        let error = tiled
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(error < 1e-11, "spatial={spatial}: {error:.16e}");
        println!("Scanner unsharp 512 px tiles, spatial={spatial}, max error {error:.16e}");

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
            assert!(
                decoded
                    .as_raw()
                    .iter()
                    .zip(&expected)
                    .all(|(&a, &b)| a == b as f32)
            );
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
            photo
                .render_export(
                    Rotation::None,
                    crop,
                    engine,
                    &engine.output_transform(OutputColorSpace::Srgb, true),
                    &ExportProgress::default(),
                    &std::env::temp_dir(),
                    |v| v.clamp(0., 1.).to_bits(),
                )
                .unwrap()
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
    assert!(baseline.negative_key() == inactive.negative_key());
    assert_eq!(render(&one, &baseline), render(&four, &inactive));
    println!(
        "All five effects determinism: {} unquantized RGB components per render",
        reference.len()
    );
}

#[test]
fn spatial_overview_and_strided_region_use_their_physical_pixel_scales() {
    let photo = preview_photo();
    let crop = CropRect {
        x: 3,
        y: 8,
        width: 29,
        height: 21,
    };
    let engine = Engine::new(Settings {
        film: 10,
        spatial: SpatialSettings {
            film_format_mm: 8.0,
            halation_enabled: true,
            halation_amount: 5.0,
            halation_scale: 3.0,
            scatter_enabled: true,
            scatter_scale: 3.0,
            grain_enabled: true,
            ..SpatialSettings::default()
        },
        ..Settings::default()
    })
    .unwrap();
    let cancelled = AtomicBool::new(false);
    let full_um = 8000.0 / 43.0;
    let original_thumbnail = photo
        .downsample(
            19,
            Rotation::None,
            Some(crop),
            crop,
            &AtomicBool::new(false),
        )
        .unwrap();
    let (width, height) = original_thumbnail.dimensions();
    let linear: Vec<_> = original_thumbnail
        .pixels()
        .map(|pixel| pixel.0.map(f64::from))
        .collect();
    let origin = SpatialOrigin {
        x: crop.x,
        y: crop.y,
        coord_step: 1,
    };
    let expected = engine.develop_negative_buffer_at(
        &linear,
        width as usize,
        height as usize,
        full_um * (29.0 / 19.0),
        origin,
    );
    photo
        .preview_cancellable(19, Rotation::None, Some(crop), Some(&engine), &cancelled)
        .unwrap();
    assert_eq!(cached_negatives(&photo).as_ref(), &expected);

    let grid = SampleGrid {
        rotation: Rotation::None,
        crop,
        stride: 2,
    };
    let (width, height) = grid.dimensions();
    let source = photo
        .sample_grid(grid, CropRect::full(width, height), &AtomicBool::new(false))
        .unwrap();
    let densities = engine.develop_negative_buffer_at(
        &source,
        width as usize,
        height as usize,
        full_um * 2.0,
        SpatialOrigin {
            coord_step: grid.stride,
            ..origin
        },
    );
    let region = PreviewRegion {
        x: -1,
        y: 3,
        width: width + 2,
        height,
        stride: 2,
    };
    let expected = render_display(region.width, region.height, &cancelled, |x, y| {
        let x = x.saturating_sub(1).min(width - 1);
        let y = (y + 3).min(height - 1);
        engine.print_negative(densities[(y * width + x) as usize])
    })
    .unwrap();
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
        expected
    );
}

#[test]
fn spatial_preview_cache_reuses_print_edits_and_rebuilds_film_edits() {
    let photo = preview_photo();
    let spatial = SpatialSettings {
        halation_enabled: true,
        scatter_enabled: true,
        grain_enabled: true,
        ..SpatialSettings::default()
    };
    let base = Settings {
        spatial,
        ..Settings::default()
    };
    let seed = 12;
    let original = Engine::new_with_seed(base, seed).unwrap();
    for max_side in [23, 43] {
        photo.preview(max_side, Some(&original));
        let densities = cached_negatives(&photo);
        for settings in [
            Settings {
                print_ev: 0.75,
                ..base
            },
            Settings { paper: 1, ..base },
            Settings {
                yellow: -12.5,
                ..base
            },
        ] {
            photo.preview(
                max_side,
                Some(&Engine::new_with_seed(settings, seed).unwrap()),
            );
            assert!(Arc::ptr_eq(&densities, &cached_negatives(&photo)));
        }
        for spatial in [
            SpatialSettings {
                halation_amount: 1.7,
                ..spatial
            },
            SpatialSettings {
                halation_scale: 0.8,
                ..spatial
            },
            SpatialSettings {
                scatter_amount: 0.5,
                ..spatial
            },
            SpatialSettings {
                scatter_scale: 1.8,
                ..spatial
            },
            SpatialSettings {
                film_format_mm: 56.0,
                ..spatial
            },
            SpatialSettings {
                grain_sublayers: false,
                ..spatial
            },
            SpatialSettings {
                grain_size: 1.5,
                ..spatial
            },
            SpatialSettings {
                grain_blur: 1.1,
                ..spatial
            },
            SpatialSettings {
                grain_enabled: false,
                ..spatial
            },
            SpatialSettings {
                bypass: true,
                ..spatial
            },
        ] {
            let edited = Engine::new_with_seed(Settings { spatial, ..base }, seed).unwrap();
            photo.preview(max_side, Some(&edited));
            if edited.has_spatial_effects() || max_side == 23 {
                assert!(!Arc::ptr_eq(&densities, &cached_negatives(&photo)));
            } else {
                // An inactive native-size render goes through the uncached pixel path.
                assert!(edited.negative_key() != original.negative_key());
            }
        }
        photo.preview(max_side, Some(&original));
        let previous = cached_negatives(&photo);
        let reseeded = Engine::new_with_seed(base, seed + 1).unwrap();
        photo.preview(max_side, Some(&reseeded));
        let current = cached_negatives(&photo);
        assert!(!Arc::ptr_eq(&previous, &current));
        assert_ne!(*previous, *current);
    }

    let halation_only = Engine::new(Settings {
        spatial: SpatialSettings {
            scatter_enabled: false,
            ..spatial
        },
        ..base
    })
    .unwrap();
    let zero_scatter = Engine::new(Settings {
        spatial: SpatialSettings {
            scatter_amount: 0.0,
            scatter_scale: 2.0,
            ..spatial
        },
        ..base
    })
    .unwrap();
    photo.preview(23, Some(&halation_only));
    let densities = cached_negatives(&photo);
    photo.preview(23, Some(&zero_scatter));
    assert!(Arc::ptr_eq(&densities, &cached_negatives(&photo)));
}

#[test]
fn glare_and_print_stage_edits_reuse_cached_dir_diffused_negatives() {
    let photo = preview_photo();
    let spatial = SpatialSettings {
        halation_enabled: true,
        dir_diffusion_enabled: true,
        grain_enabled: true,
        ..SpatialSettings::default()
    };
    let settings = Settings {
        spatial,
        ..Settings::default()
    };
    let glare = SpatialSettings {
        print_glare_enabled: true,
        ..spatial
    };
    let render = |max_side, settings| {
        let engine = Engine::new_with_seed(settings, 417).unwrap();
        photo.preview(max_side, Some(&engine))
    };
    for max_side in [23, 43] {
        let original = render(max_side, settings);
        let negative = cached_negatives(&photo);
        for edit in [
            Settings {
                spatial: glare,
                ..settings
            },
            Settings {
                spatial: SpatialSettings {
                    print_glare_percent: 0.8,
                    ..glare
                },
                ..settings
            },
            Settings {
                spatial: SpatialSettings {
                    print_glare_roughness: 1.6,
                    ..glare
                },
                ..settings
            },
            Settings {
                spatial: glare,
                print_ev: 1.0,
                ..settings
            },
            Settings {
                spatial: glare,
                yellow: -15.0,
                ..settings
            },
            Settings {
                spatial: glare,
                paper: 2,
                ..settings
            },
        ] {
            let edited = render(max_side, edit);
            if edit.spatial.print_glare_percent == 0.8 {
                assert_ne!(original, edited);
            }
            assert!(Arc::ptr_eq(&negative, &cached_negatives(&photo)));
        }
        for edit in [
            SpatialSettings {
                dir_diffusion_enabled: false,
                ..glare
            },
            SpatialSettings {
                dir_diffusion_scale: 1.6,
                ..glare
            },
        ] {
            render(
                max_side,
                Settings {
                    spatial: glare,
                    ..settings
                },
            );
            let previous = cached_negatives(&photo);
            render(
                max_side,
                Settings {
                    spatial: edit,
                    ..settings
                },
            );
            let updated = cached_negatives(&photo);
            assert!(!Arc::ptr_eq(&previous, &updated));
            assert_ne!(*previous, *updated);
        }
    }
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
    assert!(!on.has_active_print_glare());
    assert!(!on.has_spatial_effects());
    assert_eq!(on.spatial_padding_px(10.0, [crop.width, crop.height]), 0);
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
        photo
            .render_export(
                Rotation::None,
                crop,
                engine,
                &engine.output_transform(OutputColorSpace::Srgb, true),
                &ExportProgress::default(),
                &std::env::temp_dir(),
                |v| v.clamp(0., 1.).to_bits(),
            )
            .unwrap()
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
    let baseline_export = photo
        .render_export(
            Rotation::None,
            crop,
            &baseline,
            &baseline.output_transform(OutputColorSpace::Srgb, true),
            &ExportProgress::default(),
            &std::env::temp_dir(),
            |v| (65535.0 * v.clamp(0., 1.)).round() as u16,
        )
        .unwrap();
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
        assert!(!engine.has_spatial_effects());
        assert_eq!(
            engine.spatial_padding_px(10.0, [crop.width, crop.height]),
            0
        );
        assert!(engine.negative_key() == baseline.negative_key());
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
            photo
                .render_export(
                    Rotation::None,
                    crop,
                    &engine,
                    &engine.output_transform(OutputColorSpace::Srgb, true),
                    &ExportProgress::default(),
                    &std::env::temp_dir(),
                    |v| (65535.0 * v.clamp(0., 1.)).round() as u16
                )
                .unwrap(),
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
    let first_densities = cached_negatives(&photo);
    assert_eq!(render(first), first_render);
    assert!(Arc::ptr_eq(&first_densities, &cached_negatives(&photo)));

    let second_render = render(second);
    assert_ne!(second_render, first_render);
    assert!(!Arc::ptr_eq(&first_densities, &cached_negatives(&photo)));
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
        thumbnail: Mutex::new(None),
        preview_negatives: Mutex::default(),
        detail_negatives: Mutex::default(),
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
    let grid = SampleGrid {
        rotation,
        crop,
        stride: 1,
    };
    let grid_rect = CropRect::full(crop.width, crop.height);
    let cancelled = AtomicBool::new(false);
    let source = photo.sample_grid(grid, grid_rect, &cancelled).unwrap();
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
        let densities = engine.develop_negative_buffer_at(
            &source,
            crop.width as usize,
            crop.height as usize,
            photo.full_pixel_size_um(&engine),
            grid.origin(0, 0),
        );
        let glare = grid.print_glare(&engine, grid_rect, &cancelled).unwrap();
        for space in OutputColorSpace::ALL {
            let sharpened = engine.unsharp_mask().map(|(sigma, amount)| {
                let transform = engine.output_transform(space, false);
                let mut pixels: Vec<_> = densities
                    .iter()
                    .enumerate()
                    .map(|(i, &density)| {
                        let x = i as u32 % crop.width;
                        let y = i as u32 / crop.width;
                        let glare = glare.as_ref().map(|g| g.amount(x, y));
                        engine.linear_output_in(density, glare, &transform)
                    })
                    .collect();
                apply_unsharp_mask_cancellable(
                    &mut pixels,
                    crop.width as usize,
                    crop.height as usize,
                    sigma,
                    amount,
                    &cancelled,
                )
                .unwrap();
                pixels
            });
            let expected = |x, y, output: &OutputTransform| {
                let index = (y * crop.width + x) as usize;
                if let Some(pixels) = &sharpened {
                    return output.encode_rgb(pixels[index]);
                }
                let density = densities[index];
                let glare = glare.as_ref().map(|g| g.amount(x, y));
                engine.print_negative_with_output(density, glare, output)
            };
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
                let output = engine.output_transform(space, !format.is_linear());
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
                    for (x, y, pixel) in decoded.layer_data.channel_data.pixels.enumerate_pixels() {
                        assert!((0..3).all(|c| {
                            (f64::from(pixel[c]) - expected(x, y, &output)[c]).abs() < 1e-7
                        }));
                    }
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
                                let expected = expected(x, y, &output)
                                    .map(|v| (65535.0 * v.clamp(0.0, 1.0)).round() as u16);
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
                            for (x, y, pixel) in decoded.enumerate_pixels() {
                                assert!((0..3).all(|c| {
                                    (f64::from(pixel[c]) - expected(x, y, &output)[c]).abs() < 1e-7
                                }));
                            }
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
            &path,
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
fn diffusion_filters_tiles_and_exports_match_full_frame_without_seams() {
    use crate::engine::{DiffusionFilterFamily, DiffusionFilterSettings};

    let mut linear = Rgb32FImage::new(64, 48);
    for (x, y, pixel) in linear.enumerate_pixels_mut() {
        let mut r = if x < 30 { 0.06 } else { 0.45 } + 0.004 * y as f32;
        let mut g = if y < 22 { 0.30 } else { 0.08 } + 0.003 * x as f32;
        let mut b = if x < 24 && y < 30 { 0.38 } else { 0.07 };
        if (x == 22 && y == 18) || (x == 45 && y == 31) || (x == 3 && y == 5) {
            r = 7.5;
            g = 6.2;
            b = 5.4;
        }
        *pixel = Rgb([r, g, b]);
    }
    let photo = Photo::from_raster(linear, InputColor::Assumed(InputEncoding::LinearSrgb), 32);
    let rotation = Rotation::Cw90;
    let crop = CropRect {
        x: 4,
        y: 6,
        width: 40,
        height: 52,
    };
    let grid = SampleGrid {
        rotation,
        crop,
        stride: 1,
    };
    let cancelled = AtomicBool::new(false);

    let cases = [
        Settings {
            spatial: SpatialSettings {
                film_format_mm: 35.0,
                camera_diffusion: DiffusionFilterSettings {
                    enabled: true,
                    family: DiffusionFilterFamily::BlackProMist,
                    strength: 0.75,
                    spatial_scale: 1.0,
                    halo_warmth: 0.4,
                },
                ..SpatialSettings::default()
            },
            ..Settings::default()
        },
        Settings {
            spatial: SpatialSettings {
                film_format_mm: 56.0,
                enlarger_diffusion: DiffusionFilterSettings {
                    enabled: true,
                    family: DiffusionFilterFamily::CineBloom,
                    strength: 0.5,
                    spatial_scale: 0.9,
                    halo_warmth: -0.35,
                },
                ..SpatialSettings::default()
            },
            ..Settings::default()
        },
        Settings {
            spatial: SpatialSettings {
                film_format_mm: 35.0,
                camera_diffusion: DiffusionFilterSettings {
                    enabled: true,
                    family: DiffusionFilterFamily::Glimmerglass,
                    strength: 0.5,
                    spatial_scale: 1.0,
                    halo_warmth: 0.0,
                },
                enlarger_diffusion: DiffusionFilterSettings {
                    enabled: true,
                    family: DiffusionFilterFamily::ProMist,
                    strength: 0.5,
                    spatial_scale: 1.1,
                    halo_warmth: 0.25,
                },
                ..SpatialSettings::default()
            },
            scanner: ScannerSettings {
                unsharp_enabled: true,
                unsharp_sigma: 0.8,
                unsharp_amount: 0.7,
                ..ScannerSettings::default()
            },
            ..Settings::default()
        },
    ];

    for (idx, settings) in cases.into_iter().enumerate() {
        let engine = Engine::new(settings).unwrap();
        let pixel_um = photo.full_pixel_size_um(&engine);
        let full_dims = [crop.width, crop.height];
        let mut full_pixels = photo
            .sample_grid(grid, CropRect::full(crop.width, crop.height), &cancelled)
            .unwrap();
        engine
            .develop_negative_in_place_cancellable(
                &mut full_pixels,
                crop.width as usize,
                crop.height as usize,
                pixel_um,
                grid.origin(0, 0),
                &cancelled,
            )
            .unwrap();
        let mut full_linear: Vec<[f64; 3]> = if engine.has_active_enlarger_diffusion() {
            engine
                .expose_and_diffuse_print_cancellable(
                    &full_pixels,
                    [0, 0, crop.width, crop.height],
                    [0, 0, crop.width, crop.height],
                    full_dims,
                    pixel_um,
                    &cancelled,
                )
                .unwrap()
                .into_iter()
                .map(|raw| engine.linear_output_from_print_raw(raw, None))
                .collect()
        } else {
            full_pixels
                .into_iter()
                .map(|d| engine.linear_output(d, None))
                .collect()
        };
        if let Some((sigma, amount)) = engine.unsharp_mask() {
            crate::engine::apply_unsharp_mask_cancellable(
                &mut full_linear,
                crop.width as usize,
                crop.height as usize,
                sigma,
                amount,
                &cancelled,
            )
            .unwrap();
        }

        // Check multiple sub-tiles (corner, edge, interior) via preview_region (1:1).
        for (tx, ty, tw, th) in [(0, 0, 18, 22), (12, 16, 17, 19), (22, 30, 18, 22)] {
            let tile = photo
                .preview_region(
                    rotation,
                    Some(crop),
                    PreviewRegion {
                        x: tx,
                        y: ty,
                        width: tw,
                        height: th,
                        stride: 1,
                    },
                    Some(&engine),
                    &cancelled,
                )
                .unwrap();
            for y in 0..th {
                for x in 0..tw {
                    let fx = (tx as u32 + x) as usize;
                    let fy = (ty as u32 + y) as usize;
                    let expected = encode_scan(full_linear[fy * crop.width as usize + fx])
                        .map(|v| (255.0 * v.clamp(0.0, 1.0)).round() as u8);
                    let got = tile[(x, y)].0;
                    assert_eq!(
                        [got[0], got[1], got[2]],
                        expected,
                        "case {idx} tile ({tx},{ty}) pixel ({x},{y})"
                    );
                }
            }
        }

        // Check float export matches full-frame linear output in sRGB.
        let exported = photo
            .render_export(
                rotation,
                crop,
                &engine,
                &engine.output_transform(OutputColorSpace::Srgb, false),
                &ExportProgress::default(),
                &std::env::temp_dir(),
                |v| v,
            )
            .unwrap();
        let mut max_err = 0.0_f64;
        for y in 0..crop.height {
            for x in 0..crop.width {
                let got = exported[(x, y)].0;
                let expected = full_linear[(y * crop.width + x) as usize];
                for c in 0..3 {
                    max_err = max_err.max((got[c] - expected[c]).abs());
                }
            }
        }
        assert!(max_err < 1e-11, "case {idx} export max_err={max_err:e}");
    }
}

#[test]
fn enlarger_diffusion_reuses_negative_cache_and_skips_direct_scan() {
    use crate::engine::{DiffusionFilterFamily, DiffusionFilterSettings};

    let photo = preview_photo();
    let cancelled = AtomicBool::new(false);
    let base = Engine::new(Settings::default()).unwrap();
    let rect = photo.rotated_full_rect(Rotation::None);
    let d_base = photo
        .preview_densities(40, Rotation::None, None, rect, &base, &cancelled)
        .unwrap();

    let enlarger_on = Engine::new(Settings {
        spatial: SpatialSettings {
            enlarger_diffusion: DiffusionFilterSettings {
                enabled: true,
                family: DiffusionFilterFamily::BlackProMist,
                strength: 0.75,
                spatial_scale: 1.2,
                halo_warmth: 0.3,
            },
            ..SpatialSettings::default()
        },
        ..Settings::default()
    })
    .unwrap();
    assert!(base.negative_key() == enlarger_on.negative_key());
    let d_enlarger = photo
        .preview_densities(40, Rotation::None, None, rect, &enlarger_on, &cancelled)
        .unwrap();
    assert!(Arc::ptr_eq(&d_base, &d_enlarger));
    assert_ne!(
        photo.preview(40, Some(&base)),
        photo.preview(40, Some(&enlarger_on))
    );

    let camera_on = Engine::new(Settings {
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
    })
    .unwrap();
    assert!(base.negative_key() != camera_on.negative_key());
    let d_camera = photo
        .preview_densities(40, Rotation::None, None, rect, &camera_on, &cancelled)
        .unwrap();
    assert!(!Arc::ptr_eq(&d_base, &d_camera));

    // DirectScan skips enlarger diffusion across preview, tile, and export.
    let direct_off = Engine::new(Settings {
        output_path: OutputPath::DirectScan,
        ..Settings::default()
    })
    .unwrap();
    let direct_on = Engine::new(Settings {
        output_path: OutputPath::DirectScan,
        spatial: SpatialSettings {
            enlarger_diffusion: DiffusionFilterSettings {
                enabled: true,
                family: DiffusionFilterFamily::CineBloom,
                strength: 1.5,
                spatial_scale: 1.5,
                halo_warmth: 0.6,
            },
            ..SpatialSettings::default()
        },
        ..Settings::default()
    })
    .unwrap();
    assert!(!direct_on.has_active_enlarger_diffusion());
    assert!(!direct_on.has_spatial_effects());
    assert_eq!(
        photo.preview(40, Some(&direct_off)),
        photo.preview(40, Some(&direct_on))
    );
    let region = PreviewRegion {
        x: 0,
        y: 0,
        width: 24,
        height: 16,
        stride: 1,
    };
    assert_eq!(
        photo
            .preview_region(Rotation::None, None, region, Some(&direct_off), &cancelled)
            .unwrap(),
        photo
            .preview_region(Rotation::None, None, region, Some(&direct_on), &cancelled)
            .unwrap()
    );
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
    assert_eq!(
        photo
            .detail_negatives
            .lock()
            .unwrap()
            .ready
            .as_ref()
            .unwrap()
            .key
            .enlarger_rect,
        CropRect::full(768, 512),
        "the batch must develop the viewport as one region",
    );
    for (&region, actual) in regions.iter().zip(batch) {
        let expected = photo
            .preview_region(rotation, crop, region, Some(&engine), &cancelled)
            .unwrap();
        assert_eq!(actual.dimensions(), (258, 258));
        assert!(actual == expected, "tile at ({}, {})", region.x, region.y);
    }
}

#[test]
fn detail_negative_cache_reuses_print_and_enlarger_edits_and_rebuilds_film_edits() {
    use crate::engine::DiffusionFilterSettings;

    let photo = preview_photo();
    let cancelled = AtomicBool::new(false);
    let region = PreviewRegion {
        x: -1,
        y: -1,
        width: 24,
        height: 18,
        stride: 2,
    };
    let filter = DiffusionFilterSettings {
        enabled: true,
        ..DiffusionFilterSettings::default()
    };
    let spatial = SpatialSettings {
        camera_diffusion: filter,
        enlarger_diffusion: filter,
        halation_enabled: true,
        dir_diffusion_enabled: true,
        grain_enabled: true,
        ..SpatialSettings::default()
    };
    let base = Settings {
        spatial,
        ..Settings::default()
    };
    let render = |settings| {
        let engine = Engine::new_with_seed(settings, 42).unwrap();
        let image = photo
            .preview_region(Rotation::None, None, region, Some(&engine), &cancelled)
            .unwrap();
        let densities = photo
            .detail_negatives
            .lock()
            .unwrap()
            .ready
            .as_ref()
            .unwrap()
            .densities
            .clone();
        (image, densities)
    };

    let (before, negative) = render(base);
    for edited in [
        Settings {
            print_ev: 1.0,
            ..base
        },
        Settings {
            spatial: SpatialSettings {
                enlarger_diffusion: DiffusionFilterSettings {
                    strength: 1.0,
                    ..filter
                },
                ..spatial
            },
            ..base
        },
    ] {
        let (after, cached) = render(edited);
        assert!(Arc::ptr_eq(&negative, &cached));
        assert_ne!(before, after);
    }

    for edited in [
        Settings { film: 10, ..base },
        Settings {
            camera_ev: 1.0,
            ..base
        },
        Settings {
            spatial: SpatialSettings {
                camera_diffusion: DiffusionFilterSettings {
                    strength: 1.0,
                    ..filter
                },
                ..spatial
            },
            ..base
        },
    ] {
        let (_, cached) = render(edited);
        assert!(!Arc::ptr_eq(&negative, &cached));
    }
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
}

#[test]
fn windowed_diffusion_tiles_and_ols_aligned_export_match_untiled_frame_without_seams() {
    use crate::engine::{DiffusionFilterFamily, DiffusionFilterSettings};

    // Rotated source -> 1620 × 52, crop 1600 × 36 so horizontal export crosses both 512 and
    // OLS_TILE_SIDE (1536) boundaries with bright HDR highlights right on the seams.
    let photo = Photo::from_raster(
        Rgb32FImage::from_fn(52, 1620, |x, y| {
            let near_seam = (508..516).contains(&y) || (1532..1540).contains(&y);
            let bright = if near_seam && (x % 7 == 2) {
                6.5
            } else if y % 197 < 3 && x % 11 < 2 {
                3.2
            } else {
                0.03
            };
            Rgb([
                bright + (x % 29) as f32 * 0.004,
                bright * 0.9 + (y % 71) as f32 * 0.001,
                bright * 0.8 + ((x ^ y) % 37) as f32 * 0.002,
            ])
        }),
        InputColor::Assumed(InputEncoding::LinearSrgb),
        32,
    );
    let rotation = Rotation::Cw90;
    let crop = CropRect {
        x: 9,
        y: 7,
        width: 1600,
        height: 36,
    };
    let engine = Engine::new_with_seed(
        Settings {
            film: 10,
            spatial: SpatialSettings {
                camera_diffusion: DiffusionFilterSettings {
                    enabled: true,
                    family: DiffusionFilterFamily::CineBloom,
                    strength: 0.75,
                    spatial_scale: 0.3,
                    halo_warmth: 0.35,
                },
                enlarger_diffusion: DiffusionFilterSettings {
                    enabled: true,
                    family: DiffusionFilterFamily::BlackProMist,
                    strength: 0.75,
                    spatial_scale: 0.25,
                    halo_warmth: -0.25,
                },
                halation_enabled: true,
                halation_amount: 3.5,
                scatter_enabled: true,
                dir_diffusion_enabled: true,
                grain_enabled: true,
                print_glare_enabled: true,
                print_glare_percent: 0.12,
                ..SpatialSettings::default()
            },
            scanner: ScannerSettings {
                unsharp_enabled: true,
                unsharp_sigma: 1.4,
                unsharp_amount: 0.65,
                ..ScannerSettings::default()
            },
            ..Settings::default()
        },
        0x51a7_1a1e,
    )
    .unwrap();

    let cancelled = AtomicBool::new(false);
    let grid = SampleGrid {
        rotation,
        crop,
        stride: 1,
    };
    let pixel_um = photo.full_pixel_size_um(&engine);
    let full_dims = [crop.width, crop.height];
    let mut full_neg = photo
        .sample_grid(grid, CropRect::full(crop.width, crop.height), &cancelled)
        .unwrap();
    engine
        .develop_negative_in_place_cancellable(
            &mut full_neg,
            crop.width as usize,
            crop.height as usize,
            pixel_um,
            grid.origin(0, 0),
            &cancelled,
        )
        .unwrap();
    let full_print_raw = engine
        .expose_and_diffuse_print_cancellable(
            &full_neg,
            [0, 0, crop.width, crop.height],
            [0, 0, crop.width, crop.height],
            full_dims,
            pixel_um,
            &cancelled,
        )
        .unwrap();

    // Verify streaming `diffuse_enlarger_windowed_cancellable` matches `expose_and_diffuse_print_cancellable`.
    let seam_interior = [1500, 4, 96, 28];
    let streamed_print_raw = engine
        .diffuse_enlarger_windowed_cancellable(
            seam_interior,
            full_dims,
            pixel_um,
            &cancelled,
            |[wx, wy, ww, wh], cancelled| {
                let win = CropRect {
                    x: wx,
                    y: wy,
                    width: ww,
                    height: wh,
                };
                let plan = SpatialTilePlan::new(grid, pixel_um, &engine);
                let neg = photo
                    .develop_tile_negative(plan, win, &engine, cancelled, false)
                    .unwrap();
                let mut raw = Arc::unwrap_or_clone(neg);
                engine.map_print_linear_exposure_in_place(&mut raw, cancelled)?;
                Some((win, raw))
            },
            |(win, raw), sx, sy| raw[win.pixel_index(sx, sy)],
        )
        .unwrap();
    let mut max_stream_err = 0.0_f64;
    for dy in 0..seam_interior[3] {
        for dx in 0..seam_interior[2] {
            let got = streamed_print_raw[(dy * seam_interior[2] + dx) as usize];
            let exp = full_print_raw
                [((seam_interior[1] + dy) * crop.width + (seam_interior[0] + dx)) as usize];
            for c in 0..3 {
                max_stream_err = max_stream_err.max((got[c] - exp[c]).abs());
            }
        }
    }
    assert!(
        max_stream_err < 1e-8,
        "streamed enlarger diffusion max_err={max_stream_err:e}"
    );
    println!("streamed enlarger diffusion max error {max_stream_err:.16e}");

    let glare = grid
        .print_glare(&engine, CropRect::full(crop.width, crop.height), &cancelled)
        .unwrap();
    let transform = engine.output_transform(OutputColorSpace::Srgb, false);
    let mut expected_export: Vec<[f64; 3]> = full_print_raw
        .iter()
        .enumerate()
        .map(|(idx, &raw)| {
            let x = idx as u32 % crop.width;
            let y = idx as u32 / crop.width;
            engine.linear_output_from_print_raw_in(
                raw,
                glare.as_ref().map(|g| g.amount(x, y)),
                &transform,
            )
        })
        .collect();
    let mut expected_preview: Vec<[f64; 3]> = full_print_raw
        .iter()
        .enumerate()
        .map(|(idx, &raw)| {
            let x = idx as u32 % crop.width;
            let y = idx as u32 / crop.width;
            engine.linear_output_from_print_raw(raw, glare.as_ref().map(|g| g.amount(x, y)))
        })
        .collect();
    if let Some((sigma, amount)) = engine.unsharp_mask() {
        crate::engine::apply_unsharp_mask_cancellable(
            &mut expected_export,
            crop.width as usize,
            crop.height as usize,
            sigma,
            amount,
            &cancelled,
        )
        .unwrap();
        crate::engine::apply_unsharp_mask_cancellable(
            &mut expected_preview,
            crop.width as usize,
            crop.height as usize,
            sigma,
            amount,
            &cancelled,
        )
        .unwrap();
    }

    let progress = ExportProgress::default();
    let exported = photo
        .render_export(
            rotation,
            crop,
            &engine,
            &transform,
            &progress,
            &std::env::temp_dir(),
            |v| v,
        )
        .unwrap();
    assert_eq!(progress.rows(), crop.height);
    let plan = SpatialTilePlan::new(grid, pixel_um, &engine);
    let full_frame_progress = ExportProgress::default();
    let mut full_frame_output = vec![0.0; crop.pixels() as usize * 3];
    let steps = engine
        .full_frame_diffusion_export_steps(full_dims, pixel_um, 256 * 1024 * 1024)
        .unwrap();
    photo
        .render_full_frame_diffusion_export(
            plan,
            steps,
            &engine,
            &transform,
            &full_frame_progress,
            &|v| v,
            &mut full_frame_output,
        )
        .unwrap();
    assert_eq!(full_frame_progress.progress_per_mille(crop.height), 1000);
    assert!(
        full_frame_output
            .iter()
            .zip(exported.as_raw())
            .all(|(a, b)| (a - b).abs() < 1e-8)
    );
    // Exercise the bounded two-stage path with partial edge blocks and a
    // write/read seam through the scratch grid.
    let rects = [
        CropRect::full(1024, crop.height),
        CropRect {
            x: 1024,
            ..CropRect::full(crop.width - 1024, crop.height)
        },
    ];
    let scratch_progress = ExportProgress::default();
    let neg_steps: u64 = rects
        .iter()
        .map(|rect| {
            let padded = rect.padded(plan.post_camera_neg_pad, grid.dimensions());
            engine.camera_diffusion_progress_steps(
                [padded.width, padded.height],
                full_dims,
                pixel_um,
            ) + 4
        })
        .sum();
    let render_steps: u64 = rects
        .iter()
        .map(|rect| {
            let padded = rect.padded(plan.scan_pad, grid.dimensions());
            engine.enlarger_diffusion_progress_steps(
                [padded.width, padded.height],
                full_dims,
                pixel_um,
            ) + 3
        })
        .sum();
    scratch_progress.set_work_total(neg_steps + render_steps);
    let scratch_dir = tempfile::tempdir().unwrap();
    let scratch = photo
        .prepare_print_exposure_scratch(
            scratch_dir.path(),
            plan,
            rects.into_iter(),
            &engine,
            &scratch_progress,
        )
        .unwrap();
    assert!((1..1000).contains(&scratch_progress.progress_per_mille(crop.height)));
    assert_eq!(scratch_progress.rows(), 0);
    let mut print_cache = BlockSampleCache::default();
    for rect in rects {
        let padded = rect.padded(plan.scan_pad, grid.dimensions());
        let tile = scratch
            .diffuse_tile(plan, padded, &engine, &scratch_progress, &mut print_cache)
            .unwrap();
        let mut output = vec![[0.0; 3]; rect.pixels() as usize];
        let mut rows: Vec<_> = output
            .as_flattened_mut()
            .chunks_exact_mut(rect.width as usize * 3)
            .collect();
        Photo::encode_spatial_export_tile(
            plan,
            rect,
            tile,
            &engine,
            &transform,
            &scratch_progress,
            &|v| v,
            &mut rows,
        )
        .unwrap();
        for y in 0..rect.height {
            for x in 0..rect.width {
                let actual = output[(y * rect.width + x) as usize];
                let expected = exported[(rect.x + x, rect.y + y)].0;
                assert!(
                    actual
                        .into_iter()
                        .zip(expected)
                        .all(|(a, b)| (a - b).abs() < 1e-8)
                );
            }
        }
    }
    scratch_progress.check_work_complete().unwrap();
    scratch_progress.cancel();
    assert!(matches!(
        scratch.diffuse_tile(plan, rects[0], &engine, &scratch_progress, &mut print_cache),
        Err(error) if error == CANCELLED
    ));
    drop(scratch);
    assert_eq!(std::fs::read_dir(scratch_dir.path()).unwrap().count(), 0);
    let mut max_export_err = 0.0_f64;
    for y in 0..crop.height {
        for x in 0..crop.width {
            let got = exported[(x, y)].0;
            let exp = expected_export[(y * crop.width + x) as usize];
            for c in 0..3 {
                max_export_err = max_export_err.max((got[c] - exp[c]).abs());
            }
        }
    }
    assert!(
        max_export_err < 1e-8,
        "tiled export max_err={max_export_err:e}"
    );

    // Check 1:1 preview_region tiles straddling both 512 and 1536 seams.
    for x0 in [0_i64, 496, 1516] {
        let tw = 64_u32;
        let region = PreviewRegion {
            x: x0,
            y: 0,
            width: tw,
            height: crop.height,
            stride: 1,
        };
        let tile = photo
            .preview_region(rotation, Some(crop), region, Some(&engine), &cancelled)
            .unwrap();
        for y in 0..crop.height {
            for dx in 0..tw {
                let gx = (x0 as u32 + dx).min(crop.width - 1);
                let exp = encode_scan(expected_preview[(y * crop.width + gx) as usize])
                    .map(|v| (255.0 * v.clamp(0.0, 1.0)).round() as u8);
                let got = tile[(dx, y)].0;
                assert_eq!([got[0], got[1], got[2]], exp, "1:1 seam ({gx}, {y})");
            }
        }
    }

    // Also exercise the `stride > 1` windowed camera diffusion path.
    let strided_grid = SampleGrid {
        rotation,
        crop,
        stride: 2,
    };
    let (sw, sh) = strided_grid.dimensions();
    let mut strided_neg = photo
        .sample_grid(strided_grid, CropRect::full(sw, sh), &cancelled)
        .unwrap();
    engine
        .develop_negative_in_place_cancellable(
            &mut strided_neg,
            sw as usize,
            sh as usize,
            pixel_um * 2.0,
            strided_grid.origin(0, 0),
            &cancelled,
        )
        .unwrap();
    let strided_raw = engine
        .expose_and_diffuse_print_cancellable(
            &strided_neg,
            [0, 0, sw, sh],
            [0, 0, sw, sh],
            [sw, sh],
            pixel_um * 2.0,
            &cancelled,
        )
        .unwrap();
    let strided_glare = strided_grid
        .print_glare(&engine, CropRect::full(sw, sh), &cancelled)
        .unwrap();
    let mut strided_preview: Vec<[f64; 3]> = strided_raw
        .iter()
        .enumerate()
        .map(|(idx, &raw)| {
            let x = idx as u32 % sw;
            let y = idx as u32 / sw;
            engine.linear_output_from_print_raw(raw, strided_glare.as_ref().map(|g| g.amount(x, y)))
        })
        .collect();
    if let Some((sigma, amount)) = engine.unsharp_mask() {
        crate::engine::apply_unsharp_mask_cancellable(
            &mut strided_preview,
            sw as usize,
            sh as usize,
            sigma / 2.0,
            amount,
            &cancelled,
        )
        .unwrap();
    }
    let strided_tile = photo
        .preview_region(
            rotation,
            Some(crop),
            PreviewRegion {
                x: 240,
                y: 0,
                width: 48,
                height: sh,
                stride: 2,
            },
            Some(&engine),
            &cancelled,
        )
        .unwrap();
    for y in 0..sh {
        for dx in 0..48 {
            let gx = 240 + dx;
            let exp = encode_scan(strided_preview[(y * sw + gx) as usize])
                .map(|v| (255.0 * v.clamp(0.0, 1.0)).round() as u8);
            let got = strided_tile[(dx, y)].0;
            assert_eq!([got[0], got[1], got[2]], exp, "stride=2 ({gx}, {y})");
        }
    }
}

#[test]
fn high_megapixel_spatial_tile_scratch_stays_within_export_budget() {
    use crate::engine::{DiffusionFilterFamily, DiffusionFilterSettings};

    const BUDGET: u64 = TILE_SCRATCH_BUDGET_BYTES;
    let cinebloom_warm = DiffusionFilterSettings {
        enabled: true,
        family: DiffusionFilterFamily::CineBloom,
        strength: 1.0,
        spatial_scale: 1.5,
        halo_warmth: 0.5,
    };
    let cinebloom_cool = DiffusionFilterSettings {
        halo_warmth: -0.4,
        ..cinebloom_warm
    };

    let configs = [
        SpatialSettings {
            camera_diffusion: cinebloom_warm,
            ..SpatialSettings::default()
        },
        SpatialSettings {
            enlarger_diffusion: cinebloom_cool,
            ..SpatialSettings::default()
        },
        SpatialSettings {
            camera_diffusion: cinebloom_warm,
            enlarger_diffusion: cinebloom_cool,
            grain_enabled: true,
            print_glare_enabled: true,
            ..SpatialSettings::default()
        },
    ];

    for spatial in configs {
        let engine = Engine::new(Settings {
            spatial,
            scanner: ScannerSettings {
                unsharp_enabled: true,
                unsharp_sigma: 1.8,
                unsharp_amount: 0.8,
                ..ScannerSettings::default()
            },
            ..Settings::default()
        })
        .unwrap();

        // 24 MP, 60 MP, and 100 MP exports use OLS-aligned tiles within the 256 MiB scratch budget.
        for [w, h] in [[6000, 4000], [9504, 6336], [11648, 8736]] {
            let pixel_um = 36_000.0 / f64::from(w);
            assert!(!engine.fits_single_pass_spatial_export([w, h], pixel_um, BUDGET));
            let plan = SpatialTilePlan::new(
                SampleGrid {
                    rotation: Rotation::None,
                    crop: CropRect::full(w, h),
                    stride: 1,
                },
                pixel_um,
                &engine,
            );
            let separate = plan.camera_pad > 0 && plan.enlarger_pad > 0;
            let tile_dims = plan.optical_export_tile_dims(&engine, separate);
            assert!(tile_dims[0] <= OLS_TILE_SIDE);
            assert!(tile_dims[1] <= OLS_TILE_HEIGHT);
            assert!(
                tile_dims
                    .into_iter()
                    .all(|dim| dim.is_multiple_of(SAMPLE_BLOCK_SIDE))
            );
            let (prepare, render) = plan.export_tile_scratch(&engine, tile_dims, separate);
            assert_eq!(prepare > 0, separate);
            assert!(
                prepare.max(render) <= BUDGET,
                "{w}x{h}, {tile_dims:?}: prepare={prepare}, render={render}, budget={BUDGET}"
            );
            println!("{w}x{h}, {tile_dims:?}: prepare={prepare}, render={render}");
        }
    }

    // A machine's live buffers reduce its available FFT budget. Known
    // headroom permits the 24 MP direct path. Low or unknown memory keeps the
    // same image on the bounded tile path.
    let dims = [6000, 4000];
    let engine = Engine::new(Settings {
        spatial: SpatialSettings {
            camera_diffusion: cinebloom_warm,
            enlarger_diffusion: cinebloom_cool,
            ..SpatialSettings::default()
        },
        ..Settings::default()
    })
    .unwrap();
    let gib = 1024_u64.pow(3);
    let live_buffers = u64::from(dims[0]) * u64::from(dims[1]) * 18;
    for (available, expect_full_frame) in [(0, false), (2 * gib, false), (8 * gib, true)] {
        let budget = full_frame_scratch_budget(available, live_buffers);
        assert!(budget <= FULL_FRAME_SCRATCH_BUDGET_BYTES);
        assert_eq!(
            engine
                .full_frame_diffusion_export_steps(dims, 6.0, budget)
                .is_some(),
            expect_full_frame,
        );
    }

    // The camera prepass owns the wider halo when both optical stages use scratch.
    let all_stages = Engine::new(Settings {
        spatial: SpatialSettings {
            camera_diffusion: cinebloom_warm,
            enlarger_diffusion: cinebloom_cool,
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
    let plan = SpatialTilePlan::new(
        SampleGrid {
            rotation: Rotation::None,
            crop: CropRect::full(6000, 4000),
            stride: 1,
        },
        6.0,
        &all_stages,
    );
    let preferred = [OLS_TILE_SIDE, OLS_TILE_HEIGHT];
    let (preferred_prepare, _) = plan.export_tile_scratch(&all_stages, preferred, true);
    let tile_dims = plan.optical_export_tile_dims(&all_stages, true);
    let (prepare, render) = plan.export_tile_scratch(&all_stages, tile_dims, true);
    assert!(preferred_prepare > BUDGET);
    assert!(prepare < preferred_prepare);
    assert!(render <= BUDGET);
    assert!(prepare < 900 * 1024 * 1024, "prepare={prepare}");
    println!("6000x4000, all stages, {tile_dims:?}: prepare={prepare}, render={render}");

    // Moderate-resolution camera diffusion that fits in Direct 2D FFT uses a single untiled pass.
    let moderate = Engine::new(Settings {
        spatial: SpatialSettings {
            camera_diffusion: DiffusionFilterSettings {
                enabled: true,
                family: DiffusionFilterFamily::CineBloom,
                strength: 0.75,
                spatial_scale: 1.0,
                halo_warmth: 0.0,
            },
            ..SpatialSettings::default()
        },
        ..Settings::default()
    })
    .unwrap();
    assert!(moderate.fits_single_pass_spatial_export([2000, 1333], 18.0, BUDGET));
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
