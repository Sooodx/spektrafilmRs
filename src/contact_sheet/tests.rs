use super::*;
use crate::{
    edit::{EditInput, EditParameters, EditPreset},
    engine::{DiffusionFilterSettings, ScannerSettings, SpatialSettings},
    photo::{CropRect, Photo, Rotation},
};
use cosmic_text::{FontSystem, fontdb::Database};
use image::{ImageDecoder, ImageEncoder, ImageReader, RgbImage, codecs::png::PngEncoder};
use std::{
    collections::HashMap,
    fs::{self, File},
    io::Cursor,
    thread,
    time::{Duration, Instant},
};
use tiff::{
    encoder::{Rational, TiffEncoder},
    tags::Tag,
};

fn config() -> ContactSheetConfig {
    ContactSheetConfig {
        title: "暗房样张".into(),
        recipe_summary: "Portra 400 · Fujicolor Crystal Archive".into(),
        columns: 4,
        theme: ContactSheetTheme::DarkroomBlack,
        pagination: ContactSheetPagination::Paged,
        width_px: ContactSheetWidth::Standard4000.pixels(),
        show_header: true,
        show_captions: true,
        show_exif: true,
        show_stars: true,
        format: ContactSheetFormat::Jpeg,
        color_space: OutputColorSpace::Srgb,
        default_encoding: InputEncoding::LinearProPhoto,
        default_raw_wb: RawWhiteBalance::Camera,
        auto_exposure: BatchAutoExposure::ForceOff,
        replace_existing: false,
        protected_sources: Vec::new(),
    }
}

fn frame(source: PathBuf) -> ContactSheetFrame {
    ContactSheetFrame {
        label: source.file_name().unwrap().to_str().unwrap().to_owned(),
        source,
        frame_number: 1,
        starred: true,
    }
}

fn preset() -> EditPreset {
    EditPreset {
        settings: Settings::default(),
        raw_white_balance: None,
    }
}

#[test]
fn a_frame_excluded_by_roll_scope_cannot_be_a_contact_sheet_destination() {
    let temp = tempfile::tempdir().unwrap();
    let source = temp.path().join("included.png");
    RgbImage::new(8, 6).save(&source).unwrap();
    let output = temp.path().join("excluded.jpg");
    fs::write(&output, b"original").unwrap();
    let mut config = config();
    config.replace_existing = true;
    config.protected_sources.push(output.clone());

    let error = render_contact_sheet(
        &[frame(source)],
        &BatchRecipeSource::Preset(preset()),
        &config,
        &output,
        &ContactSheetProgress::new(1),
    )
    .unwrap_err();
    assert!(error.contains("不能覆盖"));
    assert_eq!(fs::read(output).unwrap(), b"original");
}

#[test]
fn plans_classic_page_rhythm_and_shortens_the_last_page() {
    for (columns, expected_rows) in [(4, 5), (5, 6), (6, 6)] {
        let mut cfg = config();
        cfg.columns = columns;
        let expected_frames = (columns * expected_rows) as usize;
        let one = plan_layout(expected_frames, &cfg).unwrap();
        assert_eq!(one.sheet_width, 4000);
        assert_eq!(one.pages, 1);
        assert_eq!(one.frames_per_page, expected_frames);
        let top = one.margin * 2 + one.header_height;
        let full_height = top + expected_rows * one.cell_height + (expected_rows - 1) * one.row_gap;
        assert_eq!(one.first_page_height, full_height);
        assert_eq!(one.page_heights, [full_height]);

        let multi = plan_layout(2 * expected_frames + 1, &cfg).unwrap();
        assert_eq!(multi.pages, 3);
        assert_eq!(
            multi.page_heights,
            [full_height, full_height, top + one.cell_height]
        );
        assert_eq!(
            multi.cell_image_max_side,
            multi.cell_width - 2 * multi.border_width
        );
    }
    assert_eq!(ContactSheetWidth::Print6000.pixels(), 6000);
}

#[test]
fn plans_single_tall_sheet_and_rejects_invalid_geometry() {
    let mut cfg = config();
    cfg.pagination = ContactSheetPagination::SingleTall;
    let tall = plan_layout(21, &cfg).unwrap();
    assert_eq!(tall.pages, 1);
    assert_eq!(tall.frames_per_page, 21);
    assert_eq!(tall.page_heights, [tall.first_page_height]);
    let error = plan_layout(10_000, &cfg).unwrap_err();
    assert!(error.contains("16384") && error.contains("分页"));
    assert!(plan_layout(0, &cfg).unwrap_err().contains("没有"));
    cfg.columns = 0;
    assert!(plan_layout(1, &cfg).unwrap_err().contains("列数"));
    cfg.columns = 9;
    assert!(plan_layout(1, &cfg).unwrap_err().contains("列数"));
    cfg.columns = 4;
    cfg.width_px = 0;
    assert!(plan_layout(1, &cfg).unwrap_err().contains("宽度"));
    cfg.width_px = 65_536;
    assert!(plan_layout(1, &cfg).unwrap_err().contains("65535"));
    cfg.width_px = 4000;
    cfg.show_header = false;
    cfg.show_captions = false;
    cfg.show_exif = false;
    let bare = plan_layout(4, &cfg).unwrap();
    assert_eq!(bare.header_height, 0);
    assert_eq!(bare.caption_height, 0);
    assert_eq!(bare.first_page_height, 2 * bare.margin + bare.cell_width);
}

#[test]
fn names_pages_with_zero_padding_and_preserves_the_extension() {
    let path = Path::new("album/sheet.jpg");
    assert_eq!(page_output_paths(path, 1).unwrap(), [path]);
    assert_eq!(
        page_output_paths(path, 2).unwrap(),
        [
            Path::new("album/sheet-01.jpg"),
            Path::new("album/sheet-02.jpg")
        ]
    );
    let many = page_output_paths(Path::new("暗房.v2.TIF"), 105).unwrap();
    assert_eq!(many[0], Path::new("暗房.v2-001.TIF"));
    assert_eq!(many[104], Path::new("暗房.v2-105.TIF"));
    assert_eq!(ContactSheetFormat::Tiff16.extension(), "tiff");
}

#[test]
fn protects_source_for_every_page_before_rendering() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("sheet-02.jpg");
    let original = b"the source must not be changed";
    fs::write(&source, original).unwrap();
    let one_frame = frame(source.clone());
    let mut cfg = config();
    cfg.replace_existing = true;
    let recipe = BatchRecipeSource::Preset(preset());

    let frames = vec![one_frame.clone(); 21];
    let progress = ContactSheetProgress::new(frames.len());
    let result = render_contact_sheet(
        &frames,
        &recipe,
        &cfg,
        &dir.path().join("sheet.jpg"),
        &progress,
    );
    assert!(result.unwrap_err().contains("不能覆盖"));
    assert_eq!(progress.snapshot().completed_frames, 0);
    assert!(!dir.path().join("sheet-01.jpg").exists());

    let alias = dir.path().join("alias.jpg");
    fs::hard_link(&source, &alias).unwrap();
    let result = render_contact_sheet(
        &[one_frame],
        &recipe,
        &cfg,
        &alias,
        &ContactSheetProgress::new(1),
    );
    assert!(result.unwrap_err().contains("不能覆盖"));
    assert_eq!(fs::read(source).unwrap(), original);
    assert_eq!(fs::read(alias).unwrap(), original);
}

fn write_exif_png(path: &Path, rgb: &RgbImage) {
    let mut metadata = Cursor::new(Vec::new());
    let mut tiff = TiffEncoder::new(&mut metadata).unwrap();
    let mut exif = tiff.extra_directory().unwrap();
    exif.write_tag(Tag::Unknown(33434), Rational { n: 1, d: 250 })
        .unwrap();
    exif.write_tag(Tag::Unknown(33437), Rational { n: 28, d: 10 })
        .unwrap();
    exif.write_tag(Tag::Unknown(34855), 400u16).unwrap();
    let offset = exif.finish_with_offsets().unwrap().offset;
    let mut ifd = tiff.image_directory().unwrap();
    ifd.write_tag(Tag::ExifDirectory, offset).unwrap();
    ifd.finish().unwrap();

    let mut encoder = PngEncoder::new(File::create(path).unwrap());
    encoder.set_exif_metadata(metadata.into_inner()).unwrap();
    encoder
        .write_image(
            rgb.as_raw(),
            rgb.width(),
            rgb.height(),
            image::ExtendedColorType::Rgb8,
        )
        .unwrap();
}

fn decode_sheet(path: &Path, cfg: &ContactSheetConfig) -> SheetImage {
    let mut decoder = ImageReader::open(path).unwrap().into_decoder().unwrap();
    let mut embedded = decoder.icc_profile().unwrap().unwrap();
    let mut expected = output_profile(cfg.color_space, false).encode().unwrap();
    // ICC headers contain the time at which the profile was serialized.
    embedded[24..36].fill(0);
    expected[24..36].fill(0);
    assert_eq!(embedded, expected);
    let image = image::DynamicImage::from_decoder(decoder).unwrap();
    match (&image, cfg.format) {
        (image::DynamicImage::ImageRgb8(_), ContactSheetFormat::Jpeg)
        | (image::DynamicImage::ImageRgb16(_), ContactSheetFormat::Tiff16) => {}
        _ => panic!("unexpected color type {:?}", image.color()),
    }
    image.into_rgb16()
}

fn near(pixel: [u16; 3], color: [u16; 3], tolerance: u16) -> bool {
    pixel
        .into_iter()
        .zip(color)
        .all(|(p, c)| p.abs_diff(c) <= tolerance)
}

fn ink_in(image: &SheetImage, area: CropRect, background: [u16; 3]) -> bool {
    (area.y..area.y + area.height)
        .any(|y| (area.x..area.x + area.width).any(|x| !near(image[(x, y)].0, background, 9_000)))
}

#[test]
fn renders_both_themes_and_formats_with_exact_rotated_crop_and_icc() {
    const WARM: [u8; 3] = [161, 57, 26];
    const COOL: [u8; 3] = [25, 105, 189];
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("京都胶卷_01.png");
    let rgb = RgbImage::from_fn(480, 320, |x, y| {
        Rgb(if y < 180 {
            [193, 191, 31]
        } else if x < 160 {
            WARM
        } else {
            COOL
        })
    });
    write_exif_png(&source, &rgb);
    let mut cfg = config();
    cfg.width_px = 520;
    cfg.show_exif = true;
    let test_fonts = !FontSystem::new().db().is_empty();
    let photo = Photo::open(&source, InputEncoding::LinearSrgb).unwrap();
    assert_eq!(
        photo.exif_capture_summary().as_deref(),
        Some("f/2.8 · 1/250s · ISO 400")
    );
    let parameters = EditParameters {
        settings: Settings::default(),
        input: EditInput::Raster(InputEncoding::LinearSrgb),
        rotation: Rotation::Cw90,
        crop: Some(CropRect {
            x: 30,
            y: 62,
            width: 100,
            height: 200,
        }),
        effect_seed: 15,
    };
    let recipe = BatchRecipeSource::PerFrameWithFallback {
        overrides: HashMap::from([(source.clone(), parameters)]),
        fallback: preset(),
    };
    let frame = frame(source);
    let engine =
        Engine::new_with_exposure(parameters.settings, parameters.effect_seed, 0.0).unwrap();
    for theme in [
        ContactSheetTheme::DarkroomBlack,
        ContactSheetTheme::ProofLight,
    ] {
        for space in [OutputColorSpace::Srgb, OutputColorSpace::DisplayP3] {
            for format in [ContactSheetFormat::Jpeg, ContactSheetFormat::Tiff16] {
                cfg.format = format;
                cfg.theme = theme;
                cfg.color_space = space;
                let path = dir
                    .path()
                    .join(format!("{theme:?}-{space:?}.{}", format.extension()));
                let progress = ContactSheetProgress::new(1);
                let report = render_contact_sheet(
                    std::slice::from_ref(&frame),
                    &recipe,
                    &cfg,
                    &path,
                    &progress,
                )
                .unwrap();
                assert_eq!(report.output_paths, std::slice::from_ref(&path));
                assert_eq!(report.rendered_frames, 1);
                assert!(report.failed_frames.is_empty());
                assert!(!report.cancelled);
                assert!(fs::metadata(&path).unwrap().len() > 0);
                let snapshot = progress.snapshot();
                assert_eq!(
                    (
                        snapshot.completed_frames,
                        snapshot.total_pages,
                        snapshot.written_pages
                    ),
                    (1, 1, 1)
                );
                assert_eq!(snapshot.phase, ContactSheetPhase::Finished);

                let palette = Palette::new(theme, space).unwrap();
                let image = decode_sheet(&path, &cfg);
                let plan = plan_layout(1, &cfg).unwrap();
                assert_eq!(
                    image.dimensions(),
                    (plan.sheet_width, plan.first_page_height)
                );
                let x = plan.grid_x;
                let y = plan.margin + plan.header_height;
                let side = plan.cell_image_max_side;
                let center_x = x + plan.cell_width / 2;
                let uniform_color = |rgb: [u8; 3]| {
                    engine
                        .pixel_in(rgb.map(|v| f64::from(v) / 255.0), space, true)
                        .map(|v| (v.clamp(0.0, 1.0) * 65535.0).round() as u16)
                };
                let tolerance = if format == ContactSheetFormat::Jpeg {
                    2800
                } else {
                    8
                };
                // The right/lower original quadrant lies below the left/lower
                // quadrant after the clockwise rotation. The crop excludes yellow.
                for (sample_y, expected) in [(y + side / 4, WARM), (y + 3 * side / 4, COOL)] {
                    let pixel = image[(center_x, sample_y)].0;
                    assert!(
                        near(pixel, uniform_color(expected), tolerance),
                        "{theme:?} {space:?} {format:?}: {pixel:?}"
                    );
                }
                assert!(near(
                    image[(x + 8, y + side / 2)].0,
                    palette.background,
                    tolerance
                ));
                assert!(near(
                    image[(x + plan.cell_width - 9, y + side / 2)].0,
                    palette.background,
                    tolerance
                ));
                if format == ContactSheetFormat::Tiff16 {
                    for row in [y + plan.border_width, y + side] {
                        let content = (x + plan.border_width..x + plan.border_width + side)
                            .filter(|&x| image[(x, row)].0 != palette.background)
                            .count();
                        assert_eq!(content as u32, side.div_ceil(2));
                    }
                    assert_eq!(image[(x, y + side / 2)].0, palette.border);
                }

                let caption_y = y + plan.cell_width + plan.caption_gap;
                let star_x = x + plan.cell_width - plan.caption_size;
                let star_y = caption_y + (line_height(plan.caption_size) - plan.caption_size) / 2;
                assert!((star_x..star_x + plan.caption_size).any(|sx| {
                    (star_y..star_y + plan.caption_size)
                        .any(|sy| near(image[(sx, sy)].0, palette.star, 5000))
                }));
                if test_fonts {
                    let title = CropRect {
                        x: plan.margin,
                        y: plan.margin,
                        width: plan.title_size * 5,
                        height: line_height(plan.title_size),
                    };
                    let caption = CropRect {
                        x: x + 16,
                        y: caption_y,
                        width: plan.cell_width - plan.caption_size - 16,
                        height: line_height(plan.caption_size),
                    };
                    let exif = CropRect {
                        x,
                        y: caption_y + line_height(plan.caption_size) + plan.caption_gap,
                        width: plan.cell_width,
                        height: line_height(plan.detail_size),
                    };
                    for (name, area) in [("title", title), ("filename", caption), ("EXIF", exif)] {
                        assert!(
                            ink_in(&image, area, palette.background),
                            "missing {name} for {theme:?} {space:?} {format:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn draws_distinct_chinese_glyphs_and_clips_long_single_line_labels() {
    let fonts = FontSystem::new();
    let has_cjk = fonts.db().faces().any(|face| {
        face.families.iter().any(|(name, _)| {
            [
                "Noto Sans CJK SC",
                "Source Han Sans SC",
                "PingFang SC",
                "Microsoft YaHei",
            ]
            .contains(&name.as_str())
        })
    });
    let mut text = TextRenderer::with_fonts(fonts);
    let mut long = SheetImage::new(150, 48);
    let white = [u16::MAX; 3];
    text.draw(
        &mut long,
        TextLine::new(5, 5, 60, 20),
        "京都胶卷_01.png：一个特别长的文件名",
        white,
    );
    assert!(
        long.enumerate_pixels()
            .all(|(x, y, p)| { p.0 == [0; 3] || ((5..65).contains(&x) && (5..30).contains(&y)) })
    );
    if has_cjk {
        let mut first = SheetImage::new(32, 32);
        let mut second = first.clone();
        text.draw(&mut first, TextLine::new(0, 0, 32, 20), "京", white);
        text.draw(&mut second, TextLine::new(0, 0, 32, 20), "都", white);
        assert!(first.pixels().any(|p| p.0 != [0; 3]));
        assert!(second.pixels().any(|p| p.0 != [0; 3]));
        assert_ne!(
            first, second,
            "both Han characters rendered as the same glyph"
        );
        assert!(
            long.pixels().any(|p| p.0 != [0; 3] && p.0 != white),
            "text should be antialiased"
        );
        let mut explicit_fit = SheetImage::new(150, 48);
        text.draw(
            &mut explicit_fit,
            TextLine::new(5, 5, 60, 20),
            "京都…",
            white,
        );
        assert_eq!(long, explicit_fit);
    }
}

#[test]
fn missing_fonts_skip_text_but_stars_still_draw_with_antialiasing() {
    let mut text = TextRenderer::with_fonts(FontSystem::new_with_locale_and_db(
        "zh-CN".into(),
        Database::new(),
    ));
    let background = [4096; 3];
    let accent = [52_000, 54_000, 40_000];
    let mut image = SheetImage::from_pixel(80, 30, Rgb(background));
    text.draw(
        &mut image,
        TextLine::new(1, 1, 60, 18),
        "暗房样张 · test",
        accent,
    );
    assert!(image.pixels().all(|p| p.0 == background));
    draw_star(&mut image, 5, 3, 19, accent);
    assert!(image.pixels().any(|p| p.0 == accent));
    assert!(image.pixels().any(|p| p.0 != background && p.0 != accent));
    assert_eq!(image[(5, 3)].0, background);
}

#[test]
fn keeps_spatial_effects_and_sharpening_in_the_cell_renderer() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("gradient.png");
    RgbImage::from_fn(80, 64, |x, y| Rgb([35 + x as u8 * 2, 22 + y as u8 * 3, 92]))
        .save(&path)
        .unwrap();
    let photo = Photo::open(&path, InputEncoding::Srgb).unwrap();
    let settings = Settings {
        spatial: SpatialSettings {
            halation_enabled: true,
            grain_enabled: true,
            print_glare_enabled: true,
            enlarger_diffusion: DiffusionFilterSettings {
                enabled: true,
                strength: 0.2,
                ..DiffusionFilterSettings::default()
            },
            ..SpatialSettings::default()
        },
        scanner: ScannerSettings {
            unsharp_enabled: true,
            ..ScannerSettings::default()
        },
        ..Settings::default()
    };
    let engine = Engine::new_with_exposure(settings, 42, 0.0).unwrap();
    let bypass = Engine::new_with_exposure(Settings::default(), 42, 0.0).unwrap();
    let cancelled = AtomicBool::new(false);
    let render = |engine| {
        photo.render_cell_cancellable(
            45,
            Rotation::None,
            None,
            engine,
            OutputColorSpace::Srgb,
            &cancelled,
        )
    };
    let cell = render(&engine).unwrap();
    assert_ne!(cell, render(&bypass).unwrap());
    let preview = photo
        .preview_cancellable(45, Rotation::None, None, Some(&engine), &cancelled)
        .unwrap();
    assert_eq!(cell.dimensions(), preview.dimensions());
    for (cell, preview) in cell.pixels().zip(preview.pixels()) {
        for (&a, &b) in cell.0.iter().zip(&preview.0) {
            assert!((((u32::from(a) + 128) / 257) as u8).abs_diff(b) <= 1);
        }
    }
    cancelled.store(true, Ordering::Relaxed);
    assert!(render(&engine).is_none());
}

#[test]
fn corrupt_frame_draws_a_placeholder_and_keeps_the_next_frame() {
    let dir = tempfile::tempdir().unwrap();
    let bad = frame(dir.path().join("坏画面.png"));
    fs::write(&bad.source, b"corrupt PNG").unwrap();
    let good = frame(dir.path().join("good.png"));
    RgbImage::from_pixel(35, 35, Rgb([172, 70, 41]))
        .save(&good.source)
        .unwrap();
    let mut cfg = config();
    cfg.width_px = 520;
    cfg.format = ContactSheetFormat::Tiff16;
    cfg.show_stars = false;
    cfg.show_captions = false;
    cfg.show_exif = false;
    cfg.show_header = false;
    let path = dir.path().join("sheet.tif");
    let plan = plan_layout(2, &cfg).unwrap();
    let progress = ContactSheetProgress::new(2);
    let report = render_contact_sheet(
        &[bad.clone(), good],
        &BatchRecipeSource::Preset(preset()),
        &cfg,
        &path,
        &progress,
    )
    .unwrap();
    assert_eq!(report.rendered_frames, 1);
    assert_eq!(report.failed_frames.len(), 1);
    assert_eq!(report.failed_frames[0].source, bad.source);
    assert!(!report.failed_frames[0].error.is_empty());
    assert_eq!(progress.snapshot().completed_frames, 2);

    let image = decode_sheet(&path, &cfg);
    let palette = Palette::new(cfg.theme, cfg.color_space).unwrap();
    let x = plan.grid_x;
    let y = plan.margin;
    assert_eq!(image[(x, y)].0, palette.border);
    assert_eq!(
        image[(x + plan.border_width, y + plan.border_width)].0,
        palette.background
    );
    if !FontSystem::new().db().is_empty() {
        assert!(ink_in(
            &image,
            CropRect {
                x: x + 3,
                y: y + 6,
                width: plan.cell_width - 6,
                height: plan.cell_width - 12
            },
            palette.background
        ));
    }
    assert_ne!(
        image[(
            x + plan.cell_width + plan.column_gap + plan.cell_width / 2,
            y + plan.cell_width / 2
        )]
            .0,
        palette.background
    );
}

#[test]
fn cancellation_during_page_write_leaves_existing_destination_intact() {
    let dir = tempfile::tempdir().unwrap();
    let source = frame(dir.path().join("exposure.png"));
    RgbImage::from_pixel(40, 32, Rgb([130, 74, 43]))
        .save(&source.source)
        .unwrap();
    let output = dir.path().join("sheet.jpg");
    fs::write(&output, b"previous sheet").unwrap();
    let mut cfg = config();
    cfg.replace_existing = true;
    let recipe = BatchRecipeSource::Preset(preset());
    let progress = ContactSheetProgress::new(1);

    thread::scope(|scope| {
        let worker =
            scope.spawn(|| render_contact_sheet(&[source], &recipe, &cfg, &output, &progress));
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            let snapshot = progress.snapshot();
            if snapshot.phase == ContactSheetPhase::Writing {
                assert_eq!(snapshot.page, Some(1));
                assert_eq!(snapshot.completed_frames, 1);
                assert!(snapshot.page_write_per_mille.is_some());
                progress.cancel();
                break;
            }
            assert_ne!(snapshot.phase, ContactSheetPhase::Finished);
            assert!(Instant::now() < deadline, "sheet never reached export");
            thread::sleep(Duration::from_millis(1));
        }
        let report = worker.join().unwrap().unwrap();
        assert!(report.cancelled);
        assert!(report.output_paths.is_empty());
    });
    let snapshot = progress.snapshot();
    assert_eq!(snapshot.written_pages, 0);
    assert_eq!(snapshot.phase, ContactSheetPhase::Finished);
    assert_eq!(fs::read(&output).unwrap(), b"previous sheet");
    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 2);
}

#[test]
fn commits_each_page_under_its_planned_name() {
    let dir = tempfile::tempdir().unwrap();
    let source = frame(dir.path().join("frame.png"));
    RgbImage::from_pixel(40, 30, Rgb([151, 70, 50]))
        .save(&source.source)
        .unwrap();
    let mut cfg = config();
    cfg.columns = 1;
    cfg.width_px = 180;
    let frames = vec![source; 3];
    let output = dir.path().join("sheet.jpg");
    let progress = ContactSheetProgress::new(3);
    let report = render_contact_sheet(
        &frames,
        &BatchRecipeSource::Preset(preset()),
        &cfg,
        &output,
        &progress,
    )
    .unwrap();
    let plan = plan_layout(3, &cfg).unwrap();
    assert_eq!(
        report.output_paths,
        [
            dir.path().join("sheet-01.jpg"),
            dir.path().join("sheet-02.jpg")
        ]
    );
    for (file, height) in report.output_paths.iter().zip(plan.page_heights) {
        assert_eq!(
            decode_sheet(file, &cfg).dimensions(),
            (plan.sheet_width, height)
        );
    }
    assert!(!output.exists());
    assert_eq!(report.rendered_frames, 3);
    assert_eq!(progress.snapshot().written_pages, 2);
}

#[test]
fn encoded_export_rejects_linear_formats_and_honors_the_commit_hook() {
    let dir = tempfile::tempdir().unwrap();
    let image = SheetImage::from_pixel(4, 3, Rgb([12_000, 16_000, 30_000]));
    let path = dir.path().join("sheet.exr");
    let result = export_encoded_rgb16(
        &path,
        &image,
        ExportFormat::Exr,
        OutputColorSpace::Srgb,
        false,
        &ExportProgress::default(),
        || panic!("unsupported formats never commit"),
    );
    assert!(String::from(result.err().unwrap()).contains("仅支持 JPEG 或 TIFF"));
    assert!(!path.exists());

    let path = dir.path().join("sheet.tiff");
    fs::write(&path, b"protected source").unwrap();
    let result = export_encoded_rgb16(
        &path,
        &image,
        ExportFormat::Tiff16,
        OutputColorSpace::AdobeRgb,
        true,
        &ExportProgress::default(),
        || Err("destination became protected".into()),
    );
    assert_eq!(
        String::from(result.err().unwrap()),
        "destination became protected"
    );
    assert_eq!(fs::read(path).unwrap(), b"protected source");
    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
}
