use super::*;
use crate::{
    engine::AutoExposureSettings,
    photo::{CropRect, MeteringMethod},
};
use image::{Rgb, RgbImage};

fn write_photo(path: &Path, shade: u8) {
    let image = RgbImage::from_fn(12, 8, |x, y| {
        Rgb([shade + x as u8 * 3, shade + y as u8 * 2, shade])
    });
    image.save(path).unwrap();
}

fn job(root: &Path, name: &str) -> BatchJobItem {
    let source = root.join(name);
    BatchJobItem {
        relative_output_stem: source.file_stem().unwrap().into(),
        source,
    }
}

fn config(root: &Path) -> BatchOutputConfig {
    BatchOutputConfig {
        output_dir: root.join("export"),
        format: ExportFormat::Tiff16,
        color_space: OutputColorSpace::Srgb,
        suffix: "-print".into(),
        overwrite: false,
        default_encoding: InputEncoding::Srgb,
        default_raw_wb: RawWhiteBalance::Daylight,
        auto_exposure: BatchAutoExposure::FollowRecipe,
        protected_sources: Vec::new(),
    }
}

fn preset() -> EditPreset {
    EditPreset {
        settings: Settings {
            print_ev: 0.4,
            ..Settings::default()
        },
        raw_white_balance: Some(RawWhiteBalance::Tungsten),
    }
}

fn assert_direct_export(
    source: &Path,
    output: &Path,
    parameters: EditParameters,
    config: &BatchOutputConfig,
) {
    let (photo, parameters) = open_record_source(source, parameters).unwrap();
    let ev = if parameters.settings.auto_exposure.enabled {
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
    let engine =
        Engine::new_with_exposure(parameters.settings, parameters.effect_seed, ev).unwrap();
    let expected = output.with_file_name("reference.tiff");
    photo
        .export(
            &expected,
            &engine,
            config.format,
            config.color_space,
            parameters.rotation,
            parameters.crop,
            true,
            &ExportProgress::default(),
        )
        .unwrap();
    assert_eq!(fs::read(output).unwrap(), fs::read(expected).unwrap());
}

#[test]
fn applies_preset_to_raster_without_changing_its_encoding() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let mut item = job(root, "photo.v1.png");
    item.relative_output_stem = PathBuf::from("sub/photo.v1");
    write_photo(&item.source, 32);
    let mut config = config(root);
    config.default_encoding = InputEncoding::LinearProPhoto;
    let preset = preset();
    let progress = BatchProgress::new(1);
    let report = run_batch(
        &[item],
        &BatchRecipeSource::Preset(preset),
        &config,
        &progress,
        None,
    )
    .unwrap();
    assert_eq!(report.succeeded, 1);
    assert!(report.failed.is_empty());
    assert_direct_export(
        &root.join("photo.v1.png"),
        &config.output_dir.join("sub/photo.v1-print.tiff"),
        EditParameters {
            settings: preset.settings,
            input: EditInput::Raster(InputEncoding::LinearProPhoto),
            rotation: Rotation::None,
            crop: None,
            effect_seed: 0,
        },
        &config,
    );

    let raw = Path::new("photo.DNG");
    assert_eq!(
        photo_parameters(
            raw,
            config.default_encoding,
            config.default_raw_wb,
            0,
            Some(preset)
        )
        .input,
        EditInput::Raw(RawWhiteBalance::Tungsten),
    );
    assert_eq!(
        photo_parameters(raw, config.default_encoding, config.default_raw_wb, 0, None).input,
        EditInput::Raw(RawWhiteBalance::Daylight),
    );
}

#[test]
fn applies_frame_recipe_or_fallback_and_uses_fresh_export_progress() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let items = [
        job(root, "edited.png"),
        job(root, "fallback.png"),
        job(root, "another.png"),
    ];
    for item in &items {
        write_photo(&item.source, 20);
    }
    let config = config(root);
    let parameters = EditParameters {
        settings: Settings {
            spatial: crate::engine::SpatialSettings {
                grain_enabled: true,
                ..Default::default()
            },
            ..Settings::default()
        },
        input: EditInput::Raster(InputEncoding::LinearSrgb),
        rotation: Rotation::Cw90,
        crop: Some(CropRect {
            x: 0,
            y: 3,
            width: 7,
            height: 6,
        }),
        effect_seed: 123,
    };
    let fallback = preset();
    let recipe = BatchRecipeSource::PerFrameWithFallback {
        overrides: HashMap::from([(items[0].source.clone(), parameters)]),
        fallback,
    };
    let progress = BatchProgress::new(items.len());
    let mut exports = Vec::new();
    let mut on_event = |event: BatchEvent<'_>| {
        if let BatchEvent::Exporting { index, source } = event {
            let snapshot = progress.snapshot();
            assert_eq!(snapshot.completed, index);
            let active = snapshot.active.unwrap();
            assert_eq!(active.index, index);
            assert_eq!(
                active.file_name,
                source.file_name().unwrap().to_str().unwrap()
            );
            assert_eq!(active.height, if index == 0 { 6 } else { 8 });
            assert_eq!(active.progress_per_mille, 0);
            exports.push(Arc::clone(
                &progress.active.lock().unwrap().as_ref().unwrap().export,
            ));
        }
    };
    let report = run_batch(&items, &recipe, &config, &progress, Some(&mut on_event)).unwrap();
    assert_eq!(report.succeeded, 3);
    assert!(report.failed.is_empty());
    assert_eq!(exports.len(), items.len());
    for (index, export) in exports.iter().enumerate() {
        assert!(
            exports[..index]
                .iter()
                .all(|previous| !Arc::ptr_eq(previous, export))
        );
        assert_eq!(export.rows(), if index == 0 { 6 } else { 8 });
    }
    assert_eq!(
        progress.snapshot(),
        BatchProgressSnapshot {
            total: 3,
            completed: 3,
            succeeded: 3,
            failed: 0,
            skipped: 0,
            cancelled: false,
            active: None
        },
    );
    assert_direct_export(
        &items[0].source,
        &config.output_dir.join("edited-print.tiff"),
        parameters,
        &config,
    );
    assert_direct_export(
        &items[1].source,
        &config.output_dir.join("fallback-print.tiff"),
        EditParameters {
            settings: fallback.settings,
            input: EditInput::Raster(config.default_encoding),
            rotation: Rotation::None,
            crop: None,
            effect_seed: 0,
        },
        &config,
    );
    assert_eq!(
        fs::read(config.output_dir.join("fallback-print.tiff")).unwrap(),
        fs::read(config.output_dir.join("another-print.tiff")).unwrap(),
    );
}

#[test]
fn skips_existing_entry_or_replaces_it_with_overwrite() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let items = [job(root, "photo.png")];
    let mut config = config(root);
    let recipe = BatchRecipeSource::Preset(preset());
    fs::create_dir(&config.output_dir).unwrap();
    let output = config.output_dir.join("photo-print.tiff");
    fs::write(&output, b"kept").unwrap();
    // An existing destination is skipped without opening an unavailable source.
    let progress = BatchProgress::new(1);
    let mut skipped = false;
    let mut on_event = |event: BatchEvent<'_>| {
        if let BatchEvent::Finished {
            outcome: BatchOutcome::Skipped(path),
            ..
        } = event
        {
            assert_eq!(path, output);
            skipped = true;
        }
    };
    let report = run_batch(&items, &recipe, &config, &progress, Some(&mut on_event)).unwrap();
    assert!(skipped);
    assert_eq!(report.skipped, 1);
    assert_eq!(progress.snapshot().skipped, 1);
    assert_eq!(fs::read(&output).unwrap(), b"kept");

    write_photo(&items[0].source, 32);
    config.overwrite = true;
    let report = run_batch(&items, &recipe, &config, &BatchProgress::new(1), None).unwrap();
    assert_eq!(report.succeeded, 1);
    assert_eq!(
        image::open(&output).unwrap().into_rgb16().dimensions(),
        (12, 8)
    );
}

#[test]
fn protects_all_sources_and_keeps_processing_after_a_failure() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let mut items = [
        job(root, "input.png"),
        job(root, "protected.tiff"),
        job(root, "later.png"),
    ];
    for item in &items {
        write_photo(&item.source, 25);
    }
    items[0].relative_output_stem = "protected".into();
    items[1].relative_output_stem = "separate".into();
    let original = fs::read(&items[1].source).unwrap();
    let mut config = config(root);
    config.output_dir = root.to_owned();
    config.suffix.clear();
    config.overwrite = true;
    let progress = BatchProgress::new(3);
    let report = run_batch(
        &items,
        &BatchRecipeSource::Preset(preset()),
        &config,
        &progress,
        None,
    )
    .unwrap();
    assert_eq!(report.succeeded, 2);
    assert_eq!(report.failed.len(), 1);
    assert_eq!(report.failed[0].source, items[0].source);
    assert!(report.failed[0].error.contains("不能覆盖本批输入"));
    assert_eq!(progress.snapshot().failed, 1);
    assert_eq!(progress.snapshot().completed, 3);
    assert_eq!(fs::read(&items[1].source).unwrap(), original);
    assert!(root.join("separate.tiff").is_file());
    assert!(root.join("later.tiff").is_file());
}

#[test]
fn an_original_excluded_by_roll_scope_is_still_protected() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let items = [job(root, "frame.png")];
    write_photo(&items[0].source, 25);
    let excluded = root.join("frame.tiff");
    write_photo(&excluded, 55);
    let original = fs::read(&excluded).unwrap();
    let mut config = config(root);
    config.output_dir = root.to_owned();
    config.suffix.clear();
    config.overwrite = true;
    config.protected_sources.push(excluded.clone());

    let report = run_batch(
        &items,
        &BatchRecipeSource::Preset(preset()),
        &config,
        &BatchProgress::new(1),
        None,
    )
    .unwrap();
    assert_eq!(report.succeeded, 0);
    assert_eq!(report.failed.len(), 1);
    assert_eq!(fs::read(excluded).unwrap(), original);
}

#[test]
fn rejects_parent_traversal_and_duplicate_claims() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let mut items = [
        job(root, "escape.png"),
        job(root, "dup.png"),
        job(root, "dup.jpg"),
    ];
    for item in &items {
        write_photo(&item.source, 25);
    }
    items[0].relative_output_stem = "../escape".into();
    let config = config(root);
    let report = run_batch(
        &items,
        &BatchRecipeSource::Preset(preset()),
        &config,
        &BatchProgress::new(3),
        None,
    )
    .unwrap();
    assert_eq!(report.succeeded, 1);
    assert_eq!(report.failed.len(), 2);
    assert!(report.failed[0].error.contains("相对于输出目录"));
    assert!(
        report.failed[1]
            .error
            .contains("输出路径与本批其他文件冲突")
    );
    assert!(!root.join("escape-print.tiff").exists());
}

#[test]
fn cancellation_stops_active_export_and_leaves_later_items_unstarted() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let items = [
        job(root, "first.png"),
        job(root, "cancel.png"),
        job(root, "later.png"),
    ];
    for item in &items {
        write_photo(&item.source, 30);
    }
    let config = config(root);
    let progress = BatchProgress::new(items.len());
    let mut on_event = |event: BatchEvent<'_>| {
        if let BatchEvent::Exporting { index: 1, .. } = event {
            let export = Arc::clone(&progress.active.lock().unwrap().as_ref().unwrap().export);
            std::thread::scope(|scope| scope.spawn(|| progress.cancel()).join().unwrap());
            assert!(export.is_cancelled());
        }
    };
    let report = run_batch(
        &items,
        &BatchRecipeSource::Preset(preset()),
        &config,
        &progress,
        Some(&mut on_event),
    )
    .unwrap();
    assert!(report.cancelled);
    assert!(report.failed.is_empty());
    assert_eq!(report.succeeded, 1);
    assert!(config.output_dir.join("first-print.tiff").is_file());
    assert_eq!(fs::read_dir(&config.output_dir).unwrap().count(), 1);
    assert_eq!(progress.snapshot().completed, 1);
    assert!(progress.snapshot().active.is_none());

    let progress = BatchProgress::new(items.len());
    progress.cancel();
    let report = run_batch(
        &items,
        &BatchRecipeSource::Preset(preset()),
        &config,
        &progress,
        None,
    )
    .unwrap();
    assert!(report.cancelled);
    assert_eq!(progress.snapshot().completed, 0);
}

#[test]
fn auto_exposure_modes_respect_recipe_method_and_meter_the_crop() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let items = [job(root, "mixed.png")];
    RgbImage::from_fn(
        12,
        8,
        |x, _| if x < 4 { Rgb([30; 3]) } else { Rgb([200; 3]) },
    )
    .save(&items[0].source)
    .unwrap();
    let mut config = config(root);
    let mut renders = Vec::new();
    for (index, (mode, recipe_enabled, expected_enabled)) in [
        (BatchAutoExposure::FollowRecipe, false, false),
        (BatchAutoExposure::ForceOn, false, true),
        (BatchAutoExposure::FollowRecipe, true, true),
        (BatchAutoExposure::ForceOff, true, false),
    ]
    .into_iter()
    .enumerate()
    {
        config.output_dir = root.join(index.to_string());
        config.auto_exposure = mode;
        let mut parameters = EditParameters {
            settings: Settings {
                auto_exposure: AutoExposureSettings {
                    enabled: recipe_enabled,
                    method: MeteringMethod::Average,
                },
                ..Settings::default()
            },
            input: EditInput::Raster(InputEncoding::Srgb),
            rotation: Rotation::Cw90,
            crop: Some(CropRect {
                x: 0,
                y: 0,
                width: 6,
                height: 3,
            }),
            effect_seed: 0,
        };
        let recipe = BatchRecipeSource::PerFrameWithFallback {
            overrides: HashMap::from([(items[0].source.clone(), parameters)]),
            fallback: preset(),
        };
        let report = run_batch(&items, &recipe, &config, &BatchProgress::new(1), None).unwrap();
        assert_eq!(report.succeeded, 1);
        parameters.settings.auto_exposure.enabled = expected_enabled;
        let output = config.output_dir.join("mixed-print.tiff");
        assert_direct_export(&items[0].source, &output, parameters, &config);
        renders.push(fs::read(output).unwrap());
    }
    assert_eq!(renders[0], renders[3]);
    assert_eq!(renders[1], renders[2]);
    assert_ne!(renders[0], renders[1]);
}

#[test]
fn skips_output_created_by_another_writer_before_commit() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let items = [job(root, "photo.png")];
    write_photo(&items[0].source, 32);
    let config = config(root);
    let output = config.output_dir.join("photo-print.tiff");
    let progress = BatchProgress::new(1);
    let mut on_event = |event: BatchEvent<'_>| {
        if let BatchEvent::Exporting { .. } = event {
            fs::write(&output, b"other writer").unwrap();
        }
    };
    let report = run_batch(
        &items,
        &BatchRecipeSource::Preset(preset()),
        &config,
        &progress,
        Some(&mut on_event),
    )
    .unwrap();
    assert_eq!(report.skipped, 1);
    assert!(report.failed.is_empty());
    assert_eq!(progress.snapshot().skipped, 1);
    assert_eq!(fs::read(output).unwrap(), b"other writer");
    assert_eq!(fs::read_dir(&config.output_dir).unwrap().count(), 1);
}
