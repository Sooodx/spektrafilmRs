use super::*;
use serde_json::{Value, json};
use tempfile::tempdir;

const RECORD_NAME: &str = "print.spektrafilm.json";

fn record(source: PathBuf) -> EditRecord {
    EditRecord {
        source,
        parameters: EditParameters {
            settings: recipe_settings(),
            input: EditInput::Raster(InputEncoding::LinearProPhoto),
            rotation: Rotation::None,
            crop: None,
            effect_seed: 0,
        },
    }
}

fn recipe_settings() -> Settings {
    Settings {
        film: 1,
        paper: 1,
        output_path: OutputPath::Print,
        camera_ev: f64::from_bits(0x3ff0_0000_0000_0001),
        print_ev: -0.0,
        print_exposure_compensation: false,
        yellow: f64::from_bits(1),
        magenta: -39.999_999_999_999_99,
        ..Settings::default()
    }
}

#[test]
fn round_trips_all_input_modes_and_exact_adjustments() {
    let directory = tempdir().unwrap();
    let source = directory.path().join("负片.tif");
    let path = directory.path().join(RECORD_NAME);
    let mut record = record(source);
    use EditInput::{Raster, Raw};
    use RawWhiteBalance::{Camera, Custom, Daylight, Tungsten};
    for (input, expected_json) in [
        (
            Raster(InputEncoding::Srgb),
            json!({"kind":"raster", "encoding":"srgb"}),
        ),
        (
            Raster(InputEncoding::LinearSrgb),
            json!({"kind":"raster", "encoding":"linear-srgb"}),
        ),
        (
            Raster(InputEncoding::LinearProPhoto),
            json!({"kind":"raster", "encoding":"linear-pro-photo"}),
        ),
        (
            Raw(Camera),
            json!({"kind":"raw", "white_balance":{"mode":"camera"}}),
        ),
        (
            Raw(Daylight),
            json!({"kind":"raw", "white_balance":{"mode":"daylight"}}),
        ),
        (
            Raw(Tungsten),
            json!({"kind":"raw", "white_balance":{"mode":"tungsten"}}),
        ),
        (
            Raw(Custom {
                kelvin: 2500,
                tint: -100,
            }),
            json!({"kind":"raw", "white_balance":{"mode":"custom", "kelvin":2500, "tint":-100}}),
        ),
        (
            Raw(Custom {
                kelvin: 10000,
                tint: 100,
            }),
            json!({"kind":"raw", "white_balance":{"mode":"custom", "kelvin":10000, "tint":100}}),
        ),
    ] {
        record.parameters.input = input;
        record.write(&path, true).unwrap();
        let stored: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(stored["kind"], "spektrafilm.edit");
        assert_eq!(stored["version"], 1);
        assert!(stored.get("effect_seed").is_none());
        assert_eq!(stored["source"], "负片.tif");
        assert_eq!(stored["settings"]["film"], "fujifilm-pro-400h");
        assert_eq!(
            stored["settings"]["paper"],
            "fujifilm-crystal-archive-type-ii"
        );
        let read = EditRecord::read(&path).unwrap();
        assert_eq!(read.source, record.source);
        assert_eq!(read.parameters.effect_seed, 0);
        assert_eq!(read.parameters.settings.spatial, SpatialSettings::default());
        assert_eq!(stored["input"], expected_json);
        assert_eq!(read.parameters.input, input);
        let expected = record.parameters.settings;
        let actual = read.parameters.settings;
        assert_eq!(actual.film, expected.film);
        assert_eq!(actual.paper, expected.paper);
        assert_eq!(actual.camera_ev.to_bits(), expected.camera_ev.to_bits());
        assert_eq!(actual.print_ev.to_bits(), expected.print_ev.to_bits());
        assert_eq!(actual.yellow.to_bits(), expected.yellow.to_bits());
        assert_eq!(actual.magenta.to_bits(), expected.magenta.to_bits());
        assert!(!actual.print_exposure_compensation);
    }
}

#[test]
fn relative_source_moves_with_record_and_can_be_missing() {
    let directory = tempdir().unwrap();
    let original = directory.path().join("original");
    let moved = directory.path().join("moved");
    fs::create_dir(&original).unwrap();
    let source = original.join("source.dng");
    fs::write(&source, b"source").unwrap();
    record(source)
        .write(&original.join(RECORD_NAME), false)
        .unwrap();

    fs::rename(&original, &moved).unwrap();
    let path = moved.join(RECORD_NAME);
    let source = moved.join("source.dng");
    assert_eq!(EditRecord::read(&path).unwrap().source, source);
    fs::remove_file(&source).unwrap();
    assert_eq!(EditRecord::read(&path).unwrap().source, source);
}

#[test]
fn source_outside_record_directory_remains_absolute() {
    let directory = tempdir().unwrap();
    let source = directory.path().join("photos").join("source.cr2");
    let path = directory.path().join(RECORD_NAME);
    record(source.clone()).write(&path, false).unwrap();
    let stored: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    assert_eq!(stored["source"], source.to_str().unwrap());
    assert_eq!(EditRecord::read(&path).unwrap().source, source);
}

#[test]
fn recognizes_the_case_insensitive_compound_suffix() {
    for name in [RECORD_NAME, "photo.SPEKTRAFILM.Json", ".spektrafilm.json"] {
        assert!(is_edit_record_path(Path::new(name)), "{name}");
    }
    for name in [
        "photo.json",
        "photo.spektrafilm.json.bak",
        "print.spektrafilmjson",
        "print.spektrafilm.json/",
    ] {
        assert!(!is_edit_record_path(Path::new(name)), "{name}");
    }
}

#[test]
fn rejects_broken_or_oversized_records() {
    let directory = tempdir().unwrap();
    let path = directory.path().join(RECORD_NAME);
    for bytes in [
        b"{".as_slice(),
        br#"["spektrafilm.edit",1,"source.tif",["kodak-portra-400","kodak-portra-endura",0,0,true,0,0],{"kind":"raster","encoding":"srgb"}]"#,
        b"",
        b"\xff",
    ] {
        fs::write(&path, bytes).unwrap();
        assert!(EditRecord::read(&path).is_err());
    }
    fs::write(&path, br#"{"kind":"spektrafilm.edit","version":2}"#).unwrap();
    assert!(matches!(EditRecord::read(&path), Err(err) if err.contains("版本 2")));
    fs::write(&path, br#"{"kind":"other-recipe","version":1}"#).unwrap();
    assert!(matches!(EditRecord::read(&path), Err(err) if err.contains("不是 spektrafilm")));
    record(directory.path().join("source.tif"))
        .write(&path, true)
        .unwrap();
    let mut bytes = fs::read(&path).unwrap();
    bytes.resize(64 * 1024, b' ');
    fs::write(&path, &bytes).unwrap();
    EditRecord::read(&path).unwrap();
    bytes.push(b' ');
    fs::write(&path, bytes).unwrap();
    assert!(matches!(EditRecord::read(&path), Err(err) if err.contains("64 KiB")));
    assert!(EditRecord::read(directory.path()).is_err());
}

#[test]
fn validates_schema_and_ranges_on_read() {
    let directory = tempdir().unwrap();
    let path = directory.path().join(RECORD_NAME);
    record(directory.path().join("source.rw2"))
        .write(&path, false)
        .unwrap();
    let baseline: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    for (location, invalid_value) in [
        ("/settings/film", json!(0)),
        ("/settings/paper", json!("discontinued-unknown-paper")),
        ("/settings/camera_ev", json!(8.0001)),
        ("/settings/print_ev", json!(null)),
        ("/settings/yellow_cc", json!(40.0001)),
        ("/settings/magenta_cc", json!(-40.0001)),
        ("/source", json!("")),
        ("/source", json!("source\0.tif")),
        ("/input", json!({"kind":"raster", "encoding":"aces"})),
        (
            "/input",
            json!({"kind":"raw", "white_balance":{"mode":"custom", "kelvin":2499, "tint":0}}),
        ),
        (
            "/input",
            json!({"kind":"raw", "white_balance":{"mode":"custom", "kelvin":6500, "tint":101}}),
        ),
    ] {
        let mut invalid = baseline.clone();
        *invalid.pointer_mut(location).unwrap() = invalid_value;
        fs::write(&path, serde_json::to_vec(&invalid).unwrap()).unwrap();
        assert!(EditRecord::read(&path).is_err(), "{location} · {invalid}");
    }
    let overflow = baseline.to_string().replace("-0.0", "1e999");
    assert_ne!(overflow, baseline.to_string());
    fs::write(&path, overflow).unwrap();
    assert!(EditRecord::read(&path).is_err());
}

#[test]
fn validates_writes_without_touching_an_existing_target() {
    let directory = tempdir().unwrap();
    let path = directory.path().join(RECORD_NAME);
    fs::write(&path, b"existing record").unwrap();
    let valid = record(directory.path().join("source.tif"));
    let invalid_settings: [fn(&mut Settings); 7] = [
        |settings| settings.camera_ev = f64::NAN,
        |settings| settings.print_ev = f64::INFINITY,
        |settings| settings.print_ev = -8.01,
        |settings| settings.yellow = f64::NEG_INFINITY,
        |settings| settings.magenta = 40.01,
        |settings| settings.film = usize::MAX,
        |settings| settings.paper = usize::MAX,
    ];
    for invalidate in invalid_settings {
        let mut invalid = valid.clone();
        invalidate(&mut invalid.parameters.settings);
        assert!(invalid.write(&path, true).is_err());
    }
    for (kelvin, tint) in [(2499, 0), (10001, 0), (6500, -101), (6500, 101)] {
        let mut invalid = valid.clone();
        invalid.parameters.input = EditInput::Raw(RawWhiteBalance::Custom { kelvin, tint });
        assert!(invalid.write(&path, true).is_err());
    }
    assert_eq!(fs::read(&path).unwrap(), b"existing record");
    assert_eq!(directory.path().read_dir().unwrap().count(), 1);
}

#[test]
fn only_replaces_existing_destination_when_requested() {
    let directory = tempdir().unwrap();
    let path = directory.path().join(RECORD_NAME);
    let record = record(directory.path().join("source.tif"));
    fs::write(&path, b"existing record").unwrap();
    assert!(record.write(&path, false).is_err());
    assert_eq!(fs::read(&path).unwrap(), b"existing record");
    assert_eq!(directory.path().read_dir().unwrap().count(), 1);
    record.write(&path, true).unwrap();
    assert_eq!(EditRecord::read(&path).unwrap().source, record.source);
}

#[test]
fn concurrent_noclobber_saves_commit_only_one_record() {
    use std::{sync::Barrier, thread};

    let directory = tempdir().unwrap();
    let path = directory.path().join(RECORD_NAME);
    let first = record(directory.path().join("source-one.tif"));
    let second = record(directory.path().join("source-two.tif"));
    let start = Barrier::new(2);
    let save = |record: &EditRecord| {
        start.wait();
        record.write(&path, false)
    };
    let (one, two) = thread::scope(|scope| {
        let one = scope.spawn(|| save(&first));
        let two = scope.spawn(|| save(&second));
        (one.join().unwrap(), two.join().unwrap())
    });
    assert_ne!(one.is_ok(), two.is_ok());
    let winner = if one.is_ok() { first } else { second };
    assert_eq!(EditRecord::read(&path).unwrap().source, winner.source);
    assert_eq!(directory.path().read_dir().unwrap().count(), 1);
}

#[test]
fn protects_source_even_if_its_name_matches_the_record_suffix() {
    let directory = tempdir().unwrap();
    let source = directory.path().join(RECORD_NAME);
    let record = record(source.clone());
    assert!(record.write(&source, false).is_err());
    assert!(!source.exists());
    fs::write(&source, b"original photo").unwrap();
    assert!(record.write(&source, true).is_err());
    let hard_link = directory.path().join("hard-link.spektrafilm.json");
    fs::hard_link(&source, &hard_link).unwrap();
    assert!(record.write(&hard_link, true).is_err());
    assert_eq!(fs::read(&source).unwrap(), b"original photo");
    assert_eq!(fs::read(&hard_link).unwrap(), b"original photo");
}

#[cfg(unix)]
#[test]
fn protects_source_symlinks_and_replaces_an_unrelated_link_at_its_exact_path() {
    use std::os::unix::fs::symlink;

    let directory = tempdir().unwrap();
    let source = directory.path().join("source.tif");
    let image_link = directory.path().join("image-link.spektrafilm.json");
    let target = directory.path().join(RECORD_NAME);
    let other = directory.path().join("other.json");
    fs::write(&source, b"original photo").unwrap();
    fs::write(&other, b"other data").unwrap();
    symlink(&source, &image_link).unwrap();
    let original = record(source.clone());
    assert!(original.write(&image_link, true).is_err());
    assert!(record(image_link.clone()).write(&source, true).is_err());
    assert!(fs::symlink_metadata(&image_link).unwrap().is_symlink());
    assert_eq!(fs::read(&source).unwrap(), b"original photo");

    symlink(&other, &target).unwrap();
    assert!(original.write(&target, false).is_err());
    assert!(fs::symlink_metadata(&target).unwrap().is_symlink());
    original.write(&target, true).unwrap();
    assert!(!fs::symlink_metadata(&target).unwrap().is_symlink());
    assert_eq!(fs::read(&other).unwrap(), b"other data");
    assert_eq!(EditRecord::read(&target).unwrap().source, source);
}

#[cfg(unix)]
#[test]
fn protects_missing_source_through_an_aliased_parent_and_requires_an_exact_file_path() {
    use std::os::unix::fs::symlink;

    let directory = tempdir().unwrap();
    let photos = directory.path().join("photos");
    let alias = directory.path().join("alias");
    fs::create_dir(&photos).unwrap();
    symlink(&photos, &alias).unwrap();
    let source = photos.join(RECORD_NAME);
    let recipe = record(alias.join(RECORD_NAME));
    assert!(recipe.write(&source, true).is_err());
    assert!(!source.exists());

    let recipe = record(photos.join("source.tif"));
    for path in [format!("{RECORD_NAME}/"), format!("{RECORD_NAME}/.")] {
        assert!(recipe.write(&photos.join(path), true).is_err());
        assert!(!source.exists());
    }
}

#[cfg(unix)]
#[test]
fn round_trips_unix_path_bytes() {
    use std::{ffi::OsStr, os::unix::ffi::OsStrExt};

    let directory = tempdir().unwrap();
    let file_name = OsStr::from_bytes(b"source-\xff.cr2");
    let source = directory.path().join(file_name);
    let path = directory
        .path()
        .join(OsStr::from_bytes(b"print-\xfe.SPEKTRAFILM.JSON"));
    assert!(is_edit_record_path(&path));
    fs::write(&source, b"original photo").unwrap();
    record(source.clone()).write(&path, false).unwrap();
    assert_eq!(EditRecord::read(&path).unwrap().source, source);
}

const PRESET_NAME: &str = "print.spektrafilm-preset.json";

fn preset_parameters(input: EditInput) -> EditParameters {
    EditParameters {
        settings: recipe_settings(),
        input,
        rotation: Rotation::None,
        crop: None,
        effect_seed: 0,
    }
}

#[test]
fn recognizes_only_the_preset_compound_suffix() {
    for name in [
        PRESET_NAME,
        "photos/photo.SPEKTRAFILM-PRESET.Json",
        ".spektrafilm-preset.json",
    ] {
        assert!(is_preset_path(Path::new(name)), "{name}");
        assert!(!is_edit_record_path(Path::new(name)), "{name}");
    }
    for name in [
        RECORD_NAME,
        "photo.json",
        "photo.spektrafilm-preset.json.bak",
        "print.spektrafilm-preset.json/",
        "print.spektrafilm-preset.json/.",
        "print.spektrafilm-preset.json/child",
        ".",
    ] {
        assert!(!is_preset_path(Path::new(name)), "{name}");
    }
}

#[test]
fn raster_preset_uses_material_ids_and_omits_input_fields() {
    let directory = tempdir().unwrap();
    let path = directory.path().join(PRESET_NAME);
    let preset = EditPreset::from_parameters(preset_parameters(EditInput::Raster(
        InputEncoding::LinearProPhoto,
    )));
    assert_eq!(
        preset.default_file_name().unwrap(),
        "fujifilm-pro-400h-fujifilm-crystal-archive-type-ii.spektrafilm-preset.json"
    );
    preset.write(&path, None, false).unwrap();

    let bytes = fs::read(&path).unwrap();
    assert!(bytes.ends_with(b"\n"));
    let mut stored: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(stored["kind"], "spektrafilm.preset");
    assert_eq!(stored["version"], 1);
    assert_eq!(stored["settings"]["film"], "fujifilm-pro-400h");
    assert_eq!(
        stored["settings"]["paper"],
        "fujifilm-crystal-archive-type-ii"
    );
    assert_eq!(stored.as_object().unwrap().len(), 3);
    assert!(stored.get("raw_white_balance").is_none());
    assert_eq!(preset.raw_white_balance, None);
    assert_eq!(EditPreset::read(&path).unwrap(), preset);

    stored["raw_white_balance"] = Value::Null;
    fs::write(&path, serde_json::to_vec(&stored).unwrap()).unwrap();
    assert_eq!(EditPreset::read(&path).unwrap(), preset);
}

#[test]
fn all_catalog_materials_round_trip_through_records_and_presets() {
    let directory = tempdir().unwrap();
    let record_path = directory.path().join(RECORD_NAME);
    let preset_path = directory.path().join(PRESET_NAME);
    let mut record = record(directory.path().join("source.tif"));
    for output_path in [OutputPath::Print, OutputPath::DirectScan] {
        for (film, film_info) in FILM_INFOS.iter().enumerate() {
            for (paper, paper_info) in PAPER_INFOS.iter().enumerate() {
                record.parameters.settings = Settings {
                    film,
                    paper,
                    output_path,
                    ..recipe_settings()
                };
                let preset = EditPreset::from_parameters(record.parameters);
                record.write(&record_path, true).unwrap();
                preset.write(&preset_path, None, true).unwrap();
                for path in [&record_path, &preset_path] {
                    let stored: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
                    assert_eq!(stored["settings"]["film"], film_info.id);
                    assert_eq!(stored["settings"]["paper"], paper_info.id);
                }
                assert_eq!(
                    EditRecord::read(&record_path).unwrap().parameters,
                    record.parameters
                );
                assert_eq!(EditPreset::read(&preset_path).unwrap(), preset);
            }
        }
    }
}

#[test]
fn direct_scan_records_and_presets_preserve_materials_and_print_adjustments() {
    let directory = tempdir().unwrap();
    let record_path = directory.path().join(RECORD_NAME);
    let preset_path = directory.path().join(PRESET_NAME);
    let mut record = record(directory.path().join("source.tif"));
    for (film, id) in [
        (2, "kodak-vision3-250d"),
        (3, "kodak-vision3-500t"),
        (4, "fujifilm-provia-100f"),
    ] {
        record.parameters.settings = Settings {
            film,
            paper: 2,
            output_path: OutputPath::DirectScan,
            print_ev: -0.5,
            print_exposure_compensation: false,
            yellow: 8.0,
            magenta: -12.0,
            preflash: PreflashSettings {
                exposure: 0.02,
                yellow: 12.0,
                magenta: -8.0,
            },
            print_curve_morph: PrintCurveMorphSettings {
                gamma_factor: 1.18,
                gamma_factor_fast: 1.32,
                gamma_factor_slow: 0.83,
                gamma_factor_red: 0.91,
                gamma_factor_green: 1.09,
                gamma_factor_blue: 1.22,
                developer_exhaustion: 0.45,
            },
            ..recipe_settings()
        };
        let preset = EditPreset::from_parameters(record.parameters);
        record.write(&record_path, true).unwrap();
        preset.write(&preset_path, None, true).unwrap();
        for path in [&record_path, &preset_path] {
            let stored: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
            assert_eq!(stored["settings"]["film"], id);
            assert_eq!(stored["settings"]["paper"], "kodak-2383");
            assert_eq!(stored["settings"]["output_path"], "direct-scan");
            assert_eq!(stored["settings"]["preflash"]["exposure"], 0.02);
            assert_eq!(
                stored["settings"]["print_curve_morph"]["developer_exhaustion"],
                0.45
            );
        }
        assert_eq!(
            EditRecord::read(&record_path).unwrap().parameters,
            record.parameters
        );
        assert_eq!(EditPreset::read(&preset_path).unwrap(), preset);
        assert_eq!(
            preset.default_file_name().unwrap(),
            format!("{id}-direct-scan{PRESET_SUFFIX}")
        );
        record.parameters.settings.output_path = OutputPath::Print;
        assert_eq!(
            EditPreset::from_parameters(record.parameters)
                .default_file_name()
                .unwrap(),
            format!("{id}-kodak-2383{PRESET_SUFFIX}")
        );
    }

    record.parameters.settings.output_path = OutputPath::DirectScan;
    for (field, value) in [
        ("paper", json!("unknown-paper")),
        ("print_ev", json!(8.01)),
        ("print_exposure_compensation", json!("false")),
        ("yellow_cc", json!(40.01)),
        ("magenta_cc", json!(-40.01)),
    ] {
        record.write(&record_path, true).unwrap();
        EditPreset::from_parameters(record.parameters)
            .write(&preset_path, None, true)
            .unwrap();
        for path in [&record_path, &preset_path] {
            let mut stored: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
            stored["settings"][field] = value.clone();
            fs::write(path, serde_json::to_vec(&stored).unwrap()).unwrap();
        }
        assert!(EditRecord::read(&record_path).is_err(), "{field}");
        assert!(EditPreset::read(&preset_path).is_err(), "{field}");
    }
}

#[test]
fn v1_recipes_default_to_print_and_reject_unknown_output_paths() {
    let directory = tempdir().unwrap();
    let record_path = directory.path().join(RECORD_NAME);
    let preset_path = directory.path().join(PRESET_NAME);
    let record = record(directory.path().join("source.tif"));
    record.write(&record_path, false).unwrap();
    EditPreset::from_parameters(record.parameters)
        .write(&preset_path, None, false)
        .unwrap();
    assert_eq!(
        EditRecord::read(&record_path)
            .unwrap()
            .parameters
            .settings
            .output_path,
        OutputPath::Print
    );
    assert_eq!(
        EditPreset::read(&preset_path).unwrap().settings.output_path,
        OutputPath::Print
    );

    for path in [&record_path, &preset_path] {
        let mut stored: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
        assert_eq!(stored["version"], 1);
        assert!(stored["settings"].get("output_path").is_none());
        stored["settings"]["output_path"] = json!("print");
        fs::write(path, serde_json::to_vec(&stored).unwrap()).unwrap();
    }
    assert_eq!(
        EditRecord::read(&record_path).unwrap().parameters,
        record.parameters
    );
    assert_eq!(
        EditPreset::read(&preset_path).unwrap().settings,
        record.parameters.settings
    );

    for path in [&record_path, &preset_path] {
        let mut stored: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
        stored["settings"]["output_path"] = json!("direct");
        fs::write(path, serde_json::to_vec(&stored).unwrap()).unwrap();
    }
    assert!(EditRecord::read(&record_path).is_err());
    assert!(EditPreset::read(&preset_path).is_err());
}

#[test]
fn v1_print_effects_are_optional_and_reject_unknown_fields() {
    let directory = tempdir().unwrap();
    let record_path = directory.path().join(RECORD_NAME);
    let preset_path = directory.path().join(PRESET_NAME);
    let mut record = record(directory.path().join("source.tif"));
    for (preflash, morph) in [
        (
            PreflashSettings::default(),
            PrintCurveMorphSettings::default(),
        ),
        (
            PreflashSettings {
                magenta: 12.5,
                ..Default::default()
            },
            PrintCurveMorphSettings::default(),
        ),
        (
            PreflashSettings::default(),
            PrintCurveMorphSettings {
                gamma_factor_blue: 1.75,
                ..Default::default()
            },
        ),
    ] {
        record.parameters.settings.preflash = preflash;
        record.parameters.settings.print_curve_morph = morph;
        let preset = EditPreset::from_parameters(record.parameters);
        record.write(&record_path, true).unwrap();
        preset.write(&preset_path, None, true).unwrap();
        for path in [&record_path, &preset_path] {
            let stored: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
            let settings = &stored["settings"];
            assert_eq!(stored["version"], 1);
            assert_eq!(settings.get("preflash").is_none(), preflash.is_default());
            assert_eq!(
                settings.get("print_curve_morph").is_none(),
                morph.is_default()
            );
        }
        assert_eq!(
            EditRecord::read(&record_path).unwrap().parameters,
            record.parameters
        );
        assert_eq!(EditPreset::read(&preset_path).unwrap(), preset);
    }

    for (group, partial) in [
        ("preflash", json!({"magenta": 12.5})),
        ("print_curve_morph", json!({"gamma_factor_blue": 1.75})),
    ] {
        for path in [&record_path, &preset_path] {
            let mut stored: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
            stored["settings"][group] = partial.clone();
            fs::write(path, serde_json::to_vec(&stored).unwrap()).unwrap();
        }
    }
    let expected = Settings {
        preflash: PreflashSettings {
            magenta: 12.5,
            ..Default::default()
        },
        ..record.parameters.settings
    };
    assert_eq!(
        EditRecord::read(&record_path).unwrap().parameters.settings,
        expected
    );
    assert_eq!(EditPreset::read(&preset_path).unwrap().settings, expected);

    let originals = [&record_path, &preset_path]
        .map(|path| serde_json::from_slice::<Value>(&fs::read(path).unwrap()).unwrap());
    for group in ["preflash", "print_curve_morph"] {
        for (path, mut stored) in [&record_path, &preset_path]
            .into_iter()
            .zip(originals.clone())
        {
            stored["settings"][group]["typo"] = json!(1.0);
            fs::write(path, serde_json::to_vec(&stored).unwrap()).unwrap();
        }
        assert!(EditRecord::read(&record_path).is_err());
        assert!(EditPreset::read(&preset_path).is_err());
    }
}

#[test]
fn print_effect_bounds_are_shared_by_engine_records_and_presets() {
    use crate::engine::Engine;

    type Field = (&'static str, fn(&mut Settings) -> &mut f64);

    let directory = tempdir().unwrap();
    let record_path = directory.path().join(RECORD_NAME);
    let preset_path = directory.path().join(PRESET_NAME);
    let mut record = record(directory.path().join("source.tif"));
    let preflash: [Field; 3] = [
        ("exposure", |s| &mut s.preflash.exposure),
        ("yellow", |s| &mut s.preflash.yellow),
        ("magenta", |s| &mut s.preflash.magenta),
    ];
    let morph: [Field; 7] = [
        ("gamma_factor", |s| &mut s.print_curve_morph.gamma_factor),
        ("gamma_factor_fast", |s| {
            &mut s.print_curve_morph.gamma_factor_fast
        }),
        ("gamma_factor_slow", |s| {
            &mut s.print_curve_morph.gamma_factor_slow
        }),
        ("gamma_factor_red", |s| {
            &mut s.print_curve_morph.gamma_factor_red
        }),
        ("gamma_factor_green", |s| {
            &mut s.print_curve_morph.gamma_factor_green
        }),
        ("gamma_factor_blue", |s| {
            &mut s.print_curve_morph.gamma_factor_blue
        }),
        ("developer_exhaustion", |s| {
            &mut s.print_curve_morph.developer_exhaustion
        }),
    ];
    for (group, fields) in [
        ("preflash", preflash.as_slice()),
        ("print_curve_morph", morph.as_slice()),
    ] {
        for &(name, field) in fields {
            let (min, max) = match name {
                "exposure" | "developer_exhaustion" => (0.0, 1.0),
                "yellow" | "magenta" => (-50.0, 50.0),
                _ => (0.5, 2.0),
            };
            for value in [min, max] {
                let mut settings = recipe_settings();
                *field(&mut settings) = value;
                assert!(Engine::new(settings).is_ok(), "{name}: {value}");
                record.parameters.settings = settings;
                record.write(&record_path, true).unwrap();
                EditPreset::from_parameters(record.parameters)
                    .write(&preset_path, None, true)
                    .unwrap();
            }

            for value in [min - 0.01, max + 0.01] {
                for path in [&record_path, &preset_path] {
                    let mut stored: Value =
                        serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
                    stored["settings"]["output_path"] = json!("direct-scan");
                    stored["settings"][group] = json!({(name): value});
                    fs::write(path, serde_json::to_vec(&stored).unwrap()).unwrap();
                }
                assert!(EditRecord::read(&record_path).is_err(), "{name}: {value}");
                assert!(EditPreset::read(&preset_path).is_err(), "{name}: {value}");
            }

            for value in [
                min - 0.01,
                max + 0.01,
                f64::NAN,
                f64::INFINITY,
                f64::NEG_INFINITY,
            ] {
                let mut settings = recipe_settings();
                *field(&mut settings) = value;
                let error = Engine::new(settings).err().expect("invalid print setting");
                settings.output_path = OutputPath::DirectScan;
                record.parameters.settings = settings;
                assert_eq!(
                    record.write(&record_path, true),
                    Err(format!("编辑记录的{error}"))
                );
                assert_eq!(
                    EditPreset::from_parameters(record.parameters).write(&preset_path, None, true),
                    Err(format!("预设的{error}"))
                );
            }
        }
    }
}

#[test]
fn film_selection_and_automatic_output_switch_are_one_history_step() {
    let initial = preset_parameters(EditInput::Raster(InputEncoding::Srgb));
    let mut history = EditHistory::default();
    history.reset(initial);

    let mut slide = initial;
    slide.settings.select_film(4);
    assert_eq!(
        slide.settings,
        Settings {
            film: 4,
            output_path: OutputPath::DirectScan,
            ..initial.settings
        }
    );
    assert!(history.record(slide));
    assert_eq!(history.undo(), Some(initial));
    assert_eq!(history.undo(), None);
    assert_eq!(history.redo(), Some(slide));
    assert_eq!(history.redo(), None);

    let mut negative = slide;
    negative.settings.select_film(2);
    assert_eq!(
        negative.settings,
        Settings {
            film: 2,
            yellow: 0.0,
            magenta: 0.0,
            ..initial.settings
        }
    );
    assert!(history.record(negative));
    assert_eq!(history.undo(), Some(slide));
    assert_eq!(history.redo(), Some(negative));

    let mut scanned_negative = Settings {
        output_path: OutputPath::DirectScan,
        ..initial.settings
    };
    scanned_negative.select_film(3);
    assert_eq!(
        scanned_negative,
        Settings {
            film: 3,
            output_path: OutputPath::DirectScan,
            ..initial.settings
        }
    );
}

#[test]
fn raw_presets_round_trip_each_white_balance_mode() {
    let directory = tempdir().unwrap();
    let path = directory.path().join(PRESET_NAME);
    for (balance, expected) in [
        (RawWhiteBalance::Camera, json!({"mode":"camera"})),
        (RawWhiteBalance::Daylight, json!({"mode":"daylight"})),
        (RawWhiteBalance::Tungsten, json!({"mode":"tungsten"})),
        (
            RawWhiteBalance::Custom {
                kelvin: 2500,
                tint: -100,
            },
            json!({"mode":"custom", "kelvin":2500, "tint":-100}),
        ),
        (
            RawWhiteBalance::Custom {
                kelvin: 10000,
                tint: 100,
            },
            json!({"mode":"custom", "kelvin":10000, "tint":100}),
        ),
    ] {
        let preset = EditPreset::from_parameters(preset_parameters(EditInput::Raw(balance)));
        assert_eq!(preset.raw_white_balance, Some(balance));
        preset.write(&path, None, true).unwrap();
        let stored: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(stored["raw_white_balance"], expected);
        assert_eq!(EditPreset::read(&path).unwrap(), preset);
    }
}

#[test]
fn applying_a_preset_changes_only_settings_and_compatible_white_balance() {
    let raw = EditInput::Raw(RawWhiteBalance::Custom {
        kelvin: 7500,
        tint: -42,
    });
    let raster = EditInput::Raster(InputEncoding::LinearProPhoto);
    let raw_preset = EditPreset::from_parameters(preset_parameters(raw));
    let raster_preset =
        EditPreset::from_parameters(preset_parameters(EditInput::Raster(InputEncoding::Srgb)));
    let camera = EditInput::Raw(RawWhiteBalance::Camera);
    for (preset, current_input, expected_input, expected_ignored) in [
        (raw_preset, camera, raw, false),
        (raw_preset, raster, raster, true),
        (raster_preset, camera, camera, false),
        (raster_preset, raster, raster, false),
    ] {
        let current = EditParameters {
            settings: Settings::default(),
            input: current_input,
            rotation: Rotation::None,
            crop: Some(CropRect::full(20, 16)),
            effect_seed: 0,
        };
        let (target, ignored) = preset.apply_to(current);
        assert_ne!(current.settings, preset.settings);
        assert_eq!(target.settings, preset.settings);
        assert_eq!(target.input, expected_input);
        assert_eq!(target.crop, current.crop);
        assert_eq!(ignored, expected_ignored);
    }
}

#[test]
fn preset_read_checks_file_type_size_kind_and_version_before_settings() {
    let directory = tempdir().unwrap();
    let path = directory.path().join(PRESET_NAME);
    let edit_path = directory.path().join(RECORD_NAME);
    record(directory.path().join("photo.png"))
        .write(&edit_path, false)
        .unwrap();
    assert_eq!(
        EditPreset::read(&edit_path),
        Err("该文件不是 spektrafilm 预设".into())
    );
    assert_eq!(
        EditPreset::read(directory.path()),
        Err("预设必须是普通文件".into())
    );
    for contents in [b" [1, 2]".as_slice(), b"null", b"", b"\xff"] {
        fs::write(&path, contents).unwrap();
        assert_eq!(EditPreset::read(&path), Err("预设必须是 JSON 对象".into()));
    }
    fs::write(&path, b"{").unwrap();
    assert!(EditPreset::read(&path).is_err());
    fs::write(&path, br#"{"kind":"another.preset","version":2}"#).unwrap();
    assert_eq!(
        EditPreset::read(&path),
        Err("该文件不是 spektrafilm 预设".into())
    );
    fs::write(
        &path,
        br#"{"kind":"spektrafilm.preset","version":2,"settings":false}"#,
    )
    .unwrap();
    assert_eq!(EditPreset::read(&path), Err("不支持预设版本 2".into()));

    let preset =
        EditPreset::from_parameters(preset_parameters(EditInput::Raw(RawWhiteBalance::Camera)));
    preset.write(&path, None, true).unwrap();
    let mut bytes = fs::read(&path).unwrap();
    bytes.resize(64 * 1024, b' ');
    fs::write(&path, &bytes).unwrap();
    assert_eq!(EditPreset::read(&path).unwrap(), preset);
    bytes.push(b' ');
    fs::write(&path, bytes).unwrap();
    assert_eq!(EditPreset::read(&path), Err("预设超过 64 KiB".into()));
}

#[test]
fn preset_read_rejects_unknown_fields_materials_and_out_of_range_adjustments() {
    let directory = tempdir().unwrap();
    let path = directory.path().join(PRESET_NAME);
    let preset =
        EditPreset::from_parameters(preset_parameters(EditInput::Raw(RawWhiteBalance::Custom {
            kelvin: 6500,
            tint: 12,
        })));
    preset.write(&path, None, false).unwrap();
    let stored: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    for (location, field, invalid) in [
        ("", "source", json!("photo.png")),
        ("", "input", json!({"kind":"raster", "encoding":"srgb"})),
        ("/settings", "unexpected", json!(true)),
        ("/settings", "film", json!("unknown-film")),
        ("/settings", "paper", json!("unknown-paper")),
        ("/settings", "camera_ev", json!(8.01)),
        ("/settings", "print_ev", json!(-8.01)),
        ("/settings", "yellow_cc", json!(40.01)),
        ("/settings", "magenta_cc", json!(-40.01)),
        ("/raw_white_balance", "unexpected", json!(true)),
        ("/raw_white_balance", "kelvin", json!(2499)),
        ("/raw_white_balance", "kelvin", json!(10001)),
        ("/raw_white_balance", "tint", json!(-101)),
        ("/raw_white_balance", "tint", json!(101)),
    ] {
        let mut value = stored.clone();
        value.pointer_mut(location).unwrap()[field] = invalid;
        fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        assert!(
            EditPreset::read(&path).is_err(),
            "{location}/{field} · {value}"
        );
    }
    let mut value = stored;
    value["raw_white_balance"] = json!({"mode":"camera", "kelvin":5500});
    fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    assert!(EditPreset::read(&path).is_err(), "{value}");
}

#[test]
fn preset_write_validates_values_and_only_replaces_when_requested() {
    let directory = tempdir().unwrap();
    let path = directory.path().join(PRESET_NAME);
    fs::write(&path, b"existing preset").unwrap();
    let preset =
        EditPreset::from_parameters(preset_parameters(EditInput::Raw(RawWhiteBalance::Camera)));
    let mut invalid = preset;
    invalid.settings.camera_ev = f64::NAN;
    assert!(invalid.write(&path, None, true).is_err());
    invalid = preset;
    invalid.settings.film = usize::MAX;
    assert!(invalid.default_file_name().is_err());
    assert!(invalid.write(&path, None, true).is_err());
    invalid = preset;
    invalid.raw_white_balance = Some(RawWhiteBalance::Custom {
        kelvin: 5500,
        tint: 101,
    });
    assert!(invalid.write(&path, None, true).is_err());
    assert_eq!(
        preset.write(&path, None, false),
        Err("预设目标已存在".into())
    );
    assert_eq!(fs::read(&path).unwrap(), b"existing preset");
    assert_eq!(directory.path().read_dir().unwrap().count(), 1);
    preset.write(&path, None, true).unwrap();
    assert_eq!(EditPreset::read(&path).unwrap(), preset);
}

#[test]
fn preset_write_protects_the_source_and_its_aliases() {
    let directory = tempdir().unwrap();
    let source = directory.path().join(PRESET_NAME);
    let preset =
        EditPreset::from_parameters(preset_parameters(EditInput::Raster(InputEncoding::Srgb)));
    let source_error = "预设不能覆盖原片或指向原片的文件";
    assert_eq!(
        preset.write(&source, Some(&source), false),
        Err(source_error.into())
    );
    assert!(!source.exists());
    fs::write(&source, b"original photo").unwrap();
    assert_eq!(
        preset.write(&source, Some(&source), true),
        Err(source_error.into())
    );
    let hard_link = directory.path().join("hard-link.spektrafilm-preset.json");
    fs::hard_link(&source, &hard_link).unwrap();
    assert_eq!(
        preset.write(&hard_link, Some(&source), true),
        Err(source_error.into())
    );
    #[cfg(unix)]
    {
        let symlink = directory.path().join("symlink.spektrafilm-preset.json");
        std::os::unix::fs::symlink(&source, &symlink).unwrap();
        assert_eq!(
            preset.write(&symlink, Some(&source), true),
            Err(source_error.into())
        );
        assert!(fs::symlink_metadata(&symlink).unwrap().is_symlink());
    }
    assert_eq!(fs::read(&source).unwrap(), b"original photo");
    assert_eq!(fs::read(&hard_link).unwrap(), b"original photo");
}

#[test]
fn applying_a_preset_is_one_history_step_and_an_identical_preset_preserves_redo() {
    let initial = EditParameters {
        settings: Settings::default(),
        input: EditInput::Raw(RawWhiteBalance::Camera),
        rotation: Rotation::None,
        crop: None,
        effect_seed: 0,
    };
    let expected = preset_parameters(EditInput::Raw(RawWhiteBalance::Custom {
        kelvin: 4700,
        tint: 35,
    }));
    let preset = EditPreset::from_parameters(expected);
    let mut history = EditHistory::default();
    history.reset(initial);

    let (target, _) = preset.apply_to(initial);
    assert_eq!(target, expected);
    assert!(history.record(target));
    assert_eq!(history.undo(), Some(initial));
    assert_eq!(history.undo(), None);

    let identical = EditPreset::from_parameters(initial);
    let (unchanged, _) = identical.apply_to(initial);
    assert!(!history.record(unchanged));
    assert_eq!(history.redo(), Some(expected));
    assert_eq!(history.redo(), None);
}

#[test]
fn v1_records_round_trip_optional_crops_and_validate_the_nested_schema() {
    let directory = tempdir().unwrap();
    let path = directory.path().join(RECORD_NAME);
    let mut record = record(directory.path().join("source.png"));
    record.write(&path, false).unwrap();
    let uncropped: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    assert_eq!(uncropped["version"], 1);
    assert!(uncropped.get("crop").is_none());
    assert_eq!(EditRecord::read(&path).unwrap().parameters.crop, None);

    let crop = CropRect {
        x: 7,
        y: 10,
        width: 22,
        height: 30,
    };
    record.parameters.crop = Some(crop);
    record.write(&path, true).unwrap();
    let saved: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    assert_eq!(
        saved["crop"],
        json!({"x": 7, "y": 10, "width": 22, "height": 30})
    );
    assert_eq!(
        EditRecord::read(&path).unwrap().parameters,
        record.parameters
    );

    for (field, value, message) in [
        ("width", json!(0), "裁切区域宽高必须大于 0"),
        ("height", json!(0), "裁切区域宽高必须大于 0"),
        ("x", json!(u32::MAX), "裁切区域超出原图范围"),
        ("extra", json!(0), "unknown field"),
    ] {
        let mut invalid = saved.clone();
        invalid["crop"][field] = value;
        fs::write(&path, serde_json::to_vec(&invalid).unwrap()).unwrap();
        assert!(matches!(EditRecord::read(&path), Err(error) if error.contains(message)));
    }
    record.parameters.crop = Some(CropRect { width: 0, ..crop });
    assert_eq!(
        record.write(&path, true),
        Err("裁切区域宽高必须大于 0".into())
    );
}

#[test]
fn edit_records_round_trip_rotation_and_validate_v1_degrees() {
    let directory = tempdir().unwrap();
    let path = directory.path().join(RECORD_NAME);
    let mut recipe = record(directory.path().join("photo.png"));
    for (rotation, degrees) in [
        (Rotation::None, 0),
        (Rotation::Cw90, 90),
        (Rotation::R180, 180),
        (Rotation::Cw270, 270),
    ] {
        recipe.parameters.rotation = rotation;
        recipe.write(&path, true).unwrap();
        let stored: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(stored["version"], 1);
        if degrees == 0 {
            assert!(stored.get("rotation_degrees").is_none());
        } else {
            assert_eq!(stored["rotation_degrees"], degrees);
        }
        assert_eq!(
            EditRecord::read(&path).unwrap().parameters,
            recipe.parameters
        );
    }

    let mut legacy: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    legacy.as_object_mut().unwrap().remove("rotation_degrees");
    fs::write(&path, serde_json::to_vec(&legacy).unwrap()).unwrap();
    assert_eq!(
        EditRecord::read(&path).unwrap().parameters.rotation,
        Rotation::None
    );
    for degrees in [45, 360] {
        legacy["rotation_degrees"] = json!(degrees);
        fs::write(&path, serde_json::to_vec(&legacy).unwrap()).unwrap();
        assert_eq!(
            EditRecord::read(&path).err().unwrap(),
            "编辑记录的旋转角度无效（仅支持 0、90、180、270）"
        );
    }
}

#[test]
fn presets_omit_framing_and_history_restores_framing_in_one_step() {
    let initial = preset_parameters(EditInput::Raster(InputEncoding::Srgb));
    let cropped = EditParameters {
        rotation: Rotation::Cw270,
        crop: Some(CropRect {
            x: 4,
            y: 12,
            width: 40,
            height: 30,
        }),
        ..initial
    };
    let directory = tempdir().unwrap();
    let path = directory.path().join(PRESET_NAME);
    let preset = EditPreset::from_parameters(cropped);
    preset.write(&path, None, false).unwrap();
    let saved: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    assert!(saved.get("crop").is_none());
    assert!(saved.get("rotation_degrees").is_none());
    let preset = EditPreset::read(&path).unwrap();
    assert_eq!(preset.apply_to(cropped).0, cropped);
    assert_eq!(preset.apply_to(initial).0, initial);

    let mut history = EditHistory::default();
    history.reset(initial);
    assert!(history.record(cropped));
    assert!(!history.record(cropped));
    assert_eq!(history.undo(), Some(initial));
    assert_eq!(history.undo(), None);
    assert_eq!(history.redo(), Some(cropped));
    assert_eq!(history.redo(), None);
    assert!(history.record(initial));
    assert_eq!(history.undo(), Some(cropped));
}

#[test]
fn v1_spatial_settings_round_trip_and_fill_in_missing_fields() {
    let directory = tempdir().unwrap();
    let record_path = directory.path().join(RECORD_NAME);
    let preset_path = directory.path().join(PRESET_NAME);
    let mut recipe = record(directory.path().join("source.tif"));
    let customized = SpatialSettings {
        bypass: false,
        film_format_mm: 56.0,
        halation_enabled: true,
        halation_amount: 2.5,
        halation_scale: 1.25,
        scatter_enabled: true,
        scatter_amount: 0.3,
        scatter_scale: 2.75,
        dir_diffusion_enabled: true,
        dir_diffusion_scale: 1.6,
        print_glare_enabled: true,
        print_glare_percent: 0.18,
        print_glare_roughness: 1.4,
        ..SpatialSettings::default()
    };
    for spatial in [
        SpatialSettings::default(),
        customized,
        SpatialSettings {
            bypass: true,
            ..customized
        },
    ] {
        recipe.parameters.settings.spatial = spatial;
        recipe.write(&record_path, true).unwrap();
        let preset = EditPreset::from_parameters(recipe.parameters);
        preset.write(&preset_path, None, true).unwrap();
        assert_eq!(
            EditRecord::read(&record_path).unwrap().parameters,
            recipe.parameters
        );
        assert_eq!(EditPreset::read(&preset_path).unwrap(), preset);
        for path in [&record_path, &preset_path] {
            let stored: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
            assert_eq!(stored["version"], 1);
            assert_eq!(
                stored["settings"].get("spatial").is_none(),
                spatial.is_default()
            );
        }
    }

    let batch_one = SpatialSettings {
        halation_enabled: true,
        scatter_amount: 0.25,
        ..SpatialSettings::default()
    };
    for (saved_spatial, expected) in [
        (None, SpatialSettings::default()),
        (
            Some(json!({"halation_enabled": true, "scatter_amount": 0.25})),
            batch_one,
        ),
        (
            Some(
                json!({"halation_enabled": true, "scatter_amount": 0.25, "grain_enabled": true, "grain_size": 2.2}),
            ),
            SpatialSettings {
                grain_enabled: true,
                grain_size: 2.2,
                ..batch_one
            },
        ),
    ] {
        for path in [&record_path, &preset_path] {
            let mut stored: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
            if let Some(spatial) = &saved_spatial {
                stored["settings"]["spatial"] = spatial.clone();
            } else {
                stored["settings"]
                    .as_object_mut()
                    .unwrap()
                    .remove("spatial");
            }
            fs::write(path, serde_json::to_vec(&stored).unwrap()).unwrap();
        }
        let parameters = EditRecord::read(&record_path).unwrap().parameters;
        assert_eq!(parameters.settings.spatial, expected);
        assert_eq!(parameters.effect_seed, 0);
        assert_eq!(
            EditPreset::read(&preset_path).unwrap().settings.spatial,
            expected
        );
    }

    for path in [&record_path, &preset_path] {
        let mut stored: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
        stored["settings"]["spatial"]["halation_scale_typo"] = json!(1.5);
        fs::write(path, serde_json::to_vec(&stored).unwrap()).unwrap();
    }
    assert!(EditRecord::read(&record_path).is_err());
    assert!(EditPreset::read(&preset_path).is_err());
}

#[test]
fn grain_settings_round_trip_and_seed_belongs_to_the_edit_record() {
    let directory = tempdir().unwrap();
    let record_path = directory.path().join(RECORD_NAME);
    let preset_path = directory.path().join(PRESET_NAME);
    let mut recipe = record(directory.path().join("source.tif"));
    recipe.parameters.effect_seed = u64::MAX;
    recipe.parameters.settings.spatial = SpatialSettings {
        grain_enabled: true,
        grain_sublayers: false,
        grain_size: 1.75,
        grain_blur: 0.4,
        dir_diffusion_enabled: true,
        dir_diffusion_scale: 1.75,
        print_glare_enabled: true,
        print_glare_percent: 0.2,
        print_glare_roughness: 1.25,
        ..SpatialSettings::default()
    };
    recipe.write(&record_path, false).unwrap();
    let preset = EditPreset::from_parameters(recipe.parameters);
    preset.write(&preset_path, None, false).unwrap();

    let stored: Value = serde_json::from_slice(&fs::read(&record_path).unwrap()).unwrap();
    assert_eq!(stored["version"], 1);
    assert_eq!(stored["effect_seed"], json!(u64::MAX));
    let reloaded = EditRecord::read(&record_path).unwrap().parameters;
    assert_eq!(reloaded, recipe.parameters);
    use crate::engine::{
        Engine, OutputColorSpace, SpatialOrigin,
        render::{Export, ExportResources, ExportTarget, GridInfo, PixelGrid},
    };
    struct GrayPatch;
    impl PixelGrid for GrayPatch {
        fn info(&self) -> GridInfo {
            GridInfo {
                dims: [16, 12],
                pixel_um: 8.0,
                origin: SpatialOrigin::default(),
                view_tag: 0,
                resident_input_bytes: 0,
            }
        }
        fn sample(&self, _: u32, _: u32) -> [f64; 3] {
            [0.18; 3]
        }
    }
    let render = |parameters: EditParameters| {
        let engine = Engine::new_with_seed(parameters.settings, parameters.effect_seed).unwrap();
        Export::bind(&engine, GrayPatch)
            .unwrap()
            .render(
                ExportTarget::linear_rgb32f(OutputColorSpace::Srgb),
                ExportResources {
                    memory_headroom: Some(0),
                    scratch_dir: directory.path(),
                },
                &std::sync::atomic::AtomicBool::new(false),
                &|_| {},
            )
            .unwrap()
    };
    assert_eq!(render(reloaded), render(recipe.parameters));
    // Glare also uses the seed. Turn it off to prove this patch actually sees grain.
    let mut grain_only = reloaded;
    grain_only.settings.spatial.print_glare_enabled = false;
    assert_ne!(
        render(grain_only),
        render(EditParameters {
            effect_seed: 42,
            ..grain_only
        })
    );

    let mut stored: Value = serde_json::from_slice(&fs::read(&preset_path).unwrap()).unwrap();
    assert!(stored.get("effect_seed").is_none());
    let imported = EditPreset::read(&preset_path).unwrap();
    assert_eq!(imported, preset);
    let current = EditParameters {
        effect_seed: 42,
        ..preset_parameters(EditInput::Raster(InputEncoding::Srgb))
    };
    let (applied, _) = imported.apply_to(current);
    assert_eq!(applied.settings.spatial, recipe.parameters.settings.spatial);
    assert_eq!(applied.effect_seed, current.effect_seed);

    stored["effect_seed"] = json!(7);
    fs::write(&preset_path, serde_json::to_vec(&stored).unwrap()).unwrap();
    assert!(EditPreset::read(&preset_path).is_err());
}

#[test]
fn scanner_settings_round_trip_in_v1_records_and_presets() {
    let directory = tempdir().unwrap();
    let record_path = directory.path().join(RECORD_NAME);
    let preset_path = directory.path().join(PRESET_NAME);
    let mut recipe = record(directory.path().join("source.tif"));
    let active = ScannerSettings {
        white_correction: true,
        black_correction: true,
        white_level: 0.96,
        black_level: 0.02,
        unsharp_enabled: true,
        unsharp_sigma: 3.5,
        unsharp_amount: 1.2,
    };
    for (path, scanner) in [
        (OutputPath::Print, ScannerSettings::default()),
        (OutputPath::Print, active),
        (OutputPath::DirectScan, active),
    ] {
        recipe.parameters.settings.output_path = path;
        recipe.parameters.settings.scanner = scanner;
        let preset = EditPreset::from_parameters(recipe.parameters);
        recipe.write(&record_path, true).unwrap();
        preset.write(&preset_path, None, true).unwrap();
        assert_eq!(
            EditRecord::read(&record_path).unwrap().parameters,
            recipe.parameters
        );
        assert_eq!(EditPreset::read(&preset_path).unwrap(), preset);
        for file in [&record_path, &preset_path] {
            let stored: Value = serde_json::from_slice(&fs::read(file).unwrap()).unwrap();
            assert_eq!(stored["version"], 1);
            assert_eq!(
                stored["settings"].get("scanner").is_none(),
                scanner.is_default()
            );
        }
    }

    for file in [&record_path, &preset_path] {
        let bytes = fs::read(file).unwrap();
        let mut stored: Value = serde_json::from_slice(&bytes).unwrap();
        stored["settings"]["scanner"] = json!({"unsharp_enabled": true});
        fs::write(file, serde_json::to_vec(&stored).unwrap()).unwrap();
    }
    let expected = ScannerSettings {
        unsharp_enabled: true,
        ..ScannerSettings::default()
    };
    assert_eq!(
        EditRecord::read(&record_path)
            .unwrap()
            .parameters
            .settings
            .scanner,
        expected
    );
    assert_eq!(
        EditPreset::read(&preset_path).unwrap().settings.scanner,
        expected
    );

    for invalid in [
        json!({"white_level": -0.01}),
        json!({"black_level": 1.01}),
        json!({"unsharp_sigma": 5.01}),
        json!({"unsharp_amount": -0.01}),
        json!({"white_correction": true, "black_correction": true, "white_level": 0.02, "black_level": 0.02}),
        json!({"scanner_sigma_typo": 0.7}),
    ] {
        for file in [&record_path, &preset_path] {
            let mut stored: Value = serde_json::from_slice(&fs::read(file).unwrap()).unwrap();
            stored["settings"]["scanner"] = invalid.clone();
            fs::write(file, serde_json::to_vec(&stored).unwrap()).unwrap();
        }
        assert!(EditRecord::read(&record_path).is_err(), "{invalid}");
        assert!(EditPreset::read(&preset_path).is_err(), "{invalid}");
    }
}

#[test]
fn scanner_engine_rejects_invalid_levels_and_sharpening_ranges() {
    use crate::engine::Engine;

    for scanner in [
        ScannerSettings {
            white_level: f64::NAN,
            ..ScannerSettings::default()
        },
        ScannerSettings {
            black_level: -0.01,
            ..ScannerSettings::default()
        },
        ScannerSettings {
            unsharp_sigma: 5.01,
            ..ScannerSettings::default()
        },
        ScannerSettings {
            unsharp_amount: f64::INFINITY,
            ..ScannerSettings::default()
        },
        ScannerSettings {
            white_correction: true,
            white_level: 0.0,
            ..ScannerSettings::default()
        },
    ] {
        assert!(
            Engine::new(Settings {
                scanner,
                ..Settings::default()
            })
            .is_err()
        );
    }
    for white_level in [0.02, 0.01] {
        let scanner = ScannerSettings {
            white_correction: true,
            black_correction: true,
            white_level,
            black_level: 0.02,
            ..ScannerSettings::default()
        };
        let positive = Settings {
            film: 4,
            output_path: OutputPath::DirectScan,
            scanner,
            ..Settings::default()
        };
        assert!(Engine::new(positive).is_err_and(|error| error.contains("扫描白位必须大于黑位")));
        assert!(
            Engine::new(Settings {
                film: 0,
                ..positive
            })
            .is_ok()
        );
    }
}

#[test]
fn spatial_bounds_are_shared_by_engine_records_and_presets() {
    let directory = tempdir().unwrap();
    let record_path = directory.path().join(RECORD_NAME);
    let preset_path = directory.path().join(PRESET_NAME);
    let mut recipe = record(directory.path().join("source.tif"));
    let valid = SpatialSettings {
        bypass: true,
        ..SpatialSettings::default()
    };
    type SpatialBounds = (
        &'static str,
        &'static str,
        fn(&mut SpatialSettings) -> &mut f64,
        f64,
        f64,
    );
    let fields: [SpatialBounds; 10] = [
        (
            "film_format_mm",
            "画幅长边",
            |s| &mut s.film_format_mm,
            8.0,
            120.0,
        ),
        (
            "halation_amount",
            "晕光强度",
            |s| &mut s.halation_amount,
            0.0,
            5.0,
        ),
        (
            "halation_scale",
            "晕光尺度",
            |s| &mut s.halation_scale,
            0.25,
            3.0,
        ),
        (
            "scatter_amount",
            "乳剂散射强度",
            |s| &mut s.scatter_amount,
            0.0,
            1.0,
        ),
        (
            "scatter_scale",
            "乳剂散射尺度",
            |s| &mut s.scatter_scale,
            0.25,
            3.0,
        ),
        ("grain_size", "颗粒尺度", |s| &mut s.grain_size, 0.25, 4.0),
        ("grain_blur", "颗粒柔化", |s| &mut s.grain_blur, 0.0, 2.0),
        (
            "dir_diffusion_scale",
            "偶合剂扩散尺度",
            |s| &mut s.dir_diffusion_scale,
            0.25,
            3.0,
        ),
        (
            "print_glare_percent",
            "相纸眩光强度",
            |s| &mut s.print_glare_percent,
            0.0,
            1.0,
        ),
        (
            "print_glare_roughness",
            "相纸眩光粗糙度",
            |s| &mut s.print_glare_roughness,
            0.0,
            2.0,
        ),
    ];
    for (key, label, field, min, max) in fields {
        let above = max + 0.01;
        for value in [min, max] {
            let mut spatial = valid;
            *field(&mut spatial) = value;
            recipe.parameters.settings.spatial = spatial;
            assert!(crate::engine::Engine::new(recipe.parameters.settings).is_ok());
            recipe.write(&record_path, true).unwrap();
            EditPreset::from_parameters(recipe.parameters)
                .write(&preset_path, None, true)
                .unwrap();
        }

        for value in [min - 0.01, above] {
            for path in [&record_path, &preset_path] {
                let mut stored: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
                stored["settings"]["spatial"][key] = json!(value);
                fs::write(path, serde_json::to_vec(&stored).unwrap()).unwrap();
            }
            assert!(
                EditRecord::read(&record_path)
                    .err()
                    .unwrap()
                    .contains(label)
            );
            assert!(EditPreset::read(&preset_path).unwrap_err().contains(label));
        }

        for value in [
            min - 0.01,
            above,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            let mut spatial = valid;
            *field(&mut spatial) = value;
            recipe.parameters.settings.spatial = spatial;
            let error = crate::engine::Engine::new(recipe.parameters.settings)
                .err()
                .unwrap();
            assert!(error.contains(label));
            assert_eq!(
                recipe.write(&record_path, true),
                Err(format!("编辑记录的{error}"))
            );
            assert_eq!(
                EditPreset::from_parameters(recipe.parameters).write(&preset_path, None, true),
                Err(format!("预设的{error}"))
            );
        }
    }
}

#[test]
fn diffusion_filter_settings_round_trip_and_validate_in_v1_records_and_presets() {
    let directory = tempdir().unwrap();
    let record_path = directory.path().join(RECORD_NAME);
    let preset_path = directory.path().join("diffusion.spektrafilm-preset.json");
    let source = directory.path().join("source.tif");

    // Round-trip all 4 families for both camera and enlarger diffusion filters.
    for (family, expected_id) in [
        (DiffusionFilterFamily::Glimmerglass, "glimmerglass"),
        (DiffusionFilterFamily::BlackProMist, "black-pro-mist"),
        (DiffusionFilterFamily::ProMist, "pro-mist"),
        (DiffusionFilterFamily::CineBloom, "cinebloom"),
    ] {
        let mut recipe = record(source.clone());
        recipe.parameters.settings.spatial.camera_diffusion = DiffusionFilterSettings {
            enabled: true,
            family,
            strength: 0.75,
            spatial_scale: 1.35,
            halo_warmth: 0.45,
        };
        recipe.parameters.settings.spatial.enlarger_diffusion = DiffusionFilterSettings {
            enabled: true,
            family,
            strength: 0.375,
            spatial_scale: 0.85,
            halo_warmth: -0.6,
        };
        recipe.write(&record_path, true).unwrap();
        EditPreset::from_parameters(recipe.parameters)
            .write(&preset_path, None, true)
            .unwrap();

        for path in [&record_path, &preset_path] {
            let stored: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
            assert_eq!(
                stored["settings"]["spatial"]["camera_diffusion"]["family"],
                expected_id
            );
            assert_eq!(
                stored["settings"]["spatial"]["enlarger_diffusion"]["family"],
                expected_id
            );
        }
        assert_eq!(
            EditRecord::read(&record_path)
                .unwrap()
                .parameters
                .settings
                .spatial,
            recipe.parameters.settings.spatial
        );
        assert_eq!(
            EditPreset::read(&preset_path).unwrap().settings.spatial,
            recipe.parameters.settings.spatial
        );
    }

    // Default diffusion sub-objects are omitted from JSON, and older v1 files without them deserialize cleanly.
    let mut partial = record(source.clone());
    partial.parameters.settings.spatial.halation_enabled = true;
    partial.write(&record_path, true).unwrap();
    let stored: Value = serde_json::from_slice(&fs::read(&record_path).unwrap()).unwrap();
    assert!(
        stored["settings"]["spatial"]
            .get("camera_diffusion")
            .is_none()
    );
    assert!(
        stored["settings"]["spatial"]
            .get("enlarger_diffusion")
            .is_none()
    );
    let loaded = EditRecord::read(&record_path).unwrap();
    assert_eq!(
        loaded.parameters.settings.spatial.camera_diffusion,
        DiffusionFilterSettings::default()
    );
    assert_eq!(
        loaded.parameters.settings.spatial.enlarger_diffusion,
        DiffusionFilterSettings::default()
    );

    // Reject unknown family, unknown nested field, and out-of-range values for both stages.
    let mut base_recipe = record(source);
    base_recipe
        .parameters
        .settings
        .spatial
        .camera_diffusion
        .enabled = true;
    base_recipe
        .parameters
        .settings
        .spatial
        .enlarger_diffusion
        .enabled = true;
    base_recipe.write(&record_path, true).unwrap();
    let baseline: Value = serde_json::from_slice(&fs::read(&record_path).unwrap()).unwrap();

    for stage_key in ["camera_diffusion", "enlarger_diffusion"] {
        for (field, bad_val) in [
            ("family", json!("unknown-mist")),
            ("strength", json!(-0.01)),
            ("strength", json!(2.01)),
            ("spatial_scale", json!(0.24)),
            ("spatial_scale", json!(3.01)),
            ("halo_warmth", json!(-1.51)),
            ("halo_warmth", json!(1.51)),
            ("extra_field", json!(true)),
        ] {
            let mut invalid = baseline.clone();
            invalid["settings"]["spatial"][stage_key][field] = bad_val;
            fs::write(&record_path, serde_json::to_vec(&invalid).unwrap()).unwrap();
            assert!(
                EditRecord::read(&record_path).is_err(),
                "{stage_key}.{field} should fail validation"
            );
        }
    }
}

#[test]
fn auto_exposure_settings_round_trip_and_default_off_for_legacy_v1_recipes() {
    let directory = tempdir().unwrap();
    let record_path = directory.path().join(RECORD_NAME);
    let preset_path = directory.path().join(PRESET_NAME);
    let source = directory.path().join("source.dng");

    for method in MeteringMethod::ALL {
        for enabled in [false, true] {
            let mut rec = record(source.clone());
            rec.parameters.settings.auto_exposure = AutoExposureSettings { enabled, method };
            let preset = EditPreset::from_parameters(rec.parameters);
            rec.write(&record_path, true).unwrap();
            preset.write(&preset_path, None, true).unwrap();

            for path in [&record_path, &preset_path] {
                let stored: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
                let omitted = !enabled && method == MeteringMethod::CenterWeighted;
                assert_eq!(stored["settings"].get("auto_exposure").is_none(), omitted);
            }
            assert_eq!(
                EditRecord::read(&record_path)
                    .unwrap()
                    .parameters
                    .settings
                    .auto_exposure,
                AutoExposureSettings { enabled, method }
            );
            assert_eq!(
                EditPreset::read(&preset_path)
                    .unwrap()
                    .settings
                    .auto_exposure,
                AutoExposureSettings { enabled, method }
            );
        }
    }

    // Legacy v1 files written without `auto_exposure` must load with auto-exposure disabled.
    let mut rec = record(source);
    rec.parameters.settings.auto_exposure = AutoExposureSettings::default();
    rec.write(&record_path, true).unwrap();
    EditPreset::from_parameters(rec.parameters)
        .write(&preset_path, None, true)
        .unwrap();
    for path in [&record_path, &preset_path] {
        let mut stored: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
        stored["settings"]
            .as_object_mut()
            .unwrap()
            .remove("auto_exposure");
        fs::write(path, serde_json::to_vec(&stored).unwrap()).unwrap();
    }
    assert_eq!(
        EditRecord::read(&record_path)
            .unwrap()
            .parameters
            .settings
            .auto_exposure,
        AutoExposureSettings::off()
    );
    assert_eq!(
        EditPreset::read(&preset_path)
            .unwrap()
            .settings
            .auto_exposure,
        AutoExposureSettings::off()
    );

    // Reject unknown metering method or unknown nested field.
    for bad in [
        json!({"enabled": true, "method": "spot"}),
        json!({"enabled": true, "method": "center-weighted", "extra": 1}),
    ] {
        let mut stored: Value = serde_json::from_slice(&fs::read(&record_path).unwrap()).unwrap();
        stored["settings"]["auto_exposure"] = bad;
        fs::write(&record_path, serde_json::to_vec(&stored).unwrap()).unwrap();
        assert!(EditRecord::read(&record_path).is_err());
    }
}
