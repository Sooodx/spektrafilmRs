use super::*;
use serde_json::{Value, json};
use tempfile::tempdir;

const RECORD_NAME: &str = "print.spektrafilm.json";

fn record(source: PathBuf) -> EditRecord {
    EditRecord {
        source,
        parameters: EditParameters {
            settings: Settings {
                film: 1,
                paper: 1,
                camera_ev: f64::from_bits(0x3ff0_0000_0000_0001),
                print_ev: -0.0,
                print_exposure_compensation: false,
                yellow: f64::from_bits(1),
                magenta: -39.999_999_999_999_99,
            },
            input: EditInput::Raster(InputEncoding::LinearProPhoto),
        },
    }
}

fn input_json(input: EditInput) -> Value {
    serde_json::to_value(StoredInput::from(input)).unwrap()
}

#[test]
fn round_trips_all_input_modes_and_exact_adjustments() {
    let directory = tempdir().unwrap();
    let source = directory.path().join("负片.tif");
    let path = directory.path().join(RECORD_NAME);
    let mut record = record(source);
    for input in [
        EditInput::Raster(InputEncoding::Srgb),
        EditInput::Raster(InputEncoding::LinearSrgb),
        EditInput::Raster(InputEncoding::LinearProPhoto),
        EditInput::Raw(RawWhiteBalance::Camera),
        EditInput::Raw(RawWhiteBalance::Daylight),
        EditInput::Raw(RawWhiteBalance::Tungsten),
        EditInput::Raw(RawWhiteBalance::Custom {
            kelvin: 2500,
            tint: -100,
        }),
        EditInput::Raw(RawWhiteBalance::Custom {
            kelvin: 10000,
            tint: 100,
        }),
    ] {
        record.parameters.input = input;
        record.write(&path, true).unwrap();
        let stored: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(stored["kind"], "spektrafilm.edit");
        assert_eq!(stored["version"], 1);
        assert_eq!(stored["source"], "负片.tif");
        assert_eq!(stored["settings"]["film"], "fujifilm-pro-400h");
        assert_eq!(
            stored["settings"]["paper"],
            "fujifilm-crystal-archive-type-ii"
        );
        let read = EditRecord::read(&path).unwrap();
        assert_eq!(read.source, record.source);
        assert_eq!(input_json(read.parameters.input), input_json(input));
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
    let source = directory.path().join("photos/source.cr2");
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
    fs::write(&path, vec![b' '; MAX_RECORD_BYTES as usize + 1]).unwrap();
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
