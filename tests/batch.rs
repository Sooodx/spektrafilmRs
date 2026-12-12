use image::{Rgb, RgbImage, RgbaImage};
use std::{
    fs,
    path::Path,
    process::{Command, Output},
};

fn headless(directory: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_spektrafilm-desktop"));
    command
        .current_dir(directory)
        .env_remove("DISPLAY")
        .env_remove("WAYLAND_DISPLAY")
        .env("RAYON_NUM_THREADS", "2");
    command
}

fn run(directory: &Path, args: &[&str], code: i32) -> (String, String) {
    let Output {
        status,
        stdout,
        stderr,
    } = headless(directory).args(args).output().unwrap();
    let stdout = String::from_utf8(stdout).unwrap();
    let stderr = String::from_utf8(stderr).unwrap();
    assert_eq!(status.code(), Some(code), "{args:?}\n{stdout}\n{stderr}");
    (stdout, stderr)
}

fn write_photo(path: &Path, shade: u8) {
    RgbImage::from_fn(15, 11, |x, y| {
        Rgb([shade, 15 + x as u8 * 10, 22 + y as u8 * 13])
    })
    .save(path)
    .unwrap();
}

#[test]
fn help_and_version_work_without_a_display() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    for (args, option) in [
        (["--help"].as_slice(), "--version"),
        (&["-h"], "--version"),
        (&["help"], "--version"),
        (&["batch", "--help"], "--preset"),
        (&["batch", "-h"], "--preset"),
    ] {
        let (stdout, stderr) = run(dir, args, 0);
        assert!(
            stdout.contains("用法") && stdout.contains(option),
            "{args:?}: {stdout}"
        );
        assert!(stderr.is_empty());
    }
    for flag in ["--version", "-V"] {
        let (stdout, stderr) = run(dir, &[flag], 0);
        assert_eq!(
            stdout.trim(),
            concat!("spektrafilm-desktop ", env!("CARGO_PKG_VERSION"))
        );
        assert!(stderr.is_empty());
    }
}

#[test]
fn malformed_invocations_print_usage_to_stderr() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    for args in [
        ["--unknown"].as_slice(),
        &["--"],
        &["a.png", "b.png"],
        &["batch"],
        &["batch", "--"],
        &["batch", "--jobs=0", "a.png"],
    ] {
        let (stdout, stderr) = run(dir, args, 2);
        assert!(stdout.is_empty());
        assert!(stderr.contains("错误") && stderr.contains("用法"));
    }
}

#[test]
fn batch_exports_a_leading_dash_filename_after_double_dash() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    write_photo(&dir.join("-photo.png"), 110);
    let (stdout, stderr) = run(dir, &["batch", "-j", "2", "--", "-photo.png"], 0);
    assert!(stdout.contains("[1/1] OK -photo.png -> -photo-暗房.tiff ("));
    assert!(stdout.contains("批处理完成：共 1 项，成功 1 项，失败 0 项"));
    assert!(stderr.is_empty());
    assert_eq!(
        image::open(dir.join("-photo-暗房.tiff"))
            .unwrap()
            .into_rgb16()
            .dimensions(),
        (15, 11)
    );
}

#[test]
fn usage_errors_are_reported_before_export() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    write_photo(&dir.join("ok.png"), 100);
    fs::write(dir.join("bad.spektrafilm-preset.json"), b"invalid preset").unwrap();
    fs::create_dir(dir.join("empty")).unwrap();
    for (args, reason) in [
        (
            &["batch", "-p", "missing.json", "ok.png"][..],
            "无法加载预设",
        ),
        (
            &["batch", "ok.png", "--preset=bad.spektrafilm-preset.json"][..],
            "无法加载预设",
        ),
        (
            &[
                "batch",
                "ok.png",
                "--preset=missing.json",
                "recipe.spektrafilm.json",
            ][..],
            "完整的单图配方",
        ),
        (
            &["batch", "ok.png", "bad.spektrafilm-preset.json"][..],
            "-p / --preset",
        ),
        (&["batch", "empty"][..], "未找到支持的照片"),
    ] {
        let (stdout, stderr) = run(dir, args, 2);
        assert!(stdout.is_empty());
        assert!(stderr.contains(reason), "{stderr}");
        assert!(!dir.join("ok-暗房.tiff").exists());
    }
}

#[test]
fn mixed_input_failures_do_not_interrupt_batch() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    write_photo(&dir.join("ok1.png"), 30);
    fs::write(dir.join("corrupt.png"), b"not a PNG").unwrap();
    RgbaImage::new(15, 11)
        .save(dir.join("transparent.png"))
        .unwrap();
    write_photo(&dir.join("ok2.png"), 200);

    let (stdout, stderr) = run(
        dir,
        &[
            "batch",
            "-o",
            "out",
            "ok1.png",
            "missing.png",
            "corrupt.png",
            "transparent.png",
            "ok2.png",
        ],
        1,
    );
    assert!(stdout.contains("[1/5] OK ok1.png") && stdout.contains("[5/5] OK ok2.png"));
    assert!(stderr.contains("[2/5] ERR missing.png:"));
    assert!(stderr.contains("[3/5] ERR corrupt.png:"));
    assert!(stderr.contains("[4/5] ERR transparent.png:") && stderr.contains("透明像素"));
    assert!(stderr.contains("批处理完成：共 5 项，成功 2 项，失败 3 项"));
    let first = image::open(dir.join("out/ok1.tiff")).unwrap();
    let last = image::open(dir.join("out/ok2.tiff")).unwrap();
    assert_ne!(first.as_bytes(), last.as_bytes());
    assert_eq!(fs::read_dir(dir.join("out")).unwrap().count(), 2);
}

#[test]
fn protects_source_and_requires_overwrite_for_existing_outputs() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    let source = dir.join("photo.tiff");
    write_photo(&source, 45);
    let contents = fs::read(&source).unwrap();
    let (_, stderr) = run(
        dir,
        &["batch", "--suffix", "", "--overwrite", "photo.tiff"],
        1,
    );
    assert!(stderr.contains("不能覆盖本批输入"));
    assert_eq!(fs::read(&source).unwrap(), contents);

    let existing = dir.join("photo-暗房.tiff");
    fs::write(&existing, b"existing file").unwrap();
    let (_, stderr) = run(dir, &["batch", "photo.tiff"], 1);
    assert!(stderr.contains("[1/1] ERR photo.tiff"));
    assert_eq!(fs::read(&existing).unwrap(), b"existing file");
    run(dir, &["batch", "--overwrite", "photo.tiff"], 0);
    assert_eq!(
        image::open(existing).unwrap().into_rgb16().dimensions(),
        (15, 11)
    );
    assert_eq!(fs::read(source).unwrap(), contents);
}

#[test]
fn never_overwrites_another_input_or_a_destination_claimed_in_the_batch() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    write_photo(&dir.join("a.png"), 200);
    RgbImage::new(9, 7).save(dir.join("a.jpg")).unwrap();
    write_photo(&dir.join("a.tiff"), 45);

    let source = fs::read(dir.join("a.tiff")).unwrap();
    let (stdout, stderr) = run(
        dir,
        &["batch", "--overwrite", "--suffix=", "a.png", "a.tiff"],
        1,
    );
    assert!(stdout.is_empty());
    assert!(stderr.contains("[1/2] ERR a.png:") && stderr.contains("不能覆盖本批输入"));
    assert_eq!(fs::read(dir.join("a.tiff")).unwrap(), source);

    let (stdout, stderr) = run(
        dir,
        &["batch", "-o", "out", "--overwrite", "a.png", "a.jpg"],
        1,
    );
    assert!(stdout.contains("[1/2] OK a.png"));
    assert!(stderr.contains("[2/2] ERR a.jpg: 输出路径与本批其他文件冲突"));
    // The first input is 15×11; the conflicting JPEG is 9×7.
    assert_eq!(
        image::image_dimensions(dir.join("out/a.tiff")).unwrap(),
        (15, 11)
    );
}

#[cfg(unix)]
#[test]
fn protects_sources_through_parent_symlinks_and_file_links() {
    use std::os::unix::fs::symlink;

    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    fs::create_dir_all(dir.join("real")).unwrap();
    fs::create_dir_all(dir.join("out")).unwrap();
    symlink("real", dir.join("alias")).unwrap();
    write_photo(&dir.join("real/input.tiff"), 80);
    let source = fs::read(dir.join("real/input.tiff")).unwrap();
    let (_, stderr) = run(
        dir,
        &["batch", "-o", "real", "--overwrite", "alias/input.tiff"],
        1,
    );
    assert!(stderr.contains("不能覆盖本批输入"));
    let target = dir.join("out/input.tiff");
    for symbolic in [false, true] {
        if symbolic {
            symlink("../real/input.tiff", &target).unwrap();
        } else {
            fs::hard_link(dir.join("real/input.tiff"), &target).unwrap();
        }
        let (_, stderr) = run(
            dir,
            &["batch", "-o", "out", "--overwrite", "real/input.tiff"],
            1,
        );
        assert!(stderr.contains("不能覆盖本批输入"));
        assert_eq!(fs::read(&target).unwrap(), source);
        fs::remove_file(&target).unwrap();
    }
}

#[test]
fn recursively_scans_dot_paths_in_order_and_skips_hidden_and_output_subtrees() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    for folder in ["roll/sub", "roll/.hidden", "roll/out/old", "separate"] {
        fs::create_dir_all(dir.join(folder)).unwrap();
    }
    for file in [
        "roll/z.png",
        "roll/sub/first.png",
        "roll/.skip.png",
        "roll/.hidden/no.png",
        "roll/out/old/previous.png",
        "separate/a.png",
    ] {
        write_photo(&dir.join(file), 113);
    }
    fs::rename(
        dir.join("roll/sub/first.png"),
        dir.join("roll/sub/first.PNG"),
    )
    .unwrap();
    for file in [
        "recipe.spektrafilm.json",
        "film.spektrafilm-preset.json",
        "a.icm",
        "b.icc",
    ] {
        fs::write(dir.join("roll").join(file), b"not a photo").unwrap();
    }
    #[cfg(unix)]
    std::os::unix::fs::symlink("..", dir.join("roll/sub/loop")).unwrap();
    let roll = dir.join("roll");
    for (cwd, root, destination) in [
        (dir, "./roll", "roll/out"),
        (roll.as_path(), ".", "out"),
        (dir.join("separate").as_path(), "../roll", "../roll/out"),
    ] {
        let (stdout, stderr) = run(
            cwd,
            &["batch", "-r", "--overwrite", "-o", destination, root],
            0,
        );
        assert!(stderr.is_empty());
        let lines: Vec<_> = stdout.lines().collect();
        assert_eq!(lines.len(), 3, "{stdout}");
        assert!(lines[0].starts_with("[1/2] OK") && lines[0].contains("first.PNG"));
        assert!(lines[1].starts_with("[2/2] OK") && lines[1].contains("z.png"));
        assert!(roll.join("out/sub/first.tiff").is_file());
        assert!(roll.join("out/z.tiff").is_file());
    }
}

#[cfg(unix)]
#[test]
fn preserves_non_utf8_paths_and_suffixes() {
    use std::{ffi::OsStr, os::unix::ffi::OsStrExt};

    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    let input = OsStr::from_bytes(b"photo\xff.png");
    write_photo(&dir.join(input), 30);
    let output = headless(dir)
        .arg("batch")
        .arg(OsStr::from_bytes(b"--output-dir=out\xfd"))
        .arg(OsStr::from_bytes(b"--suffix=-\xfe"))
        .arg(input)
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    assert!(
        dir.join(OsStr::from_bytes(b"out\xfd/photo\xff-\xfe.tiff"))
            .is_file()
    );
}

#[test]
fn exports_the_record_recipe_and_protects_its_source() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    let source = dir.join("record.tiff");
    write_photo(&source, 120);
    let original = fs::read(&source).unwrap();
    let record = "record.SPEKTRAFILM.JSON";
    let mut recipe = serde_json::json!({
        "kind": "spektrafilm.edit",
        "version": 1,
        "source": "record.tiff",
        "input": { "kind": "raster", "encoding": "srgb" },
        "settings": {
            "film": "kodak-portra-400",
            "paper": "kodak-portra-endura",
            "camera_ev": 0.0,
            "print_ev": 0.3,
            "print_exposure_compensation": true,
            "yellow_cc": 0.0,
            "magenta_cc": 0.0
        },
        "rotation_degrees": 90,
        "crop": { "x": 1, "y": 3, "width": 8, "height": 10 },
        "effect_seed": 45
    });
    let write = |recipe: &serde_json::Value| {
        fs::write(dir.join(record), serde_json::to_vec(recipe).unwrap()).unwrap();
    };
    write(&recipe);
    let (_, stderr) = run(dir, &["batch", "--suffix=", "--overwrite", record], 1);
    assert!(stderr.contains("不能覆盖本批输入"));
    assert_eq!(fs::read(&source).unwrap(), original);

    let (stdout, _) = run(dir, &["batch", "-o", "out", record], 0);
    assert!(stdout.contains(record));
    let exported = dir.join("out/record.tiff");
    assert_eq!(
        image::open(&exported).unwrap().into_rgb16().dimensions(),
        (8, 10)
    );

    let previous = fs::read(&exported).unwrap();
    recipe["crop"]["width"] = 11.into();
    write(&recipe);
    let (_, stderr) = run(dir, &["batch", "-o", "out", "--overwrite", record], 1);
    assert!(stderr.contains("裁切区域超出原图范围"));
    assert_eq!(fs::read(exported).unwrap(), previous);
}
