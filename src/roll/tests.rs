use super::*;

fn write_frames(root: &Path, names: &[&str]) {
    for name in names {
        fs::write(root.join(name), b"photo").unwrap();
    }
}

fn names(roll: &Roll) -> Vec<&str> {
    roll.frames
        .iter()
        .map(|frame| frame.file_name.as_str())
        .collect()
}

#[test]
fn scans_one_directory_and_naturally_sorts_names() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    write_frames(
        root,
        &[
            "img_10.jpg",
            "IMG_2.PNG",
            "IMG_1.DNG",
            "IMG_0001.DNG",
            ".hidden.png",
            "notes.txt",
        ],
    );
    fs::create_dir(root.join("sub.jpg")).unwrap();
    write_frames(&root.join("sub.jpg"), &["nested.jpg"]);
    let mut roll = Roll::open(root).unwrap();
    assert_eq!(
        names(&roll),
        ["IMG_0001.DNG", "IMG_1.DNG", "IMG_2.PNG", "img_10.jpg"]
    );
    let selected = roll.frames[1].path.clone();
    roll.set_sort(RollSort::NameDesc);
    assert_eq!(
        names(&roll),
        ["img_10.jpg", "IMG_2.PNG", "IMG_1.DNG", "IMG_0001.DNG"]
    );
    assert_eq!(
        roll.frames.iter().position(|frame| frame.path == selected),
        Some(2)
    );
    assert_eq!(roll.sort, RollSort::NameDesc);
    assert_eq!(natural_cmp(b"IMG_01.JPG", b"img_1.jpg"), Ordering::Less);
    assert_eq!(
        natural_cmp(
            b"IMG_999999999999999999999999999999.jpg",
            b"IMG_1000000000000000000000000000000.jpg"
        ),
        Ordering::Less,
    );
}

#[test]
fn filters_binary_stars_and_navigates_without_wrapping() {
    let temp = tempfile::tempdir().unwrap();
    write_frames(temp.path(), &["p1.jpg", "p2.jpg", "p3.jpg", "p4.jpg"]);
    let mut roll = Roll::open(temp.path()).unwrap();
    assert_eq!(roll.visible_indices(), [0, 1, 2, 3]);
    assert_eq!(roll.next_visible(1), Some(2));
    assert_eq!(roll.prev_visible(1), Some(0));
    assert!(roll.toggle_star(0));
    roll.set_star(2, true);
    assert!(roll.toggle_star(3));
    assert!(!roll.toggle_star(3));
    assert!(!roll.toggle_star(10));
    assert_eq!(roll.starred_count(), 2);
    roll.filter = RollFilter::Starred;
    assert_eq!(roll.visible_indices(), [0, 2]);
    assert_eq!(roll.next_visible(0), Some(2));
    assert_eq!(roll.next_visible(1), Some(2));
    assert_eq!(roll.prev_visible(1), Some(0));
    assert_eq!(roll.prev_visible(2), Some(0));
    assert_eq!(roll.next_visible(2), None);
    assert_eq!(roll.prev_visible(0), None);
    assert_eq!(roll.next_visible(usize::MAX), None);
    assert_eq!(roll.prev_visible(usize::MAX), None);
    roll.set_sort(RollSort::NameDesc);
    assert_eq!(roll.visible_indices(), [1, 3]);
}

#[test]
fn persists_only_current_stars_and_removes_empty_metadata() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    write_frames(root, &["photo_2.jpg", "photo_10.jpg"]);
    let meta = root.join(ROLL_META_FILE_NAME);
    let mut roll = Roll::open(root).unwrap();
    assert!(!meta.exists());
    roll.save_metadata().unwrap();
    assert!(!meta.exists());
    assert_eq!(fs::read_dir(root).unwrap().count(), 2);

    roll.set_star(0, true);
    roll.set_star(1, true);
    roll.save_metadata().unwrap();
    let mut json: serde_json::Value = serde_json::from_slice(&fs::read(&meta).unwrap()).unwrap();
    assert_eq!(
        json["starred"],
        serde_json::json!(["photo_10.jpg", "photo_2.jpg"])
    );
    json["starred"]
        .as_array_mut()
        .unwrap()
        .push("removed.png".into());
    fs::write(&meta, serde_json::to_vec(&json).unwrap()).unwrap();

    let (mut roll, warning) = Roll::open_with_warning(root).unwrap();
    assert!(warning.is_none());
    assert_eq!(roll.starred_count(), 2);
    roll.set_star(1, false);
    roll.save_metadata().unwrap();
    let json: serde_json::Value = serde_json::from_slice(&fs::read(&meta).unwrap()).unwrap();
    assert_eq!(json["starred"], serde_json::json!(["photo_2.jpg"]));
    roll.set_star(0, false);
    roll.save_metadata().unwrap();
    assert!(!meta.exists());
    assert_eq!(fs::read_dir(root).unwrap().count(), 2);
}

#[test]
fn warns_on_corrupted_metadata_and_invalid_names_but_still_opens_the_roll() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    write_frames(root, &["included.jpg"]);
    let meta = root.join(ROLL_META_FILE_NAME);
    for invalid in ["../x.jpg", "a/b.jpg", r"a\b.jpg", "..", ".", "", "a\0b.jpg"] {
        let data = serde_json::json!({"kind": KIND, "version": VERSION, "starred": ["included.jpg", invalid]});
        fs::write(&meta, serde_json::to_vec(&data).unwrap()).unwrap();
        let (roll, warning) = Roll::open_with_warning(root).unwrap();
        assert_eq!(names(&roll), ["included.jpg"]);
        assert_eq!(roll.starred_count(), 0);
        assert!(warning.unwrap().contains("单个文件名"), "{invalid}");
    }
    for contents in [
        b"{broken".as_slice(),
        br#"["spektrafilm.roll", 1, ["included.jpg"]]"#,
        br#"{"kind":"other","version":1,"starred":[]}"#,
        br#"{"kind":"spektrafilm.roll","version":2,"starred":[]}"#,
        br#"{"kind":"spektrafilm.roll","version":1,"starred":[],"unknown":1}"#,
        &vec![b' '; MAX_ROLL_META_BYTES as usize + 1],
    ] {
        fs::write(&meta, contents).unwrap();
        let (roll, warning) = Roll::open_with_warning(root).unwrap();
        assert_eq!(names(&roll), ["included.jpg"]);
        assert!(warning.is_some());
    }
}

#[test]
fn detects_sidecars_by_stem_without_parsing() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    write_frames(root, &["IMG.1.dng", "IMG.2.png", "IMG.1.spektrafilm.json"]);
    fs::create_dir(root.join("IMG.2.spektrafilm.json")).unwrap();
    let roll = Roll::open(root).unwrap();
    assert_eq!(
        roll.frames
            .iter()
            .map(|frame| frame.has_sidecar)
            .collect::<Vec<_>>(),
        [true, false]
    );
}

#[cfg(unix)]
#[test]
fn scans_file_symlinks_and_atomically_replaces_metadata_symlink() {
    use std::os::unix::fs::symlink;

    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    write_frames(root, &["photo.jpg", "other.json"]);
    fs::create_dir(root.join("folder")).unwrap();
    write_frames(&root.join("folder"), &["nested.jpg"]);
    symlink("folder", root.join("directory.png")).unwrap();
    symlink("photo.jpg", root.join("alias.jpg")).unwrap();
    symlink("unavailable.jpg", root.join("broken.jpg")).unwrap();
    let meta = root.join(ROLL_META_FILE_NAME);
    symlink("other.json", &meta).unwrap();
    let (mut roll, warning) = Roll::open_with_warning(root).unwrap();
    assert_eq!(names(&roll), ["alias.jpg", "photo.jpg"]);
    assert!(warning.is_some());
    roll.set_star(0, true);
    roll.save_metadata().unwrap();
    assert!(meta.symlink_metadata().unwrap().is_file());
    assert_eq!(fs::read(root.join("other.json")).unwrap(), b"photo");
    assert_eq!(Roll::open(root).unwrap().starred_count(), 1);
}

#[test]
fn round_trips_metadata_for_two_thousand_starred_frames() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let mut roll = Roll::open(root).unwrap();
    for index in 0..2000 {
        let file_name = format!("2026-12-04-roll-test-exposure-frame-{index:04}.DNG");
        let path = root.join(&file_name);
        File::create(&path).unwrap();
        roll.frames.push(RollFrame {
            path,
            file_name,
            starred: true,
            has_sidecar: false,
        });
    }
    roll.save_metadata().unwrap();
    let meta = root.join(ROLL_META_FILE_NAME);
    assert!(meta.metadata().unwrap().len() > 64 * 1024);
    let (reopened, warning) = Roll::open_with_warning(root).unwrap();
    assert!(warning.is_none());
    assert_eq!(reopened.starred_count(), 2000);
}
