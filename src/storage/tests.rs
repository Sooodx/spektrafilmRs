use super::*;
use serde_json::json;
#[cfg(unix)]
use std::os::unix::fs::symlink;
use tempfile::tempdir;

fn target(path: &Path) -> WriteTarget {
    WriteTarget::resolve(path).unwrap()
}

fn options(replace_existing: bool) -> CommitOptions {
    CommitOptions {
        replace_existing,
        durability: Durability::Standard,
    }
}

fn write(file: &mut File, _: &Path) -> io::Result<()> {
    file.write_all(b"new")
}

#[test]
fn resolves_only_the_parent_and_requires_an_exact_file_name() {
    let relative = target(Path::new("./output.tiff"));
    assert_eq!(relative.directory(), Path::new(".").canonicalize().unwrap());
    assert_eq!(relative.file_name(), "output.tiff");
    let dir = tempdir().unwrap();
    assert!(matches!(
        WriteTarget::resolve(&dir.path().join("missing/file")),
        Err(TargetError::Io(_))
    ));
    for name in ["file/", "file/.", "..", ".", ""] {
        assert!(matches!(
            WriteTarget::resolve(Path::new(name)),
            Err(TargetError::FileName)
        ));
    }
    for name in ["sub/file", "../file", "/file", "file/.", "file/"] {
        assert!(WriteTarget::in_directory(dir.path(), OsStr::new(name)).is_err());
    }
}

#[cfg(unix)]
#[test]
fn pins_parent_alias_and_replaces_unrelated_symlink_itself() {
    let dir = tempdir().unwrap();
    let real = ensure_output_directory(&dir.path().join("real")).unwrap();
    let alias = dir.path().join("alias");
    symlink(&real, &alias).unwrap();
    let other = real.join("other");
    fs::write(&other, b"original").unwrap();
    symlink(&other, real.join("out")).unwrap();
    let out = target(&alias.join("out"));
    assert_eq!(out.path(), real.join("out"));
    fs::remove_file(&alias).unwrap();
    fs::create_dir(&alias).unwrap();
    commit_file(
        &out,
        options(true),
        |file, directory| {
            assert_eq!(directory, real);
            write(file, directory)
        },
        || {
            protect_source(&real.join("source"), &out)
                .map_err(|_| io::Error::other("unexpected conflict"))
        },
    )
    .unwrap();
    assert_eq!(fs::read(other).unwrap(), b"original");
    assert_eq!(fs::read(out.path()).unwrap(), b"new");
    assert!(!out.path().is_symlink());
    assert!(!alias.join("out").exists());
}

#[test]
fn live_protection_rechecks_missing_and_replaced_sources_at_commit() {
    let dir = tempdir().unwrap();
    let source = dir.path().join("source");
    let out = target(&dir.path().join("out"));
    assert!(matches!(
        protect_source(&source, &target(&source)),
        Err(ProtectionError::Conflict)
    ));
    fs::write(out.path(), b"original").unwrap();
    for exists in [false, true] {
        if exists {
            fs::write(&source, b"previous").unwrap();
        }
        protect_source(&source, &out).unwrap();
        let result = commit_file(
            &out,
            options(true),
            |file, _| {
                file.write_all(b"new")?;
                if exists {
                    fs::remove_file(&source)?;
                }
                fs::hard_link(out.path(), &source)?;
                Ok(())
            },
            || protect_source(&source, &out),
        );
        assert!(matches!(
            result,
            Err(CommitError::Callback(ProtectionError::Conflict))
        ));
        assert_eq!(fs::read(&source).unwrap(), b"original");
        assert_eq!(fs::read(out.path()).unwrap(), b"original");
        fs::remove_file(&source).unwrap();
    }
}

#[cfg(unix)]
#[test]
fn protects_source_links_and_missing_entries_through_parent_aliases() {
    let dir = tempdir().unwrap();
    let alias = dir.path().join("alias");
    symlink(dir.path(), &alias).unwrap();
    let source = alias.join("source");
    let entry = target(&dir.path().join("source"));
    let link = target(&dir.path().join("link"));
    symlink(&source, link.path()).unwrap();
    protect_source(&source, &link).unwrap();
    for present in [false, true] {
        if present {
            fs::write(&source, b"photo").unwrap();
        }
        let protected = ProtectedSources::new([source.as_path()]).unwrap();
        assert!(matches!(
            protected.check(&entry),
            Err(ProtectionError::Conflict)
        ));
        assert!(matches!(
            protect_source(&source, &entry),
            Err(ProtectionError::Conflict)
        ));
        assert_eq!(protected.check(&link).is_err(), present);
        assert_eq!(protect_source(&source, &link).is_err(), present);
    }
    fs::remove_file(&source).unwrap();
    assert!(matches!(
        protect_source(link.path(), &link),
        Err(ProtectionError::Conflict)
    ));
}

#[cfg(unix)]
#[test]
fn metadata_errors_are_distinct_from_conflicts_and_do_not_release_claims() {
    let dir = tempdir().unwrap();
    let out = target(&dir.path().join("loop"));
    symlink(out.path(), out.path()).unwrap();
    let source = dir.path().join("missing");
    assert!(matches!(
        protect_source(&source, &out),
        Err(ProtectionError::Io(_))
    ));
    assert!(matches!(
        ProtectedSources::new([out.path()]),
        Err(ProtectionError::Io(_))
    ));
    let protected = ProtectedSources::new([source.as_path()]).unwrap();
    assert!(matches!(protected.check(&out), Err(ProtectionError::Io(_))));
    let mut claims = OutputClaims::default();
    assert!(matches!(claims.claim(&out), Err(ProtectionError::Io(_))));
    assert!(matches!(
        claims.remember_existing(&out),
        Err(ProtectionError::Io(_))
    ));
    fs::remove_file(out.path()).unwrap();
    assert!(matches!(claims.claim(&out), Err(ProtectionError::Conflict)));
}

#[test]
fn protects_batch_inputs_by_entry_and_identity() {
    let dir = tempdir().unwrap();
    let source = dir.path().join("source");
    fs::write(&source, b"photo").unwrap();
    let protected = ProtectedSources::new([source.as_path()]).unwrap();
    let alias = target(&dir.path().join("hardlink"));
    fs::hard_link(&source, alias.path()).unwrap();
    assert!(matches!(
        protected.check(&alias),
        Err(ProtectionError::Conflict)
    ));
    fs::remove_file(&source).unwrap();
    assert!(matches!(
        protected.check(&target(&source)),
        Err(ProtectionError::Conflict)
    ));
    #[cfg(unix)]
    assert!(matches!(
        protected.check(&alias),
        Err(ProtectionError::Conflict)
    ));
}

#[test]
fn remembers_skipped_and_committed_outputs_and_rechecks_preclaimed_pages() {
    let dir = tempdir().unwrap();
    let mut claims = OutputClaims::default();
    let skipped = target(&dir.path().join("skip"));
    fs::write(skipped.path(), b"existing").unwrap();
    claims.claim(&skipped).unwrap();
    claims.remember_existing(&skipped).unwrap();
    let alias = target(&dir.path().join("alias"));
    fs::hard_link(skipped.path(), alias.path()).unwrap();
    assert!(matches!(
        claims.claim(&alias),
        Err(ProtectionError::Conflict)
    ));
    fs::remove_file(alias.path()).unwrap();
    assert!(matches!(
        claims.claim(&alias),
        Err(ProtectionError::Conflict)
    ));

    let first = target(&dir.path().join("page1"));
    let second = target(&dir.path().join("page2"));
    claims.claim(&first).unwrap();
    claims.claim(&second).unwrap();
    assert!(matches!(
        claims.claim(&second),
        Err(ProtectionError::Conflict)
    ));
    commit_file(&first, options(false), write, || Ok(())).unwrap();
    claims.remember_existing(&first).unwrap();
    fs::hard_link(first.path(), second.path()).unwrap();
    assert!(matches!(
        claims.check_existing_identity(&second),
        Err(ProtectionError::Conflict)
    ));
}

#[test]
fn only_final_noclobber_conflicts_count_as_destination_exists() {
    let dir = tempdir().unwrap();
    let out = target(&dir.path().join("result"));
    let result = commit_file(&out, options(false), write, || {
        fs::write(out.path(), b"racer")
    });
    assert!(matches!(result, Err(CommitError::DestinationExists(_))));
    assert!(matches!(
        commit_file(&out, options(false), write, || Ok(())),
        Err(CommitError::DestinationExists(_))
    ));
    assert_eq!(fs::read(out.path()).unwrap(), b"racer");
    commit_file(&out, options(true), write, || Ok(())).unwrap();
    assert_eq!(fs::read(out.path()).unwrap(), b"new");
    assert_eq!(dir.path().read_dir().unwrap().count(), 1);
    fs::remove_file(out.path()).unwrap();
    fs::create_dir(out.path()).unwrap();
    assert!(matches!(
        commit_file(&out, options(true), write, || Ok(())),
        Err(CommitError::Io(_))
    ));
    assert_eq!(dir.path().read_dir().unwrap().count(), 1);
}

#[test]
fn callback_failures_keep_original_and_clean_temporary_files() {
    let dir = tempdir().unwrap();
    let out = target(&dir.path().join("result"));
    fs::write(out.path(), b"old").unwrap();
    for fail_write in [true, false] {
        let result = commit_file(
            &out,
            options(false),
            |file, directory| {
                write(file, directory)?;
                if fail_write {
                    return Err(io::Error::from(io::ErrorKind::AlreadyExists));
                }
                Ok(())
            },
            || {
                assert!(!fail_write);
                Err(io::Error::from(io::ErrorKind::AlreadyExists))
            },
        );
        assert!(
            matches!(result,Err(CommitError::Callback(error)) if error.kind()==io::ErrorKind::AlreadyExists)
        );
        assert_eq!(fs::read(out.path()).unwrap(), b"old");
        assert_eq!(dir.path().read_dir().unwrap().count(), 1);
    }
}

#[test]
fn json_read_enforces_object_and_inclusive_byte_limit() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("object");
    let options = ReadOptions {
        max_bytes: 5,
        symlinks: SymlinkPolicy::Reject,
    };
    assert!(matches!(
        read_json_object(&path, options),
        Err(ReadError::NotFound(_))
    ));
    assert!(matches!(
        read_json_object(dir.path(), options),
        Err(ReadError::NotFile)
    ));
    for invalid in ["", "   ", " []", "null", "\u{a0}{}"] {
        fs::write(&path, invalid).unwrap();
        assert!(matches!(
            read_json_object(&path, options),
            Err(ReadError::NotObject)
        ));
    }
    fs::write(&path, b" \t{}\n").unwrap();
    assert_eq!(read_json_object(&path, options).unwrap(), b" \t{}\n");
    fs::write(&path, b"  \t{}\n").unwrap();
    assert!(matches!(
        read_json_object(&path, options),
        Err(ReadError::TooLarge)
    ));
}

#[cfg(unix)]
#[test]
fn json_symlink_policy_applies_before_open() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("object");
    let link = dir.path().join("link");
    symlink(&path, &link).unwrap();
    let reject = ReadOptions {
        max_bytes: 2,
        symlinks: SymlinkPolicy::Reject,
    };
    assert!(matches!(
        read_json_object(&link, reject),
        Err(ReadError::NotFile)
    ));
    fs::write(path, b"{}").unwrap();
    assert!(matches!(
        read_json_object(&link, reject),
        Err(ReadError::NotFile)
    ));
    assert_eq!(
        read_json_object(
            &link,
            ReadOptions {
                symlinks: SymlinkPolicy::Follow,
                ..reject
            }
        )
        .unwrap(),
        b"{}"
    );
}

#[test]
fn json_writes_count_newline_in_both_formats_and_honor_commit_guard() {
    let dir = tempdir().unwrap();
    let out = target(&dir.path().join("object"));
    let value = json!({"x":1});
    for (formatting, expected) in [
        (JsonFormatting::Compact, "{\"x\":1}\n"),
        (JsonFormatting::Pretty, "{\n  \"x\": 1\n}\n"),
    ] {
        let options = WriteOptions {
            formatting,
            max_bytes: expected.len() as u64,
            replace_existing: true,
        };
        write_json_object(&out, &value, options, || Ok(())).unwrap();
        assert_eq!(fs::read_to_string(out.path()).unwrap(), expected);
        let replacement = json!({"x":2});
        assert!(matches!(
            write_json_object(
                &out,
                &replacement,
                WriteOptions {
                    max_bytes: options.max_bytes - 1,
                    ..options
                },
                || panic!()
            ),
            Err(WriteError::TooLarge)
        ));
        assert_eq!(fs::read_to_string(out.path()).unwrap(), expected);
        assert!(matches!(
            write_json_object(
                &out,
                &replacement,
                WriteOptions {
                    replace_existing: false,
                    ..options
                },
                || Ok(())
            ),
            Err(WriteError::DestinationExists)
        ));
        assert_eq!(fs::read_to_string(out.path()).unwrap(), expected);
        assert!(matches!(
            write_json_object(&out, &json!({}), options, || protect_source(
                out.path(),
                &out
            )),
            Err(WriteError::Protection(ProtectionError::Conflict))
        ));
        assert_eq!(fs::read_to_string(out.path()).unwrap(), expected);
        assert_eq!(dir.path().read_dir().unwrap().count(), 1);
    }
}

#[test]
fn growth_and_disappearance_after_metadata_check_are_read_errors() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("object");
    fs::write(&path, b"{}").unwrap();
    let limit = path.symlink_metadata().unwrap().len();
    fs::write(&path, b"{}  ").unwrap();
    assert!(matches!(
        read_checked_object(&path, limit),
        Err(ReadError::TooLarge)
    ));
    fs::remove_file(&path).unwrap();
    assert!(
        matches!(read_checked_object(&path,limit),Err(ReadError::Io(error)) if error.kind()==io::ErrorKind::NotFound)
    );
}
