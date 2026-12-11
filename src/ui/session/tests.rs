use super::DarkroomSession;
use crate::{
    edit::{EditInput, EditParameters, EditPreset, EditRecord},
    engine::Settings,
    photo::{CropRect, InputColor, InputEncoding, Photo, RawWhiteBalance, Rotation},
    roll::{Roll, RollFilter, RollFrame, RollSort},
    ui::load::{LoadInput, LoadOutcome, LoadRequest, LoadedPhoto},
};
use std::{
    path::{Path, PathBuf},
    sync::{Arc, OnceLock},
    time::{Duration, Instant},
};

const RASTER: EditInput = EditInput::Raster(InputEncoding::Srgb);
const RAW: EditInput = EditInput::Raw(RawWhiteBalance::Camera);
const SWITCH: Duration = Duration::from_millis(120);
const WB: Duration = Duration::from_millis(100);

fn time(ms: u64) -> Duration {
    Duration::from_millis(ms)
}

fn scan(root: &str, frames: &[(&str, bool)]) -> Roll {
    let root = PathBuf::from(root);
    Roll {
        frames: frames
            .iter()
            .map(|(name, starred)| RollFrame {
                path: root.join(name),
                file_name: (*name).to_owned(),
                starred: *starred,
                has_sidecar: false,
            })
            .collect(),
        root,
        sort: RollSort::NameAsc,
        filter: RollFilter::All,
    }
}

fn receipt(
    request: &LoadRequest,
    input: EditInput,
    parameters: Option<EditParameters>,
) -> LoadOutcome {
    LoadOutcome::Photo(loaded(request, input, false), parameters)
}

fn loaded(request: &LoadRequest, input: EditInput, resized: bool) -> LoadedPhoto {
    // Photo has no in-memory constructor. Build tiny pixel fixtures once; all
    // requests and completions below are driven directly, not decoded from disk.
    static PHOTOS: OnceLock<[Arc<Photo>; 4]> = OnceLock::new();
    let photos = PHOTOS.get_or_init(|| {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("fixture.png");
        let make = |width, encoding, raw| {
            image::RgbImage::from_fn(width, 6, |x, _| image::Rgb([24 + x as u8 * 20; 3]))
                .save(&path)
                .unwrap();
            let mut photo = Photo::open(&path, encoding).unwrap();
            if raw {
                photo.input_color = InputColor::RawAces;
            }
            Arc::new(photo)
        };
        [
            make(8, InputEncoding::Srgb, false),
            make(8, InputEncoding::LinearSrgb, false),
            make(8, InputEncoding::Srgb, true),
            make(9, InputEncoding::LinearSrgb, false),
        ]
    });
    let index = match (input, resized) {
        (RASTER, false) => 0,
        (EditInput::Raster(InputEncoding::LinearSrgb), false) => 1,
        (EditInput::Raw(_), false) => 2,
        (EditInput::Raster(InputEncoding::LinearSrgb), true) => 3,
        _ => panic!("unsupported test fixture"),
    };
    LoadedPhoto {
        revision: request.revision,
        path: request.path.clone(),
        photo: photos[index].clone(),
        original_srgb: Arc::new(image::RgbaImage::new(1, 1)),
        input,
    }
}

fn accept(
    session: &mut DarkroomSession,
    request: &LoadRequest,
    input: EditInput,
    parameters: Option<EditParameters>,
    now: Instant,
) {
    let effects = session.finish_load(
        request.revision,
        Ok(receipt(request, input, parameters)),
        now,
    );
    assert!(effects.accepted_photo && effects.reconcile_preview && effects.changed);
}

fn open_roll(session: &mut DarkroomSession, now: Instant, input: EditInput) {
    let (effects, revision) = session.begin_roll_scan();
    assert!(effects.reconcile_preview && effects.changed);
    let roll = scan("roll", &[("a.png", false), ("b.png", false)]);
    let opened = session.finish_roll_scan(revision, Ok((roll, None)), now);
    assert!(opened.start_load && opened.reset_filmstrip);
    let first = session.take_ready_load(now).unwrap();
    assert_eq!(first.path, Path::new("roll/a.png"));
    accept(session, &first, input, None, now);
    assert!(!session.roll_frame_unsettled());
}

fn saved_parameters(request: &LoadRequest) -> EditParameters {
    let LoadInput::RollFrame {
        saved: Some(parameters),
        ..
    } = &request.input
    else {
        panic!("the outgoing frame should have saved parameters");
    };
    **parameters
}

fn switch(session: &mut DarkroomSession, index: usize, now: Instant) -> LoadRequest {
    let effects = session.select_roll_frame(index, now);
    assert!(effects.reveal_active_frame && effects.start_load && effects.clear_crop_editor);
    assert_eq!(session.next_load_delay(now), Some(SWITCH));
    assert!(session.take_ready_load(now + SWITCH - time(1)).is_none());
    session.take_ready_load(now + SWITCH).unwrap()
}

#[test]
fn deferred_switch_commits_input_then_saves_history_and_can_cancel_the_next_decode() {
    let now = Instant::now();
    for (before, after, cancel_switch) in [
        (RAW, EditInput::Raw(RawWhiteBalance::Daylight), false),
        (RASTER, EditInput::Raster(InputEncoding::LinearSrgb), false),
        (RAW, EditInput::Raw(RawWhiteBalance::Daylight), true),
        (RASTER, EditInput::Raster(InputEncoding::LinearSrgb), true),
    ] {
        let mut session = DarkroomSession::default();
        open_roll(&mut session, now, before);
        let a = Path::new("roll/a.png");
        let b = Path::new("roll/b.png");
        let document = session.photo_session();
        session.update_effect_seed(17);
        assert!(session.select_edit_input(after, now).start_load);
        assert!(
            session
                .select_roll_frame(1, now + time(20))
                .reveal_active_frame
        );
        assert!(session.roll_frame_unsettled());
        assert!(!session.can_undo());
        assert_eq!(session.photo().unwrap().path, a);
        let input_request = session.take_ready_load(now + WB).unwrap();
        assert_eq!(input_request.path, a);
        assert!(session.take_ready_load(now + WB).is_none());
        let finished = now + time(110);
        let effects = session.finish_load(
            input_request.revision,
            Ok(receipt(&input_request, after, None)),
            finished,
        );
        assert!(effects.accepted_photo && effects.start_load && effects.reconcile_preview);
        assert!(!effects.clear_crop_editor);
        assert_eq!(session.photo_session(), document);
        assert_eq!(session.next_load_delay(finished), Some(time(30)));
        assert!(session.take_ready_load(now + time(139)).is_none());
        let next = session.take_ready_load(now + time(140)).unwrap();
        assert_eq!(next.path, b);

        if cancel_switch {
            assert!(!session.select_roll_frame(0, now + time(141)).start_load);
            assert!(!session.load_pending());
            assert!(!session.roll_frame_unsettled());
            assert!(session.can_undo());
            let late = session.finish_load(
                next.revision,
                Ok(receipt(&next, RASTER, None)),
                now + time(150),
            );
            assert!(!late.accepted_photo && !late.reconcile_preview && !late.changed);
            assert_eq!(session.photo().unwrap().path, a);
            continue;
        }
        // Switch away without selecting A again first: only the deferred
        // completion could have saved A's edited input and undo history.
        accept(&mut session, &next, RASTER, None, now + time(150));
        let back = switch(&mut session, 0, now + time(300));
        let restored = saved_parameters(&back);
        assert_eq!(restored.input, after);
        assert_eq!(restored.effect_seed, 17);
        accept(&mut session, &back, after, Some(restored), now + time(420));
        assert!(session.undo(now + time(420)).start_load);
        assert_eq!(session.edit_parameters().unwrap().input, before);
        assert_eq!(session.edit_parameters().unwrap().effect_seed, 17);
    }
}

#[test]
fn a_superseded_wb_decode_cannot_commit_and_reverting_it_unblocks_the_frame_switch() {
    let now = Instant::now();
    let mut session = DarkroomSession::default();
    open_roll(&mut session, now, RAW);
    let daylight = EditInput::Raw(RawWhiteBalance::Daylight);
    let custom = RawWhiteBalance::Custom {
        kelvin: 4200,
        tint: -12,
    };
    session.select_edit_input(daylight, now);
    assert_eq!(session.next_load_delay(now), Some(WB));
    let obsolete = session.take_ready_load(now + WB).unwrap();
    session.select_edit_input(EditInput::Raw(custom), now + time(105));
    session.select_roll_frame(1, now + time(110));
    assert_eq!(session.raw_white_balance(), Some(custom));
    assert_eq!(session.next_load_delay(now + time(110)), Some(time(95)));
    let stale = session.finish_load(
        obsolete.revision,
        Ok(receipt(&obsolete, daylight, None)),
        now + time(112),
    );
    assert!(!stale.accepted_photo && stale.start_load);
    assert_eq!(session.photo().unwrap().input, RAW);
    assert!(session.select_edit_input(RAW, now + time(115)).start_load);
    assert_eq!(session.next_load_delay(now + time(115)), Some(time(115)));
    let next = session.take_ready_load(now + time(230)).unwrap();
    assert_eq!(next.path, Path::new("roll/b.png"));
}

#[test]
fn displayed_edit_overrides_a_stale_cached_snapshot_after_undo_to_baseline() {
    let now = Instant::now();
    let mut session = DarkroomSession::default();
    open_roll(&mut session, now, RASTER);
    let a = Path::new("roll/a.png");
    let baseline = session.edit_parameters().unwrap();
    let crop = CropRect {
        x: 1,
        y: 1,
        width: 4,
        height: 3,
    };
    let full_ev = session.effective_auto_exposure_ev();
    let invalid = CropRect { width: 9, ..crop };
    let rejected = session.commit_crop(Rotation::Cw90, Some(invalid));
    assert!(rejected.changed && !rejected.clear_crop_editor);
    assert_eq!(session.edit_parameters(), Some(baseline));
    assert!(
        session
            .commit_crop(Rotation::Cw90, Some(crop))
            .reset_framing
    );
    assert_ne!(session.effective_auto_exposure_ev(), full_ev);
    let edited = session.edit_parameters().unwrap();
    assert!(session.is_frame_edited(0));
    assert_eq!(session.per_frame_overrides().get(a), Some(&edited));

    let b = switch(&mut session, 1, now);
    accept(&mut session, &b, RASTER, None, now + SWITCH);
    assert!(!session.can_undo());
    assert!(session.is_frame_edited(0));
    assert_eq!(session.per_frame_overrides().get(a), Some(&edited));
    let back = switch(&mut session, 0, now + SWITCH);
    accept(
        &mut session,
        &back,
        RASTER,
        Some(saved_parameters(&back)),
        now + 2 * SWITCH,
    );
    assert_eq!(session.edit_parameters(), Some(edited));
    assert!(session.undo(now + 2 * SWITCH).clear_crop_editor);
    assert_eq!(session.edit_parameters(), Some(baseline));
    assert_eq!(session.effective_auto_exposure_ev(), full_ev);
    assert!(!session.is_frame_edited(0));
    assert!(session.per_frame_overrides().is_empty());
    assert!(session.can_redo());
    session.redo(now + 2 * SWITCH);
    assert!(session.is_frame_edited(0));
    assert_eq!(session.per_frame_overrides().get(a), Some(&edited));
}

#[test]
fn marking_sidecars_clears_both_cached_and_displayed_baselines() {
    let now = Instant::now();
    let mut session = DarkroomSession::default();
    open_roll(&mut session, now, RASTER);
    let a = Path::new("roll/a.png");
    let b = Path::new("roll/b.png");
    let next = switch(&mut session, 1, now);
    accept(&mut session, &next, RASTER, None, now + SWITCH);
    assert!(session.per_frame_overrides().is_empty());
    let revision = session.roll_revision();
    assert!(
        !session
            .mark_sidecar(revision, a, Path::new("elsewhere/a.spektrafilm.json"))
            .changed
    );
    for (index, path) in [a, b].into_iter().enumerate() {
        assert!(
            session
                .mark_sidecar(revision, path, &path.with_extension("spektrafilm.json"))
                .changed
        );
        assert!(session.is_frame_edited(index));
        assert!(session.per_frame_overrides().contains_key(path));
    }
    let back = switch(&mut session, 0, now + SWITCH);
    accept(
        &mut session,
        &back,
        RASTER,
        Some(saved_parameters(&back)),
        now + 2 * SWITCH,
    );
    assert!(session.is_frame_edited(0));
    assert_eq!(session.per_frame_overrides().len(), 2);
}

#[test]
fn resized_reload_is_rejected_without_invalidating_existing_crop_or_history() {
    let now = Instant::now();
    let mut session = DarkroomSession::default();
    open_roll(&mut session, now, RASTER);
    let crop = CropRect {
        x: 1,
        y: 1,
        width: 4,
        height: 3,
    };
    session.commit_crop(Rotation::Cw90, Some(crop));
    let before = session.edit_parameters().unwrap();
    let document = session.photo_session();
    let previous = session.photo().unwrap().revision;
    let selected = InputEncoding::LinearSrgb;
    assert!(session.select_encoding(selected, now).start_load);
    assert_eq!(session.selected_encoding(), selected);
    let request = session.take_ready_load(now).unwrap();
    let resized = LoadOutcome::Photo(loaded(&request, EditInput::Raster(selected), true), None);
    let effects = session.finish_load(request.revision, Ok(resized), now);
    assert!(!effects.accepted_photo && !effects.reset_framing && !effects.clear_crop_editor);
    assert_eq!(session.load_error(), Some("原片尺寸已改变，请重新打开照片"));
    assert_eq!(session.photo().unwrap().revision, previous);
    assert_eq!(session.photo_session(), document);
    assert_eq!(session.selected_encoding(), InputEncoding::Srgb);
    assert_eq!(session.edit_parameters(), Some(before));
    session.undo(now);
    assert_eq!((session.rotation(), session.crop()), (Rotation::None, None));
    assert!(!session.can_undo());
}

#[test]
fn failed_input_rolls_back_wb_or_encoding_but_keeps_settings_edits_during_decode() {
    let now = Instant::now();
    let custom = RawWhiteBalance::Custom {
        kelvin: 3900,
        tint: 15,
    };
    for (applied, desired) in [
        (RAW, EditInput::Raw(custom)),
        (RASTER, EditInput::Raster(InputEncoding::LinearSrgb)),
    ] {
        let mut session = DarkroomSession::default();
        open_roll(&mut session, now, applied);
        let baseline = session.edit_parameters().unwrap();
        session.select_edit_input(desired, now);
        let request = session.take_ready_load(now + WB).unwrap();
        session.begin_edit_gesture();
        for ev in [0.5, 1.0] {
            session.update_settings(Settings {
                camera_ev: ev,
                ..baseline.settings
            });
        }
        assert!(
            !session
                .finish_load(request.revision, Err("decode failed".into()), now + WB)
                .accepted_photo
        );
        assert_eq!(session.load_error(), Some("decode failed"));
        assert_eq!(session.edit_parameters().unwrap().input, applied);
        if applied == RAW {
            assert_eq!(session.raw_white_balance(), Some(RawWhiteBalance::Camera));
            assert_eq!(session.custom_white_balance(), (3900, 15));
        } else {
            assert_eq!(session.selected_encoding(), InputEncoding::Srgb);
        }
        session.commit_edit_gesture();
        assert_eq!(session.settings().camera_ev, 1.0);
        assert!(session.can_undo());
        assert!(!session.undo(now + WB).start_load);
        assert_eq!(session.edit_parameters(), Some(baseline));
        assert!(!session.can_undo());
        assert!(session.can_redo());
        session.redo(now + WB);
        assert_eq!(session.settings().camera_ev, 1.0);
        assert_eq!(session.edit_parameters().unwrap().input, applied);
    }
}

#[test]
fn opening_and_relocating_advance_document_identity_but_presets_edit_in_place() {
    let now = Instant::now();
    let mut session = DarkroomSession::default();
    assert!(session.open_file("first.png".into(), now).start_load);
    let first = session.take_ready_load(now).unwrap();
    accept(&mut session, &first, RASTER, None, now);
    let document = session.photo_session();
    session.update_effect_seed(23);
    session.commit_crop(Rotation::Cw90, None);
    let before = session.edit_parameters().unwrap();
    let (effects, ignored) = session.apply_preset(
        EditPreset {
            settings: Settings {
                camera_ev: 1.5,
                ..Settings::default()
            },
            raw_white_balance: Some(RawWhiteBalance::Daylight),
        },
        now,
    );
    assert!(effects.reconcile_preview && !effects.start_load && ignored);
    assert_eq!(session.photo_session(), document);
    let recipe = session.edit_parameters().unwrap();
    assert_eq!(
        recipe,
        EditParameters {
            settings: session.settings(),
            ..before
        }
    );
    assert_eq!(recipe.settings.camera_ev, 1.5);
    session.undo(now);
    assert_eq!(session.edit_parameters(), Some(before));

    session.open_file("obsolete.png".into(), now);
    let obsolete = session.take_ready_load(now).unwrap();
    session.open_file("edits.SPEKTRAFILM.JSON".into(), now);
    assert!(
        !session
            .finish_load(obsolete.revision, Ok(receipt(&obsolete, RASTER, None)), now)
            .accepted_photo
    );
    let record = session.take_ready_load(now).unwrap();
    assert!(matches!(record.input, LoadInput::EditRecord));
    session.finish_load(
        record.revision,
        Ok(LoadOutcome::MissingSource(EditRecord {
            source: "missing.png".into(),
            parameters: recipe,
        })),
        now,
    );
    assert!(session.can_relocate());
    assert_eq!(
        session.missing_edit().unwrap().source,
        Path::new("missing.png")
    );
    assert_eq!(session.photo_session(), document);
    assert!(session.relocate("moved.png".into(), now).start_load);
    let relocated = session.take_ready_load(now).unwrap();
    assert!(
        matches!(&relocated.input, LoadInput::RelocatedSource(parameters) if **parameters == recipe)
    );
    accept(&mut session, &relocated, RASTER, Some(recipe), now);
    assert_eq!(session.photo_session(), document + 1);
    assert_eq!(session.edit_parameters(), Some(recipe));
    assert!(!session.can_relocate() && !session.can_undo());
    assert!(session.missing_edit().is_none());
    session.open_file("next.png".into(), now);
    let next = session.take_ready_load(now).unwrap();
    accept(&mut session, &next, RASTER, None, now);
    assert_eq!(session.photo_session(), document + 2);
    assert_eq!(
        (session.rotation(), session.effect_seed()),
        (Rotation::None, 0)
    );
}

#[test]
fn filtering_reveals_the_first_starred_frame_and_sorting_keeps_that_frame_selected() {
    let now = Instant::now();
    let mut session = DarkroomSession::default();
    let (_, revision) = session.begin_roll_scan();
    session.finish_roll_scan(
        revision,
        Ok((
            scan(
                "roll",
                &[("a.png", false), ("b.png", true), ("c.png", false)],
            ),
            Some("metadata unreadable".into()),
        )),
        now,
    );
    let first = session.take_ready_load(now).unwrap();
    accept(&mut session, &first, RASTER, None, now);
    assert!(session.can_navigate_roll());
    assert!(session.toggle_star(2).star_update);
    assert!(session.roll().unwrap().roll.frames[2].starred);
    assert!(!session.finish_star_update(revision + 1, Ok(())).changed);
    assert_eq!(
        session.roll().unwrap().warning.as_deref(),
        Some("metadata unreadable")
    );
    assert!(session.finish_star_update(revision, Ok(())).changed);
    assert!(session.roll().unwrap().warning.is_none());
    let filter = session.filter_roll(RollFilter::Starred, now);
    assert!(filter.start_load && filter.reveal_active_frame && filter.reset_roll_scroll);
    let second = session.take_ready_load(now + SWITCH).unwrap();
    assert_eq!(second.path, Path::new("roll/b.png"));
    accept(&mut session, &second, RASTER, None, now + SWITCH);
    session.step_roll(true, now + SWITCH);
    let third = session.take_ready_load(now + 2 * SWITCH).unwrap();
    accept(&mut session, &third, RASTER, None, now + 2 * SWITCH);
    assert_eq!(session.roll().unwrap().active_index, Some(2));
    let sorted = session.sort_roll();
    assert!(sorted.reveal_active_frame && !sorted.start_load);
    let roll = session.roll().unwrap();
    assert_eq!(roll.roll.sort, RollSort::NameDesc);
    assert_eq!(roll.active_index, Some(0));
    assert_eq!(roll.active_frame().unwrap().path, third.path);
    assert!(!session.roll_frame_unsettled());
}

#[test]
fn closing_and_replacing_a_roll_preserve_or_clear_the_workspace_and_reject_late_work() {
    let now = Instant::now();
    let mut session = DarkroomSession::default();
    open_roll(&mut session, now, RASTER);
    session.update_effect_seed(17);
    let old_roll = session.roll_revision();
    let old_doc = session.photo_session();
    let stale_frame = switch(&mut session, 1, now);
    let closed = session.close_roll();
    assert!(closed.reset_filmstrip && closed.reconcile_preview && !closed.reset_framing);
    assert!(!session.can_navigate_roll() && !session.load_pending() && session.can_undo());
    // Closing the roll keeps the displayed photo and its edits open as a standalone document.
    assert_eq!(
        session.photo().map(|loaded| loaded.path.as_path()),
        Some(Path::new("roll/a.png"))
    );
    assert_eq!(session.effect_seed(), 17);
    assert_eq!(session.photo_session(), old_doc);
    assert!(
        !session
            .finish_load(
                stale_frame.revision,
                Ok(receipt(&stale_frame, RASTER, None)),
                now + SWITCH,
            )
            .accepted_photo
    );
    assert!(!session.finish_star_update(old_roll, Ok(())).changed);

    open_roll(&mut session, now, RASTER);
    let obsolete = switch(&mut session, 1, now);
    let (replaced, scan_one) = session.begin_roll_scan();
    assert!(replaced.reset_filmstrip && replaced.reconcile_preview && !replaced.reset_framing);
    // Keeping the displayed photo during scan protects it if the new directory fails to open.
    assert!(session.photo().is_some() && session.roll_frame_unsettled());
    let (_, scan_two) = session.begin_roll_scan();
    assert!(
        !session
            .finish_roll_scan(
                scan_one,
                Ok((scan("obsolete", &[("old.png", false)]), None)),
                now + SWITCH
            )
            .changed
    );
    assert!(
        !session
            .finish_load(
                obsolete.revision,
                Err("obsolete frame".into()),
                now + SWITCH
            )
            .changed
    );
    let opened = session.finish_roll_scan(
        scan_two,
        Ok((scan("new", &[("new.png", false)]), None)),
        now + SWITCH,
    );
    assert!(opened.start_load && opened.reset_framing && opened.clear_crop_editor);
    assert!(session.photo().is_none());
    let next = session.take_ready_load(now + SWITCH).unwrap();
    assert_eq!(next.path, Path::new("new/new.png"));
    accept(&mut session, &next, RASTER, None, now + SWITCH);
    assert!(session.load_error().is_none());
    assert!(!session.roll_frame_unsettled());
    assert!(session.per_frame_overrides().is_empty());
}

#[test]
fn custom_white_balance_is_remembered_before_debounce_and_sidecar_badge_stays_consistent() {
    let now = Instant::now();
    let mut session = DarkroomSession::default();
    let (_, scan_rev) = session.begin_roll_scan();
    let mut roll = scan("roll", &[("raw.dng", false), ("other.dng", false)]);
    roll.frames[0].has_sidecar = true;
    session.finish_roll_scan(scan_rev, Ok((roll, None)), now);
    let first = session.take_ready_load(now).unwrap();
    // Simulate a broken/unreadable sidecar: has_sidecar is true, but decode fell back to None.
    accept(&mut session, &first, RAW, None, now);
    assert!(session.is_frame_edited(0));
    assert!(session.per_frame_overrides().is_empty());

    // Selecting Custom WB and switching away within the 100ms debounce still remembers it.
    session.select_edit_input(
        EditInput::Raw(RawWhiteBalance::Custom {
            kelvin: 6200,
            tint: 10,
        }),
        now,
    );
    session.select_edit_input(EditInput::Raw(RawWhiteBalance::Daylight), now);
    assert_eq!(session.custom_white_balance(), (6200, 10));
}
