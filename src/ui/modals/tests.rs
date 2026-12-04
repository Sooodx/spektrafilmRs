use super::*;
use crate::{
    batch::{ActiveBatchItemSnapshot, BatchFailure, BatchReport},
    contact_sheet::{ContactSheetFailure, ContactSheetReport},
    engine::Settings,
    roll::{RollFilter, RollSort},
};

fn sample_roll() -> Roll {
    let make_frame = |name: &str, starred| RollFrame {
        path: PathBuf::from(name),
        file_name: name.into(),
        starred,
        has_sidecar: false,
    };
    Roll {
        root: PathBuf::from("roll"),
        frames: vec![
            make_frame("first.png", true),
            make_frame("second.png", false),
            make_frame("third.png", true),
        ],
        sort: RollSort::NameAsc,
        filter: RollFilter::All,
    }
}

#[test]
fn scopes_keep_sort_order_and_original_frame_numbers() {
    let mut roll = sample_roll();
    assert_eq!(RollScope::Filtered.indices(&roll), [0, 1, 2]);
    roll.filter = RollFilter::Starred;
    assert_eq!(RollScope::Filtered.count(&roll), 2);
    assert_eq!(RollScope::Filtered.indices(&roll), [0, 2]);
    assert_eq!(RollScope::Starred.indices(&roll), [0, 2]);
    assert_eq!(RollScope::All.count(&roll), 3);
    let frames = RollScope::Starred.frames(&roll);
    assert_eq!(
        frames.iter().map(|(number, _)| *number).collect::<Vec<_>>(),
        [1, 3]
    );
    assert_eq!(frames[1].1.path, Path::new("third.png"));
    roll.set_sort(RollSort::NameDesc);
    assert_eq!(
        RollScope::Starred.frames(&roll)[0].1.path,
        Path::new("third.png")
    );
}

#[test]
fn preset_suffix_keeps_unicode_and_cleans_unsafe_characters() {
    assert_eq!(
        preset_suffix(Path::new("暖色.SPEKTRAFILM-PRESET.JSON")),
        "-暖色"
    );
    assert_eq!(
        preset_suffix(Path::new("...spektrafilm-preset.json")),
        "-预设"
    );
    #[cfg(unix)]
    assert_eq!(
        preset_suffix(Path::new("暖:色\\夜\t景.spektrafilm-preset.json")),
        "-暖-色-夜-景"
    );
}

#[test]
fn contact_sheet_suggestion_is_a_filename_even_for_a_root_directory() {
    for (directory, expected_stem) in [("rolls/夜景", "夜景-接触印相"), ("/", "接触印相")]
    {
        let suggestion = contact_sheet_filename(Path::new(directory), ContactSheetFormat::Tiff16);
        assert_eq!(suggestion, format!("{expected_stem}.tiff"));
    }
}

#[test]
fn batch_confirm_requires_a_source_recipe_and_output_directory() {
    let mut state = BatchExportDialogState::default();
    assert!(state.validate(0, false).is_err());
    assert_eq!(state.validate(3, true), Err("请先选择一个预设"));
    state.options.preset = Some(LoadedPreset {
        path: PathBuf::from("print.spektrafilm-preset.json"),
        preset: EditPreset {
            settings: Settings::default(),
            raw_white_balance: None,
        },
    });
    assert_eq!(state.validate(3, true), Err("请选择输出目录"));
    state.output_dir = Some(PathBuf::from("output"));
    assert_eq!(state.validate(3, false), Ok(()));
    state.options.recipe = RecipeChoice::PerFrame;
    assert!(state.validate(3, false).is_err());
    assert_eq!(state.validate(3, true), Ok(()));
    state.options.pending = true;
    assert!(state.validate(3, true).is_err());
    state.options.pending = false;
    state.suffix = BatchSuffixPreset::PresetName;
    assert_eq!(state.suffix().as_deref(), Some("-print"));
    state.options.preset = None;
    assert!(state.validate(3, true).is_err());
}

#[test]
fn contact_confirm_checks_preset_selection() {
    let mut state = ContactSheetDialogState::default();
    assert!(state.overwrite);
    assert!(state.options.ready());
    state.options.recipe = RecipeChoice::PresetFile;
    assert!(!state.options.ready());
    state.options.preset = Some(LoadedPreset {
        path: "print.spektrafilm-preset.json".into(),
        preset: EditPreset {
            settings: Settings::default(),
            raw_white_balance: None,
        },
    });
    assert!(state.options.ready());
    state.options.pending = true;
    assert!(!state.options.ready());
}

#[test]
fn job_status_formats_live_progress_and_cancellation() {
    let mut contact = ContactSheetProgressSnapshot {
        total_frames: 36,
        completed_frames: 36,
        total_pages: 3,
        written_pages: 2,
        cancelled: false,
        phase: ContactSheetPhase::Writing,
        page: Some(3),
        label: None,
        page_write_per_mille: Some(756),
    };
    assert_eq!(contact_status(&contact), "接触印相写入第 3/3 页 · 75.6%");
    contact.cancelled = true;
    assert_eq!(contact_status(&contact), "正在取消接触印相…");

    let mut batch = BatchProgressSnapshot {
        total: 7,
        completed: 4,
        succeeded: 2,
        skipped: 1,
        failed: 1,
        cancelled: false,
        active: Some(ActiveBatchItemSnapshot {
            index: 4,
            file_name: "frame.dng".into(),
            height: 2000,
            progress_per_mille: 218,
        }),
    };
    assert_eq!(
        batch_status(&batch),
        "批量导出 [5/7] frame.dng · 21.8%（成功 2 · 跳过 1 · 失败 1）"
    );
    batch.cancelled = true;
    assert_eq!(batch_status(&batch), "正在取消批量导出…");
}

#[test]
fn reports_offer_details_for_partial_failures() {
    let report = ExportState::CompleteBatch(BatchReport {
        succeeded: 1,
        skipped: 2,
        failed: vec![BatchFailure {
            source: "failed.png".into(),
            error: "读取失败".into(),
        }],
        cancelled: false,
    })
    .status()
    .unwrap();
    assert_eq!(report.text, "批量导出完成 · 成功 1，跳过 2，失败 1");
    assert!(report.has_details);
    assert!(!report.can_cancel);

    let report = ExportState::CompleteContactSheet(ContactSheetReport {
        output_paths: vec!["output.jpeg".into()],
        failed_frames: vec![ContactSheetFailure {
            source: "failed.png".into(),
            error: "读取失败".into(),
        }],
        ..ContactSheetReport::default()
    })
    .status()
    .unwrap();
    assert_eq!(
        report.text,
        "已生成接触印相 · 共 1 页 · 失败 1 张（output.jpeg）"
    );
    assert!(report.has_details);
    assert!(!report.can_cancel);
}
