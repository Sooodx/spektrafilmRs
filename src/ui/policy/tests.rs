use super::*;
use crate::{
    engine::{
        DiffusionFilterFamily, PreflashSettings, PrintCurveMorphSettings, ScannerSettings,
        SpatialSettings,
    },
    photo::MeteringMethod,
};

fn film_index_of(kind: FilmKind) -> usize {
    FILM_INFOS
        .iter()
        .position(|film| film.kind == kind)
        .expect("catalog should contain film of requested kind")
}

#[test]
fn scanner_bw_applicable_covers_all_output_path_and_film_kind_combinations() {
    assert!(scanner_bw_applicable(OutputPath::Print, FilmKind::Negative));
    assert!(scanner_bw_applicable(OutputPath::Print, FilmKind::Positive));
    assert!(scanner_bw_applicable(
        OutputPath::DirectScan,
        FilmKind::Positive
    ));
    assert!(!scanner_bw_applicable(
        OutputPath::DirectScan,
        FilmKind::Negative
    ));
}

#[test]
fn reset_settings_resets_print_advanced_in_print_mode_and_preserves_it_in_direct_scan() {
    let custom_preflash = PreflashSettings {
        exposure: 0.045,
        yellow: 12.0,
        magenta: -8.0,
    };
    let custom_morph = PrintCurveMorphSettings {
        gamma_factor: 1.25,
        gamma_factor_fast: 1.1,
        gamma_factor_slow: 0.9,
        gamma_factor_red: 1.04,
        gamma_factor_green: 0.96,
        gamma_factor_blue: 1.08,
        developer_exhaustion: 0.2,
    };
    let custom_camera_diffusion = crate::engine::DiffusionFilterSettings {
        enabled: true,
        family: DiffusionFilterFamily::ProMist,
        strength: 0.5,
        spatial_scale: 1.4,
        halo_warmth: 0.25,
    };
    let custom_enlarger_diffusion = crate::engine::DiffusionFilterSettings {
        enabled: true,
        family: DiffusionFilterFamily::CineBloom,
        strength: 0.75,
        spatial_scale: 1.2,
        halo_warmth: -0.3,
    };
    let custom_spatial = SpatialSettings {
        camera_diffusion: custom_camera_diffusion,
        halation_enabled: true,
        enlarger_diffusion: custom_enlarger_diffusion,
        print_glare_enabled: true,
        print_glare_percent: 0.12,
        print_glare_roughness: 1.1,
        ..SpatialSettings::default()
    };
    let custom_scanner = ScannerSettings {
        white_correction: true,
        black_correction: true,
        white_level: 0.92,
        black_level: 0.05,
        unsharp_enabled: true,
        unsharp_sigma: 1.4,
        unsharp_amount: 1.1,
    };

    let print_edited = Settings {
        film: 2,
        paper: 3,
        output_path: OutputPath::Print,
        auto_exposure: crate::engine::AutoExposureSettings {
            enabled: false,
            method: MeteringMethod::HighlightWeighted,
        },
        camera_ev: 1.5,
        print_ev: -0.75,
        print_exposure_compensation: false,
        yellow: 10.0,
        magenta: -5.0,
        preflash: custom_preflash,
        print_curve_morph: custom_morph,
        spatial: custom_spatial,
        scanner: custom_scanner,
    };
    assert_eq!(FILM_INFOS[print_edited.film].kind, FilmKind::Negative);
    let print_reset = reset_settings_for_path(print_edited);
    assert_eq!(print_reset.film, 2);
    assert_eq!(print_reset.paper, 3);
    assert_eq!(print_reset.output_path, OutputPath::Print);
    assert_eq!(
        print_reset.auto_exposure,
        crate::engine::AutoExposureSettings::default()
    );
    assert_eq!(print_reset.camera_ev, 0.0);
    assert_eq!(print_reset.print_ev, 0.0);
    assert!(print_reset.print_exposure_compensation);
    assert_eq!(print_reset.yellow, 0.0);
    assert_eq!(print_reset.magenta, 0.0);
    assert_eq!(print_reset.preflash, PreflashSettings::default());
    assert_eq!(
        print_reset.print_curve_morph,
        PrintCurveMorphSettings::default()
    );
    assert_eq!(print_reset.spatial, SpatialSettings::default());
    assert_eq!(print_reset.scanner, ScannerSettings::default());

    // Negative DirectScan preserves inactive print and B/W scanner fields, while resetting USM.
    let scan_edited = Settings {
        output_path: OutputPath::DirectScan,
        ..print_edited
    };
    let scan_reset = reset_settings_for_path(scan_edited);
    assert_eq!(scan_reset.output_path, OutputPath::DirectScan);
    assert_eq!(scan_reset.camera_ev, 0.0);
    assert_eq!(scan_reset.print_ev, -0.75);
    assert!(!scan_reset.print_exposure_compensation);
    assert_eq!(scan_reset.yellow, 10.0);
    assert_eq!(scan_reset.magenta, -5.0);
    assert_eq!(scan_reset.preflash, custom_preflash);
    assert_eq!(scan_reset.print_curve_morph, custom_morph);
    let expected_direct_scan_spatial = SpatialSettings {
        enlarger_diffusion: custom_enlarger_diffusion,
        print_glare_enabled: true,
        print_glare_percent: 0.12,
        print_glare_roughness: 1.1,
        ..SpatialSettings::default()
    };
    assert_eq!(scan_reset.spatial, expected_direct_scan_spatial);
    assert_eq!(
        scan_reset.scanner,
        ScannerSettings {
            white_correction: true,
            black_correction: true,
            white_level: 0.92,
            black_level: 0.05,
            ..ScannerSettings::default()
        }
    );

    // Positive DirectScan resets all scanner fields (both B/W and USM) while preserving print fields.
    let positive_film = FILM_INFOS
        .iter()
        .position(|film| film.kind == FilmKind::Positive)
        .unwrap();
    let positive_scan_edited = Settings {
        film: positive_film,
        output_path: OutputPath::DirectScan,
        ..print_edited
    };
    let positive_scan_reset = reset_settings_for_path(positive_scan_edited);
    assert_eq!(positive_scan_reset.film, positive_film);
    assert_eq!(positive_scan_reset.output_path, OutputPath::DirectScan);
    assert_eq!(positive_scan_reset.camera_ev, 0.0);
    assert_eq!(positive_scan_reset.print_ev, -0.75);
    assert_eq!(positive_scan_reset.preflash, custom_preflash);
    assert_eq!(positive_scan_reset.print_curve_morph, custom_morph);
    assert_eq!(positive_scan_reset.spatial, expected_direct_scan_spatial);
    assert_eq!(positive_scan_reset.scanner, ScannerSettings::default());
}

const PATHS: [OutputPath; 2] = [OutputPath::Print, OutputPath::DirectScan];
const FLAGS: [bool; 2] = [false, true];

fn releases(old: Settings, next: Settings, keep: bool) -> bool {
    InspectorPolicy::releases_control_focus(old, next, keep)
}

#[test]
fn print_advanced_focus_transition_detects_direct_scan_and_preflash_deactivation() {
    let print = |exposure, output_path| Settings {
        output_path,
        preflash: PreflashSettings {
            exposure,
            ..Default::default()
        },
        ..Default::default()
    };
    for path in PATHS {
        for next_path in PATHS {
            for (from, to) in [(0., 0.), (0., 0.02), (0.02, 0.), (0.02, 0.02), (0.02, 0.05)] {
                for keep in FLAGS {
                    let old = print(from, path);
                    let next = print(to, next_path);
                    assert_eq!(
                        InspectorPolicy::for_settings(old).preflash_filters_enabled,
                        path == OutputPath::Print && from > 0.
                    );
                    assert_eq!(
                        releases(old, next, keep),
                        path == OutputPath::Print
                            && (next_path == OutputPath::DirectScan
                                || (!keep && from > 0. && to == 0.))
                    );
                }
            }
        }
    }
}

#[test]
fn scanner_focus_transition_detects_bw_inapplicability_and_toggles() {
    let mut cases = Vec::new();
    for (kind, output_path, applicable) in [
        (FilmKind::Negative, OutputPath::Print, true),
        (FilmKind::Positive, OutputPath::Print, true),
        (FilmKind::Negative, OutputPath::DirectScan, false),
        (FilmKind::Positive, OutputPath::DirectScan, true),
    ] {
        for white in FLAGS {
            for black in FLAGS {
                for usm in FLAGS {
                    let settings = Settings {
                        film: film_index_of(kind),
                        output_path,
                        scanner: ScannerSettings {
                            white_correction: white,
                            black_correction: black,
                            unsharp_enabled: usm,
                            ..Default::default()
                        },
                        ..Default::default()
                    };
                    let policy = InspectorPolicy::for_settings(settings);
                    assert_eq!(policy.scanner_bw_enabled, applicable);
                    let sliders = [applicable && white, applicable && black, usm];
                    assert_eq!(
                        [
                            policy.scanner_white_level_enabled,
                            policy.scanner_black_level_enabled,
                            policy.scanner_unsharp_controls_enabled
                        ],
                        sliders
                    );
                    cases.push((settings, policy, sliders));
                }
            }
        }
    }
    for (old, before, a) in &cases {
        for (next, after, b) in &cases {
            let scanner_loss = a.iter().zip(b).any(|(&was, &now)| was && !now);
            assert_eq!(before.loses_scanner_controls(after), scanner_loss);
            let path_loss =
                old.output_path == OutputPath::Print && next.output_path == OutputPath::DirectScan;
            for keep in FLAGS {
                assert_eq!(releases(*old, *next, keep), path_loss || scanner_loss);
            }
        }
    }
}

#[test]
fn spatial_focus_transition_detects_bypass_and_stage_disable() {
    let mut base = SpatialSettings::default();
    // Each stage in isolation, including the all-off parent transition.
    let mut stages = vec![(base, false)];
    base.camera_diffusion.enabled = true;
    stages.push((base, false));
    base.camera_diffusion.enabled = false;
    stages.extend([
        (
            SpatialSettings {
                halation_enabled: true,
                ..base
            },
            false,
        ),
        (
            SpatialSettings {
                scatter_enabled: true,
                ..base
            },
            false,
        ),
        (
            SpatialSettings {
                dir_diffusion_enabled: true,
                ..base
            },
            false,
        ),
        (
            SpatialSettings {
                grain_enabled: true,
                ..base
            },
            false,
        ),
        (
            SpatialSettings {
                print_glare_enabled: true,
                ..base
            },
            true,
        ),
    ]);
    base.enlarger_diffusion.enabled = true;
    stages.push((base, true));
    for (index, (stage, print_only)) in stages.into_iter().enumerate() {
        let mut cases = Vec::new();
        for output_path in PATHS {
            for bypass in FLAGS {
                for on in FLAGS {
                    let spatial = if on {
                        stage
                    } else {
                        SpatialSettings::default()
                    };
                    let settings = Settings {
                        output_path,
                        spatial: SpatialSettings { bypass, ..spatial },
                        ..Default::default()
                    };
                    let policy = InspectorPolicy::for_settings(settings);
                    let printing = output_path == OutputPath::Print;
                    let active = index != 0 && on && !bypass && (!print_only || printing);
                    assert_eq!(policy.spatial_enabled, !bypass);
                    assert_eq!(policy.spatial_print_enabled, !bypass && printing);
                    let children = [
                        policy.camera_diffusion_controls_enabled,
                        policy.halation_controls_enabled,
                        policy.scatter_controls_enabled,
                        policy.dir_diffusion_controls_enabled,
                        policy.grain_controls_enabled,
                        policy.print_glare_controls_enabled,
                        policy.enlarger_diffusion_controls_enabled,
                    ];
                    for (i, enabled) in children.into_iter().enumerate() {
                        assert_eq!(enabled, active && i + 1 == index);
                    }
                    cases.push((settings, policy, active));
                }
            }
        }
        for (old, before, was) in &cases {
            for (next, after, now) in &cases {
                let spatial_loss = (!old.spatial.bypass && next.spatial.bypass) || (*was && !now);
                assert_eq!(before.loses_spatial_controls(after), spatial_loss);
                let path_loss = old.output_path == OutputPath::Print
                    && next.output_path == OutputPath::DirectScan;
                for keep in FLAGS {
                    assert_eq!(releases(*old, *next, keep), path_loss || spatial_loss);
                }
            }
        }
    }
}

#[test]
fn retaining_preflash_focus_does_not_mask_other_losses() {
    let mut old = Settings {
        output_path: OutputPath::Print,
        ..Default::default()
    };
    old.preflash.exposure = 0.02;
    old.scanner.unsharp_enabled = true;
    old.spatial.grain_enabled = true;
    let mut off = old;
    off.preflash.exposure = 0.;
    assert!(!releases(old, off, true));
    let mut scan = off;
    scan.output_path = OutputPath::DirectScan;
    let mut usm = off;
    usm.scanner.unsharp_enabled = false;
    let mut bypass = off;
    bypass.spatial.bypass = true;
    let mut swap = off;
    swap.spatial.grain_enabled = false;
    swap.spatial.halation_enabled = true;
    for next in [scan, usm, bypass, swap] {
        assert!(releases(old, next, true));
    }
}

#[test]
fn effect_values_do_not_determine_control_focus() {
    let mut old = Settings {
        output_path: OutputPath::Print,
        ..Default::default()
    };
    old.scanner.unsharp_enabled = true;
    old.scanner.unsharp_amount = 1.;
    old.scanner.unsharp_sigma = 1.;
    old.spatial.halation_enabled = true;
    old.spatial.halation_amount = 1.;
    old.spatial.scatter_enabled = true;
    old.spatial.scatter_amount = 1.;
    old.print_curve_morph.gamma_factor_red = 1.2;
    let mut next = old;
    next.scanner.unsharp_amount = 0.;
    next.scanner.unsharp_sigma = 0.;
    next.spatial.halation_amount = 0.;
    next.spatial.scatter_amount = 0.;
    next.print_curve_morph = PrintCurveMorphSettings::default();
    assert!(!releases(old, next, false));
}

#[test]
fn selecting_film_releases_print_focus_even_when_scanner_stays_applicable() {
    let mut old = Settings {
        film: film_index_of(FilmKind::Negative),
        output_path: OutputPath::Print,
        ..Default::default()
    };
    old.scanner.white_correction = true;
    let mut next = old;
    next.select_film(film_index_of(FilmKind::Positive));
    assert_eq!(next.output_path, OutputPath::DirectScan);
    assert!(InspectorPolicy::for_settings(next).scanner_white_level_enabled);
    assert!(releases(old, next, true));
    let mut restored = next;
    restored.select_film(old.film);
    assert_eq!(restored.output_path, OutputPath::Print);
    assert!(!releases(next, restored, false));
}

#[test]
fn reset_uses_path_not_transient_control_availability() {
    let mut edited = Settings {
        output_path: OutputPath::Print,
        ..Default::default()
    };
    edited.spatial.bypass = true;
    edited.spatial.print_glare_percent = 0.12;
    edited.preflash.yellow = 12.;
    edited.scanner.unsharp_amount = 2.;
    edited.scanner.white_level = 0.9;
    let reset = reset_settings_for_path(edited);
    assert_eq!(reset.spatial, SpatialSettings::default());
    assert_eq!(reset.preflash, PreflashSettings::default());
    assert_eq!(reset.scanner, ScannerSettings::default());
}

const STABLE: UiActionState = UiActionState {
    has_photo: true,
    load_pending: false,
    roll_frame_unsettled: false,
    can_edit_photo: true,
    can_undo: true,
    can_redo: true,
    can_relocate: true,
    can_navigate_roll: true,
    has_roll: true,
    has_roll_frames: true,
    has_open_dialog: false,
    editing_crop: false,
    load_running: false,
    export_running: false,
    edit_save_running: false,
    preset_busy: false,
    display_profile_loading: false,
    has_display_profile: true,
};

#[test]
fn photo_stability_editability_and_task_exclusion_are_independent() {
    let empty = UiActionState {
        has_photo: false,
        can_edit_photo: false,
        ..STABLE
    };
    let pending = UiActionState {
        load_pending: true,
        ..STABLE
    };
    // Export, edit save, preset save, preset apply, crop, zoom, jobs.
    for (name, state, expected) in [
        ("stable", STABLE, [true, true, true, true, true, true, true]),
        (
            "empty",
            empty,
            [false, false, false, false, false, false, true],
        ),
        (
            "opening",
            UiActionState {
                load_pending: true,
                ..empty
            },
            [false, false, false, false, false, false, true],
        ),
        (
            "photo edit",
            pending,
            [false, false, false, true, true, true, true],
        ),
        (
            "replacement",
            UiActionState {
                can_edit_photo: false,
                ..pending
            },
            [false, false, false, false, false, true, true],
        ),
        (
            "loader alone",
            UiActionState {
                load_running: true,
                ..STABLE
            },
            [true, false, false, true, true, true, true],
        ),
        (
            "unsettled",
            UiActionState {
                roll_frame_unsettled: true,
                can_edit_photo: false,
                ..STABLE
            },
            [false, false, false, false, false, true, true],
        ),
        (
            "crop",
            UiActionState {
                editing_crop: true,
                ..STABLE
            },
            [false, false, true, false, true, false, false],
        ),
        (
            "dialog",
            UiActionState {
                has_open_dialog: true,
                ..STABLE
            },
            [false, false, false, false, false, true, false],
        ),
        (
            "export",
            UiActionState {
                export_running: true,
                ..STABLE
            },
            [false, true, true, true, true, true, false],
        ),
        (
            "save",
            UiActionState {
                edit_save_running: true,
                ..STABLE
            },
            [true, false, true, true, true, true, true],
        ),
        (
            "preset",
            UiActionState {
                preset_busy: true,
                ..STABLE
            },
            [true, true, false, false, true, true, true],
        ),
        (
            "ICC",
            UiActionState {
                display_profile_loading: true,
                ..STABLE
            },
            [true, true, true, true, true, true, true],
        ),
    ] {
        let a = state.capabilities();
        assert_eq!(
            [
                a.can_export,
                a.can_save_edit,
                a.can_save_preset,
                a.can_apply_preset(),
                a.can_edit_crop,
                a.can_zoom,
                a.can_open_job_dialog
            ],
            expected,
            "{name}"
        );
        assert_eq!(a.can_batch_export, expected[6], "{name}");
        assert_eq!(a.can_contact_sheet, expected[6], "{name}");
        assert_eq!(a.can_apply_preset(), a.preset_apply_block.is_none());
    }
    assert!(empty.capabilities().can_toggle_auto_exposure);
}

#[test]
fn dialog_and_crop_gate_distinct_actions_without_redeciding_session_facts() {
    for (has_open_dialog, editing_crop, ordinary, navigation) in [
        (false, false, true, true),
        (false, true, true, false),
        (true, false, false, false),
        (true, true, false, false),
    ] {
        let a = UiActionState {
            has_open_dialog,
            editing_crop,
            ..STABLE
        }
        .capabilities();
        assert_eq!(
            [
                a.can_choose_file,
                a.can_undo,
                a.can_redo,
                a.can_relocate,
                a.roll_controls_enabled,
                a.can_choose_display_profile,
                a.can_reset_display_profile
            ],
            [ordinary; 7]
        );
        assert_eq!(
            [
                a.can_choose_directory,
                a.can_toggle_auto_exposure,
                a.can_navigate_roll
            ],
            [navigation; 3]
        );
    }
    let a = UiActionState {
        can_undo: false,
        can_redo: false,
        can_relocate: false,
        can_navigate_roll: false,
        ..STABLE
    }
    .capabilities();
    assert!(!a.can_undo && !a.can_redo && !a.can_relocate && !a.can_navigate_roll);
    assert!(a.roll_controls_enabled);
}

#[test]
fn batch_does_not_require_a_roll_but_contact_sheet_requires_frames() {
    for (has_roll, has_roll_frames) in [(false, false), (true, false), (true, true)] {
        let a = UiActionState {
            has_roll,
            has_roll_frames,
            can_navigate_roll: has_roll,
            ..STABLE
        }
        .capabilities();
        assert_eq!(a.roll_controls_enabled, has_roll);
        assert_eq!(a.can_navigate_roll, has_roll);
        assert_eq!(a.can_contact_sheet, has_roll_frames);
        assert!(a.can_batch_export && a.can_open_job_dialog);
    }
}

#[test]
fn loading_a_display_profile_does_not_disable_reset_of_an_existing_profile() {
    for has_display_profile in FLAGS {
        for display_profile_loading in FLAGS {
            let a = UiActionState {
                has_display_profile,
                display_profile_loading,
                ..STABLE
            }
            .capabilities();
            assert_eq!(a.can_choose_display_profile, !display_profile_loading);
            assert_eq!(a.can_reset_display_profile, has_display_profile);
        }
    }
}

#[test]
fn preset_block_priority_and_availability_agree() {
    let empty = UiActionState {
        has_photo: false,
        can_edit_photo: false,
        ..STABLE
    };
    let busy = UiActionState {
        preset_busy: true,
        ..empty
    };
    let crop = UiActionState {
        editing_crop: true,
        ..busy
    };
    let dialog = UiActionState {
        has_open_dialog: true,
        ..crop
    };
    for (state, reason) in [
        (dialog, Some("请先关闭当前对话框后再应用预设")),
        (crop, Some("请先完成裁切，再应用预设")),
        (busy, Some("请等待当前预设操作完成后再应用预设")),
        (empty, Some("请先打开照片，再应用预设")),
        (
            UiActionState {
                load_pending: true,
                ..empty
            },
            Some("请等待当前照片加载完成后再应用预设"),
        ),
        (
            UiActionState {
                can_edit_photo: false,
                ..STABLE
            },
            Some("请等待当前照片加载完成后再应用预设"),
        ),
        (
            UiActionState {
                load_pending: true,
                can_edit_photo: false,
                ..STABLE
            },
            Some("请等待当前照片加载完成后再应用预设"),
        ),
        (
            UiActionState {
                load_pending: true,
                ..STABLE
            },
            None,
        ),
        (STABLE, None),
    ] {
        let a = state.capabilities();
        assert_eq!(a.preset_apply_block_reason(), reason);
        assert_eq!(a.can_apply_preset(), reason.is_none());
        assert_eq!(a.can_apply_preset(), a.preset_apply_block.is_none());
    }
}
