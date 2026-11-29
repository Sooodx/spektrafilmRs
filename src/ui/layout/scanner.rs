use crate::engine::{FILM_INFOS, FilmKind, OutputPath, ScannerSettings, Settings};

pub(in crate::ui) fn scanner_bw_applicable(output_path: OutputPath, film_kind: FilmKind) -> bool {
    output_path == OutputPath::Print || film_kind == FilmKind::Positive
}

pub(super) fn scanner_status_summary(
    scanner: ScannerSettings,
    output_path: OutputPath,
    film_kind: FilmKind,
) -> String {
    let bw_applicable = scanner_bw_applicable(output_path, film_kind);
    let mut parts = Vec::with_capacity(2);
    if bw_applicable {
        match (scanner.white_correction, scanner.black_correction) {
            (true, true) => parts.push("黑白点校正".to_string()),
            (true, false) => parts.push("白点校正".to_string()),
            (false, true) => parts.push("黑点校正".to_string()),
            (false, false) => {}
        }
    }
    if scanner.is_unsharp_active() {
        parts.push(format!(
            "USM {:.2} / {:.2}",
            scanner.unsharp_sigma, scanner.unsharp_amount
        ));
    }
    if parts.is_empty() {
        "默认".into()
    } else {
        parts.join(" · ")
    }
}

pub(in crate::ui) fn scanner_controls_disabled_transition(
    old_settings: Settings,
    next_settings: Settings,
) -> bool {
    let old_bw =
        scanner_bw_applicable(old_settings.output_path, FILM_INFOS[old_settings.film].kind);
    let next_bw = scanner_bw_applicable(
        next_settings.output_path,
        FILM_INFOS[next_settings.film].kind,
    );
    let white_disabled = (old_bw && old_settings.scanner.white_correction)
        && !(next_bw && next_settings.scanner.white_correction);
    let black_disabled = (old_bw && old_settings.scanner.black_correction)
        && !(next_bw && next_settings.scanner.black_correction);
    let unsharp_disabled =
        old_settings.scanner.unsharp_enabled && !next_settings.scanner.unsharp_enabled;
    white_disabled || black_disabled || unsharp_disabled
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn scanner_status_summary_covers_defaults_bw_usm_and_negative_direct_scan() {
        let base = ScannerSettings::default();
        for output_path in [OutputPath::Print, OutputPath::DirectScan] {
            for film_kind in [FilmKind::Negative, FilmKind::Positive] {
                assert_eq!(scanner_status_summary(base, output_path, film_kind), "默认");
            }
        }

        let white_only = ScannerSettings {
            white_correction: true,
            ..base
        };
        let black_only = ScannerSettings {
            black_correction: true,
            ..base
        };
        let both_bw = ScannerSettings {
            white_correction: true,
            black_correction: true,
            ..base
        };

        // Print (both negative and positive) and Positive DirectScan reflect B/W toggles.
        for (output_path, film_kind) in [
            (OutputPath::Print, FilmKind::Negative),
            (OutputPath::Print, FilmKind::Positive),
            (OutputPath::DirectScan, FilmKind::Positive),
        ] {
            assert_eq!(
                scanner_status_summary(white_only, output_path, film_kind),
                "白点校正"
            );
            assert_eq!(
                scanner_status_summary(black_only, output_path, film_kind),
                "黑点校正"
            );
            assert_eq!(
                scanner_status_summary(both_bw, output_path, film_kind),
                "黑白点校正"
            );
        }

        // Negative DirectScan ignores B/W settings in the summary.
        assert_eq!(
            scanner_status_summary(white_only, OutputPath::DirectScan, FilmKind::Negative),
            "默认"
        );
        assert_eq!(
            scanner_status_summary(black_only, OutputPath::DirectScan, FilmKind::Negative),
            "默认"
        );
        assert_eq!(
            scanner_status_summary(both_bw, OutputPath::DirectScan, FilmKind::Negative),
            "默认"
        );

        // USM alone works in every output path and film kind.
        let usm_only = ScannerSettings {
            unsharp_enabled: true,
            unsharp_sigma: 1.25,
            unsharp_amount: 0.85,
            ..base
        };
        for output_path in [OutputPath::Print, OutputPath::DirectScan] {
            for film_kind in [FilmKind::Negative, FilmKind::Positive] {
                assert_eq!(
                    scanner_status_summary(usm_only, output_path, film_kind),
                    "USM 1.25 / 0.85"
                );
            }
        }

        // USM enabled with zero sigma or zero amount is inactive.
        let zero_sigma = ScannerSettings {
            unsharp_enabled: true,
            unsharp_sigma: 0.0,
            unsharp_amount: 1.0,
            ..base
        };
        let zero_amount = ScannerSettings {
            unsharp_enabled: true,
            unsharp_sigma: 1.0,
            unsharp_amount: 0.0,
            ..base
        };
        assert_eq!(
            scanner_status_summary(zero_sigma, OutputPath::Print, FilmKind::Negative),
            "默认"
        );
        assert_eq!(
            scanner_status_summary(zero_amount, OutputPath::DirectScan, FilmKind::Negative),
            "默认"
        );

        // Combined B/W + USM.
        let combined = ScannerSettings {
            white_correction: true,
            black_correction: true,
            unsharp_enabled: true,
            unsharp_sigma: 0.7,
            unsharp_amount: 0.7,
            ..base
        };
        assert_eq!(
            scanner_status_summary(combined, OutputPath::Print, FilmKind::Negative),
            "黑白点校正 · USM 0.70 / 0.70"
        );
        assert_eq!(
            scanner_status_summary(combined, OutputPath::DirectScan, FilmKind::Positive),
            "黑白点校正 · USM 0.70 / 0.70"
        );
        assert_eq!(
            scanner_status_summary(combined, OutputPath::DirectScan, FilmKind::Negative),
            "USM 0.70 / 0.70"
        );

        let white_and_usm = ScannerSettings {
            white_correction: true,
            unsharp_enabled: true,
            ..base
        };
        assert_eq!(
            scanner_status_summary(white_and_usm, OutputPath::Print, FilmKind::Negative),
            "白点校正 · USM 0.70 / 0.70"
        );
    }

    #[test]
    fn scanner_controls_disabled_transition_detects_bw_inapplicability_and_toggles() {
        let neg = film_index_of(FilmKind::Negative);
        let pos = film_index_of(FilmKind::Positive);
        let base = Settings {
            film: neg,
            output_path: OutputPath::Print,
            ..Settings::default()
        };

        let white_on = Settings {
            scanner: ScannerSettings {
                white_correction: true,
                ..ScannerSettings::default()
            },
            ..base
        };
        let black_on = Settings {
            scanner: ScannerSettings {
                black_correction: true,
                ..ScannerSettings::default()
            },
            ..base
        };
        let usm_on = Settings {
            scanner: ScannerSettings {
                unsharp_enabled: true,
                ..ScannerSettings::default()
            },
            ..base
        };

        // Enabling controls is not a disabled transition.
        assert!(!scanner_controls_disabled_transition(base, white_on));
        assert!(!scanner_controls_disabled_transition(base, black_on));
        assert!(!scanner_controls_disabled_transition(base, usm_on));

        // Disabling active controls triggers focus restoration.
        assert!(scanner_controls_disabled_transition(white_on, base));
        assert!(scanner_controls_disabled_transition(black_on, base));
        assert!(scanner_controls_disabled_transition(usm_on, base));

        // Switching from Print to Negative DirectScan disables active B/W sliders.
        let neg_scan_white = Settings {
            output_path: OutputPath::DirectScan,
            ..white_on
        };
        let neg_scan_black = Settings {
            output_path: OutputPath::DirectScan,
            ..black_on
        };
        assert!(scanner_controls_disabled_transition(
            white_on,
            neg_scan_white
        ));
        assert!(scanner_controls_disabled_transition(
            black_on,
            neg_scan_black
        ));

        // Switching from Print to Negative DirectScan when B/W was off does not disable scanner sliders.
        let neg_scan_base = Settings {
            output_path: OutputPath::DirectScan,
            ..base
        };
        assert!(!scanner_controls_disabled_transition(base, neg_scan_base));

        // Switching from Positive DirectScan to Negative DirectScan disables active B/W sliders.
        let pos_scan_white = Settings {
            film: pos,
            output_path: OutputPath::DirectScan,
            ..white_on
        };
        assert!(scanner_controls_disabled_transition(
            pos_scan_white,
            neg_scan_white
        ));
        // Staying in Positive DirectScan keeps B/W sliders enabled.
        assert!(!scanner_controls_disabled_transition(
            white_on,
            pos_scan_white
        ));

        // Toggling B/W off while already in Negative DirectScan is not a disabled transition.
        assert!(!scanner_controls_disabled_transition(
            neg_scan_white,
            neg_scan_base
        ));
        assert!(!scanner_controls_disabled_transition(
            neg_scan_black,
            neg_scan_base
        ));

        // USM remains active in Negative DirectScan, and disabling it there is detected.
        let neg_scan_usm = Settings {
            output_path: OutputPath::DirectScan,
            ..usm_on
        };
        assert!(!scanner_controls_disabled_transition(usm_on, neg_scan_usm));
        assert!(scanner_controls_disabled_transition(
            neg_scan_usm,
            neg_scan_base
        ));
    }
}
