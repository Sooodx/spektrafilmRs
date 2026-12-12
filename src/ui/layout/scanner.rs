use crate::engine::{FilmKind, OutputPath, ScannerSettings};
use crate::ui::policy::scanner_bw_applicable;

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

#[cfg(test)]
mod tests {
    use super::*;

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
}
