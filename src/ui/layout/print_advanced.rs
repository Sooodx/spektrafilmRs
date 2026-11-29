use crate::engine::{OutputPath, PreflashSettings, PrintCurveMorphSettings};

fn has_other_morph_adjustments(morph: PrintCurveMorphSettings) -> bool {
    let defaults = PrintCurveMorphSettings::default();
    morph.gamma_factor_fast != defaults.gamma_factor_fast
        || morph.gamma_factor_slow != defaults.gamma_factor_slow
        || morph.gamma_factor_red != defaults.gamma_factor_red
        || morph.gamma_factor_green != defaults.gamma_factor_green
        || morph.gamma_factor_blue != defaults.gamma_factor_blue
        || morph.developer_exhaustion != defaults.developer_exhaustion
}

pub(super) fn print_rgb_gamma_status(morph: PrintCurveMorphSettings) -> &'static str {
    let defaults = PrintCurveMorphSettings::default();
    if morph.gamma_factor_red != defaults.gamma_factor_red
        || morph.gamma_factor_green != defaults.gamma_factor_green
        || morph.gamma_factor_blue != defaults.gamma_factor_blue
    {
        "已调"
    } else {
        "默认"
    }
}

pub(super) fn print_advanced_status_summary(
    preflash: PreflashSettings,
    morph: PrintCurveMorphSettings,
    output_path: OutputPath,
) -> String {
    if output_path == OutputPath::DirectScan {
        return "直扫已停用".into();
    }
    let mut parts = Vec::with_capacity(3);
    if preflash.is_active() {
        parts.push(format!("预闪 {:.3}", preflash.exposure));
    }
    if !morph.is_default() {
        let gamma_changed = morph.gamma_factor != PrintCurveMorphSettings::default().gamma_factor;
        let other_changed = has_other_morph_adjustments(morph);
        match (gamma_changed, other_changed) {
            (true, false) => parts.push(format!("反差 ×{:.2}", morph.gamma_factor)),
            (true, true) => {
                parts.push(format!("反差 ×{:.2}", morph.gamma_factor));
                parts.push("曲线已调".into());
            }
            (false, _) => parts.push("曲线已调".into()),
        }
    }
    if parts.is_empty() {
        "默认".into()
    } else {
        parts.join(" · ")
    }
}

pub(in crate::ui) fn print_advanced_controls_disabled_transition(
    old_preflash: PreflashSettings,
    next_preflash: PreflashSettings,
    old_path: OutputPath,
    next_path: OutputPath,
) -> bool {
    (old_path == OutputPath::Print && next_path == OutputPath::DirectScan)
        || (old_path == OutputPath::Print && old_preflash.is_active() && !next_preflash.is_active())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn print_advanced_status_summary_covers_direct_scan_default_preflash_and_morph() {
        let preflash_default = PreflashSettings::default();
        let morph_default = PrintCurveMorphSettings::default();

        assert_eq!(
            print_advanced_status_summary(preflash_default, morph_default, OutputPath::DirectScan),
            "直扫已停用"
        );
        assert_eq!(
            print_advanced_status_summary(preflash_default, morph_default, OutputPath::Print),
            "默认"
        );

        let inactive_preflash_with_filters = PreflashSettings {
            exposure: 0.0,
            yellow: 15.0,
            magenta: -10.0,
        };
        assert_eq!(
            print_advanced_status_summary(
                inactive_preflash_with_filters,
                morph_default,
                OutputPath::Print
            ),
            "默认"
        );

        let preflash_only = PreflashSettings {
            exposure: 0.035,
            ..preflash_default
        };
        assert_eq!(
            print_advanced_status_summary(preflash_only, morph_default, OutputPath::Print),
            "预闪 0.035"
        );
        assert_eq!(
            print_advanced_status_summary(preflash_only, morph_default, OutputPath::DirectScan),
            "直扫已停用"
        );

        let gamma_only = PrintCurveMorphSettings {
            gamma_factor: 1.25,
            ..morph_default
        };
        assert_eq!(
            print_advanced_status_summary(preflash_default, gamma_only, OutputPath::Print),
            "反差 ×1.25"
        );

        let gamma_and_exhaustion = PrintCurveMorphSettings {
            gamma_factor: 0.85,
            developer_exhaustion: 0.24,
            ..morph_default
        };
        assert_eq!(
            print_advanced_status_summary(
                preflash_default,
                gamma_and_exhaustion,
                OutputPath::Print
            ),
            "反差 ×0.85 · 曲线已调"
        );

        let gamma_and_rgb = PrintCurveMorphSettings {
            gamma_factor: 1.15,
            gamma_factor_blue: 0.92,
            ..morph_default
        };
        assert_eq!(
            print_advanced_status_summary(preflash_default, gamma_and_rgb, OutputPath::Print),
            "反差 ×1.15 · 曲线已调"
        );

        for curve_only in [
            PrintCurveMorphSettings {
                gamma_factor_fast: 1.15,
                ..morph_default
            },
            PrintCurveMorphSettings {
                gamma_factor_slow: 0.9,
                ..morph_default
            },
            PrintCurveMorphSettings {
                gamma_factor_red: 1.04,
                ..morph_default
            },
            PrintCurveMorphSettings {
                gamma_factor_green: 0.96,
                ..morph_default
            },
            PrintCurveMorphSettings {
                gamma_factor_blue: 1.08,
                ..morph_default
            },
            PrintCurveMorphSettings {
                developer_exhaustion: 0.3,
                ..morph_default
            },
        ] {
            assert_eq!(
                print_advanced_status_summary(preflash_default, curve_only, OutputPath::Print),
                "曲线已调"
            );
            assert_eq!(
                print_advanced_status_summary(preflash_only, curve_only, OutputPath::Print),
                "预闪 0.035 · 曲线已调"
            );
        }

        assert_eq!(
            print_advanced_status_summary(preflash_only, gamma_only, OutputPath::Print),
            "预闪 0.035 · 反差 ×1.25"
        );
        assert_eq!(
            print_advanced_status_summary(preflash_only, gamma_and_exhaustion, OutputPath::Print),
            "预闪 0.035 · 反差 ×0.85 · 曲线已调"
        );
        assert_eq!(
            print_advanced_status_summary(
                preflash_only,
                gamma_and_exhaustion,
                OutputPath::DirectScan
            ),
            "直扫已停用"
        );
    }

    #[test]
    fn print_rgb_gamma_status_reflects_per_channel_changes() {
        let base = PrintCurveMorphSettings::default();
        assert_eq!(print_rgb_gamma_status(base), "默认");
        assert_eq!(
            print_rgb_gamma_status(PrintCurveMorphSettings {
                gamma_factor: 1.3,
                gamma_factor_fast: 1.1,
                gamma_factor_slow: 0.9,
                developer_exhaustion: 0.5,
                ..base
            }),
            "默认"
        );
        assert_eq!(
            print_rgb_gamma_status(PrintCurveMorphSettings {
                gamma_factor_red: 1.02,
                ..base
            }),
            "已调"
        );
        assert_eq!(
            print_rgb_gamma_status(PrintCurveMorphSettings {
                gamma_factor_green: 0.98,
                ..base
            }),
            "已调"
        );
        assert_eq!(
            print_rgb_gamma_status(PrintCurveMorphSettings {
                gamma_factor_blue: 1.04,
                ..base
            }),
            "已调"
        );
    }

    #[test]
    fn print_advanced_focus_transition_detects_direct_scan_and_preflash_deactivation() {
        let off = PreflashSettings::default();
        let on = PreflashSettings {
            exposure: 0.02,
            ..off
        };
        let higher = PreflashSettings {
            exposure: 0.05,
            ..off
        };

        assert!(print_advanced_controls_disabled_transition(
            off,
            off,
            OutputPath::Print,
            OutputPath::DirectScan
        ));
        assert!(print_advanced_controls_disabled_transition(
            on,
            on,
            OutputPath::Print,
            OutputPath::DirectScan
        ));
        assert!(print_advanced_controls_disabled_transition(
            on,
            off,
            OutputPath::Print,
            OutputPath::Print
        ));

        assert!(!print_advanced_controls_disabled_transition(
            off,
            on,
            OutputPath::Print,
            OutputPath::Print
        ));
        assert!(!print_advanced_controls_disabled_transition(
            on,
            higher,
            OutputPath::Print,
            OutputPath::Print
        ));
        assert!(!print_advanced_controls_disabled_transition(
            on,
            off,
            OutputPath::DirectScan,
            OutputPath::DirectScan
        ));
        assert!(!print_advanced_controls_disabled_transition(
            on,
            on,
            OutputPath::DirectScan,
            OutputPath::Print
        ));
        assert!(!print_advanced_controls_disabled_transition(
            off,
            off,
            OutputPath::Print,
            OutputPath::Print
        ));
    }
}
