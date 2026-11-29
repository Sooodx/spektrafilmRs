use crate::engine::{DiffusionFilterFamily, FilmInfo, MaterialUse, OutputPath, SpatialSettings};

const FILM_FORMAT_TOLERANCE_MM: f64 = 1e-3;

pub(super) const DIFFUSION_FAMILY_ROWS: [[DiffusionFilterFamily; 2]; 2] = [
    [
        DiffusionFilterFamily::Glimmerglass,
        DiffusionFilterFamily::BlackProMist,
    ],
    [
        DiffusionFilterFamily::ProMist,
        DiffusionFilterFamily::CineBloom,
    ],
];

pub(super) fn format_diffusion_strength(value: f64) -> String {
    let value = if value == 0.0 { 0.0 } else { value };
    const NAMED_STOPS: [(f64, &str); 10] = [
        (0.0, "0"),
        (0.125, "1/8"),
        (0.25, "1/4"),
        (0.375, "3/8"),
        (0.5, "1/2"),
        (0.625, "5/8"),
        (0.75, "3/4"),
        (0.875, "7/8"),
        (1.0, "1"),
        (2.0, "2"),
    ];
    for (stop, label) in NAMED_STOPS {
        if (value - stop).abs() <= 1e-6 {
            return label.into();
        }
    }
    if (value - value.round()).abs() <= 1e-6 {
        let rounded = value.round();
        return format!("{:.0}", if rounded == 0.0 { 0.0 } else { rounded });
    }
    let formatted = format!("{value:.3}");
    let trimmed = formatted.trim_end_matches('0').trim_end_matches('.');
    if trimmed == "-0" {
        "0".into()
    } else {
        trimmed.into()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FilmFormatPreset {
    Format35mm,
    Format120,
    Format4x5,
}

impl FilmFormatPreset {
    pub(super) const ALL: [Self; 3] = [Self::Format35mm, Self::Format120, Self::Format4x5];

    pub(super) const fn id(self) -> &'static str {
        match self {
            Self::Format35mm => "film-format-35mm",
            Self::Format120 => "film-format-120",
            Self::Format4x5 => "film-format-4x5",
        }
    }

    pub(super) const fn label(self) -> &'static str {
        match self {
            Self::Format35mm => "35mm",
            Self::Format120 => "120",
            Self::Format4x5 => "4×5",
        }
    }

    pub(super) const fn mm(self) -> f64 {
        match self {
            Self::Format35mm => 35.0,
            Self::Format120 => 56.0,
            Self::Format4x5 => 120.0,
        }
    }

    pub(super) fn from_mm(mm: f64) -> Option<Self> {
        if !mm.is_finite() {
            return None;
        }
        Self::ALL
            .into_iter()
            .find(|preset| (mm - preset.mm()).abs() <= FILM_FORMAT_TOLERANCE_MM)
    }
}

pub(super) fn custom_film_format_label(mm: f64) -> Option<String> {
    FilmFormatPreset::from_mm(mm)
        .is_none()
        .then(|| format!("自定义 {mm:.0} mm"))
}

pub(super) fn film_halation_prior_note(film: &FilmInfo) -> String {
    let base = match film.use_kind {
        MaterialUse::Still => "片基 65 µm",
        MaterialUse::Cine => "电影片基 50 µm",
    };
    format!("{base} · {}", film.antihalation.label())
}

pub(super) fn spatial_status_summary(spatial: SpatialSettings, output_path: OutputPath) -> String {
    if spatial.bypass {
        return "已旁路（保留参数）".into();
    }
    let mut active = Vec::with_capacity(7);
    if spatial.has_active_camera_diffusion() {
        active.push("镜头柔光");
    }
    if spatial.has_active_halation() {
        active.push("晕光");
    }
    if spatial.has_active_scatter() {
        active.push("乳剂散射");
    }
    if spatial.has_active_dir_diffusion() {
        active.push("偶合剂扩散");
    }
    if spatial.has_active_grain() {
        active.push("颗粒");
    }
    if spatial.has_active_enlarger_diffusion(output_path) {
        active.push("印相柔光");
    }
    if spatial.has_active_print_glare(output_path) {
        active.push("相纸眩光");
    }
    if active.is_empty() {
        "已关闭".into()
    } else {
        active.join(" · ")
    }
}

pub(super) fn show_effect_seed_row(spatial: SpatialSettings, output_path: OutputPath) -> bool {
    spatial.grain_enabled || (output_path == OutputPath::Print && spatial.print_glare_enabled)
}

pub(in crate::ui) fn spatial_controls_disabled_transition(
    old_spatial: SpatialSettings,
    next_spatial: SpatialSettings,
    old_path: OutputPath,
    next_path: OutputPath,
) -> bool {
    (!old_spatial.bypass && next_spatial.bypass)
        || (!old_spatial.bypass
            && ((old_spatial.camera_diffusion.enabled && !next_spatial.camera_diffusion.enabled)
                || (old_spatial.halation_enabled && !next_spatial.halation_enabled)
                || (old_spatial.scatter_enabled && !next_spatial.scatter_enabled)
                || (old_spatial.dir_diffusion_enabled && !next_spatial.dir_diffusion_enabled)
                || (old_spatial.grain_enabled && !next_spatial.grain_enabled)
                || (old_path == OutputPath::Print
                    && ((old_spatial.enlarger_diffusion.enabled
                        && (!next_spatial.enlarger_diffusion.enabled
                            || next_path == OutputPath::DirectScan))
                        || (old_spatial.print_glare_enabled
                            && (!next_spatial.print_glare_enabled
                                || next_path == OutputPath::DirectScan))))))
}

pub(in crate::ui) fn next_effect_seed(current: u64) -> u64 {
    let mut z = current.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    let next = (z ^ (z >> 31)) & u64::from(u32::MAX);
    if next == current {
        next.wrapping_add(1) & u64::from(u32::MAX)
    } else {
        next
    }
}

pub(super) fn format_effect_seed(seed: u64) -> String {
    if seed <= u64::from(u32::MAX) {
        format!("#{seed:08X}")
    } else {
        format!("#{seed:016X}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{AntihalationLevel, DiffusionFilterSettings, FILM_INFOS, FilmKind};

    fn film(use_kind: MaterialUse, antihalation: AntihalationLevel) -> FilmInfo {
        FilmInfo {
            id: "synthetic-film",
            name: "Synthetic Film",
            kind: FilmKind::Negative,
            use_kind,
            tag: "负片",
            antihalation,
        }
    }

    #[test]
    fn diffusion_family_rows_cover_all_families_exactly_once() {
        assert_eq!(DIFFUSION_FAMILY_ROWS.map(|row| row.len()), [2, 2]);
        let flattened: Vec<DiffusionFilterFamily> = DIFFUSION_FAMILY_ROWS
            .iter()
            .flat_map(|row| row.iter().copied())
            .collect();
        assert_eq!(flattened.len(), DiffusionFilterFamily::ALL.len());

        let unique: std::collections::HashSet<DiffusionFilterFamily> =
            flattened.iter().copied().collect();
        assert_eq!(unique.len(), DiffusionFilterFamily::ALL.len());
        for family in DiffusionFilterFamily::ALL {
            assert!(unique.contains(&family), "missing {family:?}");
        }

        let unique_ids: std::collections::HashSet<&str> = flattened
            .iter()
            .map(|family| {
                assert!(!family.id().is_empty());
                assert!(!family.label().is_empty());
                family.id()
            })
            .collect();
        assert_eq!(unique_ids.len(), DiffusionFilterFamily::ALL.len());
    }

    #[test]
    fn format_diffusion_strength_formats_commercial_stops_and_decimals() {
        assert_eq!(format_diffusion_strength(0.0), "0");
        assert_eq!(format_diffusion_strength(-0.0), "0");
        assert_eq!(format_diffusion_strength(0.125), "1/8");
        assert_eq!(format_diffusion_strength(0.25), "1/4");
        assert_eq!(format_diffusion_strength(0.375), "3/8");
        assert_eq!(format_diffusion_strength(0.5), "1/2");
        assert_eq!(format_diffusion_strength(0.625), "5/8");
        assert_eq!(format_diffusion_strength(0.75), "3/4");
        assert_eq!(format_diffusion_strength(0.875), "7/8");
        assert_eq!(format_diffusion_strength(1.0), "1");
        assert_eq!(format_diffusion_strength(1.125), "1.125");
        assert_eq!(format_diffusion_strength(1.25), "1.25");
        assert_eq!(format_diffusion_strength(1.5), "1.5");
        assert_eq!(format_diffusion_strength(1.75), "1.75");
        assert_eq!(format_diffusion_strength(2.0), "2");
        assert_eq!(format_diffusion_strength(0.333), "0.333");
    }

    #[test]
    fn film_format_presets_match_within_tolerance_and_fall_back_for_custom_values() {
        for preset in FilmFormatPreset::ALL {
            assert_eq!(FilmFormatPreset::from_mm(preset.mm()), Some(preset));
            assert_eq!(FilmFormatPreset::from_mm(preset.mm() + 5e-4), Some(preset));
            assert_eq!(FilmFormatPreset::from_mm(preset.mm() - 5e-4), Some(preset));
            assert_eq!(custom_film_format_label(preset.mm()), None);
        }

        assert_eq!(FilmFormatPreset::Format35mm.label(), "35mm");
        assert_eq!(FilmFormatPreset::Format120.label(), "120");
        assert_eq!(FilmFormatPreset::Format4x5.label(), "4×5");

        assert_eq!(FilmFormatPreset::from_mm(35.002), None);
        assert_eq!(FilmFormatPreset::from_mm(65.0), None);
        assert_eq!(FilmFormatPreset::from_mm(f64::NAN), None);
        assert_eq!(FilmFormatPreset::from_mm(f64::INFINITY), None);
        assert_eq!(
            custom_film_format_label(65.0).as_deref(),
            Some("自定义 65 mm")
        );
    }

    #[test]
    fn film_halation_prior_note_covers_still_cine_and_antihalation_levels() {
        assert_eq!(
            film_halation_prior_note(&film(MaterialUse::Still, AntihalationLevel::Strong)),
            "片基 65 µm · 强防晕层"
        );
        assert_eq!(
            film_halation_prior_note(&film(MaterialUse::Still, AntihalationLevel::Weak)),
            "片基 65 µm · 弱防晕层"
        );
        assert_eq!(
            film_halation_prior_note(&film(MaterialUse::Cine, AntihalationLevel::Strong)),
            "电影片基 50 µm · 强防晕层"
        );
        assert_eq!(
            film_halation_prior_note(&film(MaterialUse::Cine, AntihalationLevel::Weak)),
            "电影片基 50 µm · 弱防晕层"
        );

        let portra = FILM_INFOS
            .iter()
            .find(|film| film.id == "kodak-portra-400")
            .unwrap();
        let gold = FILM_INFOS
            .iter()
            .find(|film| film.id == "kodak-gold-200")
            .unwrap();
        let vision3 = FILM_INFOS
            .iter()
            .find(|film| film.id == "kodak-vision3-500t")
            .unwrap();
        assert_eq!(film_halation_prior_note(portra), "片基 65 µm · 强防晕层");
        assert_eq!(film_halation_prior_note(gold), "片基 65 µm · 弱防晕层");
        assert_eq!(
            film_halation_prior_note(vision3),
            "电影片基 50 µm · 强防晕层"
        );
    }

    #[test]
    fn spatial_status_summary_reflects_active_and_bypassed_states() {
        let off = SpatialSettings::default();
        assert_eq!(spatial_status_summary(off, OutputPath::Print), "已关闭");
        assert_eq!(
            spatial_status_summary(off, OutputPath::DirectScan),
            "已关闭"
        );

        let print_glare_only = SpatialSettings {
            print_glare_enabled: true,
            ..off
        };
        assert_eq!(
            spatial_status_summary(print_glare_only, OutputPath::Print),
            "相纸眩光"
        );
        assert_eq!(
            spatial_status_summary(print_glare_only, OutputPath::DirectScan),
            "已关闭"
        );

        let dir_only = SpatialSettings {
            dir_diffusion_enabled: true,
            ..off
        };
        assert_eq!(
            spatial_status_summary(dir_only, OutputPath::Print),
            "偶合剂扩散"
        );
        assert_eq!(
            spatial_status_summary(dir_only, OutputPath::DirectScan),
            "偶合剂扩散"
        );

        for mask in 0u8..32 {
            let halation = mask & 1 != 0;
            let scatter = mask & 2 != 0;
            let dir_diffusion = mask & 4 != 0;
            let grain = mask & 8 != 0;
            let print_glare = mask & 16 != 0;
            let spatial = SpatialSettings {
                halation_enabled: halation,
                scatter_enabled: scatter,
                dir_diffusion_enabled: dir_diffusion,
                grain_enabled: grain,
                print_glare_enabled: print_glare,
                ..off
            };
            for output_path in [OutputPath::Print, OutputPath::DirectScan] {
                let mut expected = Vec::new();
                if halation {
                    expected.push("晕光");
                }
                if scatter {
                    expected.push("乳剂散射");
                }
                if dir_diffusion {
                    expected.push("偶合剂扩散");
                }
                if grain {
                    expected.push("颗粒");
                }
                if print_glare && output_path == OutputPath::Print {
                    expected.push("相纸眩光");
                }
                let expected = if expected.is_empty() {
                    "已关闭".to_string()
                } else {
                    expected.join(" · ")
                };
                assert_eq!(spatial_status_summary(spatial, output_path), expected);
            }
        }

        let all_five = SpatialSettings {
            halation_enabled: true,
            scatter_enabled: true,
            dir_diffusion_enabled: true,
            grain_enabled: true,
            print_glare_enabled: true,
            ..off
        };
        assert_eq!(
            spatial_status_summary(all_five, OutputPath::Print),
            "晕光 · 乳剂散射 · 偶合剂扩散 · 颗粒 · 相纸眩光"
        );
        assert_eq!(
            spatial_status_summary(all_five, OutputPath::DirectScan),
            "晕光 · 乳剂散射 · 偶合剂扩散 · 颗粒"
        );

        let bypassed_with_active = SpatialSettings {
            bypass: true,
            ..all_five
        };
        assert_eq!(
            spatial_status_summary(bypassed_with_active, OutputPath::Print),
            "已旁路（保留参数）"
        );
        assert_eq!(
            spatial_status_summary(bypassed_with_active, OutputPath::DirectScan),
            "已旁路（保留参数）"
        );

        let zero_amount = SpatialSettings {
            halation_enabled: true,
            halation_amount: 0.0,
            scatter_enabled: true,
            scatter_amount: 0.0,
            print_glare_enabled: true,
            print_glare_percent: 0.0,
            ..off
        };
        assert_eq!(
            spatial_status_summary(zero_amount, OutputPath::Print),
            "已关闭"
        );
        assert_eq!(
            spatial_status_summary(zero_amount, OutputPath::DirectScan),
            "已关闭"
        );

        let zero_amount_with_grain = SpatialSettings {
            grain_enabled: true,
            ..zero_amount
        };
        assert_eq!(
            spatial_status_summary(zero_amount_with_grain, OutputPath::Print),
            "颗粒"
        );

        let camera_diffusion_only = SpatialSettings {
            camera_diffusion: DiffusionFilterSettings {
                enabled: true,
                ..DiffusionFilterSettings::default()
            },
            ..off
        };
        assert_eq!(
            spatial_status_summary(camera_diffusion_only, OutputPath::Print),
            "镜头柔光"
        );
        assert_eq!(
            spatial_status_summary(camera_diffusion_only, OutputPath::DirectScan),
            "镜头柔光"
        );

        let enlarger_diffusion_only = SpatialSettings {
            enlarger_diffusion: DiffusionFilterSettings {
                enabled: true,
                ..DiffusionFilterSettings::default()
            },
            ..off
        };
        assert_eq!(
            spatial_status_summary(enlarger_diffusion_only, OutputPath::Print),
            "印相柔光"
        );
        assert_eq!(
            spatial_status_summary(enlarger_diffusion_only, OutputPath::DirectScan),
            "已关闭"
        );

        let zero_strength_diffusion = SpatialSettings {
            camera_diffusion: DiffusionFilterSettings {
                enabled: true,
                strength: 0.0,
                ..DiffusionFilterSettings::default()
            },
            enlarger_diffusion: DiffusionFilterSettings {
                enabled: true,
                strength: 0.0,
                ..DiffusionFilterSettings::default()
            },
            ..off
        };
        assert_eq!(
            spatial_status_summary(zero_strength_diffusion, OutputPath::Print),
            "已关闭"
        );

        let all_seven = SpatialSettings {
            camera_diffusion: DiffusionFilterSettings {
                enabled: true,
                ..DiffusionFilterSettings::default()
            },
            enlarger_diffusion: DiffusionFilterSettings {
                enabled: true,
                ..DiffusionFilterSettings::default()
            },
            ..all_five
        };
        assert_eq!(
            spatial_status_summary(all_seven, OutputPath::Print),
            "镜头柔光 · 晕光 · 乳剂散射 · 偶合剂扩散 · 颗粒 · 印相柔光 · 相纸眩光"
        );
        assert_eq!(
            spatial_status_summary(all_seven, OutputPath::DirectScan),
            "镜头柔光 · 晕光 · 乳剂散射 · 偶合剂扩散 · 颗粒"
        );
    }

    #[test]
    fn show_effect_seed_row_depends_on_grain_and_print_glare_output_path() {
        let base = SpatialSettings::default();
        let grain_only = SpatialSettings {
            grain_enabled: true,
            ..base
        };
        let glare_only = SpatialSettings {
            print_glare_enabled: true,
            ..base
        };
        let both = SpatialSettings {
            grain_enabled: true,
            print_glare_enabled: true,
            ..base
        };

        assert!(!show_effect_seed_row(base, OutputPath::Print));
        assert!(!show_effect_seed_row(base, OutputPath::DirectScan));

        assert!(show_effect_seed_row(grain_only, OutputPath::Print));
        assert!(show_effect_seed_row(grain_only, OutputPath::DirectScan));

        assert!(show_effect_seed_row(glare_only, OutputPath::Print));
        assert!(!show_effect_seed_row(glare_only, OutputPath::DirectScan));

        assert!(show_effect_seed_row(both, OutputPath::Print));
        assert!(show_effect_seed_row(both, OutputPath::DirectScan));

        assert!(show_effect_seed_row(
            SpatialSettings {
                bypass: true,
                ..glare_only
            },
            OutputPath::Print
        ));
        assert!(!show_effect_seed_row(
            SpatialSettings {
                bypass: true,
                ..glare_only
            },
            OutputPath::DirectScan
        ));
    }

    #[test]
    fn spatial_focus_transition_detects_bypass_and_stage_disable() {
        let base = SpatialSettings::default();
        let halation = SpatialSettings {
            halation_enabled: true,
            ..base
        };
        let scatter = SpatialSettings {
            scatter_enabled: true,
            ..base
        };
        let dir_diffusion = SpatialSettings {
            dir_diffusion_enabled: true,
            ..base
        };
        let grain = SpatialSettings {
            grain_enabled: true,
            ..base
        };
        let print_glare = SpatialSettings {
            print_glare_enabled: true,
            ..base
        };
        let bypassed = SpatialSettings {
            bypass: true,
            ..halation
        };
        let bypassed_grain = SpatialSettings {
            bypass: true,
            ..grain
        };
        let bypassed_glare = SpatialSettings {
            bypass: true,
            ..print_glare
        };

        assert!(!spatial_controls_disabled_transition(
            base,
            halation,
            OutputPath::Print,
            OutputPath::Print
        ));
        assert!(!spatial_controls_disabled_transition(
            base,
            dir_diffusion,
            OutputPath::Print,
            OutputPath::Print
        ));
        assert!(!spatial_controls_disabled_transition(
            base,
            grain,
            OutputPath::Print,
            OutputPath::Print
        ));
        assert!(!spatial_controls_disabled_transition(
            base,
            print_glare,
            OutputPath::Print,
            OutputPath::Print
        ));
        assert!(!spatial_controls_disabled_transition(
            bypassed,
            halation,
            OutputPath::Print,
            OutputPath::Print
        ));
        assert!(!spatial_controls_disabled_transition(
            bypassed_grain,
            grain,
            OutputPath::Print,
            OutputPath::Print
        ));

        assert!(spatial_controls_disabled_transition(
            base,
            bypassed,
            OutputPath::Print,
            OutputPath::Print
        ));
        assert!(spatial_controls_disabled_transition(
            halation,
            bypassed,
            OutputPath::Print,
            OutputPath::Print
        ));
        assert!(spatial_controls_disabled_transition(
            grain,
            bypassed_grain,
            OutputPath::Print,
            OutputPath::Print
        ));
        assert!(spatial_controls_disabled_transition(
            halation,
            base,
            OutputPath::Print,
            OutputPath::Print
        ));
        assert!(spatial_controls_disabled_transition(
            scatter,
            base,
            OutputPath::Print,
            OutputPath::Print
        ));
        assert!(spatial_controls_disabled_transition(
            dir_diffusion,
            base,
            OutputPath::Print,
            OutputPath::Print
        ));
        assert!(spatial_controls_disabled_transition(
            dir_diffusion,
            base,
            OutputPath::DirectScan,
            OutputPath::DirectScan
        ));
        assert!(spatial_controls_disabled_transition(
            grain,
            base,
            OutputPath::Print,
            OutputPath::Print
        ));
        assert!(spatial_controls_disabled_transition(
            print_glare,
            base,
            OutputPath::Print,
            OutputPath::Print
        ));
        assert!(spatial_controls_disabled_transition(
            print_glare,
            print_glare,
            OutputPath::Print,
            OutputPath::DirectScan
        ));
        assert!(!spatial_controls_disabled_transition(
            base,
            base,
            OutputPath::Print,
            OutputPath::DirectScan
        ));
        assert!(!spatial_controls_disabled_transition(
            print_glare,
            base,
            OutputPath::DirectScan,
            OutputPath::DirectScan
        ));
        assert!(!spatial_controls_disabled_transition(
            print_glare,
            print_glare,
            OutputPath::DirectScan,
            OutputPath::Print
        ));
        assert!(!spatial_controls_disabled_transition(
            bypassed_glare,
            bypassed_glare,
            OutputPath::Print,
            OutputPath::DirectScan
        ));
        assert!(!spatial_controls_disabled_transition(
            bypassed,
            SpatialSettings {
                bypass: true,
                ..base
            },
            OutputPath::Print,
            OutputPath::Print
        ));
        assert!(!spatial_controls_disabled_transition(
            bypassed_grain,
            SpatialSettings {
                bypass: true,
                ..base
            },
            OutputPath::Print,
            OutputPath::Print
        ));

        let camera_diffusion = SpatialSettings {
            camera_diffusion: DiffusionFilterSettings {
                enabled: true,
                ..DiffusionFilterSettings::default()
            },
            ..base
        };
        let enlarger_diffusion = SpatialSettings {
            enlarger_diffusion: DiffusionFilterSettings {
                enabled: true,
                ..DiffusionFilterSettings::default()
            },
            ..base
        };
        let bypassed_camera_diffusion = SpatialSettings {
            bypass: true,
            ..camera_diffusion
        };
        let bypassed_enlarger_diffusion = SpatialSettings {
            bypass: true,
            ..enlarger_diffusion
        };

        assert!(!spatial_controls_disabled_transition(
            base,
            camera_diffusion,
            OutputPath::Print,
            OutputPath::Print
        ));
        assert!(spatial_controls_disabled_transition(
            camera_diffusion,
            base,
            OutputPath::Print,
            OutputPath::Print
        ));
        assert!(spatial_controls_disabled_transition(
            camera_diffusion,
            base,
            OutputPath::DirectScan,
            OutputPath::DirectScan
        ));
        assert!(spatial_controls_disabled_transition(
            camera_diffusion,
            bypassed_camera_diffusion,
            OutputPath::Print,
            OutputPath::Print
        ));
        assert!(!spatial_controls_disabled_transition(
            bypassed_camera_diffusion,
            SpatialSettings {
                bypass: true,
                ..base
            },
            OutputPath::Print,
            OutputPath::Print
        ));

        assert!(!spatial_controls_disabled_transition(
            base,
            enlarger_diffusion,
            OutputPath::Print,
            OutputPath::Print
        ));
        assert!(spatial_controls_disabled_transition(
            enlarger_diffusion,
            base,
            OutputPath::Print,
            OutputPath::Print
        ));
        assert!(spatial_controls_disabled_transition(
            enlarger_diffusion,
            enlarger_diffusion,
            OutputPath::Print,
            OutputPath::DirectScan
        ));
        assert!(!spatial_controls_disabled_transition(
            enlarger_diffusion,
            base,
            OutputPath::DirectScan,
            OutputPath::DirectScan
        ));
        assert!(!spatial_controls_disabled_transition(
            enlarger_diffusion,
            enlarger_diffusion,
            OutputPath::DirectScan,
            OutputPath::Print
        ));
        assert!(!spatial_controls_disabled_transition(
            bypassed_enlarger_diffusion,
            bypassed_enlarger_diffusion,
            OutputPath::Print,
            OutputPath::DirectScan
        ));
    }

    #[test]
    fn effect_seed_progression_is_deterministic_non_repeating_and_formatted_compactly() {
        assert_eq!(format_effect_seed(0), "#00000000");
        assert_eq!(format_effect_seed(0x00AB_CDEF), "#00ABCDEF");
        assert_eq!(format_effect_seed(u64::from(u32::MAX)), "#FFFFFFFF");
        assert_eq!(
            format_effect_seed(u64::from(u32::MAX) + 1),
            "#0000000100000000"
        );
        assert_eq!(
            format_effect_seed(0xDEAD_BEEF_CAFE_BABE),
            "#DEADBEEFCAFEBABE"
        );

        let mut seed = 0u64;
        for _ in 0..64 {
            let next = next_effect_seed(seed);
            assert_eq!(next, next_effect_seed(seed));
            assert_ne!(next, seed);
            assert!(next <= u64::from(u32::MAX));
            seed = next;
        }
        let from_64bit = next_effect_seed(0xDEAD_BEEF_CAFE_BABE);
        assert_ne!(from_64bit, 0xDEAD_BEEF_CAFE_BABE);
        assert!(from_64bit <= u64::from(u32::MAX));
    }
}
