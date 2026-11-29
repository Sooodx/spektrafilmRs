use crate::engine::{FilmInfo, MaterialUse, SpatialSettings};

const FILM_FORMAT_TOLERANCE_MM: f64 = 1e-3;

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

pub(super) fn spatial_status_summary(spatial: SpatialSettings) -> &'static str {
    if spatial.bypass {
        return "已旁路（保留参数）";
    }
    match (spatial.has_active_halation(), spatial.has_active_scatter()) {
        (true, true) => "晕光 · 乳剂散射",
        (true, false) => "晕光",
        (false, true) => "乳剂散射",
        (false, false) => "已关闭",
    }
}

pub(in crate::ui) fn spatial_controls_disabled_transition(
    old: SpatialSettings,
    next: SpatialSettings,
) -> bool {
    (!old.bypass && next.bypass)
        || (!old.bypass && old.halation_enabled && !next.halation_enabled)
        || (!old.bypass && old.scatter_enabled && !next.scatter_enabled)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{AntihalationLevel, FILM_INFOS, FilmKind};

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
        assert_eq!(spatial_status_summary(off), "已关闭");

        let halation_only = SpatialSettings {
            halation_enabled: true,
            ..off
        };
        assert_eq!(spatial_status_summary(halation_only), "晕光");

        let scatter_only = SpatialSettings {
            scatter_enabled: true,
            ..off
        };
        assert_eq!(spatial_status_summary(scatter_only), "乳剂散射");

        let both = SpatialSettings {
            halation_enabled: true,
            scatter_enabled: true,
            ..off
        };
        assert_eq!(spatial_status_summary(both), "晕光 · 乳剂散射");

        let bypassed_with_active = SpatialSettings {
            bypass: true,
            ..both
        };
        assert_eq!(
            spatial_status_summary(bypassed_with_active),
            "已旁路（保留参数）"
        );

        let zero_amount = SpatialSettings {
            halation_enabled: true,
            halation_amount: 0.0,
            scatter_enabled: true,
            scatter_amount: 0.0,
            ..off
        };
        assert_eq!(spatial_status_summary(zero_amount), "已关闭");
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
        let bypassed = SpatialSettings {
            bypass: true,
            ..halation
        };

        assert!(!spatial_controls_disabled_transition(base, halation));
        assert!(!spatial_controls_disabled_transition(bypassed, halation));
        assert!(spatial_controls_disabled_transition(base, bypassed));
        assert!(spatial_controls_disabled_transition(halation, bypassed));
        assert!(spatial_controls_disabled_transition(halation, base));
        assert!(spatial_controls_disabled_transition(scatter, base));
        assert!(!spatial_controls_disabled_transition(
            bypassed,
            SpatialSettings {
                bypass: true,
                ..base
            }
        ));
    }
}
