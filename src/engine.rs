//! Deterministic simulation of film development, optical printing, and scanning.

mod calibration;
mod color_ref;
mod diffusion;
mod gamut;
mod grain;
mod morph;
mod rng;
mod spatial;
#[cfg(test)]
mod tests;

use crate::photo::{CropRect, MeteringMethod};
use rayon::prelude::*;
use std::array;
use std::borrow::Cow;
use std::f64::consts::LN_10;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};

pub(crate) use diffusion::{
    MAX_CACHED_SAMPLE_BLOCKS, OLS_TILE_HEIGHT, OLS_TILE_SIDE, SAMPLE_BLOCK_SIDE,
};
pub(crate) use spatial::GlareField;
pub(crate) use spatial::apply_unsharp_mask_cancellable;

/// Maximum negative pixel count materialized as a single buffer for enlarger diffusion
/// before switching to bounded Overlap-Save window streaming (`4.5M × 24B ≈ 108 MiB`).
pub(crate) const MAX_MATERIALIZED_ENLARGER_PIXELS: u64 = 4_500_000;

use calibration::{
    ENLARGER, FILM_CALIBRATIONS, NEUTRAL_FILTERS, OUTPUT_CALIBRATIONS, PAPER_CALIBRATIONS,
};
use gamut::{BoundaryTable, ScanGamut, signed_power};

pub(crate) fn linear_srgb_luminance(rgb: [f64; 3]) -> f64 {
    dot(calibration::SRGB_TO_XYZ[1], rgb)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OutputPath {
    #[default]
    Print,
    DirectScan,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum OutputColorSpace {
    #[default]
    Srgb,
    DisplayP3,
    AdobeRgb,
    Rec2020,
    ProPhotoRgb,
}

impl OutputColorSpace {
    pub const ALL: [Self; 5] = [
        Self::Srgb,
        Self::DisplayP3,
        Self::AdobeRgb,
        Self::Rec2020,
        Self::ProPhotoRgb,
    ];

    #[allow(dead_code)] // Stable ID for format selection and reference fixtures.
    pub const fn id(self) -> &'static str {
        match self {
            Self::Srgb => "srgb",
            Self::DisplayP3 => "display-p3",
            Self::AdobeRgb => "adobe-rgb",
            Self::Rec2020 => "rec2020",
            Self::ProPhotoRgb => "prophoto-rgb",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Srgb => "sRGB",
            Self::DisplayP3 => "Display P3",
            Self::AdobeRgb => "Adobe RGB",
            Self::Rec2020 => "Rec.2020",
            Self::ProPhotoRgb => "ProPhoto RGB",
        }
    }

    fn calibration(self) -> &'static OutputCalibration {
        &OUTPUT_CALIBRATIONS[self as usize]
    }

    pub(crate) fn chromaticities(self) -> [[f64; 2]; 4] {
        self.calibration().chromaticities
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FilmKind {
    Negative,
    Positive,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaterialUse {
    Still,
    Cine,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AntihalationLevel {
    Strong,
    Weak,
}

impl AntihalationLevel {
    pub fn label(self) -> &'static str {
        match self {
            Self::Strong => "强防晕层",
            Self::Weak => "弱防晕层",
        }
    }
}

pub struct FilmInfo {
    pub id: &'static str,
    pub name: &'static str,
    pub kind: FilmKind,
    pub use_kind: MaterialUse,
    pub antihalation: AntihalationLevel,
    pub tag: &'static str,
}

pub struct PaperInfo {
    pub id: &'static str,
    pub name: &'static str,
    pub use_kind: MaterialUse,
    pub tag: &'static str,
}

// The catalog order matches the calibration exporter. Persisted IDs are stable.
pub const FILM_INFOS: [FilmInfo; 20] = [
    FilmInfo {
        id: "kodak-portra-400",
        name: "Kodak Portra 400",
        kind: FilmKind::Negative,
        use_kind: MaterialUse::Still,
        antihalation: AntihalationLevel::Strong,
        tag: "负片",
    },
    FilmInfo {
        id: "fujifilm-pro-400h",
        name: "Fujifilm Pro 400H",
        kind: FilmKind::Negative,
        use_kind: MaterialUse::Still,
        antihalation: AntihalationLevel::Strong,
        tag: "负片",
    },
    FilmInfo {
        id: "kodak-vision3-250d",
        name: "Kodak Vision3 250D",
        kind: FilmKind::Negative,
        use_kind: MaterialUse::Cine,
        antihalation: AntihalationLevel::Strong,
        tag: "电影负片",
    },
    FilmInfo {
        id: "kodak-vision3-500t",
        name: "Kodak Vision3 500T",
        kind: FilmKind::Negative,
        use_kind: MaterialUse::Cine,
        antihalation: AntihalationLevel::Strong,
        tag: "电影负片 · 钨丝",
    },
    FilmInfo {
        id: "fujifilm-provia-100f",
        name: "Fujifilm Provia 100F",
        kind: FilmKind::Positive,
        use_kind: MaterialUse::Still,
        antihalation: AntihalationLevel::Strong,
        tag: "反转片",
    },
    FilmInfo {
        id: "kodak-portra-160",
        name: "Kodak Portra 160",
        kind: FilmKind::Negative,
        use_kind: MaterialUse::Still,
        antihalation: AntihalationLevel::Strong,
        tag: "负片",
    },
    FilmInfo {
        id: "kodak-portra-800",
        name: "Kodak Portra 800",
        kind: FilmKind::Negative,
        use_kind: MaterialUse::Still,
        antihalation: AntihalationLevel::Strong,
        tag: "负片",
    },
    FilmInfo {
        id: "kodak-portra-800-push1",
        name: "Kodak Portra 800 (+1)",
        kind: FilmKind::Negative,
        use_kind: MaterialUse::Still,
        antihalation: AntihalationLevel::Strong,
        tag: "负片 · 迫冲",
    },
    FilmInfo {
        id: "kodak-portra-800-push2",
        name: "Kodak Portra 800 (+2)",
        kind: FilmKind::Negative,
        use_kind: MaterialUse::Still,
        antihalation: AntihalationLevel::Strong,
        tag: "负片 · 迫冲",
    },
    FilmInfo {
        id: "kodak-ektar-100",
        name: "Kodak Ektar 100",
        kind: FilmKind::Negative,
        use_kind: MaterialUse::Still,
        antihalation: AntihalationLevel::Strong,
        tag: "负片",
    },
    FilmInfo {
        id: "kodak-gold-200",
        name: "Kodak Gold 200",
        kind: FilmKind::Negative,
        use_kind: MaterialUse::Still,
        antihalation: AntihalationLevel::Weak,
        tag: "负片",
    },
    FilmInfo {
        id: "kodak-ultramax-400",
        name: "Kodak Ultramax 400",
        kind: FilmKind::Negative,
        use_kind: MaterialUse::Still,
        antihalation: AntihalationLevel::Weak,
        tag: "负片",
    },
    FilmInfo {
        id: "fujifilm-c200",
        name: "Fujifilm C200",
        kind: FilmKind::Negative,
        use_kind: MaterialUse::Still,
        antihalation: AntihalationLevel::Weak,
        tag: "负片",
    },
    FilmInfo {
        id: "fujifilm-xtra-400",
        name: "Fujifilm X-Tra 400",
        kind: FilmKind::Negative,
        use_kind: MaterialUse::Still,
        antihalation: AntihalationLevel::Weak,
        tag: "负片",
    },
    FilmInfo {
        id: "kodak-vision3-50d",
        name: "Kodak Vision3 50D",
        kind: FilmKind::Negative,
        use_kind: MaterialUse::Cine,
        antihalation: AntihalationLevel::Strong,
        tag: "电影负片",
    },
    FilmInfo {
        id: "kodak-vision3-200t",
        name: "Kodak Vision3 200T",
        kind: FilmKind::Negative,
        use_kind: MaterialUse::Cine,
        antihalation: AntihalationLevel::Strong,
        tag: "电影负片 · 钨丝",
    },
    FilmInfo {
        id: "kodak-verita-200d",
        name: "Kodak Verita 200D",
        kind: FilmKind::Negative,
        use_kind: MaterialUse::Cine,
        antihalation: AntihalationLevel::Strong,
        tag: "电影负片",
    },
    FilmInfo {
        id: "fujifilm-velvia-100",
        name: "Fujifilm Velvia 100",
        kind: FilmKind::Positive,
        use_kind: MaterialUse::Still,
        antihalation: AntihalationLevel::Strong,
        tag: "反转片",
    },
    FilmInfo {
        id: "kodak-ektachrome-100",
        name: "Kodak Ektachrome 100",
        kind: FilmKind::Positive,
        use_kind: MaterialUse::Still,
        antihalation: AntihalationLevel::Strong,
        tag: "反转片",
    },
    FilmInfo {
        id: "kodak-kodachrome-64",
        name: "Kodak Kodachrome 64",
        kind: FilmKind::Positive,
        use_kind: MaterialUse::Still,
        antihalation: AntihalationLevel::Weak,
        tag: "反转片",
    },
];

pub const PAPER_INFOS: [PaperInfo; 8] = [
    PaperInfo {
        id: "kodak-portra-endura",
        name: "Kodak Portra Endura",
        use_kind: MaterialUse::Still,
        tag: "相纸",
    },
    PaperInfo {
        id: "fujifilm-crystal-archive-type-ii",
        name: "Fujifilm Crystal Archive Type II",
        use_kind: MaterialUse::Still,
        tag: "相纸",
    },
    PaperInfo {
        id: "kodak-2383",
        name: "Kodak Vision 2383",
        use_kind: MaterialUse::Cine,
        tag: "电影拷贝片",
    },
    PaperInfo {
        id: "kodak-endura-premier",
        name: "Kodak Endura Premier",
        use_kind: MaterialUse::Still,
        tag: "相纸",
    },
    PaperInfo {
        id: "kodak-supra-endura",
        name: "Kodak Supra Endura",
        use_kind: MaterialUse::Still,
        tag: "相纸",
    },
    PaperInfo {
        id: "kodak-ektacolor-edge",
        name: "Kodak Ektacolor Edge",
        use_kind: MaterialUse::Still,
        tag: "相纸",
    },
    PaperInfo {
        id: "kodak-ultra-endura",
        name: "Kodak Ultra Endura",
        use_kind: MaterialUse::Still,
        tag: "相纸 · 实验",
    },
    PaperInfo {
        id: "kodak-2393",
        name: "Kodak Vision Premier 2393",
        use_kind: MaterialUse::Cine,
        tag: "电影拷贝片",
    },
];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DiffusionFilterFamily {
    Glimmerglass,
    #[default]
    BlackProMist,
    ProMist,
    CineBloom,
}

impl DiffusionFilterFamily {
    pub const ALL: [Self; 4] = [
        Self::Glimmerglass,
        Self::BlackProMist,
        Self::ProMist,
        Self::CineBloom,
    ];

    #[allow(dead_code)] // Stable ID shared with serialization tests.
    pub const fn id(self) -> &'static str {
        match self {
            Self::Glimmerglass => "glimmerglass",
            Self::BlackProMist => "black-pro-mist",
            Self::ProMist => "pro-mist",
            Self::CineBloom => "cinebloom",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Glimmerglass => "Glimmerglass",
            Self::BlackProMist => "Black Pro-Mist",
            Self::ProMist => "Pro-Mist",
            Self::CineBloom => "CineBloom",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiffusionFilterSettings {
    pub enabled: bool,
    pub family: DiffusionFilterFamily,
    pub strength: f64,
    pub spatial_scale: f64,
    pub halo_warmth: f64,
}

impl Default for DiffusionFilterSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            family: DiffusionFilterFamily::BlackProMist,
            strength: 0.25,
            spatial_scale: 1.0,
            halo_warmth: 0.0,
        }
    }
}

impl DiffusionFilterSettings {
    pub fn is_default(self) -> bool {
        self == Self::default()
    }

    pub fn is_active(self) -> bool {
        self.enabled && self.strength > 0.0 && self.spatial_scale > 0.0
    }

    fn validate(self, stage: &str) -> Result<(), String> {
        for (name, value, min, max) in [
            ("柔光强度", self.strength, 0.0, 2.0),
            ("柔光尺度", self.spatial_scale, 0.25, 3.0),
            ("柔光光晕暖度", self.halo_warmth, -1.5, 1.5),
        ] {
            if !(min..=max).contains(&value) {
                return Err(format!("{stage}{name}必须在 {min}–{max} 范围内"));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpatialSettings {
    /// Master bypass toggle: disables all spatial effects without clearing their parameters.
    pub bypass: bool,
    /// Film format longest side in millimeters (default 35.0 mm).
    pub film_format_mm: f64,
    pub camera_diffusion: DiffusionFilterSettings,
    pub halation_enabled: bool,
    pub halation_amount: f64,
    pub halation_scale: f64,
    pub scatter_enabled: bool,
    pub scatter_amount: f64,
    pub scatter_scale: f64,
    pub grain_enabled: bool,
    /// Enable 3-sublayer dye-cloud and micro-structure model.
    pub grain_sublayers: bool,
    /// Multiplier on reference particle area (0.2 um^2), range 0.25..=4.0, default 1.0.
    pub grain_size: f64,
    /// Final grain blur in pixels, range 0.0..=2.0, default 0.65.
    pub grain_blur: f64,
    pub dir_diffusion_enabled: bool,
    /// Multiplier on DIR coupler spatial diffusion radii (20 um Gaussian core, 200 um exponential tail), range 0.25..=3.0, default 1.0.
    pub dir_diffusion_scale: f64,
    pub enlarger_diffusion: DiffusionFilterSettings,
    pub print_glare_enabled: bool,
    /// Print surface glare reflectance percent (default 0.03%, range 0.0..=1.0%).
    pub print_glare_percent: f64,
    /// Print glare lognormal roughness (std / mean, default 0.7, range 0.0..=2.0).
    pub print_glare_roughness: f64,
}

impl Default for SpatialSettings {
    fn default() -> Self {
        Self {
            bypass: false,
            film_format_mm: 35.0,
            camera_diffusion: DiffusionFilterSettings::default(),
            halation_enabled: false,
            halation_amount: 1.0,
            halation_scale: 1.0,
            scatter_enabled: false,
            scatter_amount: 1.0,
            scatter_scale: 1.0,
            grain_enabled: false,
            grain_sublayers: true,
            grain_size: 1.0,
            grain_blur: 0.65,
            dir_diffusion_enabled: false,
            dir_diffusion_scale: 1.0,
            enlarger_diffusion: DiffusionFilterSettings::default(),
            print_glare_enabled: false,
            print_glare_percent: 0.03,
            print_glare_roughness: 0.7,
        }
    }
}

impl SpatialSettings {
    pub fn is_default(self) -> bool {
        self == Self::default()
    }

    pub fn has_active_camera_diffusion(self) -> bool {
        !self.bypass && self.camera_diffusion.is_active()
    }

    pub fn has_active_halation(self) -> bool {
        !self.bypass && self.halation_enabled && self.halation_amount > 0.0
    }

    pub fn has_active_scatter(self) -> bool {
        !self.bypass && self.scatter_enabled && self.scatter_amount > 0.0
    }

    pub fn has_active_grain(self) -> bool {
        !self.bypass && self.grain_enabled
    }

    pub fn has_active_dir_diffusion(self) -> bool {
        !self.bypass && self.dir_diffusion_enabled
    }

    pub fn has_active_enlarger_diffusion(self, output_path: OutputPath) -> bool {
        !self.bypass && output_path == OutputPath::Print && self.enlarger_diffusion.is_active()
    }

    pub fn has_active_print_glare(self, output_path: OutputPath) -> bool {
        !self.bypass
            && output_path == OutputPath::Print
            && self.print_glare_enabled
            && self.print_glare_percent > 0.0
    }

    pub fn has_active_film_effects(self) -> bool {
        self.has_active_camera_diffusion()
            || self.has_active_halation()
            || self.has_active_scatter()
            || self.has_active_dir_diffusion()
            || self.has_active_grain()
    }

    #[allow(dead_code)] // Settings-level query for tests/UI, independent of output path.
    pub fn has_active_effects(self) -> bool {
        self.has_active_film_effects()
            || (!self.bypass
                && (self.enlarger_diffusion.is_active()
                    || (self.print_glare_enabled && self.print_glare_percent > 0.0)))
    }
}

impl SpatialSettings {
    pub(crate) fn validate(self) -> Result<(), String> {
        self.camera_diffusion.validate("镜头")?;
        self.enlarger_diffusion.validate("放大机")?;
        for (name, value, min, max) in [
            ("画幅长边（毫米）", self.film_format_mm, 8.0, 120.0),
            ("晕光强度", self.halation_amount, 0.0, 5.0),
            ("晕光尺度", self.halation_scale, 0.25, 3.0),
            ("乳剂散射强度", self.scatter_amount, 0.0, 1.0),
            ("乳剂散射尺度", self.scatter_scale, 0.25, 3.0),
            ("颗粒尺度", self.grain_size, 0.25, 4.0),
            ("颗粒柔化", self.grain_blur, 0.0, 2.0),
            ("偶合剂扩散尺度", self.dir_diffusion_scale, 0.25, 3.0),
            ("相纸眩光强度", self.print_glare_percent, 0.0, 1.0),
            ("相纸眩光粗糙度", self.print_glare_roughness, 0.0, 2.0),
        ] {
            if !(min..=max).contains(&value) {
                return Err(format!("{name}必须在 {min}–{max} 范围内"));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PreflashSettings {
    pub exposure: f64,
    pub yellow: f64,
    pub magenta: f64,
}

impl Default for PreflashSettings {
    fn default() -> Self {
        Self {
            exposure: 0.0,
            yellow: 0.0,
            magenta: 0.0,
        }
    }
}

impl PreflashSettings {
    pub fn is_default(self) -> bool {
        self == Self::default()
    }

    pub fn is_active(self) -> bool {
        self.exposure > 0.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrintCurveMorphSettings {
    pub gamma_factor: f64,
    pub gamma_factor_fast: f64,
    pub gamma_factor_slow: f64,
    pub gamma_factor_red: f64,
    pub gamma_factor_green: f64,
    pub gamma_factor_blue: f64,
    pub developer_exhaustion: f64,
}

impl Default for PrintCurveMorphSettings {
    fn default() -> Self {
        Self {
            gamma_factor: 1.0,
            gamma_factor_fast: 1.0,
            gamma_factor_slow: 1.0,
            gamma_factor_red: 1.0,
            gamma_factor_green: 1.0,
            gamma_factor_blue: 1.0,
            developer_exhaustion: 0.0,
        }
    }
}

impl PrintCurveMorphSettings {
    pub fn is_default(self) -> bool {
        self == Self::default()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScannerSettings {
    pub white_correction: bool,
    pub black_correction: bool,
    pub white_level: f64,
    pub black_level: f64,
    pub unsharp_enabled: bool,
    pub unsharp_sigma: f64,
    pub unsharp_amount: f64,
}

impl Default for ScannerSettings {
    fn default() -> Self {
        Self {
            white_correction: false,
            black_correction: false,
            white_level: 0.98,
            black_level: 0.01,
            unsharp_enabled: false,
            unsharp_sigma: 0.7,
            unsharp_amount: 0.7,
        }
    }
}

impl ScannerSettings {
    pub fn is_default(self) -> bool {
        self == Self::default()
    }

    pub fn has_black_white_correction(self) -> bool {
        self.white_correction || self.black_correction
    }

    pub fn is_unsharp_active(self) -> bool {
        self.unsharp_enabled && self.unsharp_sigma > 0.0 && self.unsharp_amount > 0.0
    }
}

impl ScannerSettings {
    pub(crate) fn validate(self, check_level_order: bool) -> Result<(), String> {
        for (name, value, max) in [
            ("扫描白位", self.white_level, 1.0),
            ("扫描黑位", self.black_level, 1.0),
            ("扫描锐化半径", self.unsharp_sigma, 5.0),
            ("扫描锐化强度", self.unsharp_amount, 3.0),
        ] {
            if !(0.0..=max).contains(&value) {
                return Err(format!("{name}必须在 0–{max} 范围内"));
            }
        }
        if check_level_order
            && self.white_correction
            && self.black_correction
            && self.white_level <= self.black_level
        {
            return Err("扫描白位必须大于黑位".into());
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AutoExposureSettings {
    pub enabled: bool,
    pub method: MeteringMethod,
}

impl Default for AutoExposureSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            method: MeteringMethod::CenterWeighted,
        }
    }
}

impl AutoExposureSettings {
    pub const fn off() -> Self {
        Self {
            enabled: false,
            method: MeteringMethod::CenterWeighted,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub film: usize,
    pub paper: usize,
    pub output_path: OutputPath,
    pub auto_exposure: AutoExposureSettings,
    pub camera_ev: f64,
    pub print_ev: f64,
    /// Apply camera exposure to the reference gray used for print normalization.
    pub print_exposure_compensation: bool,
    /// Yellow filter shift from the selected pair's neutral point, in Kodak CC.
    pub yellow: f64,
    /// Magenta filter shift from the selected pair's neutral point, in Kodak CC.
    pub magenta: f64,
    pub preflash: PreflashSettings,
    pub print_curve_morph: PrintCurveMorphSettings,
    pub spatial: SpatialSettings,
    pub scanner: ScannerSettings,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            film: 0,
            paper: 0,
            output_path: OutputPath::Print,
            auto_exposure: AutoExposureSettings::default(),
            camera_ev: 0.0,
            print_ev: 0.0,
            print_exposure_compensation: true,
            yellow: 0.0,
            magenta: 0.0,
            preflash: Default::default(),
            print_curve_morph: Default::default(),
            spatial: SpatialSettings::default(),
            scanner: ScannerSettings::default(),
        }
    }
}

impl Settings {
    pub(crate) fn validate_print_effects(self) -> Result<(), String> {
        let preflash = self.preflash;
        let morph = self.print_curve_morph;
        for (name, value, min, max) in [
            ("预闪曝光", preflash.exposure, 0.0, 1.0),
            ("预闪黄色滤色", preflash.yellow, -50.0, 50.0),
            ("预闪品红滤色", preflash.magenta, -50.0, 50.0),
            ("印相整体伽马", morph.gamma_factor, 0.5, 2.0),
            ("印相快层伽马", morph.gamma_factor_fast, 0.5, 2.0),
            ("印相慢层伽马", morph.gamma_factor_slow, 0.5, 2.0),
            ("印相红色伽马", morph.gamma_factor_red, 0.5, 2.0),
            ("印相绿色伽马", morph.gamma_factor_green, 0.5, 2.0),
            ("印相蓝色伽马", morph.gamma_factor_blue, 0.5, 2.0),
            ("印相显影剂耗竭", morph.developer_exhaustion, 0.0, 1.0),
        ] {
            if !(min..=max).contains(&value) {
                return Err(format!("{name}必须在 {min}–{max} 范围内"));
            }
        }
        Ok(())
    }

    pub(crate) fn select_film(&mut self, index: usize) {
        let old_kind = FILM_INFOS[self.film].kind;
        let new_kind = FILM_INFOS[index].kind;
        self.film = index;
        match (old_kind, new_kind, self.output_path) {
            (FilmKind::Negative, FilmKind::Positive, OutputPath::Print) => {
                self.output_path = OutputPath::DirectScan;
            }
            (FilmKind::Positive, FilmKind::Negative, OutputPath::DirectScan) => {
                self.output_path = OutputPath::Print;
                self.reset_filters();
            }
            (_, _, OutputPath::Print) => self.reset_filters(),
            (_, _, OutputPath::DirectScan) => {}
        }
    }

    pub(crate) fn reset_filters(&mut self) {
        self.yellow = 0.0;
        self.magenta = 0.0;
    }
}

type Channels = [f64; 3];
type Matrix = [Channels; 3];
type Curve = [[f64; 4]; 256];

#[derive(Clone, Copy)]
enum ViewingIlluminant {
    D50,
    K75P,
}

struct OutputCalibration {
    viewing_xyz_to_rgb: [Matrix; 2],
    xyz_to_rgb: Matrix,
    rgb_to_xyz: Matrix,
    white_xyz: Channels,
    encoding_matrix: Matrix,
    chromaticities: [[f64; 2]; 4],
    boundary: &'static BoundaryTable,
}

/// Prepared scan color conversion, reused across an export's pixels.
pub struct OutputTransform {
    gamut: ScanGamut,
    calibration: &'static OutputCalibration,
    encode: Option<fn(f64) -> f64>,
}

impl OutputTransform {
    fn new(color_space: OutputColorSpace, cctf_encoded: bool) -> Self {
        Self {
            gamut: ScanGamut::new(color_space),
            calibration: color_space.calibration(),
            encode: cctf_encoded.then_some(encoding_curve(color_space)),
        }
    }

    fn to_linear_rgb(&self, xyz: Channels, illuminant: ViewingIlluminant) -> Channels {
        let rgb = matrix_vector(
            &self.calibration.viewing_xyz_to_rgb[illuminant as usize],
            xyz,
        );
        self.gamut.compress(rgb)
    }

    pub(crate) fn encode_rgb(&self, linear: Channels) -> Channels {
        if let Some(encode) = self.encode {
            // The reference encodes with RGB_to_RGB, which composes the
            // published forward and inverse matrices before applying the CCTF.
            matrix_vector(&self.calibration.encoding_matrix, linear).map(encode)
        } else {
            linear
        }
    }
}

const TC_SIZE: usize = 192;
const TC_BYTES: usize = TC_SIZE * TC_SIZE * 3 * size_of::<f32>();
const LAYER_CURVE_BYTES: usize = 256 * 3 * 3 * size_of::<f32>();
const EXPOSURE_FLOOR: f64 = 1e-10;
const SUPPORTED_EXPOSURE_EV: std::ops::RangeInclusive<f64> = -512.0..=512.0;
// Well above every film stock's shoulder (~1e5) while leaving >200 orders of
// magnitude of headroom for 2D FFT, halation, and B/W scale sums without inf/NaN.
const MAX_FILM_RAW: f64 = 1e80;

struct FilmCalibration {
    tc_lut: &'static [u8; TC_BYTES],
    input_to_xyz: Matrix,
    curve: &'static Curve,
    density_curves_layers: &'static [u8; LAYER_CURVE_BYTES],
    dyes: &'static [(usize, [f64; 4])],
    base_density: &'static [(usize, f64)],
    base_density_mean: f64,
    couplers: Matrix,
    halation_first_sigma_um: Channels,
    halation_strength: Channels,
    positive: bool,
    viewing_illuminant: ViewingIlluminant,
    scan_bands: &'static [([f64; 4], Channels)],
}

struct PaperCalibration {
    illuminant_xyz: Channels,
    viewing_illuminant: ViewingIlluminant,
    curve: &'static Curve,
    raw_curve: &'static [[f64; 3]],
    base_density_mean: f64,
    curve_model: PaperCurveModel,
    sensitivity: &'static [Channels; 81],
    scan_bands: &'static [([f64; 4], Channels)],
}

struct PaperCurveModel {
    centers: Matrix,
    amplitudes: Matrix,
    sigmas: Matrix,
}

struct SpectralBand {
    dyes: Channels,
    weights: Channels,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct NegativeKey {
    film: usize,
    auto_exposure_scale_bits: u64,
    camera_scale_bits: u64,
    filming_bw_scale_bits: u64,
    spatial: Option<SpatialNegativeKey>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct SpatialNegativeKey {
    film_format_bits: u64,
    camera_diffusion: Option<(DiffusionFilterFamily, [u64; 3])>,
    halation: Option<[u64; 2]>,
    scatter: Option<[u64; 2]>,
    dir_diffusion: Option<u64>,
    grain: Option<GrainNegativeKey>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct GrainNegativeKey {
    sublayers: bool,
    size_bits: u64,
    blur_bits: u64,
    effect_seed: u64,
}

/// Source coordinates of a developed buffer's top-left sample and grid spacing.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct SpatialOrigin {
    pub x: u32,
    pub y: u32,
    pub coord_step: u32,
}

impl Default for SpatialOrigin {
    fn default() -> Self {
        Self {
            x: 0,
            y: 0,
            coord_step: 1,
        }
    }
}

pub struct Engine {
    film_index: usize,
    film: &'static FilmCalibration,
    auto_exposure_scale: f64,
    camera_scale: f64,
    filming_bw_scale: f64,
    scanner: ScannerSettings,
    color_reference: Option<color_ref::Correction>,
    spatial: SpatialSettings,
    effect_seed: u64,
    grain: Option<grain::Grain>,
    film_curve: Curve,
    film_curve_before_couplers: Curve,
    film_maxima: Channels,
    output: OutputStage,
    viewing_illuminant: ViewingIlluminant,
    preview_scan_to_rgb: &'static Matrix,
    preview_gamut: ScanGamut,
}

enum OutputStage {
    Print {
        printer: Printer,
        scanner: Vec<SpectralBand>,
    },
    DirectScan {
        scanner: Vec<SpectralBand>,
    },
}

struct Printer {
    paper: &'static PaperCalibration,
    paper_curve: Cow<'static, [[f64; 4]]>,
    print_scale: f64,
    bw_print_scale: f64,
    print_normalization: f64,
    enlarger: Vec<SpectralBand>,
    raw_preflash: Channels,
}

impl Engine {
    /// Create an engine with the default effect seed and no auto-exposure pre-gain.
    #[allow(dead_code)]
    pub fn new(settings: Settings) -> Result<Self, String> {
        Self::new_with_exposure(settings, 0, 0.0)
    }

    #[allow(dead_code)]
    pub fn new_with_seed(settings: Settings, effect_seed: u64) -> Result<Self, String> {
        Self::new_with_exposure(settings, effect_seed, 0.0)
    }

    /// Create an engine with an optional pre-filming auto-exposure shift in EV.
    ///
    /// Matches upstream `FilmingStage.auto_exposure`: the measured EV scales the
    /// linear scene input before film spectral sampling and is NOT cancelled by
    /// enlarger `print_exposure_compensation` (which only compensates manual
    /// `settings.camera_ev`).
    pub fn new_with_exposure(
        settings: Settings,
        effect_seed: u64,
        auto_exposure_ev: f64,
    ) -> Result<Self, String> {
        settings.spatial.validate()?;
        let film = FILM_CALIBRATIONS
            .get(settings.film)
            .ok_or_else(|| format!("Unknown film index {}", settings.film))?;
        let bw_applicable = settings.output_path == OutputPath::Print || film.positive;
        settings.scanner.validate(bw_applicable)?;
        if !SUPPORTED_EXPOSURE_EV.contains(&auto_exposure_ev) {
            return Err("Auto exposure is outside the supported range".into());
        }
        if !SUPPORTED_EXPOSURE_EV.contains(&settings.camera_ev) {
            return Err("Camera exposure is outside the supported range".into());
        }
        let auto_exposure_scale = auto_exposure_ev.exp2();
        let camera_scale = settings.camera_ev.exp2();

        let (mut output, viewing_illuminant) = match settings.output_path {
            OutputPath::Print => {
                let printer = Printer::new(settings, film, camera_scale)?;
                let scanner = build_scanner(printer.paper.scan_bands);
                let viewing_illuminant = printer.paper.viewing_illuminant;
                (OutputStage::Print { printer, scanner }, viewing_illuminant)
            }
            OutputPath::DirectScan => (
                OutputStage::DirectScan {
                    scanner: build_scanner(film.scan_bands),
                },
                film.viewing_illuminant,
            ),
        };
        let mut filming_bw_scale = 1.0;
        let color_reference = if bw_applicable && settings.scanner.has_black_white_correction() {
            let (correction, exposure_scale) =
                color_ref::calculate(settings.scanner, film, &output)?;
            match &mut output {
                OutputStage::Print { printer, .. } => printer.bw_print_scale = exposure_scale,
                OutputStage::DirectScan { .. } => filming_bw_scale = exposure_scale,
            }
            Some(correction)
        } else {
            None
        };
        let (film_curve, film_curve_before_couplers, film_maxima) =
            film_curves(film.curve, &film.couplers, film.positive);
        let grain = settings
            .spatial
            .has_active_grain()
            .then(|| grain::Grain::new(settings.spatial, film, &film_curve, film_maxima));

        Ok(Self {
            film_index: settings.film,
            film,
            auto_exposure_scale,
            camera_scale,
            filming_bw_scale,
            scanner: settings.scanner,
            color_reference,
            spatial: settings.spatial,
            effect_seed,
            grain,
            film_curve,
            film_curve_before_couplers,
            film_maxima,
            output,
            viewing_illuminant,
            preview_scan_to_rgb: &OutputColorSpace::Srgb.calibration().viewing_xyz_to_rgb
                [viewing_illuminant as usize],
            preview_gamut: ScanGamut::new(OutputColorSpace::Srgb),
        })
    }

    pub fn effect_seed(&self) -> u64 {
        self.effect_seed
    }

    /// Process linear sRGB primaries and return unquantized sRGB-encoded components.
    pub fn pixel(&self, linear_srgb: [f64; 3]) -> [f64; 3] {
        self.print_negative(self.develop_negative(linear_srgb))
    }

    pub fn output_transform(
        &self,
        color_space: OutputColorSpace,
        cctf_encoded: bool,
    ) -> OutputTransform {
        OutputTransform::new(color_space, cctf_encoded)
    }

    /// Develop a single linear sRGB pixel and scan it into the selected output space.
    #[allow(dead_code)] // Exports reuse a prepared transform across their pixels.
    pub fn pixel_in(
        &self,
        linear_srgb: [f64; 3],
        color_space: OutputColorSpace,
        cctf_encoded: bool,
    ) -> [f64; 3] {
        let output = self.output_transform(color_space, cctf_encoded);
        self.print_negative_with_output(self.develop_negative(linear_srgb), None, &output)
    }

    pub fn output_path(&self) -> OutputPath {
        match self.output {
            OutputStage::Print { .. } => OutputPath::Print,
            OutputStage::DirectScan { .. } => OutputPath::DirectScan,
        }
    }

    pub fn has_active_film_spatial_effects(&self) -> bool {
        self.spatial.has_active_film_effects()
    }

    pub fn has_active_print_glare(&self) -> bool {
        self.spatial.has_active_print_glare(self.output_path())
    }

    pub fn has_active_enlarger_diffusion(&self) -> bool {
        self.spatial
            .has_active_enlarger_diffusion(self.output_path())
    }

    fn active_camera_diffusion(&self) -> DiffusionFilterSettings {
        if self.spatial.has_active_camera_diffusion() {
            self.spatial.camera_diffusion
        } else {
            DiffusionFilterSettings::default()
        }
    }

    fn active_enlarger_diffusion(&self) -> DiffusionFilterSettings {
        if self.has_active_enlarger_diffusion() {
            self.spatial.enlarger_diffusion
        } else {
            DiffusionFilterSettings::default()
        }
    }

    pub fn has_spatial_effects(&self) -> bool {
        self.has_active_film_spatial_effects()
            || self.has_active_enlarger_diffusion()
            || self.has_active_print_glare()
    }

    /// Scanner sharpening at full image resolution.
    pub(crate) fn unsharp_mask(&self) -> Option<(f64, f64)> {
        self.scanner
            .is_unsharp_active()
            .then_some((self.scanner.unsharp_sigma, self.scanner.unsharp_amount))
    }

    pub(crate) fn unsharp_padding_px(&self, sigma: f64) -> u32 {
        spatial::unsharp_padding_px(sigma)
    }

    pub(crate) fn enlarger_diffusion_padding_px(
        &self,
        pixel_size_um: f64,
        full_dims: [u32; 2],
    ) -> u32 {
        if !self.has_active_enlarger_diffusion() {
            return 0;
        }
        assert!(pixel_size_um.is_finite() && pixel_size_um > 0.0);
        diffusion::radius_px(self.spatial.enlarger_diffusion, pixel_size_um, full_dims)
    }

    pub fn film_format_mm(&self) -> f64 {
        self.spatial.film_format_mm
    }

    pub(crate) fn camera_diffusion_padding_px(
        &self,
        pixel_size_um: f64,
        full_dims: [u32; 2],
    ) -> u32 {
        if !self.spatial.has_active_camera_diffusion() {
            return 0;
        }
        assert!(pixel_size_um.is_finite() && pixel_size_um > 0.0);
        diffusion::radius_px(self.spatial.camera_diffusion, pixel_size_um, full_dims)
    }

    pub(crate) fn post_camera_spatial_padding_px(&self, pixel_size_um: f64) -> u32 {
        if !self.has_active_film_spatial_effects() {
            return 0;
        }
        assert!(pixel_size_um.is_finite() && pixel_size_um > 0.0);
        let filming_pad = spatial::padding_px(self.spatial, self.film, pixel_size_um);
        let dir_pad = spatial::dir_diffusion_padding_px(self.spatial, pixel_size_um);
        let grain_pad = self
            .grain
            .as_ref()
            .map_or(0, |grain| grain.padding_px(pixel_size_um));
        filming_pad
            .saturating_add(dir_pad)
            .saturating_add(grain_pad)
    }

    /// Padding for negative development. Enlarger diffusion and print glare pad their own stages.
    #[cfg(test)]
    pub fn spatial_padding_px(&self, pixel_size_um: f64, full_dims: [u32; 2]) -> u32 {
        if !self.has_active_film_spatial_effects() {
            return 0;
        }
        self.camera_diffusion_padding_px(pixel_size_um, full_dims)
            .saturating_add(self.post_camera_spatial_padding_px(pixel_size_um))
    }

    /// Peak working buffers for scratch-file preparation and for final rendering.
    /// The two passes run in sequence and have separate sample caches.
    pub(crate) fn spatial_tile_scratch_bytes(
        &self,
        interior: CropRect,
        full_dims: [u32; 2],
        pixel_um: f64,
        separate_optical_stages: bool,
    ) -> (u64, u64) {
        let [fw, fh] = full_dims;
        let scan_pad = self
            .unsharp_mask()
            .map_or(0, |(sigma, _)| self.unsharp_padding_px(sigma));
        let scan_rect = interior.padded(scan_pad, (fw, fh));
        let scan_dims = [scan_rect.width, scan_rect.height];
        let scan_bytes = scan_rect.pixels() * size_of::<Channels>() as u64;
        let post_cam_pad = self.post_camera_spatial_padding_px(pixel_um);
        let cache_bytes = diffusion::sample_cache_bytes(full_dims, MAX_CACHED_SAMPLE_BLOCKS as u64);
        let cam_cache = if self.spatial.has_active_camera_diffusion() {
            cache_bytes
        } else {
            0
        };

        let neg_stage_bytes = |post_cam_rect: CropRect| {
            let film_bytes = self.film_stage_scratch_bytes(post_cam_rect);
            if self.spatial.has_active_camera_diffusion() {
                let cam_bytes = post_cam_rect.pixels() * size_of::<Channels>() as u64
                    + diffusion::windowed_scratch_bytes(
                        [post_cam_rect.width, post_cam_rect.height],
                        self.active_camera_diffusion(),
                        pixel_um,
                        full_dims,
                        0,
                    );
                (film_bytes + cache_bytes).max(cam_bytes)
            } else {
                film_bytes
            }
        };

        let finish = self.spatial_export_finish_bytes(scan_rect, full_dims);
        if separate_optical_stages {
            // Scratch I/O uses one packed block alongside the exposure pixels.
            let block_bytes = diffusion::sample_cache_bytes(full_dims, 1);
            let prepare = neg_stage_bytes(interior.padded(post_cam_pad, (fw, fh)))
                .max(interior.pixels() * size_of::<Channels>() as u64 + cache_bytes + block_bytes);
            let render = scan_bytes
                + diffusion::windowed_scratch_bytes(
                    scan_dims,
                    self.active_enlarger_diffusion(),
                    pixel_um,
                    full_dims,
                    block_bytes,
                );
            return (prepare, render.max(finish + cache_bytes));
        }

        let (develop, retained) = if self.has_active_enlarger_diffusion() {
            let enlarger_pad = self.enlarger_diffusion_padding_px(pixel_um, full_dims);
            let enlarger_rect = scan_rect.padded(enlarger_pad, (fw, fh));
            let enlarger_pixels = enlarger_rect.pixels();
            if enlarger_pixels <= MAX_MATERIALIZED_ENLARGER_PIXELS {
                let fft = diffusion::scratch_bytes(
                    [enlarger_rect.width, enlarger_rect.height],
                    self.active_enlarger_diffusion(),
                    pixel_um,
                    full_dims,
                    diffusion::BoundaryReflect::for_tile(
                        [
                            enlarger_rect.x,
                            enlarger_rect.y,
                            enlarger_rect.width,
                            enlarger_rect.height,
                        ],
                        full_dims,
                    ),
                );
                let crop_bytes = if enlarger_rect == scan_rect {
                    0
                } else {
                    scan_bytes
                };
                let develop = neg_stage_bytes(enlarger_rect.padded(post_cam_pad, (fw, fh))).max(
                    enlarger_pixels * size_of::<Channels>() as u64
                        + fft.max(crop_bytes)
                        + cam_cache,
                );
                (develop, cam_cache)
            } else {
                let fill_bytes = if self.has_active_film_spatial_effects() {
                    // With camera diffusion each cache miss develops a single
                    // block. Otherwise it can develop three adjacent blocks.
                    let width = if cam_cache > 0 {
                        SAMPLE_BLOCK_SIDE
                    } else {
                        3 * SAMPLE_BLOCK_SIDE
                    };
                    let double_pad = post_cam_pad.saturating_mul(2);
                    neg_stage_bytes(CropRect::full(
                        width.saturating_add(double_pad).min(fw),
                        SAMPLE_BLOCK_SIDE.saturating_add(double_pad).min(fh),
                    ))
                    .saturating_sub(cam_cache)
                } else {
                    0
                };
                let window = diffusion::windowed_scratch_bytes(
                    scan_dims,
                    self.active_enlarger_diffusion(),
                    pixel_um,
                    full_dims,
                    fill_bytes,
                ) + cam_cache;
                (scan_bytes + window, cache_bytes + cam_cache)
            }
        } else {
            (
                neg_stage_bytes(scan_rect.padded(post_cam_pad, (fw, fh))),
                cam_cache,
            )
        };
        (0, develop.max(finish + retained).max(1))
    }

    fn film_stage_scratch_bytes(&self, rect: CropRect) -> u64 {
        // RGB exposure plus RGB silver density and four scalar planes during DIR.
        // Without DIR the largest overlap is the RGB frame and grain/film planes.
        let per_pixel = if self.spatial.has_active_dir_diffusion() {
            80
        } else {
            64
        };
        rect.pixels() * per_pixel + spatial::gaussian_worker_scratch_bytes(rect.width, rect.height)
    }

    fn spatial_export_finish_bytes(&self, rect: CropRect, [fw, fh]: [u32; 2]) -> u64 {
        let scan_bytes = rect.pixels() * size_of::<Channels>() as u64;
        let glare_peak = if self.has_active_print_glare() {
            spatial::GlareField::scratch_bytes(rect, (fw, fh))
        } else {
            0
        };
        let unsharp = if self.unsharp_mask().is_some() {
            2 * scan_bytes + 3 * spatial::gaussian_worker_scratch_bytes(rect.width, rect.height)
        } else {
            0
        };
        scan_bytes + glare_peak.max(unsharp)
    }

    pub(crate) fn fits_single_pass_spatial_export(
        &self,
        full_dims: [u32; 2],
        pixel_um: f64,
        budget_bytes: u64,
    ) -> bool {
        if self.spatial.has_active_camera_diffusion()
            && !diffusion::fits_direct_fft(
                full_dims,
                self.active_camera_diffusion(),
                pixel_um,
                full_dims,
            )
        {
            return false;
        }
        if self.has_active_enlarger_diffusion()
            && (u64::from(full_dims[0]) * u64::from(full_dims[1])
                > MAX_MATERIALIZED_ENLARGER_PIXELS
                || !diffusion::fits_direct_fft(
                    full_dims,
                    self.active_enlarger_diffusion(),
                    pixel_um,
                    full_dims,
                ))
        {
            return false;
        }
        self.spatial_tile_scratch_bytes(
            CropRect::full(full_dims[0], full_dims[1]),
            full_dims,
            pixel_um,
            false,
        )
        .1 <= budget_bytes
    }

    /// Use a single exact FFT per optical stage when the frame and working
    /// buffers fit the export budget. The tile path uses a smaller FFT budget.
    pub(crate) fn full_frame_diffusion_export_steps(
        &self,
        dims: [u32; 2],
        pixel_um: f64,
        budget: u64,
    ) -> Option<[u64; 2]> {
        let filters = [
            self.active_camera_diffusion(),
            self.active_enlarger_diffusion(),
        ];
        let steps =
            filters.map(|filter| diffusion::full_frame_progress_steps(dims, filter, pixel_um));
        if steps == [0, 0] {
            return None;
        }
        let pixels = u64::from(dims[0]) * u64::from(dims[1]);
        let fft = filters
            .map(|filter| diffusion::direct_fft_scratch_bytes(dims, filter, pixel_um, dims))
            .into_iter()
            .max()
            .unwrap_or_default();
        let rect = CropRect::full(dims[0], dims[1]);
        let peak = (pixels * size_of::<Channels>() as u64 + fft)
            .max(self.film_stage_scratch_bytes(rect))
            .max(self.spatial_export_finish_bytes(rect, dims));
        (peak <= budget).then_some(steps)
    }

    pub(crate) fn apply_full_frame_camera_diffusion(
        &self,
        raw: &mut [Channels],
        dims: [u32; 2],
        pixel_um: f64,
        cancelled: &AtomicBool,
        on_step: &mut dyn FnMut(),
    ) -> Option<()> {
        diffusion::apply_full_frame_with_progress(
            raw,
            dims,
            self.active_camera_diffusion(),
            pixel_um,
            cancelled,
            on_step,
        )
    }

    pub(crate) fn apply_full_frame_enlarger_diffusion(
        &self,
        densities: &mut [Channels],
        dims: [u32; 2],
        pixel_um: f64,
        cancelled: &AtomicBool,
        on_step: &mut dyn FnMut(),
    ) -> Option<()> {
        self.map_print_linear_exposure_in_place(densities, cancelled)?;
        on_step();
        diffusion::apply_full_frame_with_progress(
            densities,
            dims,
            self.active_enlarger_diffusion(),
            pixel_um,
            cancelled,
            on_step,
        )
    }

    pub(crate) fn negative_key(&self) -> NegativeKey {
        let spatial = self.spatial;
        NegativeKey {
            film: self.film_index,
            auto_exposure_scale_bits: self.auto_exposure_scale.to_bits(),
            camera_scale_bits: self.camera_scale.to_bits(),
            filming_bw_scale_bits: self.filming_bw_scale.to_bits(),
            spatial: spatial
                .has_active_film_effects()
                .then(|| SpatialNegativeKey {
                    film_format_bits: spatial.film_format_mm.to_bits(),
                    camera_diffusion: spatial.has_active_camera_diffusion().then(|| {
                        let df = spatial.camera_diffusion;
                        (
                            df.family,
                            [df.strength, df.spatial_scale, df.halo_warmth].map(f64::to_bits),
                        )
                    }),
                    halation: spatial.has_active_halation().then(|| {
                        [spatial.halation_amount, spatial.halation_scale].map(f64::to_bits)
                    }),
                    scatter: spatial
                        .has_active_scatter()
                        .then(|| [spatial.scatter_amount, spatial.scatter_scale].map(f64::to_bits)),
                    dir_diffusion: spatial
                        .has_active_dir_diffusion()
                        .then(|| spatial.dir_diffusion_scale.to_bits()),
                    grain: spatial.has_active_grain().then(|| GrainNegativeKey {
                        sublayers: spatial.grain_sublayers,
                        size_bits: spatial.grain_size.to_bits(),
                        blur_bits: spatial.grain_blur.to_bits(),
                        effect_seed: self.effect_seed(),
                    }),
                }),
        }
    }

    /// Develop row-major linear sRGB pixels at the given physical pixel size.
    #[cfg(test)]
    pub fn develop_negative_buffer(
        &self,
        linear_srgb: &[[f64; 3]],
        width: usize,
        height: usize,
        pixel_size_um: f64,
    ) -> Vec<[f64; 3]> {
        self.develop_negative_buffer_at(
            linear_srgb,
            width,
            height,
            pixel_size_um,
            SpatialOrigin::default(),
        )
    }

    /// Develop row-major linear sRGB pixels on a named source sampling grid.
    #[cfg(test)]
    pub fn develop_negative_buffer_at(
        &self,
        linear_srgb: &[[f64; 3]],
        width: usize,
        height: usize,
        pixel_size_um: f64,
        origin: SpatialOrigin,
    ) -> Vec<[f64; 3]> {
        let mut pixels = linear_srgb.to_vec();
        self.develop_negative_in_place_cancellable(
            &mut pixels,
            width,
            height,
            pixel_size_um,
            origin,
            &AtomicBool::new(false),
        )
        .expect("negative development without cancellation");
        pixels
    }

    pub(crate) fn develop_negative_in_place_cancellable(
        &self,
        pixels: &mut [Channels],
        width: usize,
        height: usize,
        pixel_size_um: f64,
        origin: SpatialOrigin,
        cancelled: &AtomicBool,
    ) -> Option<()> {
        check_cancelled(cancelled).ok()?;
        assert_eq!(width.checked_mul(height), Some(pixels.len()));
        if pixels.is_empty() || !self.has_active_film_spatial_effects() {
            return map_pixels(pixels, cancelled, |pixel| self.develop_negative(pixel));
        }
        self.map_film_raw_exposure_in_place(pixels, cancelled)?;
        assert!(pixel_size_um.is_finite() && pixel_size_um > 0.0);
        if self.spatial.has_active_camera_diffusion() {
            diffusion::apply_cancellable(
                pixels,
                width,
                height,
                self.spatial.camera_diffusion,
                pixel_size_um,
                [width as u32, height as u32],
                diffusion::BoundaryReflect::ALL,
                cancelled,
            )?;
        }
        spatial::apply_cancellable(
            pixels,
            width,
            height,
            self.spatial,
            self.film,
            pixel_size_um,
            cancelled,
        )?;
        if self.spatial.has_active_dir_diffusion() {
            map_pixels(pixels, cancelled, |pixel| self.film_raw_to_log(pixel))?;
            self.diffuse_negative_density_cancellable(
                pixels,
                width,
                height,
                pixel_size_um,
                cancelled,
            )?;
        } else {
            map_pixels(pixels, cancelled, |pixel| {
                self.negative_density(self.film_raw_to_log(pixel))
            })?;
        }
        if let Some(grain) = &self.grain {
            grain.apply_cancellable(
                pixels,
                width,
                height,
                pixel_size_um,
                origin,
                self.effect_seed(),
                cancelled,
            )?;
        }
        check_cancelled(cancelled).ok()
    }

    /// Develop a padded spatial tile and progressively crop its halo after each
    /// spatial stage so downstream stages (especially grain) never compute work
    /// outside their own receptive field.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn develop_negative_tile_cancellable(
        &self,
        mut pixels: Vec<Channels>,
        padded: [u32; 4],    // [x, y, width, height] in sample-grid coords
        interior: [u32; 4],  // [x, y, width, height] inside padded
        full_dims: [u32; 2], // [width, height] of the full sample grid
        pixel_size_um: f64,
        grid_origin: SpatialOrigin, // origin of sample-grid (0, 0)
        cancelled: &AtomicBool,
    ) -> Option<Vec<Channels>> {
        check_cancelled(cancelled).ok()?;
        let [mut rx, mut ry, mut rw, mut rh] = padded;
        let [ix, iy, iw, ih] = interior;
        assert_eq!((rw as usize).checked_mul(rh as usize), Some(pixels.len()));
        if pixels.is_empty() || !self.has_active_film_spatial_effects() {
            pixels = crop_channels(
                pixels,
                rw as usize,
                (ix - rx) as usize,
                (iy - ry) as usize,
                iw as usize,
                ih as usize,
                cancelled,
            )?;
            map_pixels(&mut pixels, cancelled, |pixel| self.develop_negative(pixel))?;
            return Some(pixels);
        }
        assert!(pixel_size_um.is_finite() && pixel_size_um > 0.0);

        // Stage 1: linear film raw + camera diffusion.
        self.map_film_raw_exposure_in_place(&mut pixels, cancelled)?;
        if self.spatial.has_active_camera_diffusion() {
            diffusion::apply_cancellable(
                &mut pixels,
                rw as usize,
                rh as usize,
                self.spatial.camera_diffusion,
                pixel_size_um,
                full_dims,
                diffusion::BoundaryReflect::for_tile([rx, ry, rw, rh], full_dims),
                cancelled,
            )?;
            let keep = self.post_camera_spatial_padding_px(pixel_size_um);
            let nx = ix.saturating_sub(keep).max(rx);
            let ny = iy.saturating_sub(keep).max(ry);
            let nw = (ix + iw).saturating_add(keep).min(rx + rw) - nx;
            let nh = (iy + ih).saturating_add(keep).min(ry + rh) - ny;
            pixels = crop_channels(
                pixels,
                rw as usize,
                (nx - rx) as usize,
                (ny - ry) as usize,
                nw as usize,
                nh as usize,
                cancelled,
            )?;
            rx = nx;
            ry = ny;
            rw = nw;
            rh = nh;
        }
        self.develop_post_camera_tile_cancellable(
            pixels,
            [rx, ry, rw, rh],
            interior,
            pixel_size_um,
            grid_origin,
            cancelled,
        )
    }

    #[inline]
    pub(crate) fn film_raw_exposure(&self, linear_srgb: Channels) -> Channels {
        let exposed = linear_srgb.map(|value| value * self.auto_exposure_scale);
        if exposed.into_iter().any(f64::is_infinite) && linear_srgb.into_iter().all(f64::is_finite)
        {
            // Apply both gains before restoring the scene magnitude so a lower
            // camera EV can still offset a high auto exposure.
            let (normalized, magnitude) = normalize_channels(linear_srgb);
            return self.film.raw(normalized).map(|raw| {
                scale_film_raw(
                    raw * self.auto_exposure_scale * self.camera_scale,
                    magnitude,
                )
            });
        }
        self.film
            .raw(exposed)
            .map(|raw| scale_film_raw(raw, self.camera_scale))
    }

    pub(crate) fn map_film_raw_exposure_in_place(
        &self,
        pixels: &mut [Channels],
        cancelled: &AtomicBool,
    ) -> Option<()> {
        map_pixels(pixels, cancelled, |pixel| self.film_raw_exposure(pixel))
    }

    pub(crate) fn camera_diffusion_progress_steps(
        &self,
        out_dims: [u32; 2],
        full_dims: [u32; 2],
        pixel_size_um: f64,
    ) -> u64 {
        diffusion::windowed_progress_steps(
            out_dims,
            self.active_camera_diffusion(),
            pixel_size_um,
            full_dims,
        )
    }

    pub(crate) fn enlarger_diffusion_progress_steps(
        &self,
        out_dims: [u32; 2],
        full_dims: [u32; 2],
        pixel_size_um: f64,
    ) -> u64 {
        diffusion::windowed_progress_steps(
            out_dims,
            self.active_enlarger_diffusion(),
            pixel_size_um,
            full_dims,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn diffuse_camera_windowed_with_progress_cancellable<S: Sync>(
        &self,
        out_rect: [u32; 4],
        full_dims: [u32; 2],
        pixel_size_um: f64,
        cancelled: &AtomicBool,
        prepare_window: impl FnMut([u32; 4], &AtomicBool) -> Option<S>,
        sample: impl Fn(&S, u32, u32) -> Channels + Sync,
        on_step: &mut dyn FnMut(),
    ) -> Option<Vec<Channels>> {
        diffusion::convolve_windowed_with_progress_cancellable(
            out_rect,
            self.active_camera_diffusion(),
            pixel_size_um,
            full_dims,
            cancelled,
            prepare_window,
            sample,
            on_step,
        )
    }

    /// Run post-camera-diffusion film spatial stages (scatter & halation, DIR coupler
    /// development, stochastic dye-cloud grain) on `raw_pixels` covering `padded` and
    /// progressively crop halos down to `interior`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn develop_post_camera_tile_cancellable(
        &self,
        pixels: Vec<Channels>,
        padded: [u32; 4],
        interior: [u32; 4],
        pixel_size_um: f64,
        grid_origin: SpatialOrigin,
        cancelled: &AtomicBool,
    ) -> Option<Vec<Channels>> {
        self.develop_post_camera_tile_with_progress_cancellable(
            pixels,
            padded,
            interior,
            pixel_size_um,
            grid_origin,
            cancelled,
            &mut || {},
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn develop_post_camera_tile_with_progress_cancellable(
        &self,
        mut pixels: Vec<Channels>,
        padded: [u32; 4],
        interior: [u32; 4],
        pixel_size_um: f64,
        grid_origin: SpatialOrigin,
        cancelled: &AtomicBool,
        on_step: &mut dyn FnMut(),
    ) -> Option<Vec<Channels>> {
        check_cancelled(cancelled).ok()?;
        let [mut rx, mut ry, mut rw, mut rh] = padded;
        let [ix, iy, iw, ih] = interior;
        assert_eq!((rw as usize).checked_mul(rh as usize), Some(pixels.len()));
        if pixels.is_empty() {
            return Some(pixels);
        }
        let grain_pad = self
            .grain
            .as_ref()
            .map_or(0, |grain| grain.padding_px(pixel_size_um));

        let shrink = |pixels: Vec<Channels>,
                      rx: &mut u32,
                      ry: &mut u32,
                      rw: &mut u32,
                      rh: &mut u32,
                      keep_pad: u32| {
            let nx = ix.saturating_sub(keep_pad).max(*rx);
            let ny = iy.saturating_sub(keep_pad).max(*ry);
            let nright = (ix + iw).saturating_add(keep_pad).min(*rx + *rw);
            let nbottom = (iy + ih).saturating_add(keep_pad).min(*ry + *rh);
            let nw = nright - nx;
            let nh = nbottom - ny;
            if nx == *rx && ny == *ry && nw == *rw && nh == *rh {
                return Some(pixels);
            }
            let cropped = crop_channels(
                pixels,
                *rw as usize,
                (nx - *rx) as usize,
                (ny - *ry) as usize,
                nw as usize,
                nh as usize,
                cancelled,
            )?;
            *rx = nx;
            *ry = ny;
            *rw = nw;
            *rh = nh;
            Some(cropped)
        };

        spatial::apply_cancellable(
            &mut pixels,
            rw as usize,
            rh as usize,
            self.spatial,
            self.film,
            pixel_size_um,
            cancelled,
        )?;
        on_step();

        // Stage 2: log exposure + DIR coupler development (point-wise or diffused).
        if self.spatial.has_active_dir_diffusion() {
            // Keep the full developed window for the recursive DIR filter.
            // Cropping the halation/scatter halo first moves the filter boundary inward.
            map_pixels(&mut pixels, cancelled, |pixel| self.film_raw_to_log(pixel))?;
            self.diffuse_negative_density_cancellable(
                &mut pixels,
                rw as usize,
                rh as usize,
                pixel_size_um,
                cancelled,
            )?;
            // Shrink to the grain halo only before running stochastic grain.
            pixels = shrink(pixels, &mut rx, &mut ry, &mut rw, &mut rh, grain_pad)?;
        } else {
            // Shrink to the grain halo before point-wise development and grain.
            pixels = shrink(pixels, &mut rx, &mut ry, &mut rw, &mut rh, grain_pad)?;
            map_pixels(&mut pixels, cancelled, |pixel| {
                self.negative_density(self.film_raw_to_log(pixel))
            })?;
        }
        on_step();

        // Stage 3: film grain & dye clouds.
        if let Some(grain) = &self.grain {
            let origin = SpatialOrigin {
                x: grid_origin.x + rx * grid_origin.coord_step,
                y: grid_origin.y + ry * grid_origin.coord_step,
                coord_step: grid_origin.coord_step,
            };
            grain.apply_cancellable(
                &mut pixels,
                rw as usize,
                rh as usize,
                pixel_size_um,
                origin,
                self.effect_seed(),
                cancelled,
            )?;
        }
        on_step();

        // Final crop to the requested interior rectangle.
        shrink(pixels, &mut rx, &mut ry, &mut rw, &mut rh, 0)
    }

    pub(crate) fn develop_negative(&self, linear_srgb: Channels) -> Channels {
        self.negative_density(self.film_log_exposure(linear_srgb))
    }

    pub(crate) fn print_negative(&self, film_density: Channels) -> Channels {
        self.print_negative_with_glare(film_density, None)
    }

    pub(crate) fn print_glare_field_cancellable(
        &self,
        grid_origin: SpatialOrigin,
        grid_size: [u32; 2],
        x: Range<u32>,
        y: Range<u32>,
        cancelled: &AtomicBool,
    ) -> Option<Option<GlareField>> {
        check_cancelled(cancelled).ok()?;
        if self.has_active_print_glare() {
            GlareField::new_cancellable(
                self.spatial,
                self.effect_seed,
                grid_origin,
                grid_size,
                x,
                y,
                cancelled,
            )
            .map(Some)
        } else {
            Some(None)
        }
    }

    pub(crate) fn print_negative_with_glare(
        &self,
        film_density: Channels,
        glare_amount: Option<f64>,
    ) -> Channels {
        // Preview always uses the same sRGB transfer function.
        encode_scan(self.linear_output(film_density, glare_amount))
    }

    pub(crate) fn linear_output(
        &self,
        film_density: Channels,
        glare_amount: Option<f64>,
    ) -> Channels {
        self.preview_gamut
            .compress(self.scan_negative(film_density, glare_amount))
    }

    pub fn print_negative_with_output(
        &self,
        film_density: [f64; 3],
        glare_amount: Option<f64>,
        output: &OutputTransform,
    ) -> [f64; 3] {
        output.encode_rgb(self.linear_output_in(film_density, glare_amount, output))
    }

    pub(crate) fn linear_output_in(
        &self,
        film_density: Channels,
        glare_amount: Option<f64>,
        output: &OutputTransform,
    ) -> Channels {
        output.to_linear_rgb(
            self.scan_negative_xyz(film_density, glare_amount),
            self.viewing_illuminant,
        )
    }

    /// Expose a developed negative tile through the enlarger, apply enlarger diffusion
    /// on the linear paper irradiance before log10/paper development, and crop to `interior`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn expose_and_diffuse_print_cancellable(
        &self,
        densities: &[Channels],
        padded: [u32; 4],
        interior: [u32; 4],
        full_dims: [u32; 2],
        pixel_size_um: f64,
        cancelled: &AtomicBool,
    ) -> Option<Vec<Channels>> {
        check_cancelled(cancelled).ok()?;
        let OutputStage::Print { printer, .. } = &self.output else {
            return None;
        };
        let [rx, ry, rw, rh] = padded;
        let [ix, iy, iw, ih] = interior;
        assert_eq!(
            (rw as usize).checked_mul(rh as usize),
            Some(densities.len())
        );
        let mut raw = vec![[0.0; 3]; densities.len()];
        raw.par_chunks_mut(256)
            .zip(densities.par_chunks(256))
            .try_for_each(|(out, input)| {
                check_cancelled(cancelled)?;
                for (dst, &density) in out.iter_mut().zip(input) {
                    *dst = printer.print_linear_exposure(density);
                }
                Ok::<_, ()>(())
            })
            .ok()?;
        diffusion::apply_cancellable(
            &mut raw,
            rw as usize,
            rh as usize,
            self.active_enlarger_diffusion(),
            pixel_size_um,
            full_dims,
            diffusion::BoundaryReflect::for_tile(padded, full_dims),
            cancelled,
        )?;
        if padded == interior {
            return Some(raw);
        }
        crop_channels(
            raw,
            rw as usize,
            (ix - rx) as usize,
            (iy - ry) as usize,
            iw as usize,
            ih as usize,
            cancelled,
        )
    }

    #[inline]
    pub(crate) fn print_linear_exposure(&self, film_density: Channels) -> Option<Channels> {
        let OutputStage::Print { printer, .. } = &self.output else {
            return None;
        };
        Some(printer.print_linear_exposure(film_density))
    }

    pub(crate) fn map_print_linear_exposure_in_place(
        &self,
        pixels: &mut [Channels],
        cancelled: &AtomicBool,
    ) -> Option<()> {
        let OutputStage::Print { printer, .. } = &self.output else {
            return None;
        };
        map_pixels(pixels, cancelled, |density| {
            printer.print_linear_exposure(density)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn expose_and_diffuse_print_owned_cancellable(
        &self,
        densities: std::sync::Arc<Vec<Channels>>,
        padded: [u32; 4],
        interior: [u32; 4],
        full_dims: [u32; 2],
        pixel_size_um: f64,
        cancelled: &AtomicBool,
    ) -> Option<Vec<Channels>> {
        match std::sync::Arc::try_unwrap(densities) {
            Ok(mut raw) => {
                check_cancelled(cancelled).ok()?;
                let [rx, ry, rw, rh] = padded;
                let [ix, iy, iw, ih] = interior;
                assert_eq!((rw as usize).checked_mul(rh as usize), Some(raw.len()));
                self.map_print_linear_exposure_in_place(&mut raw, cancelled)?;
                diffusion::apply_cancellable(
                    &mut raw,
                    rw as usize,
                    rh as usize,
                    self.active_enlarger_diffusion(),
                    pixel_size_um,
                    full_dims,
                    diffusion::BoundaryReflect::for_tile(padded, full_dims),
                    cancelled,
                )?;
                if padded == interior {
                    return Some(raw);
                }
                crop_channels(
                    raw,
                    rw as usize,
                    (ix - rx) as usize,
                    (iy - ry) as usize,
                    iw as usize,
                    ih as usize,
                    cancelled,
                )
            }
            Err(shared) => self.expose_and_diffuse_print_cancellable(
                &shared,
                padded,
                interior,
                full_dims,
                pixel_size_um,
                cancelled,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[cfg(test)]
    pub(crate) fn diffuse_enlarger_windowed_cancellable<S: Sync>(
        &self,
        out_rect: [u32; 4],
        full_dims: [u32; 2],
        pixel_size_um: f64,
        cancelled: &AtomicBool,
        prepare_window: impl FnMut([u32; 4], &AtomicBool) -> Option<S>,
        sample: impl Fn(&S, u32, u32) -> Channels + Sync,
    ) -> Option<Vec<Channels>> {
        self.diffuse_enlarger_windowed_with_progress_cancellable(
            out_rect,
            full_dims,
            pixel_size_um,
            cancelled,
            prepare_window,
            sample,
            &mut || {},
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn diffuse_enlarger_windowed_with_progress_cancellable<S: Sync>(
        &self,
        out_rect: [u32; 4],
        full_dims: [u32; 2],
        pixel_size_um: f64,
        cancelled: &AtomicBool,
        prepare_window: impl FnMut([u32; 4], &AtomicBool) -> Option<S>,
        sample: impl Fn(&S, u32, u32) -> Channels + Sync,
        on_step: &mut dyn FnMut(),
    ) -> Option<Vec<Channels>> {
        if !matches!(self.output, OutputStage::Print { .. }) {
            return None;
        }
        diffusion::convolve_windowed_with_progress_cancellable(
            out_rect,
            self.active_enlarger_diffusion(),
            pixel_size_um,
            full_dims,
            cancelled,
            prepare_window,
            sample,
            on_step,
        )
    }

    pub(crate) fn linear_output_from_print_raw(
        &self,
        print_raw: Channels,
        glare_amount: Option<f64>,
    ) -> Channels {
        self.preview_gamut.compress(matrix_vector(
            self.preview_scan_to_rgb,
            self.scan_print_raw_xyz(print_raw, glare_amount),
        ))
    }

    pub(crate) fn linear_output_from_print_raw_in(
        &self,
        print_raw: Channels,
        glare_amount: Option<f64>,
        output: &OutputTransform,
    ) -> Channels {
        output.to_linear_rgb(
            self.scan_print_raw_xyz(print_raw, glare_amount),
            self.viewing_illuminant,
        )
    }

    fn scan_print_raw_xyz(&self, print_raw: Channels, glare_amount: Option<f64>) -> Channels {
        let correct = |xyz| {
            self.color_reference
                .map_or(xyz, |correction| correction.apply(xyz))
        };
        match &self.output {
            OutputStage::Print { printer, scanner } => {
                let print_log = print_raw.map(log_exposure);
                let mut xyz = correct(scan_xyz(scanner, printer.paper_density(print_log)));
                if let Some(amount) = glare_amount {
                    xyz = printer.paper.add_glare(xyz, amount);
                }
                xyz
            }
            OutputStage::DirectScan { scanner } => correct(scan_xyz(scanner, print_raw)),
        }
    }

    fn scan_negative(&self, film_density: Channels, glare_amount: Option<f64>) -> Channels {
        matrix_vector(
            self.preview_scan_to_rgb,
            self.scan_negative_xyz(film_density, glare_amount),
        )
    }

    fn scan_negative_xyz(&self, film_density: Channels, glare_amount: Option<f64>) -> Channels {
        let correct = |xyz| {
            self.color_reference
                .map_or(xyz, |correction| correction.apply(xyz))
        };
        match &self.output {
            OutputStage::Print { printer, scanner } => {
                let print_log = printer.print_log_exposure(film_density);
                let mut xyz = correct(scan_xyz(scanner, printer.paper_density(print_log)));
                if let Some(amount) = glare_amount {
                    xyz = printer.paper.add_glare(xyz, amount);
                }
                xyz
            }
            OutputStage::DirectScan { scanner } => correct(scan_xyz(scanner, film_density)),
        }
    }

    fn film_log_exposure(&self, linear_srgb: Channels) -> Channels {
        self.film_raw_to_log(self.film_raw_exposure(linear_srgb))
    }

    fn film_raw_to_log(&self, raw: Channels) -> Channels {
        raw.map(|value| log_exposure(value * self.filming_bw_scale))
    }

    fn negative_density(&self, film_log: Channels) -> Channels {
        let silver = self.silver_density(film_log);
        let corrected = array::from_fn(|c| film_log[c] - inhibitor(&self.film.couplers, silver, c));
        interpolate(&self.film_curve_before_couplers, corrected)
    }

    fn silver_density(&self, film_log: Channels) -> Channels {
        let nominal = interpolate(&self.film_curve, film_log);
        if self.film.positive {
            array::from_fn(|c| self.film_maxima[c] - nominal[c])
        } else {
            nominal
        }
    }

    fn diffuse_negative_density_cancellable(
        &self,
        log_raw: &mut [Channels],
        width: usize,
        height: usize,
        pixel_um: f64,
        cancelled: &AtomicBool,
    ) -> Option<()> {
        check_cancelled(cancelled).ok()?;
        const CHUNK: usize = 256;
        let mut silver = vec![[0.0; 3]; log_raw.len()];
        silver
            .par_chunks_mut(CHUNK)
            .zip(log_raw.par_chunks(CHUNK))
            .try_for_each(|(out, input)| {
                check_cancelled(cancelled)?;
                for (out, &pixel) in out.iter_mut().zip(input) {
                    *out = self.silver_density(pixel);
                }
                Ok::<_, ()>(())
            })
            .ok()?;
        let mut correction = vec![0.0; log_raw.len()];
        let scale = self.spatial.dir_diffusion_scale / pixel_um;
        for c in 0..3 {
            correction
                .par_chunks_mut(CHUNK)
                .zip(silver.par_chunks(CHUNK))
                .try_for_each(|(out, input)| {
                    check_cancelled(cancelled)?;
                    for (out, &pixel) in out.iter_mut().zip(input) {
                        *out = inhibitor(&self.film.couplers, pixel, c);
                    }
                    Ok::<_, ()>(())
                })
                .ok()?;
            let diffused = spatial::diffuse_dir_correction_cancellable(
                &mut correction,
                width,
                height,
                scale,
                cancelled,
            )?;
            log_raw
                .par_chunks_mut(CHUNK)
                .zip(diffused.par_chunks(CHUNK))
                .try_for_each(|(pixels, values)| {
                    check_cancelled(cancelled)?;
                    for (pixel, &value) in pixels.iter_mut().zip(values) {
                        pixel[c] = interpolate_at(
                            &self.film_curve_before_couplers,
                            pixel[c] - value,
                            0,
                            c + 1,
                        );
                    }
                    Ok::<_, ()>(())
                })
                .ok()?;
        }
        check_cancelled(cancelled).ok()
    }
}

pub(crate) fn check_cancelled(cancelled: &AtomicBool) -> Result<(), ()> {
    (!cancelled.load(Ordering::Relaxed)).then_some(()).ok_or(())
}

fn map_pixels(
    pixels: &mut [Channels],
    cancelled: &AtomicBool,
    map: impl Fn(Channels) -> Channels + Sync,
) -> Option<()> {
    pixels
        .par_chunks_mut(256)
        .try_for_each(|chunk| {
            check_cancelled(cancelled)?;
            for pixel in chunk {
                *pixel = map(*pixel);
            }
            Ok::<_, ()>(())
        })
        .ok()?;
    check_cancelled(cancelled).ok()
}

pub(crate) fn crop_channels(
    pixels: Vec<Channels>,
    width: usize,
    offset_x: usize,
    offset_y: usize,
    new_width: usize,
    new_height: usize,
    cancelled: &AtomicBool,
) -> Option<Vec<Channels>> {
    check_cancelled(cancelled).ok()?;
    if offset_x == 0 && offset_y == 0 && new_width == width && new_height * width == pixels.len() {
        return Some(pixels);
    }
    let mut cropped = Vec::with_capacity(new_width * new_height);
    for row in offset_y..offset_y + new_height {
        check_cancelled(cancelled).ok()?;
        let start = row * width + offset_x;
        cropped.extend_from_slice(&pixels[start..start + new_width]);
    }
    Some(cropped)
}

impl PaperCalibration {
    fn add_glare(&self, xyz: Channels, amount: f64) -> Channels {
        array::from_fn(|c| xyz[c] + amount * self.illuminant_xyz[c])
    }
}

impl Printer {
    fn new(settings: Settings, film: &FilmCalibration, camera_scale: f64) -> Result<Self, String> {
        settings.validate_print_effects()?;
        let paper = PAPER_CALIBRATIONS
            .get(settings.paper)
            .ok_or_else(|| format!("Unknown paper index {}", settings.paper))?;
        if !SUPPORTED_EXPOSURE_EV.contains(&settings.print_ev) {
            return Err("Print exposure is outside the supported range".into());
        }
        let print_scale = settings.print_ev.exp2();
        if !settings.magenta.is_finite() || !settings.yellow.is_finite() {
            return Err("Enlarger filter shifts must be finite".into());
        }
        let neutral = NEUTRAL_FILTERS[settings.film][settings.paper];
        let filter_transmission = filter_transmission(neutral, settings.magenta, settings.yellow);
        if !filter_transmission
            .into_iter()
            .all(|value| value.is_finite())
        {
            return Err("Enlarger filter shift is outside the supported range".into());
        }
        let enlarger = film
            .dyes
            .iter()
            .map(|&(index, dyes)| {
                let light = filtered_enlarger_light(index, filter_transmission);
                SpectralBand::new(dyes, paper.sensitivity[index], light)
            })
            .collect::<Vec<_>>();

        // Normalize around 18.4% gray using the stock curve before per-pixel
        // DIR development. Compensation applies camera EV to the reference gray.
        let midgray_scale = if settings.print_exposure_compensation {
            camera_scale
        } else {
            1.0
        };
        let midgray_raw = film.raw([0.184 * midgray_scale; 3]);
        let midgray_density = interpolate(film.curve, midgray_raw.map(log_exposure));
        let midgray_print = integrate(&enlarger, midgray_density);
        let mean_log = midgray_print.map(|raw| raw.max(EXPOSURE_FLOOR).ln());
        let print_normalization = (-(mean_log[0] + mean_log[1] + mean_log[2]) / 3.0).exp();
        if !print_normalization.is_finite()
            || print_normalization == 0.0
            || !enlarger.iter().all(SpectralBand::has_finite_weights)
        {
            return Err("Enlarger exposure is outside the supported range".into());
        }

        let paper_curve = if settings.print_curve_morph.is_default() {
            Cow::Borrowed(paper.curve.as_slice())
        } else {
            Cow::Owned(morph::paper_curve(paper, settings.print_curve_morph))
        };
        Ok(Self {
            paper,
            paper_curve,
            print_scale,
            bw_print_scale: 1.0,
            print_normalization,
            enlarger,
            raw_preflash: raw_preflash(settings.preflash, film, paper, neutral),
        })
    }

    fn enlarger_raw(&self, negative: Channels) -> Channels {
        let raw = integrate(&self.enlarger, negative);
        array::from_fn(|c| {
            let preflashed = raw[c] * self.print_normalization + self.raw_preflash[c];
            preflashed.max(0.0) + EXPOSURE_FLOOR
        })
    }

    fn enlarger_log_raw(&self, negative: Channels) -> Channels {
        self.enlarger_raw(negative).map(f64::log10)
    }

    fn print_linear_exposure(&self, negative: Channels) -> Channels {
        self.enlarger_raw(negative)
            .map(|normalized| normalized * self.print_scale * self.bw_print_scale)
    }

    fn print_log_exposure(&self, negative: Channels) -> Channels {
        self.print_linear_exposure(negative).map(log_exposure)
    }

    fn paper_density(&self, print_log: Channels) -> Channels {
        interpolate(&self.paper_curve, print_log)
    }
}

fn filter_transmission([cyan, magenta, yellow]: Channels, m_shift: f64, y_shift: f64) -> Channels {
    [cyan, magenta + m_shift, yellow + y_shift].map(|cc| (-cc * LN_10 / 100.0).exp())
}

fn filtered_enlarger_light(index: usize, filter_transmission: Channels) -> f64 {
    let [lamp, cyan, magenta, yellow] = ENLARGER[index];
    let filter = [cyan, magenta, yellow];
    let transmission = (0..3)
        .map(|c| 1.0 - (1.0 - filter[c]) * (1.0 - filter_transmission[c]))
        .product::<f64>();
    lamp * transmission
}

fn raw_preflash(
    settings: PreflashSettings,
    film: &FilmCalibration,
    paper: &PaperCalibration,
    neutral: Channels,
) -> Channels {
    let mut raw = [0.0; 3];
    if settings.is_active() {
        let transmission = filter_transmission(neutral, settings.magenta, settings.yellow);
        for &(band, base_density) in film.base_density {
            let light = 10.0_f64.powf(-base_density) * filtered_enlarger_light(band, transmission);
            for (total, sensitivity) in raw.iter_mut().zip(paper.sensitivity[band]) {
                *total += light * sensitivity;
            }
        }
        raw = raw.map(|value| value * settings.exposure);
    }
    raw
}

fn build_scanner(bands: &[([f64; 4], Channels)]) -> Vec<SpectralBand> {
    bands
        .iter()
        .map(|&(dyes, weights)| SpectralBand::new(dyes, weights, 1.0))
        .collect()
}

fn scan_xyz(scanner: &[SpectralBand], density: Channels) -> Channels {
    integrate(scanner, density).map(|value| value.max(0.0) + EXPOSURE_FLOOR)
}

impl FilmCalibration {
    fn raw(&self, linear_srgb: Channels) -> Channels {
        let mut xyz = matrix_vector(&self.input_to_xyz, linear_srgb);
        let mut brightness = xyz[0] + xyz[1] + xyz[2];
        let mut magnitude = 1.0;
        if !brightness.is_finite()
            && linear_srgb.into_iter().all(f64::is_finite)
            && linear_srgb.into_iter().any(|value| value > 0.0)
        {
            // Chromaticity is independent of the overall scale.
            let (normalized, scale) = normalize_channels(linear_srgb);
            xyz = matrix_vector(&self.input_to_xyz, normalized);
            brightness = xyz[0] + xyz[1] + xyz[2];
            magnitude = scale;
        }
        if !brightness.is_finite() || brightness <= 0.0 {
            return [0.0; 3];
        }
        let divisor = brightness.max(EXPOSURE_FLOOR / magnitude);
        let x = xyz[0] / divisor;
        let y = xyz[1] / divisor;
        // Hanatos maps the CIE xy triangle to a square before interpolation.
        let one_minus_x = 1.0 - x;
        let u = (one_minus_x * one_minus_x).clamp(0.0, 1.0);
        let v = (y / one_minus_x.max(EXPOSURE_FLOOR)).clamp(0.0, 1.0);
        self.interpolate_tc(u, v)
            .map(|raw| scale_film_raw(raw * brightness, magnitude))
    }

    fn interpolate_tc(&self, u: f64, v: f64) -> Channels {
        let x = cubic_samples(u);
        let y = cubic_samples(v);
        let mut raw = [0.0; 3];
        let mut weight_sum = 0.0;
        for (i, wx) in x {
            for (j, wy) in y {
                let weight = wx * wy;
                weight_sum += weight;
                let sample = (i * TC_SIZE + j) * 3;
                for (channel, value) in raw.iter_mut().enumerate() {
                    *value += weight * read_f32(self.tc_lut, sample + channel);
                }
            }
        }
        raw.map(|value| value / weight_sum)
    }
}

fn normalize_channels(channels: Channels) -> (Channels, f64) {
    let magnitude = channels.map(f64::abs).into_iter().fold(0.0, f64::max);
    (channels.map(|value| value / magnitude), magnitude)
}

fn scale_film_raw(raw: f64, scale: f64) -> f64 {
    (raw * scale).clamp(-MAX_FILM_RAW, MAX_FILM_RAW)
}

fn cubic_samples(coordinate: f64) -> [(usize, f64); 4] {
    let coordinate = coordinate * (TC_SIZE - 1) as f64;
    let base = (coordinate as usize).min(TC_SIZE - 2);
    let fraction = coordinate - base as f64;
    array::from_fn(|i| {
        let index = (base + i) as isize - 1;
        let last = (TC_SIZE - 1) as isize;
        let reflected = if index > last {
            2 * last - index
        } else {
            index.abs()
        };
        (
            reflected as usize,
            mitchell_netravali(fraction + 1.0 - i as f64),
        )
    })
}

// Mitchell–Netravali with B = C = 1/3.
fn mitchell_netravali(offset: f64) -> f64 {
    let x = offset.abs();
    if x < 1.0 {
        ((7.0 * x - 12.0) * x * x + 16.0 / 3.0) / 6.0
    } else if x < 2.0 {
        (((-7.0 / 3.0 * x + 12.0) * x - 20.0) * x + 32.0 / 3.0) / 6.0
    } else {
        0.0
    }
}

fn film_curves(stock: &Curve, couplers: &Matrix, positive: bool) -> (Curve, Curve, Channels) {
    let mut minima = [f64::INFINITY; 3];
    let mut maxima = [f64::NEG_INFINITY; 3];
    for row in stock {
        for c in 0..3 {
            minima[c] = minima[c].min(row[c + 1]);
            maxima[c] = maxima[c].max(row[c + 1]);
        }
    }
    let maxima: Channels = array::from_fn(|c| maxima[c] - minima[c]);
    let nominal =
        stock.map(|[exposure, c, m, y]| [exposure, c - minima[0], m - minima[1], y - minima[2]]);
    let mut before = nominal;
    for c in 0..3 {
        let shifted = nominal.map(|[x, cyan, magenta, yellow]| {
            let density = [cyan, magenta, yellow];
            let silver = if positive {
                array::from_fn(|i| maxima[i] - density[i])
            } else {
                density
            };
            [x - inhibitor(couplers, silver, c), density[c]]
        });
        for row in &mut before {
            // Negating the density before and after interpolation, as NumPy
            // does for reversal film, leaves the same interpolated value.
            row[c + 1] = interpolate_at(&shifted, row[0], 0, 1);
        }
    }
    (nominal, before, maxima)
}

fn inhibitor(couplers: &Matrix, density: Channels, receiver: usize) -> f64 {
    density[0] * couplers[0][receiver]
        + density[1] * couplers[1][receiver]
        + density[2] * couplers[2][receiver]
}

fn interpolate(curve: &[[f64; 4]], exposure: Channels) -> Channels {
    array::from_fn(|c| interpolate_at(curve, exposure[c], 0, c + 1))
}

fn interpolate_at<const C: usize>(rows: &[[f64; C]], x: f64, axis: usize, channel: usize) -> f64 {
    let index = rows.partition_point(|row| row[axis] <= x);
    if index == 0 {
        return rows[0][channel];
    }
    if index == rows.len() {
        return rows[index - 1][channel];
    }
    let lo = rows[index - 1];
    let hi = rows[index];
    lo[channel] + (hi[channel] - lo[channel]) * ((x - lo[axis]) / (hi[axis] - lo[axis]))
}

impl SpectralBand {
    fn new([cyan, magenta, yellow, base]: [f64; 4], response: Channels, light: f64) -> Self {
        // The unexposed base density is constant and can be folded into the
        // integration weights once when settings change.
        let incident = light * (-base * LN_10).exp();
        Self {
            dyes: [cyan, magenta, yellow].map(|dye| -LN_10 * dye),
            weights: response.map(|weight| incident * weight),
        }
    }

    fn has_finite_weights(&self) -> bool {
        self.weights.into_iter().all(f64::is_finite)
    }
}

fn integrate(bands: &[SpectralBand], density: Channels) -> Channels {
    let mut sum = [0.0; 3];
    for band in bands {
        let transmitted = dot(band.dyes, density).exp();
        for (total, weight) in sum.iter_mut().zip(band.weights) {
            *total += weight * transmitted;
        }
    }
    sum
}

fn log_exposure(raw: f64) -> f64 {
    (raw.max(0.0) + EXPOSURE_FLOOR).log10()
}

fn dot([a, b, c]: Channels, [x, y, z]: Channels) -> f64 {
    a * x + b * y + c * z
}

fn matrix_vector(matrix: &Matrix, values: Channels) -> Channels {
    matrix.map(|row| dot(row, values))
}

fn read_f32(table: &[u8], index: usize) -> f64 {
    let start = index * size_of::<f32>();
    f32::from_le_bytes(table[start..start + size_of::<f32>()].try_into().unwrap()) as f64
}

pub(crate) fn encode_scan(linear: Channels) -> Channels {
    // The reference encodes through its published sRGB matrices, whose rounded
    // coefficients compose to a near-identity matrix.
    matrix_vector(&OUTPUT_CALIBRATIONS[0].encoding_matrix, linear).map(encode_srgb)
}

fn encoding_curve(color_space: OutputColorSpace) -> fn(f64) -> f64 {
    match color_space {
        OutputColorSpace::Srgb | OutputColorSpace::DisplayP3 => encode_srgb,
        OutputColorSpace::AdobeRgb => |v| signed_power(v, 256.0 / 563.0),
        OutputColorSpace::Rec2020 => |v| {
            if v < 0.018 {
                4.5 * v
            } else {
                1.099 * signed_power(v, 0.45) - 0.099
            }
        },
        OutputColorSpace::ProPhotoRgb => |v| {
            if v < 1.0 / 512.0 {
                16.0 * v
            } else {
                signed_power(v, 1.0 / 1.8)
            }
        },
    }
}

pub(crate) fn encode_srgb(linear: f64) -> f64 {
    if linear <= 0.003_130_8 {
        12.92 * linear
    } else {
        1.055 * linear.powf(1.0 / 2.4) - 0.055
    }
}
