//! Pure, short-lived projections of settings and existing session/shell facts.
//! No session state, engine semantics, transactions, effects, async result handling
//! or shortcut dispatch belong here.

use crate::engine::{FILM_INFOS, FilmKind, OutputPath, Settings};

#[cfg(test)]
mod tests;

pub(super) fn scanner_bw_applicable(output_path: OutputPath, film_kind: FilmKind) -> bool {
    output_path == OutputPath::Print || film_kind == FilmKind::Positive
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct InspectorPolicy {
    pub print_enabled: bool,
    pub preflash_filters_enabled: bool,
    pub spatial_enabled: bool,
    pub camera_diffusion_controls_enabled: bool,
    pub halation_controls_enabled: bool,
    pub scatter_controls_enabled: bool,
    pub dir_diffusion_controls_enabled: bool,
    pub grain_controls_enabled: bool,
    pub spatial_print_enabled: bool,
    pub enlarger_diffusion_controls_enabled: bool,
    pub print_glare_controls_enabled: bool,
    pub scanner_bw_enabled: bool,
    pub scanner_white_level_enabled: bool,
    pub scanner_black_level_enabled: bool,
    pub scanner_unsharp_controls_enabled: bool,
}

fn lost(old: bool, next: bool) -> bool {
    old && !next
}

impl InspectorPolicy {
    pub(super) fn for_settings(settings: Settings) -> Self {
        let print_enabled = settings.output_path == OutputPath::Print;
        let spatial = settings.spatial;
        let spatial_enabled = !spatial.bypass;
        let spatial_print_enabled = spatial_enabled && print_enabled;
        let scanner_bw_enabled =
            scanner_bw_applicable(settings.output_path, FILM_INFOS[settings.film].kind);
        Self {
            print_enabled,
            preflash_filters_enabled: print_enabled && settings.preflash.is_active(),
            spatial_enabled,
            camera_diffusion_controls_enabled: spatial_enabled && spatial.camera_diffusion.enabled,
            halation_controls_enabled: spatial_enabled && spatial.halation_enabled,
            scatter_controls_enabled: spatial_enabled && spatial.scatter_enabled,
            dir_diffusion_controls_enabled: spatial_enabled && spatial.dir_diffusion_enabled,
            grain_controls_enabled: spatial_enabled && spatial.grain_enabled,
            spatial_print_enabled,
            enlarger_diffusion_controls_enabled: spatial_print_enabled
                && spatial.enlarger_diffusion.enabled,
            print_glare_controls_enabled: spatial_print_enabled && spatial.print_glare_enabled,
            scanner_bw_enabled,
            scanner_white_level_enabled: scanner_bw_enabled && settings.scanner.white_correction,
            scanner_black_level_enabled: scanner_bw_enabled && settings.scanner.black_correction,
            scanner_unsharp_controls_enabled: settings.scanner.unsharp_enabled,
        }
    }

    pub(super) fn releases_control_focus(
        old: Settings,
        next: Settings,
        keep_slider_focus: bool,
    ) -> bool {
        let old = Self::for_settings(old);
        let next = Self::for_settings(next);
        lost(old.print_enabled, next.print_enabled)
            || old.loses_spatial_controls(&next)
            || (!keep_slider_focus
                && lost(old.preflash_filters_enabled, next.preflash_filters_enabled))
            || old.loses_scanner_controls(&next)
    }

    fn loses_spatial_controls(&self, next: &Self) -> bool {
        lost(self.spatial_enabled, next.spatial_enabled)
            || lost(
                self.camera_diffusion_controls_enabled,
                next.camera_diffusion_controls_enabled,
            )
            || lost(
                self.halation_controls_enabled,
                next.halation_controls_enabled,
            )
            || lost(self.scatter_controls_enabled, next.scatter_controls_enabled)
            || lost(
                self.dir_diffusion_controls_enabled,
                next.dir_diffusion_controls_enabled,
            )
            || lost(self.grain_controls_enabled, next.grain_controls_enabled)
            || lost(
                self.enlarger_diffusion_controls_enabled,
                next.enlarger_diffusion_controls_enabled,
            )
            || lost(
                self.print_glare_controls_enabled,
                next.print_glare_controls_enabled,
            )
    }

    fn loses_scanner_controls(&self, next: &Self) -> bool {
        lost(
            self.scanner_white_level_enabled,
            next.scanner_white_level_enabled,
        ) || lost(
            self.scanner_black_level_enabled,
            next.scanner_black_level_enabled,
        ) || lost(
            self.scanner_unsharp_controls_enabled,
            next.scanner_unsharp_controls_enabled,
        )
    }
}

#[derive(Clone, Copy)]
pub(super) struct UiActionState {
    pub has_photo: bool,
    pub load_pending: bool,
    pub roll_frame_unsettled: bool,
    pub can_edit_photo: bool,
    pub can_undo: bool,
    pub can_redo: bool,
    pub can_relocate: bool,
    pub can_navigate_roll: bool,
    pub has_roll: bool,
    pub has_roll_frames: bool,
    pub has_open_dialog: bool,
    pub editing_crop: bool,
    pub load_running: bool,
    pub export_running: bool,
    pub edit_save_running: bool,
    pub preset_busy: bool,
    pub display_profile_loading: bool,
    pub has_display_profile: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ActionCapabilities {
    pub can_choose_file: bool,
    pub can_choose_directory: bool,
    pub can_relocate: bool,
    pub can_undo: bool,
    pub can_redo: bool,
    pub can_toggle_auto_exposure: bool,
    pub can_edit_crop: bool,
    pub can_zoom: bool,
    pub can_export: bool,
    pub can_save_edit: bool,
    pub can_save_preset: bool,
    preset_apply_block: Option<PresetApplyBlock>,
    pub can_open_job_dialog: bool,
    pub can_batch_export: bool,
    pub can_contact_sheet: bool,
    pub roll_controls_enabled: bool,
    pub can_navigate_roll: bool,
    pub can_choose_display_profile: bool,
    pub can_reset_display_profile: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PresetApplyBlock {
    Dialog,
    Crop,
    Busy,
    NoPhoto,
    Loading,
}

impl UiActionState {
    pub(super) fn capabilities(self) -> ActionCapabilities {
        let no_dialog = !self.has_open_dialog;
        let outside_crop = no_dialog && !self.editing_crop;
        let stable = self.has_photo && !self.load_pending && !self.roll_frame_unsettled;
        let can_open_job_dialog = outside_crop && !self.export_running;
        let preset_apply_block = if self.has_open_dialog {
            Some(PresetApplyBlock::Dialog)
        } else if self.editing_crop {
            Some(PresetApplyBlock::Crop)
        } else if self.preset_busy {
            Some(PresetApplyBlock::Busy)
        } else if self.can_edit_photo {
            None
        } else if !self.has_photo && !self.load_pending {
            Some(PresetApplyBlock::NoPhoto)
        } else {
            Some(PresetApplyBlock::Loading)
        };
        ActionCapabilities {
            can_choose_file: no_dialog,
            can_choose_directory: outside_crop,
            can_relocate: no_dialog && self.can_relocate,
            can_undo: no_dialog && self.can_undo,
            can_redo: no_dialog && self.can_redo,
            can_toggle_auto_exposure: outside_crop,
            can_edit_crop: no_dialog && self.can_edit_photo,
            can_zoom: self.has_photo && !self.editing_crop,
            can_export: outside_crop && stable && !self.export_running,
            can_save_edit: outside_crop && stable && !self.load_running && !self.edit_save_running,
            can_save_preset: no_dialog && stable && !self.load_running && !self.preset_busy,
            preset_apply_block,
            can_open_job_dialog,
            can_batch_export: can_open_job_dialog,
            can_contact_sheet: can_open_job_dialog && self.has_roll_frames,
            roll_controls_enabled: no_dialog && self.has_roll,
            can_navigate_roll: outside_crop && self.can_navigate_roll,
            can_choose_display_profile: no_dialog && !self.display_profile_loading,
            can_reset_display_profile: no_dialog && self.has_display_profile,
        }
    }
}

impl ActionCapabilities {
    pub(super) fn can_apply_preset(&self) -> bool {
        self.preset_apply_block.is_none()
    }

    pub(super) fn preset_apply_block_reason(&self) -> Option<&'static str> {
        Some(match self.preset_apply_block.as_ref()? {
            PresetApplyBlock::Dialog => "请先关闭当前对话框后再应用预设",
            PresetApplyBlock::Crop => "请先完成裁切，再应用预设",
            PresetApplyBlock::Busy => "请等待当前预设操作完成后再应用预设",
            PresetApplyBlock::NoPhoto => "请先打开照片，再应用预设",
            PresetApplyBlock::Loading => "请等待当前照片加载完成后再应用预设",
        })
    }
}

pub(super) fn reset_settings_for_path(mut settings: Settings) -> Settings {
    let policy = InspectorPolicy::for_settings(settings);
    let defaults = Settings::default();
    settings.auto_exposure = defaults.auto_exposure;
    settings.camera_ev = defaults.camera_ev;
    if policy.print_enabled {
        settings.print_ev = defaults.print_ev;
        settings.print_exposure_compensation = defaults.print_exposure_compensation;
        settings.reset_filters();
        settings.preflash = defaults.preflash;
        settings.print_curve_morph = defaults.print_curve_morph;
        settings.spatial = defaults.spatial;
    } else {
        let enlarger_diffusion = settings.spatial.enlarger_diffusion;
        let print_glare_enabled = settings.spatial.print_glare_enabled;
        let print_glare_percent = settings.spatial.print_glare_percent;
        let print_glare_roughness = settings.spatial.print_glare_roughness;
        settings.spatial = defaults.spatial;
        settings.spatial.enlarger_diffusion = enlarger_diffusion;
        settings.spatial.print_glare_enabled = print_glare_enabled;
        settings.spatial.print_glare_percent = print_glare_percent;
        settings.spatial.print_glare_roughness = print_glare_roughness;
    }
    if policy.scanner_bw_enabled {
        settings.scanner = defaults.scanner;
    } else {
        settings.scanner.unsharp_enabled = defaults.scanner.unsharp_enabled;
        settings.scanner.unsharp_sigma = defaults.scanner.unsharp_sigma;
        settings.scanner.unsharp_amount = defaults.scanner.unsharp_amount;
    }
    settings
}
