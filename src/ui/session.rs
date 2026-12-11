//! Darkroom document and roll transactions. The caller supplies time and executes effects.

use super::load::{
    LoadInput, LoadOutcome, LoadRequest, LoadedPhoto, file_name, white_balance_label,
};
use crate::{
    edit::{EditHistory, EditInput, EditParameters, EditPreset, EditRecord},
    engine::Settings,
    photo::{CropRect, InputColor, InputEncoding, RawWhiteBalance, Rotation},
    roll::{Roll, RollFrame},
};
use load_queue::LoadQueue;
use std::{
    collections::HashMap,
    path::PathBuf,
    time::{Duration, Instant},
};

pub(super) const DEFAULT_CUSTOM_WHITE_BALANCE: (u16, i16) = (5500, 0);
const SWITCH_DELAY: Duration = Duration::from_millis(120);

/// Work for the shell after the transaction has committed. In particular,
/// `accepted_photo` permits handing the accompanying display image to preview.
#[derive(Default)]
pub(super) struct SessionEffects {
    pub(super) changed: bool,
    pub(super) start_load: bool,
    pub(super) reconcile_preview: bool,
    pub(super) accepted_photo: bool,
    pub(super) reset_framing: bool,
    pub(super) reset_view_mode: bool,
    pub(super) clear_crop_editor: bool,
    pub(super) reset_filmstrip: bool,
    pub(super) end_edit_gesture: bool,
    pub(super) reset_roll_scroll: bool,
    pub(super) reveal_active_frame: bool,
    pub(super) star_update: bool,
}

impl SessionEffects {
    fn changed() -> Self {
        Self {
            changed: true,
            ..Self::default()
        }
    }

    fn preview() -> Self {
        Self {
            reconcile_preview: true,
            ..Self::changed()
        }
    }

    fn loading() -> Self {
        Self {
            start_load: true,
            ..Self::preview()
        }
    }
}

pub(super) struct DarkroomSession {
    photo: Option<LoadedPhoto>,
    photo_session: u64,
    encoding: InputEncoding,
    settings: Settings,
    effect_seed: u64,
    rotation: Rotation,
    crop: Option<CropRect>,
    metered_ev: Option<f64>,
    custom_white_balance: (u16, i16),
    history: EditHistory,
    editing_gesture: bool,
    missing_edit: Option<EditRecord>,
    load_error: Option<String>,
    loads: LoadQueue,
    roll: Option<RollState>,
    roll_revision: u64,
    roll_scanning: bool,
}

impl Default for DarkroomSession {
    fn default() -> Self {
        Self {
            photo: None,
            photo_session: 0,
            encoding: InputEncoding::Srgb,
            settings: Settings::default(),
            effect_seed: 0,
            rotation: Rotation::None,
            crop: None,
            metered_ev: None,
            custom_white_balance: DEFAULT_CUSTOM_WHITE_BALANCE,
            history: EditHistory::default(),
            editing_gesture: false,
            missing_edit: None,
            load_error: None,
            loads: LoadQueue::default(),
            roll: None,
            roll_revision: 0,
            roll_scanning: false,
        }
    }
}

struct FrameEdit {
    parameters: EditParameters,
    history: EditHistory,
    baseline: Option<EditParameters>,
}

pub(super) struct RollState {
    pub(super) roll: Roll,
    pub(super) revision: u64,
    pub(super) active_index: Option<usize>,
    pub(super) warning: Option<String>,
    frame_edits: HashMap<PathBuf, FrameEdit>,
    baseline: Option<EditParameters>,
    deferred_switch: Option<DeferredSwitch>,
}

struct DeferredSwitch {
    outgoing: PathBuf,
    ready_at: Instant,
}

impl RollState {
    pub(super) fn active_frame(&self) -> Option<&RollFrame> {
        self.roll.frames.get(self.active_index?)
    }
}

impl DarkroomSession {
    pub(super) fn photo(&self) -> Option<&LoadedPhoto> {
        self.photo.as_ref()
    }
    pub(super) fn photo_session(&self) -> u64 {
        self.photo_session
    }
    pub(super) fn settings(&self) -> Settings {
        self.settings
    }
    pub(super) fn effect_seed(&self) -> u64 {
        self.effect_seed
    }
    pub(super) fn rotation(&self) -> Rotation {
        self.rotation
    }
    pub(super) fn crop(&self) -> Option<CropRect> {
        self.crop
    }
    pub(super) fn metered_ev(&self) -> Option<f64> {
        self.metered_ev
    }
    pub(super) fn encoding(&self) -> InputEncoding {
        self.encoding
    }
    pub(super) fn missing_edit(&self) -> Option<&EditRecord> {
        self.missing_edit.as_ref()
    }
    pub(super) fn load_error(&self) -> Option<&str> {
        self.load_error.as_deref()
    }
    pub(super) fn roll(&self) -> Option<&RollState> {
        self.roll.as_ref()
    }
    pub(super) fn roll_revision(&self) -> u64 {
        self.roll_revision
    }
    pub(super) fn open_revision(&self) -> u64 {
        self.loads.open_revision()
    }
    pub(super) fn load_pending(&self) -> bool {
        self.loads.pending().is_some()
    }
    pub(super) fn accepts_photo_edit(&self) -> bool {
        self.loads.accepts_photo_edit()
    }

    pub(super) fn load_status(&self) -> Option<String> {
        if self.roll_scanning {
            return Some("正在扫描拍摄目录…".into());
        }
        let request = self.loads.pending()?;
        Some(match &request.input {
            LoadInput::File(_) | LoadInput::RollFrame { .. } => {
                format!("正在读取 {}", file_name(&request.path))
            }
            LoadInput::WhiteBalance(balance) => {
                format!("正在更新 RAW 白平衡 · {}", white_balance_label(*balance))
            }
            LoadInput::InputEncoding(encoding) => {
                format!("正在更新输入色彩 · {}", encoding.label())
            }
            LoadInput::EditRecord => format!("正在打开编辑记录 · {}", file_name(&request.path)),
            LoadInput::RelocatedSource(_) => {
                format!("正在读取重新定位的原片 · {}", file_name(&request.path))
            }
        })
    }

    pub(super) fn can_select_encoding(&self) -> bool {
        self.loads
            .pending()
            .is_none_or(|request| request.selectable_encoding().is_some())
    }

    pub(super) fn selected_encoding(&self) -> InputEncoding {
        self.loads
            .pending()
            .and_then(LoadRequest::selectable_encoding)
            .unwrap_or(self.encoding)
    }

    pub(super) fn raw_white_balance(&self) -> Option<RawWhiteBalance> {
        let EditInput::Raw(applied) = self.photo.as_ref()?.input else {
            return None;
        };
        Some(self.loads.white_balance(applied))
    }

    pub(super) fn custom_white_balance(&self) -> (u16, i16) {
        match self.raw_white_balance() {
            Some(RawWhiteBalance::Custom { kelvin, tint }) => (kelvin, tint),
            _ => self.custom_white_balance,
        }
    }

    pub(super) fn edit_parameters(&self) -> Option<EditParameters> {
        let loaded = self.photo.as_ref()?;
        let input = match (&loaded.photo.input_color, loaded.input) {
            (InputColor::Assumed(applied), _) => {
                EditInput::Raster(self.loads.input_encoding(*applied))
            }
            (_, EditInput::Raw(applied)) => EditInput::Raw(self.loads.white_balance(applied)),
            (_, input) => input,
        };
        Some(EditParameters {
            settings: self.settings,
            input,
            rotation: self.rotation,
            crop: self.crop,
            effect_seed: self.effect_seed,
        })
    }

    pub(super) fn effective_auto_exposure_ev(&self) -> f64 {
        if self.settings.auto_exposure.enabled {
            self.metered_ev.unwrap_or(0.0)
        } else {
            0.0
        }
    }

    pub(super) fn set_load_error(&mut self, error: Option<String>) -> SessionEffects {
        let changed = self.load_error != error;
        self.load_error = error;
        SessionEffects {
            changed,
            ..SessionEffects::default()
        }
    }

    pub(super) fn can_relocate(&self) -> bool {
        !self.load_pending() && self.missing_edit.is_some()
    }

    pub(super) fn cancel_relocation(&mut self) -> SessionEffects {
        if !self.can_relocate() {
            return SessionEffects::default();
        }
        self.missing_edit = None;
        self.load_error = None;
        SessionEffects::changed()
    }

    pub(super) fn relocate(&mut self, path: PathBuf, now: Instant) -> SessionEffects {
        let Some(record) = self.missing_edit.as_ref().filter(|_| self.can_relocate()) else {
            return SessionEffects::default();
        };
        self.loads.relocate(path, record.parameters, now);
        self.load_error = None;
        SessionEffects::loading()
    }

    pub(super) fn open_file(&mut self, path: PathBuf, now: Instant) -> SessionEffects {
        if let Some(index) = self.roll_frame_index(&path) {
            return self.select_roll_frame(index, now);
        }
        self.commit_edit_gesture();
        let encoding = self.selected_encoding();
        let reset_filmstrip = self.detach_roll();
        self.missing_edit = None;
        let mut effects = self.queue_open(path, encoding, now);
        effects.reset_filmstrip = reset_filmstrip;
        effects
    }

    fn queue_open(
        &mut self,
        path: PathBuf,
        encoding: InputEncoding,
        now: Instant,
    ) -> SessionEffects {
        if self.load_pending() && self.accepts_photo_edit() {
            // If opening fails, the old photo and its applied input will still be displayed.
            self.reconcile_applied_input();
        }
        self.loads.open(path, encoding, now);
        self.load_error = None;
        SessionEffects::loading()
    }

    pub(super) fn select_encoding(
        &mut self,
        encoding: InputEncoding,
        now: Instant,
    ) -> SessionEffects {
        if let Some(request) = self.loads.pending()
            && !self.accepts_photo_edit()
        {
            if request
                .selectable_encoding()
                .is_some_and(|selected| selected != encoding)
            {
                return self.queue_open(request.path.clone(), encoding, now);
            }
        } else if self
            .photo
            .as_ref()
            .is_some_and(|loaded| matches!(loaded.photo.input_color, InputColor::Assumed(_)))
        {
            return self.select_edit_input(EditInput::Raster(encoding), now);
        } else if self.encoding != encoding {
            self.encoding = encoding;
            return SessionEffects::changed();
        }
        SessionEffects::default()
    }

    pub(super) fn select_edit_input(&mut self, input: EditInput, now: Instant) -> SessionEffects {
        if !self.queue_edit_input(input, now) {
            return SessionEffects::default();
        }
        self.record_edit();
        self.after_input_change(now)
    }

    fn queue_edit_input(&mut self, input: EditInput, now: Instant) -> bool {
        let Some(loaded) = &self.photo else {
            return false;
        };
        let changed = match (input, loaded.input, &loaded.photo.input_color) {
            (EditInput::Raw(balance), EditInput::Raw(applied), _) => self
                .loads
                .select_white_balance(&loaded.path, applied, balance, now),
            (EditInput::Raster(encoding), _, InputColor::Assumed(applied)) => self
                .loads
                .select_input_encoding(&loaded.path, *applied, encoding, now),
            _ => false,
        };
        if changed {
            self.remember_custom_white_balance(input);
        }
        changed
    }

    fn remember_custom_white_balance(&mut self, input: EditInput) {
        if let EditInput::Raw(RawWhiteBalance::Custom { kelvin, tint }) = input {
            self.custom_white_balance = (kelvin, tint);
        }
    }

    fn after_input_change(&mut self, now: Instant) -> SessionEffects {
        self.load_error = None;
        // Returning to the applied input cancels the decode. There will be no
        // completion to wake a deferred switch, so settle it here instead.
        if !self.load_pending() {
            self.complete_deferred_switch(now);
        }
        SessionEffects {
            start_load: self.load_pending(),
            ..SessionEffects::preview()
        }
    }

    /// Claim the current revision once. A claimed load remains pending until
    /// completion or supersession; the shell serializes physical decode work.
    pub(super) fn take_ready_load(&mut self, now: Instant) -> Option<LoadRequest> {
        self.loads.take_ready(now)
    }

    pub(super) fn next_load_delay(&self, now: Instant) -> Option<Duration> {
        self.loads.next_delay(now)
    }

    pub(super) fn finish_load(
        &mut self,
        revision: u64,
        result: Result<LoadOutcome, String>,
        now: Instant,
    ) -> SessionEffects {
        let Some(request) = self.loads.finish(revision) else {
            return SessionEffects {
                start_load: self.load_pending(),
                ..SessionEffects::default()
            };
        };
        let editing_input = request.input.is_photo_edit();
        let mut effects = SessionEffects::preview();
        let result = result.and_then(|outcome| {
            // Same-photo reloads retain draft and history coordinates.
            if editing_input
                && let LoadOutcome::Photo(next, _) = &outcome
                && self.photo.as_ref().is_some_and(|current| {
                    current.photo.rotated_dimensions(Rotation::None)
                        != next.photo.rotated_dimensions(Rotation::None)
                })
            {
                return Err("原片尺寸已改变，请重新打开照片".into());
            }
            Ok(outcome)
        });
        match result {
            Ok(LoadOutcome::Photo(photo, parameters)) => {
                self.apply_photo(photo, request.input, parameters, &mut effects);
                self.load_error = None;
                effects.accepted_photo = true;
            }
            Ok(LoadOutcome::MissingSource(record)) => self.missing_edit = Some(record),
            Err(error) => {
                if editing_input {
                    self.reconcile_applied_input();
                }
                self.load_error = Some(error);
            }
        }
        // Publish one transaction: the accepted source and the next load gate
        // must be visible together to the preview scheduler.
        self.complete_deferred_switch(now);
        effects.start_load = self.load_pending();
        effects
    }

    fn apply_photo(
        &mut self,
        photo: LoadedPhoto,
        request: LoadInput,
        parameters: Option<EditParameters>,
        effects: &mut SessionEffects,
    ) {
        let opened = !request.is_photo_edit();
        let roll_frame = matches!(request, LoadInput::RollFrame { .. });
        if opened {
            self.photo_session += 1;
            self.editing_gesture = false;
            let rotation = parameters.map_or(Rotation::None, |parameters| parameters.rotation);
            let crop = parameters.and_then(|parameters| parameters.crop);
            let different_file = self.photo.as_ref().is_none_or(|old| old.path != photo.path);
            let old_rect = self.photo.as_ref().map(|old| {
                self.crop
                    .unwrap_or_else(|| old.photo.rotated_full_rect(self.rotation))
            });
            let next_rect = crop.unwrap_or_else(|| photo.photo.rotated_full_rect(rotation));
            effects.reset_view_mode = different_file;
            effects.reset_framing =
                different_file || old_rect != Some(next_rect) || self.rotation != rotation;
            effects.clear_crop_editor = true;
            effects.end_edit_gesture = true;
            self.rotation = rotation;
            self.crop = crop;
            self.effect_seed = parameters.map_or(0, |parameters| parameters.effect_seed);
            self.custom_white_balance = DEFAULT_CUSTOM_WHITE_BALANCE;
            self.missing_edit = None;
        }
        if let Some(parameters) = parameters {
            self.settings = parameters.settings;
            if let EditInput::Raster(encoding) = parameters.input {
                self.encoding = encoding;
            }
        } else {
            if roll_frame {
                self.settings = Settings::default();
            }
            if let LoadInput::File(encoding)
            | LoadInput::InputEncoding(encoding)
            | LoadInput::RollFrame { encoding, .. } = request
            {
                self.encoding = encoding;
            }
        }
        self.remember_custom_white_balance(photo.input);
        self.photo = Some(photo);
        if opened && let Some(parameters) = self.edit_parameters() {
            self.history.reset(parameters);
        }
        if roll_frame {
            self.restore_roll_frame_history(parameters.is_some());
        }
        self.refresh_metered_ev();
    }

    fn reconcile_applied_input(&mut self) {
        if let Some(loaded) = &self.photo {
            self.history.reconcile_failed_input(loaded.input);
        }
    }

    pub(super) fn begin_edit_gesture(&mut self) -> SessionEffects {
        let effects = self.commit_edit_gesture();
        self.editing_gesture = true;
        self.history.begin_gesture();
        effects
    }

    pub(super) fn commit_edit_gesture(&mut self) -> SessionEffects {
        let changed = std::mem::take(&mut self.editing_gesture)
            && self
                .edit_parameters()
                .is_some_and(|after| self.history.commit_gesture(after));
        SessionEffects {
            changed,
            ..SessionEffects::default()
        }
    }

    fn record_edit(&mut self) {
        if !self.editing_gesture
            && let Some(next) = self.edit_parameters()
        {
            self.history.record(next);
        }
    }

    pub(super) fn can_edit_photo(&self) -> bool {
        self.photo.is_some() && !self.roll_frame_unsettled() && self.accepts_photo_edit()
    }

    pub(super) fn can_undo(&self) -> bool {
        self.can_edit_photo() && self.history.can_undo()
    }
    pub(super) fn can_redo(&self) -> bool {
        self.can_edit_photo() && self.history.can_redo()
    }

    pub(super) fn undo(&mut self, now: Instant) -> SessionEffects {
        let effects = self.commit_edit_gesture();
        if self.can_undo()
            && let Some(parameters) = self.history.undo()
        {
            return self.restore_edit(parameters, now);
        }
        effects
    }

    pub(super) fn redo(&mut self, now: Instant) -> SessionEffects {
        let effects = self.commit_edit_gesture();
        if self.can_redo()
            && let Some(parameters) = self.history.redo()
        {
            return self.restore_edit(parameters, now);
        }
        effects
    }

    fn restore_edit(&mut self, parameters: EditParameters, now: Instant) -> SessionEffects {
        let reset_framing = self.set_crop(parameters.rotation, parameters.crop);
        self.remember_custom_white_balance(parameters.input);
        self.set_settings(parameters.settings);
        self.effect_seed = parameters.effect_seed;
        let mut effects = if self.queue_edit_input(parameters.input, now) {
            self.after_input_change(now)
        } else {
            SessionEffects::preview()
        };
        effects.reset_framing = reset_framing;
        effects.clear_crop_editor = true;
        effects
    }

    pub(super) fn commit_crop(
        &mut self,
        rotation: Rotation,
        crop: Option<CropRect>,
    ) -> SessionEffects {
        let Some(photo) = self.photo.as_ref().filter(|_| self.can_edit_photo()) else {
            return SessionEffects::default();
        };
        let (width, height) = photo.photo.rotated_dimensions(rotation);
        let crop = match crop {
            Some(crop) => match crop.validate_for(width, height) {
                Ok(crop) => crop,
                Err(error) => return self.set_load_error(Some(error)),
            },
            None => None,
        };
        self.commit_edit_gesture();
        let changed = self.set_crop(rotation, crop);
        if changed {
            self.record_edit();
        }
        SessionEffects {
            reset_framing: changed,
            clear_crop_editor: true,
            ..SessionEffects::preview()
        }
    }

    fn set_crop(&mut self, rotation: Rotation, crop: Option<CropRect>) -> bool {
        if (self.rotation, self.crop) == (rotation, crop) {
            return false;
        }
        self.rotation = rotation;
        self.crop = crop;
        self.refresh_metered_ev();
        true
    }

    pub(super) fn update_settings(&mut self, settings: Settings) -> SessionEffects {
        if settings == self.settings {
            return SessionEffects::default();
        }
        self.set_settings(settings);
        self.record_edit();
        SessionEffects::preview()
    }

    fn set_settings(&mut self, settings: Settings) {
        let before = std::mem::replace(&mut self.settings, settings);
        if before.auto_exposure.method != settings.auto_exposure.method
            || !before.auto_exposure.enabled
                && settings.auto_exposure.enabled
                && self.metered_ev.is_none()
        {
            self.refresh_metered_ev();
        }
    }

    fn refresh_metered_ev(&mut self) {
        self.metered_ev = self.photo.as_ref().and_then(|loaded| {
            loaded
                .photo
                .measure_auto_exposure(self.rotation, self.crop, self.settings.auto_exposure.method)
                .ok()
        });
    }

    pub(super) fn update_effect_seed(&mut self, seed: u64) -> SessionEffects {
        if seed == self.effect_seed {
            return SessionEffects::default();
        }
        self.effect_seed = seed;
        self.record_edit();
        SessionEffects::preview()
    }

    pub(super) fn apply_preset(
        &mut self,
        preset: EditPreset,
        now: Instant,
    ) -> (SessionEffects, bool) {
        if !self.can_edit_photo() {
            return (SessionEffects::default(), false);
        }
        self.commit_edit_gesture();
        let current = self.edit_parameters().expect("editable photo");
        let (target, ignored_raw_wb) = preset.apply_to(current);
        self.set_settings(target.settings);
        let input_changed = self.queue_edit_input(target.input, now);
        self.record_edit();
        let effects = if input_changed {
            self.after_input_change(now)
        } else {
            SessionEffects::preview()
        };
        (effects, ignored_raw_wb)
    }
}

mod load_queue;
mod roll;
#[cfg(test)]
mod tests;
