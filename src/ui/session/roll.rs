use super::{DarkroomSession, DeferredSwitch, FrameEdit, RollState, SWITCH_DELAY, SessionEffects};
use crate::{
    edit::EditParameters,
    photo::Rotation,
    roll::{Roll, RollFilter, RollSort},
    ui::load::{LoadInput, paths_match},
};
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    time::Instant,
};

impl DarkroomSession {
    pub(in crate::ui) fn begin_roll_scan(&mut self) -> (SessionEffects, u64) {
        self.commit_edit_gesture();
        let had_roll = self.detach_roll();
        self.roll_revision += 1;
        self.roll_scanning = true;
        self.loads.cancel();
        self.reconcile_applied_input();
        self.missing_edit = None;
        self.load_error = None;
        let effects = SessionEffects {
            reset_filmstrip: had_roll,
            ..SessionEffects::preview()
        };
        (effects, self.roll_revision)
    }

    pub(in crate::ui) fn finish_roll_scan(
        &mut self,
        revision: u64,
        result: Result<(Roll, Option<String>), String>,
        now: Instant,
    ) -> SessionEffects {
        if self.roll_revision != revision || !self.roll_scanning {
            return SessionEffects::default();
        }
        self.roll_scanning = false;
        match result {
            Ok((roll, warning)) => {
                let mut effects = if self.photo.is_some() {
                    self.clear_workspace()
                } else {
                    SessionEffects::preview()
                };
                let active_index = roll.visible_indices().first().copied();
                self.roll = Some(RollState {
                    roll,
                    revision,
                    active_index,
                    warning,
                    frame_edits: HashMap::new(),
                    baseline: None,
                    deferred_switch: None,
                });
                self.queue_selected_frame(now);
                effects.start_load = self.load_pending();
                effects.reset_filmstrip = true;
                effects
            }
            Err(error) => self.set_load_error(Some(error)),
        }
    }

    pub(in crate::ui) fn close_roll(&mut self) -> SessionEffects {
        if !self.detach_roll() {
            return SessionEffects::default();
        }
        SessionEffects {
            reset_filmstrip: true,
            ..SessionEffects::preview()
        }
    }

    fn clear_workspace(&mut self) -> SessionEffects {
        self.photo_session += 1;
        self.photo = None;
        self.rotation = Rotation::None;
        self.crop = None;
        self.effect_seed = 0;
        self.metered_ev = None;
        self.custom_white_balance = super::DEFAULT_CUSTOM_WHITE_BALANCE;
        self.editing_gesture = false;
        self.history = Default::default();
        SessionEffects {
            reset_filmstrip: true,
            end_edit_gesture: true,
            clear_crop_editor: true,
            reset_framing: true,
            reset_view_mode: true,
            ..SessionEffects::preview()
        }
    }

    pub(super) fn detach_roll(&mut self) -> bool {
        if self.roll.is_none() && !self.roll_scanning {
            return false;
        }
        self.roll_revision += 1;
        self.roll = None;
        self.roll_scanning = false;
        if self
            .loads
            .pending()
            .is_some_and(|request| matches!(request.input, LoadInput::RollFrame { .. }))
        {
            self.loads.cancel();
        }
        self.load_error = None;
        true
    }

    pub(in crate::ui) fn roll_frame_index(&self, path: &Path) -> Option<usize> {
        let frames = &self.roll.as_ref()?.roll.frames;
        frames
            .iter()
            .position(|frame| frame.path == path)
            .or_else(|| {
                let canonical = path.canonicalize().ok()?;
                frames
                    .iter()
                    .position(|frame| paths_match(&frame.path, &canonical))
            })
    }

    pub(in crate::ui) fn roll_frame_unsettled(&self) -> bool {
        self.roll_scanning
            || self
                .roll
                .as_ref()
                .and_then(RollState::active_frame)
                .is_some_and(|frame| {
                    self.photo
                        .as_ref()
                        .is_none_or(|loaded| loaded.path != frame.path)
                })
    }

    pub(in crate::ui) fn can_navigate_roll(&self) -> bool {
        self.roll.is_some()
    }

    pub(in crate::ui) fn select_roll_frame(
        &mut self,
        index: usize,
        now: Instant,
    ) -> SessionEffects {
        let Some(roll) = &self.roll else {
            return SessionEffects::default();
        };
        if index >= roll.roll.frames.len()
            || (roll.active_index == Some(index) && self.load_error.is_none())
        {
            return SessionEffects::default();
        }
        let outgoing = roll.active_frame().map(|frame| frame.path.clone());
        self.commit_edit_gesture();
        if let Some(path) = &outgoing {
            self.save_displayed_frame(path);
        }
        let input_pending = self.load_pending() && self.accepts_photo_edit();
        let ready_at = now + SWITCH_DELAY;
        let roll = self.roll.as_mut().expect("open roll");
        roll.active_index = Some(index);
        self.load_error = None;
        if input_pending {
            // Save the frame's history only after its requested input settles.
            if let Some(deferred) = &mut roll.deferred_switch {
                deferred.ready_at = ready_at;
            } else if let Some(outgoing) = outgoing.filter(|path| {
                self.photo
                    .as_ref()
                    .is_some_and(|loaded| &loaded.path == path)
            }) {
                roll.deferred_switch = Some(DeferredSwitch { outgoing, ready_at });
            }
        } else {
            self.queue_selected_frame(ready_at);
        }
        SessionEffects {
            start_load: self.load_pending(),
            clear_crop_editor: true,
            reveal_active_frame: true,
            ..SessionEffects::preview()
        }
    }

    fn save_displayed_frame(&mut self, outgoing: &Path) {
        if self.load_pending()
            || self
                .photo
                .as_ref()
                .is_none_or(|loaded| loaded.path != outgoing)
        {
            return;
        }
        if let Some(parameters) = self.edit_parameters()
            && let Some(roll) = &mut self.roll
        {
            roll.frame_edits.insert(
                outgoing.to_owned(),
                FrameEdit {
                    parameters,
                    history: self.history.clone(),
                    baseline: roll.baseline,
                },
            );
        }
    }

    pub(super) fn complete_deferred_switch(&mut self, now: Instant) {
        let Some(deferred) = self
            .roll
            .as_mut()
            .and_then(|roll| roll.deferred_switch.take())
        else {
            return;
        };
        self.save_displayed_frame(&deferred.outgoing);
        self.queue_selected_frame(deferred.ready_at.max(now));
    }

    fn queue_selected_frame(&mut self, ready_at: Instant) {
        let Some(roll) = &self.roll else { return };
        let Some(frame) = roll.active_frame() else {
            return;
        };
        if self
            .photo
            .as_ref()
            .is_some_and(|loaded| loaded.path == frame.path)
        {
            // The user stepped back before another frame could replace the canvas.
            if self.load_pending() {
                self.loads.cancel();
            }
            return;
        }
        self.loads.open_roll_frame(
            frame.path.clone(),
            self.encoding,
            frame.has_sidecar,
            roll.frame_edits
                .get(&frame.path)
                .map(|saved| saved.parameters),
            ready_at,
        );
    }

    pub(super) fn restore_roll_frame_history(&mut self, restored: bool) {
        let (Some(loaded), Some(roll)) = (&self.photo, &mut self.roll) else {
            return;
        };
        roll.baseline = if restored {
            if let Some(saved) = roll.frame_edits.get(&loaded.path) {
                self.history = saved.history.clone();
                saved.baseline
            } else {
                None
            }
        } else {
            roll.frame_edits.remove(&loaded.path);
            self.history.current()
        };
    }

    fn displayed_edit(&self, roll: &RollState) -> Option<(&Path, Option<EditParameters>)> {
        let path = self.photo.as_ref()?.path.as_path();
        let parameters = self.edit_parameters()?;
        // Even during a switch, the displayed frame is the one with live edits.
        Some((
            path,
            (roll.baseline != Some(parameters)).then_some(parameters),
        ))
    }

    pub(in crate::ui) fn is_frame_edited(&self, index: usize) -> bool {
        let Some(roll) = &self.roll else { return false };
        let Some(frame) = roll.roll.frames.get(index) else {
            return false;
        };
        if let Some((displayed, edit)) = self.displayed_edit(roll)
            && displayed == frame.path
        {
            return frame.has_sidecar || edit.is_some();
        }
        frame.has_sidecar || Self::cached_edit(roll, &frame.path).is_some()
    }

    pub(in crate::ui) fn per_frame_overrides(&self) -> HashMap<PathBuf, EditParameters> {
        let Some(roll) = &self.roll else {
            return HashMap::new();
        };
        let displayed = self.displayed_edit(roll);
        let mut overrides: HashMap<_, _> = roll
            .frame_edits
            .keys()
            .filter(|path| displayed.is_none_or(|(displayed, _)| displayed != *path))
            .filter_map(|path| Self::cached_edit(roll, path).map(|edit| (path.clone(), edit)))
            .collect();
        if let Some((path, Some(edit))) = displayed {
            overrides.insert(path.to_owned(), edit);
        }
        overrides
    }

    fn cached_edit(roll: &RollState, path: &Path) -> Option<EditParameters> {
        let saved = roll.frame_edits.get(path)?;
        (saved.baseline != Some(saved.parameters)).then_some(saved.parameters)
    }

    pub(in crate::ui) fn mark_sidecar(
        &mut self,
        revision: u64,
        source: &Path,
        saved: &Path,
    ) -> SessionEffects {
        if revision != self.roll_revision
            || !paths_match(&source.with_extension("spektrafilm.json"), saved)
        {
            return SessionEffects::default();
        }
        let Some(index) = self.roll_frame_index(source) else {
            return SessionEffects::default();
        };
        let roll = self.roll.as_mut().expect("frame belongs to open roll");
        let frame = &mut roll.roll.frames[index];
        frame.has_sidecar = true;
        if let Some(state) = roll.frame_edits.get_mut(&frame.path) {
            state.baseline = None;
        }
        if self
            .photo
            .as_ref()
            .is_some_and(|loaded| loaded.path == frame.path)
        {
            roll.baseline = None;
        }
        SessionEffects::changed()
    }

    pub(in crate::ui) fn step_roll(&mut self, forward: bool, now: Instant) -> SessionEffects {
        let Some(roll) = &self.roll else {
            return SessionEffects::default();
        };
        let index = match roll.active_index {
            Some(index) if forward => roll.roll.next_visible(index),
            Some(index) => roll.roll.prev_visible(index),
            None => roll.roll.visible_indices().first().copied(),
        };
        index.map_or_else(SessionEffects::default, |index| {
            self.select_roll_frame(index, now)
        })
    }

    pub(in crate::ui) fn filter_roll(
        &mut self,
        filter: RollFilter,
        now: Instant,
    ) -> SessionEffects {
        let Some(roll) = &mut self.roll else {
            return SessionEffects::default();
        };
        if roll.roll.filter == filter {
            return SessionEffects::default();
        }
        roll.roll.filter = filter;
        let mut effects = if filter == RollFilter::Starred
            && roll.active_frame().is_none_or(|frame| !frame.starred)
            && let Some(index) = roll.roll.visible_indices().first().copied()
        {
            self.select_roll_frame(index, now)
        } else {
            SessionEffects::changed()
        };
        effects.reset_roll_scroll = true;
        effects.reveal_active_frame = true;
        effects
    }

    pub(in crate::ui) fn sort_roll(&mut self) -> SessionEffects {
        let Some(roll) = &mut self.roll else {
            return SessionEffects::default();
        };
        let active = roll.active_frame().map(|frame| frame.path.clone());
        let sort = match roll.roll.sort {
            RollSort::NameAsc => RollSort::NameDesc,
            RollSort::NameDesc => RollSort::NameAsc,
        };
        roll.roll.set_sort(sort);
        roll.active_index =
            active.and_then(|path| roll.roll.frames.iter().position(|frame| frame.path == path));
        SessionEffects {
            reveal_active_frame: true,
            ..SessionEffects::changed()
        }
    }

    pub(in crate::ui) fn toggle_star(&mut self, index: usize) -> SessionEffects {
        let Some(roll) = &mut self.roll else {
            return SessionEffects::default();
        };
        if index >= roll.roll.frames.len() {
            return SessionEffects::default();
        }
        // Unstarring a selected frame doesn't switch it out of the workspace.
        roll.roll.toggle_star(index);
        SessionEffects {
            star_update: true,
            reveal_active_frame: true,
            ..SessionEffects::changed()
        }
    }

    pub(in crate::ui) fn finish_star_update(
        &mut self,
        revision: u64,
        result: Result<(), String>,
    ) -> SessionEffects {
        let Some(roll) = self.roll.as_mut().filter(|roll| roll.revision == revision) else {
            return SessionEffects::default();
        };
        roll.warning = result.err();
        SessionEffects::changed()
    }
}
