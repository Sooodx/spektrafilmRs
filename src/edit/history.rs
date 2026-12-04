use super::{EditInput, EditParameters};
use std::collections::VecDeque;

const MAX_HISTORY: usize = 128;

#[derive(Clone, Default)]
pub(crate) struct EditHistory {
    current: Option<EditParameters>,
    undo: VecDeque<EditParameters>,
    redo: Vec<EditParameters>,
    gesture_before: Option<EditParameters>,
}

impl EditHistory {
    pub(crate) fn reset(&mut self, initial: EditParameters) {
        self.current = Some(initial);
        self.undo.clear();
        self.redo.clear();
        self.gesture_before = None;
    }

    pub(crate) fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    pub(crate) fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }

    pub(crate) fn current(&self) -> Option<EditParameters> {
        self.current
    }

    pub(crate) fn begin_gesture(&mut self) {
        if self.gesture_before.is_none() {
            self.gesture_before = self.current();
        }
    }

    pub(crate) fn commit_gesture(&mut self, after: EditParameters) -> bool {
        self.gesture_before.is_some() && self.record(after)
    }

    pub(crate) fn record(&mut self, next: EditParameters) -> bool {
        // A caller without a separate gesture endpoint can record the combined change.
        let Some(before) = self.gesture_before.take().or(self.current()) else {
            return false;
        };
        if before == next {
            return false;
        }
        self.push_undo(before);
        self.current = Some(next);
        self.redo.clear();
        true
    }

    pub(crate) fn undo(&mut self) -> Option<EditParameters> {
        let current = self.current()?;
        let prev = self.undo.pop_back()?;
        self.redo.push(current);
        self.current = Some(prev);
        self.gesture_before = None;
        Some(prev)
    }

    pub(crate) fn redo(&mut self) -> Option<EditParameters> {
        let current = self.current()?;
        let next = self.redo.pop()?;
        self.push_undo(current);
        self.current = Some(next);
        self.gesture_before = None;
        Some(next)
    }

    pub(crate) fn reconcile_failed_input(&mut self, actual_input: EditInput) {
        let Some(current) = &mut self.current else {
            return;
        };
        let failed_input = current.input;
        current.input = actual_input;
        if let Some(before) = &mut self.gesture_before {
            before.input = actual_input;
        }

        if failed_input != actual_input {
            // Settings edits made while decoding carry the same input selection.
            // Keep their settings so undo can restore them using the displayed input.
            let mut first = self.undo.len();
            for previous in self
                .undo
                .iter_mut()
                .rev()
                .take_while(|previous| previous.input == failed_input)
            {
                previous.input = actual_input;
                first -= 1;
            }
            if first > 0 && self.undo.get(first - 1) == self.undo.get(first) {
                self.undo.remove(first - 1);
            }
        }
        if self.undo.back() == Some(current) {
            self.undo.pop_back();
        }
        if self.redo.last() == Some(current) {
            self.redo.pop();
        }
    }

    fn push_undo(&mut self, snapshot: EditParameters) {
        if self.undo.len() == MAX_HISTORY {
            self.undo.pop_front();
        }
        self.undo.push_back(snapshot);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        engine::Settings,
        photo::{InputEncoding, RawWhiteBalance, Rotation},
    };

    fn parameters(camera_ev: f64) -> EditParameters {
        EditParameters {
            settings: Settings {
                camera_ev,
                ..Settings::default()
            },
            input: EditInput::Raster(InputEncoding::Srgb),
            rotation: Rotation::None,
            crop: None,
            effect_seed: 0,
        }
    }

    #[test]
    fn undo_and_redo_visit_snapshots_in_order_and_stop_at_the_boundaries() {
        let mut history = EditHistory::default();
        assert_eq!(history.current(), None);
        assert!(!history.record(parameters(0.)));
        assert_eq!(history.undo(), None);
        assert_eq!(history.redo(), None);

        let [first, second, third] = [0., 1., 2.].map(parameters);
        history.reset(first);
        assert_eq!(history.current(), Some(first));
        assert!(history.record(second));
        assert!(history.record(third));
        assert_eq!(history.current(), Some(third));
        assert!(history.can_undo());
        assert!(!history.can_redo());

        assert_eq!(history.undo(), Some(second));
        assert_eq!(history.undo(), Some(first));
        assert_eq!(history.undo(), None);
        assert_eq!(history.current(), Some(first));
        assert!(!history.can_undo());
        assert!(history.can_redo());

        assert_eq!(history.redo(), Some(second));
        assert_eq!(history.redo(), Some(third));
        assert_eq!(history.redo(), None);
        assert_eq!(history.current(), Some(third));
    }

    #[test]
    fn reset_clears_both_stacks_and_any_open_gesture() {
        let mut history = EditHistory::default();
        history.reset(parameters(0.));
        assert!(history.record(parameters(1.)));
        assert!(history.record(parameters(2.)));
        history.undo();
        history.begin_gesture();

        let new_baseline = parameters(3.);
        history.reset(new_baseline);
        assert!(!history.commit_gesture(parameters(4.)));
        assert_eq!(history.current(), Some(new_baseline));
        assert!(!history.can_undo());
        assert!(!history.can_redo());
    }

    #[test]
    fn only_a_changed_edit_after_undo_discards_redo() {
        let mut history = EditHistory::default();
        let first = parameters(0.);
        history.reset(first);
        assert!(history.record(parameters(1.)));
        assert_eq!(history.undo(), Some(first));

        assert!(!history.record(parameters(-0.0)));
        assert!(!history.can_undo());
        assert!(history.can_redo());
        let replacement = parameters(-1.);
        assert!(history.record(replacement));
        assert!(!history.can_redo());
        assert_eq!(history.undo(), Some(first));
        assert_eq!(history.redo(), Some(replacement));
    }

    #[test]
    fn oldest_snapshots_are_evicted_after_128_undo_steps() {
        let mut history = EditHistory::default();
        let snapshot = |step| parameters(f64::from(step) / 64.);
        history.reset(snapshot(0));
        for step in 1..=130 {
            assert!(history.record(snapshot(step)));
        }
        for step in (2..130).rev() {
            assert_eq!(history.undo(), Some(snapshot(step)));
        }
        assert_eq!(history.undo(), None);
        for step in 3..=130 {
            assert_eq!(history.redo(), Some(snapshot(step)));
        }
        assert_eq!(history.undo.len(), MAX_HISTORY);
    }

    #[test]
    fn a_drag_commits_only_its_endpoints_and_returning_to_start_preserves_redo() {
        let mut history = EditHistory::default();
        let initial = parameters(0.);
        history.reset(initial);

        history.begin_gesture();
        let mut live = initial;
        for value in [0.25, 1.5, 2.5] {
            live.settings.camera_ev = value;
            history.begin_gesture();
            assert_eq!(history.current(), Some(initial));
            assert!(!history.can_undo());
        }
        assert!(history.commit_gesture(live));
        assert_eq!(history.undo(), Some(initial));
        assert!(!history.can_undo());

        history.begin_gesture();
        assert!(!history.commit_gesture(initial));
        assert!(!history.can_undo());
        assert_eq!(history.redo(), Some(live));
    }

    #[test]
    fn recording_during_an_open_gesture_keeps_the_start_once() {
        let mut history = EditHistory::default();
        let start = parameters(0.);
        history.reset(start);
        history.begin_gesture();

        assert!(history.record(parameters(2.)));
        assert!(!history.commit_gesture(parameters(2.)));
        assert_eq!(history.undo(), Some(start));
        assert_eq!(history.undo(), None);
    }

    #[test]
    fn a_material_change_restores_the_previous_filter_offsets_in_one_step() {
        let mut history = EditHistory::default();
        let mut before = parameters(0.);
        before.settings.yellow = -4.;
        before.settings.magenta = 3.;
        history.reset(before);
        let mut after = parameters(0.);
        after.settings.paper = 1;

        assert!(history.record(after));
        assert_eq!(history.undo(), Some(before));
        assert_eq!(history.undo(), None);
        assert_eq!(history.redo(), Some(after));
    }

    #[test]
    fn failed_white_balance_and_encoding_leave_no_undo_step() {
        for (actual, failed) in [
            (
                EditInput::Raw(RawWhiteBalance::Camera),
                EditInput::Raw(RawWhiteBalance::Daylight),
            ),
            (
                EditInput::Raster(InputEncoding::Srgb),
                EditInput::Raster(InputEncoding::LinearSrgb),
            ),
        ] {
            let mut history = EditHistory::default();
            let initial = EditParameters {
                input: actual,
                ..parameters(0.)
            };
            history.reset(initial);
            assert!(history.record(EditParameters {
                input: failed,
                ..initial
            }));
            history.reconcile_failed_input(actual);
            assert_eq!(history.current(), Some(initial));
            assert_eq!(history.undo(), None);
        }
    }

    #[test]
    fn failed_input_preserves_settings_edits_during_decode_and_an_open_drag() {
        let mut history = EditHistory::default();
        let [initial, first, second, third] = [0., 0.25, 0.50, 0.75].map(parameters);
        let failed = |snapshot| EditParameters {
            input: EditInput::Raster(InputEncoding::LinearProPhoto),
            ..snapshot
        };
        history.reset(initial);
        assert!(history.record(failed(initial)));
        assert!(history.record(failed(first)));
        assert!(history.record(failed(second)));
        history.begin_gesture();

        history.reconcile_failed_input(initial.input);
        assert_eq!(history.current(), Some(second));
        assert!(history.commit_gesture(third));
        assert_eq!(history.undo(), Some(second));
        assert_eq!(history.undo(), Some(first));
        assert_eq!(history.undo(), Some(initial));
        assert_eq!(history.undo(), None);
        assert_eq!(history.redo(), Some(first));
    }

    #[test]
    fn failed_undo_leaves_no_duplicate_redo_step() {
        let mut history = EditHistory::default();
        let initial = parameters(0.);
        let mut changed = initial;
        changed.input = EditInput::Raster(InputEncoding::LinearSrgb);
        history.reset(initial);
        assert!(history.record(changed));
        assert_eq!(history.undo(), Some(initial));

        history.reconcile_failed_input(changed.input);
        assert_eq!(history.current(), Some(changed));
        assert_eq!(history.redo(), None);
    }
}
