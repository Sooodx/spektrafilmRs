use crate::{
    edit::{EditParameters, is_edit_record_path},
    photo::{InputEncoding, RawWhiteBalance},
    ui::load::{LoadInput, LoadRequest},
};
use std::{
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

const WHITE_BALANCE_DELAY: Duration = Duration::from_millis(100);

#[derive(Default)]
pub(super) struct LoadQueue {
    revision: u64,
    open_revision: u64,
    pending: Option<LoadRequest>,
    started: bool,
}

impl LoadQueue {
    pub(super) fn pending(&self) -> Option<&LoadRequest> {
        self.pending.as_ref()
    }

    pub(super) fn take_ready(&mut self, now: Instant) -> Option<LoadRequest> {
        let request = self
            .pending()
            .filter(|request| !self.started && request.ready_at <= now)?
            .clone();
        self.started = true;
        Some(request)
    }

    pub(super) fn next_delay(&self, now: Instant) -> Option<Duration> {
        let delay = self
            .pending()
            .filter(|_| !self.started)?
            .ready_at
            .checked_duration_since(now)?;
        (!delay.is_zero()).then_some(delay)
    }

    pub(super) fn open_revision(&self) -> u64 {
        self.open_revision
    }

    pub(super) fn open(&mut self, path: PathBuf, encoding: InputEncoding, now: Instant) {
        let input = if is_edit_record_path(&path) {
            LoadInput::EditRecord
        } else {
            LoadInput::File(encoding)
        };
        self.replace(path, input, now);
    }

    pub(super) fn cancel(&mut self) {
        self.revision += 1;
        self.open_revision = self.revision;
        self.clear_pending();
    }

    pub(super) fn open_roll_frame(
        &mut self,
        path: PathBuf,
        encoding: InputEncoding,
        has_sidecar: bool,
        saved: Option<EditParameters>,
        ready_at: Instant,
    ) {
        let input = LoadInput::RollFrame {
            encoding,
            has_sidecar,
            saved: saved.map(Box::new),
        };
        self.replace(path, input, ready_at);
    }

    pub(super) fn relocate(&mut self, path: PathBuf, parameters: EditParameters, now: Instant) {
        self.replace(path, LoadInput::RelocatedSource(Box::new(parameters)), now);
    }

    pub(super) fn accepts_photo_edit(&self) -> bool {
        self.pending()
            .is_none_or(|request| request.input.is_photo_edit())
    }

    pub(super) fn white_balance(&self, applied: RawWhiteBalance) -> RawWhiteBalance {
        match self.pending().map(|request| &request.input) {
            Some(LoadInput::WhiteBalance(balance)) => *balance,
            _ => applied,
        }
    }

    pub(super) fn select_white_balance(
        &mut self,
        path: &Path,
        applied: RawWhiteBalance,
        balance: RawWhiteBalance,
        now: Instant,
    ) -> bool {
        if !self.accepts_photo_edit() || self.white_balance(applied) == balance {
            return false;
        }
        if balance == applied {
            self.clear_pending();
        } else {
            self.replace(
                path.to_owned(),
                LoadInput::WhiteBalance(balance),
                now + WHITE_BALANCE_DELAY,
            );
        }
        true
    }

    pub(super) fn input_encoding(&self, applied: InputEncoding) -> InputEncoding {
        match self.pending().map(|request| &request.input) {
            Some(LoadInput::InputEncoding(encoding)) => *encoding,
            _ => applied,
        }
    }

    pub(super) fn select_input_encoding(
        &mut self,
        path: &Path,
        applied: InputEncoding,
        encoding: InputEncoding,
        now: Instant,
    ) -> bool {
        if !self.accepts_photo_edit() || self.input_encoding(applied) == encoding {
            return false;
        }
        if encoding == applied {
            self.clear_pending();
        } else {
            self.replace(path.to_owned(), LoadInput::InputEncoding(encoding), now);
        }
        true
    }

    pub(super) fn finish(&mut self, revision: u64) -> Option<LoadRequest> {
        if self.started
            && self
                .pending()
                .is_some_and(|request| request.revision == revision)
        {
            self.started = false;
            self.pending.take()
        } else {
            None
        }
    }

    fn clear_pending(&mut self) {
        self.pending = None;
        self.started = false;
    }

    fn replace(&mut self, path: PathBuf, input: LoadInput, ready_at: Instant) {
        self.revision += 1;
        if !input.is_photo_edit() {
            self.open_revision = self.revision;
        }
        self.started = false;
        self.pending = Some(LoadRequest {
            revision: self.revision,
            path,
            input,
            ready_at,
        });
    }
}
