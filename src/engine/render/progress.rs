use super::*;
use std::sync::atomic::{AtomicU32, AtomicU64};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ProgressUpdate {
    pub per_mille: u16,
    pub rows_completed: u32,
}

/// Reporting is synchronous and serialized, even if work finishes out of order.
/// The callback may cancel the render, but must not wait for another callback.
pub(super) struct Progress<'a> {
    pub cancelled: &'a AtomicBool,
    report: &'a (dyn Fn(ProgressUpdate) + Sync),
    total: u64,
    done: AtomicU64,
    rows: AtomicU32,
    last: Mutex<ProgressUpdate>,
}

impl<'a> Progress<'a> {
    pub(super) fn start(
        total: u64,
        cancelled: &'a AtomicBool,
        report: &'a (dyn Fn(ProgressUpdate) + Sync),
    ) -> Result<Self, RenderError> {
        debug_assert!(total > 0);
        check_cancelled(cancelled)?;
        let initial = ProgressUpdate {
            per_mille: 0,
            rows_completed: 0,
        };
        report(initial);
        check_cancelled(cancelled)?;
        Ok(Self {
            total,
            cancelled,
            report,
            done: 0.into(),
            rows: 0.into(),
            last: Mutex::new(initial),
        })
    }

    fn advance(&self, steps: u64, rows: u32) {
        self.done.fetch_add(steps, Ordering::Relaxed);
        if rows > 0 {
            self.rows.fetch_add(rows, Ordering::Relaxed);
        }
        let mut last = self.last.lock().unwrap();
        let done = self.done.load(Ordering::Relaxed);
        debug_assert!(done <= self.total);
        let update = ProgressUpdate {
            per_mille: ((999 * u128::from(done) / u128::from(self.total)) as u16)
                .max(u16::from(done > 0))
                .max(last.per_mille),
            rows_completed: self.rows.load(Ordering::Relaxed).max(last.rows_completed),
        };
        if update != *last && !self.cancelled.load(Ordering::Relaxed) {
            *last = update;
            (self.report)(update);
        }
    }

    pub(super) fn finish(&self, height: u32) -> Result<(), RenderError> {
        debug_assert_eq!(self.done.load(Ordering::Relaxed), self.total);
        debug_assert_eq!(self.rows.load(Ordering::Relaxed), height);
        check_cancelled(self.cancelled)?;
        (self.report)(ProgressUpdate {
            per_mille: 1000,
            rows_completed: height,
        });
        Ok(())
    }
}

pub(super) const ROWS_PER_GROUP: usize = 64;

/// The same stage describes the planned work and meters its successful execution.
#[derive(Clone, Copy)]
pub(super) enum Work {
    Pointwise(u32),
    Sample(u32),
    Camera(u64),
    Film,
    PostCamera,
    MaterializedEnlarger,
    ScratchWrite,
    PrintExposure,
    Enlarger(u64),
    Glare,
    Sharpen,
    Encode(u32),
}

impl Work {
    pub(super) fn steps(self) -> u64 {
        match self {
            Self::Pointwise(rows) => u64::from(rows),
            Self::Sample(rows) | Self::Encode(rows) => {
                u64::from(rows.div_ceil(ROWS_PER_GROUP as u32))
            }
            Self::Camera(steps) | Self::Enlarger(steps) => steps,
            Self::PostCamera => super::super::PostCameraStage::ALL.len() as u64,
            Self::Film
            | Self::MaterializedEnlarger
            | Self::ScratchWrite
            | Self::PrintExposure
            | Self::Glare
            | Self::Sharpen => 1,
        }
    }

    pub(super) fn tick(self, progress: &Progress<'_>, rows: u32) {
        progress.advance(1, rows);
    }

    pub(super) fn once<T>(self, progress: Option<&Progress<'_>>, result: Option<T>) -> Option<T> {
        let value = result?;
        if let Some(progress) = progress {
            debug_assert_eq!(self.steps(), 1);
            self.tick(progress, 0);
        }
        Some(value)
    }

    pub(super) fn run<T, E>(
        self,
        progress: Option<&Progress<'_>>,
        run: impl FnOnce(&mut dyn FnMut()) -> Result<T, E>,
    ) -> Result<T, E> {
        if let Some(progress) = progress {
            let mut emitted = 0;
            let value = run(&mut || {
                emitted += 1;
                self.tick(progress, 0);
            })?;
            debug_assert_eq!(emitted, self.steps());
            Ok(value)
        } else {
            run(&mut || {})
        }
    }
}

impl Progress<'_> {
    pub(super) fn complete_rows(&self, rows: u32) {
        self.advance(0, rows);
    }
}
