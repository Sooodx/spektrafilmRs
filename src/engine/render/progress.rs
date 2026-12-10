use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ProgressUpdate {
    pub per_mille: u16,
    pub rows_completed: u32,
}

pub(super) type Weight = u128;

/// Reporting is synchronous and serialized, even if operations finish out of order.
/// The callback may cancel the render, but must not wait for another callback.
pub(super) struct Progress<'a> {
    pub cancelled: &'a AtomicBool,
    report: &'a (dyn Fn(ProgressUpdate) + Sync),
    total: Weight,
    state: Mutex<State>,
}

struct State {
    credited: Weight,
    rows: u32,
    last: ProgressUpdate,
}

impl<'a> Progress<'a> {
    pub(super) fn start(
        total: Weight,
        cancelled: &'a AtomicBool,
        report: &'a (dyn Fn(ProgressUpdate) + Sync),
    ) -> Result<Self, RenderError> {
        check_cancelled(cancelled)?;
        let initial = ProgressUpdate {
            per_mille: 0,
            rows_completed: 0,
        };
        report(initial);
        check_cancelled(cancelled)?;
        Ok(Self {
            total: total.max(1),
            cancelled,
            report,
            state: Mutex::new(State {
                credited: 0,
                rows: 0,
                last: initial,
            }),
        })
    }

    fn credit(&self, weight: Weight, rows: u32) {
        let mut state = self.state.lock().unwrap();
        if self.cancelled.load(Ordering::Relaxed) {
            return;
        }
        state.credited += weight;
        state.rows += rows;
        let update = ProgressUpdate {
            per_mille: ((999 * state.credited.min(self.total) / self.total) as u16)
                .max(u16::from(state.credited > 0)),
            rows_completed: state.rows,
        };
        if update != state.last {
            state.last = update;
            (self.report)(update);
        }
    }

    pub(super) fn finish(&self, height: u32) -> Result<(), RenderError> {
        check_cancelled(self.cancelled)?;
        #[cfg(debug_assertions)]
        {
            // All raster writers have joined. Check the totals without coupling
            // stage weights to the number or timing of intermediate reports.
            let state = self.state.lock().unwrap();
            debug_assert_eq!(state.credited, self.total, "frame progress weight");
            debug_assert_eq!(state.rows, height, "frame progress rows");
        }
        (self.report)(ProgressUpdate {
            per_mille: 1000,
            rows_completed: height,
        });
        Ok(())
    }

    pub(super) fn complete_rows(&self, rows: u32) {
        self.credit(0, rows);
    }
}

pub(super) const ROWS_PER_GROUP: usize = 64;

/// Relative cost per processed pixel, not a promise about callback count or elapsed time.
/// Admitted rectangles account for halos and for clipped edge tiles.
#[derive(Clone, Copy)]
pub(super) enum Stage {
    Pointwise,
    Sample,
    Camera,
    Film,
    MaterializedEnlarger,
    ScratchWrite,
    PrintExposure,
    Enlarger,
    Glare,
    Sharpen,
    Raster,
}

impl Stage {
    pub(super) fn weight(self, rect: CropRect) -> Weight {
        u128::from(rect.pixels())
            * match self {
                Self::Camera | Self::Enlarger => 8,
                Self::MaterializedEnlarger => 9,
                Self::Pointwise | Self::Sharpen => 4,
                Self::Film | Self::Raster => 3,
                Self::ScratchWrite => 2,
                Self::Sample | Self::PrintExposure | Self::Glare => 1,
            }
    }

    pub(super) fn rows(self, progress: &Progress<'_>, width: u32, rows: u32, completed: u32) {
        progress.credit(self.weight(CropRect::full(width, rows)), completed);
    }

    pub(super) fn once<T>(
        self,
        rect: CropRect,
        progress: Option<&Progress<'_>>,
        result: Option<T>,
    ) -> Option<T> {
        self.run(rect, progress, |_| result.ok_or(())).ok()
    }

    pub(super) fn run<T, E>(
        self,
        rect: CropRect,
        progress: Option<&Progress<'_>>,
        run: impl FnOnce(&mut dyn FnMut(f64)) -> Result<T, E>,
    ) -> Result<T, E> {
        measure(progress, self.weight(rect), run)
    }
}

/// Credit only this operation's new high-water mark. Success credits its exact remaining
/// share once, even if the operation was a cache hit or had no intermediate milestones.
pub(super) fn measure<T, E>(
    progress: Option<&Progress<'_>>,
    weight: Weight,
    run: impl FnOnce(&mut dyn FnMut(f64)) -> Result<T, E>,
) -> Result<T, E> {
    let Some(progress) = progress else {
        return run(&mut |_| {});
    };
    let mut credited = 0;
    let value = run(&mut |fraction| {
        // Leave the final unit for successful completion, not an inner milestone.
        let next =
            ((weight as f64 * fraction.clamp(0.0, 1.0)) as Weight).min(weight.saturating_sub(1));
        if next > credited {
            progress.credit(next - credited, 0);
            credited = next;
        }
    })?;
    progress.credit(weight - credited, 0);
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn operation_completion_credits_only_its_unreported_share() {
        let cancelled = AtomicBool::new(false);
        let updates = Mutex::new(Vec::new());
        let report = |update: ProgressUpdate| updates.lock().unwrap().push(update.per_mille);
        let progress = Progress::start(100, &cancelled, &report).unwrap();
        measure(Some(&progress), 60, |outer| {
            outer(0.5);
            measure(Some(&progress), 20, |_| Ok(()))?; // No intermediate milestones (e.g. a cache hit).
            outer(0.25); // Ignore a late, lower estimate for this operation.
            Ok::<_, ()>(())
        })
        .unwrap();
        let failed = measure(Some(&progress), 20, |report| {
            report(0.5);
            Err::<(), _>(())
        });
        assert!(failed.is_err());
        assert_eq!(*updates.lock().unwrap(), [0, 299, 499, 799, 899]);
    }
}
