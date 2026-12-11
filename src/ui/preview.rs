//! Preview policy above the one-shot spatial render requests. The caller submits
//! committed facts, executes each Work once, and returns exactly one terminal receipt.
//! Images transfer ownership at this seam; only previously published images retire.

use crate::{
    engine::{Engine, Settings},
    photo::{CropRect, Rotation},
};
use std::{
    collections::{HashMap, HashSet},
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

#[cfg(test)]
mod tests;

const MAX_DETAIL_BATCH: usize = 12;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) struct Tile {
    pub(super) x: u32,
    pub(super) y: u32,
    pub(super) stride: u32,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) enum ViewMode {
    Original,
    #[default]
    Processed,
}

impl ViewMode {
    fn other(self) -> Self {
        match self {
            Self::Original => Self::Processed,
            Self::Processed => Self::Original,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Transform {
    pub(super) rotation: Rotation,
    pub(super) crop: Option<CropRect>,
    pub(super) size: [u32; 2],
}

impl Transform {
    fn original_lane(self) -> Lane {
        if self.crop.is_some() || self.rotation != Rotation::None {
            Lane::TransformedOriginal
        } else {
            Lane::DefaultOriginal
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Scene {
    pub(super) source: u64,
    pub(super) transform: Transform,
}

/// Full Engine key. Pixel identity is slightly coarser: when auto exposure is
/// off, choosing a different metering method does not invalidate rendered pixels.
#[derive(Clone, Copy, PartialEq)]
pub(super) struct Recipe {
    pub(super) settings: Settings,
    pub(super) seed: u64,
    ev_bits: u64,
}

impl Recipe {
    pub(super) fn new(settings: Settings, seed: u64, effective_ev: f64) -> Self {
        Self {
            settings,
            seed,
            ev_bits: (effective_ev + 0.0).to_bits(),
        }
    }

    pub(super) fn exposure(self) -> f64 {
        f64::from_bits(self.ev_bits)
    }

    fn pixel_key(mut self) -> Self {
        if !self.settings.auto_exposure.enabled {
            self.settings.auto_exposure.method = Default::default();
        }
        self
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct ThumbnailTarget {
    pub(super) roll_revision: u64,
    pub(super) path: PathBuf,
}

#[derive(Clone, PartialEq)]
pub(super) struct Snapshot {
    pub(super) scene: Option<Scene>,
    pub(super) active_display_epoch: u64,
    pub(super) recipe: Recipe,
    /// Center-first demand. Paint can intersect it with the actual frame's tiles.
    pub(super) visible: Vec<Tile>,
    pub(super) mode: ViewMode,
    pub(super) load_pending: bool,
    pub(super) exporting: bool,
    pub(super) thumbnail_target: Option<ThumbnailTarget>,
}

pub(super) enum PreviewEvent<Img> {
    Reconcile {
        snapshot: Box<Snapshot>,
        /// Only on source commit, and only when default sRGB is active. A decode
        /// image has never been published and transfers directly into its slot.
        decoded_original: Option<Img>,
    },
    Completed(Receipt<Img>),
    Shutdown,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct JobId(u64);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Lane {
    DefaultOriginal,
    TransformedOriginal,
    Processed,
    Detail,
}

impl Lane {
    const OVERVIEWS: [Self; 3] = [
        Self::DefaultOriginal,
        Self::TransformedOriginal,
        Self::Processed,
    ];
    const ALL: [Self; 4] = [
        Self::DefaultOriginal,
        Self::TransformedOriginal,
        Self::Processed,
        Self::Detail,
    ];
}

pub(super) struct Work {
    pub(super) id: JobId,
    pub(super) lane: Lane,
    pub(super) scene: Scene,
    pub(super) cancel: Arc<AtomicBool>,
    pub(super) recipe: Option<Recipe>,
    pub(super) cached_engine: Option<Arc<Engine>>,
    pub(super) make_thumbnail: bool,
    /// Nonempty only for detail. Execute the first tile or the full batch.
    pub(super) candidates: Vec<Tile>,
}

#[derive(Debug, Eq, PartialEq)]
pub(super) enum Failure {
    Render,
    Engine(String),
    Interrupted,
    MalformedReceipt,
}

pub(super) enum Outcome<T> {
    Ready(T),
    Cancelled,
    Failed(Failure),
}

pub(super) enum Product<Img> {
    Overview { image: Img, thumbnail: Option<Img> },
    Detail(Vec<(Tile, Img)>),
}

pub(super) struct Receipt<Img> {
    pub(super) id: JobId,
    pub(super) outcome: Outcome<Product<Img>>,
    pub(super) attempted: Vec<Tile>,
    pub(super) built_engine: Option<Arc<Engine>>,
}

pub(super) struct Effects<Img> {
    pub(super) retired: Vec<Img>,
    pub(super) work: Vec<Work>,
    pub(super) accepted_thumbnail: Option<(ThumbnailTarget, Img)>,
    pub(super) changed: bool,
}

impl<Img> Default for Effects<Img> {
    fn default() -> Self {
        Self {
            retired: Vec::new(),
            work: Vec::new(),
            accepted_thumbnail: None,
            changed: false,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum BaseKind {
    DefaultOriginal,
    TransformedOriginal,
    ProcessedCurrent,
    ProcessedFallback,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum OverviewStatus<'a> {
    Absent,
    Waiting,
    Running,
    PausedForLoad,
    Ready,
    Failed(&'a Failure),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum DetailStatus<'a> {
    NotNeeded,
    WaitingForOverview,
    BlockedByOverview,
    Queued,
    Rendering,
    PausedForLoad,
    PausedForExport,
    Failed(&'a Failure),
    Ready,
}

pub(super) struct DetailProgress<'a> {
    pub(super) status: DetailStatus<'a>,
    pub(super) ready: usize,
    pub(super) total: usize,
    pub(super) stride: Option<u32>,
}

pub(super) struct PreviewPresentation<'a, Img> {
    pub(super) mode: ViewMode,
    pub(super) base: Option<(BaseKind, &'a Img)>,
    pub(super) tiles: &'a HashMap<Tile, Img>,
    pub(super) original: OverviewStatus<'a>,
    pub(super) processed: OverviewStatus<'a>,
    pub(super) detail: DetailProgress<'a>,
}

struct Overview<Img> {
    // Retained across recipe-only invalidation. The tag distinguishes a fallback
    // from a current result, including A -> B -> A recipes.
    published: Option<(u64, Img)>,
    failure: Option<Failure>,
}

impl<Img> Default for Overview<Img> {
    fn default() -> Self {
        Self {
            published: None,
            failure: None,
        }
    }
}

impl<Img> Overview<Img> {
    fn retire(&mut self, effects: &mut Effects<Img>) {
        if let Some((_, old)) = self.published.take() {
            effects.retired.push(old);
        }
    }

    fn publish(&mut self, generation: u64, image: Img, effects: &mut Effects<Img>) {
        self.retire(effects);
        self.published = Some((generation, image));
    }
}

struct DetailFailure {
    reason: Failure,
    // Unordered, and only the tiles the worker actually attempted. The owning
    // mode's state is reset on source, transform, display or (processed) recipe change.
    attempted: HashSet<Tile>,
}

struct Detail<Img> {
    images: HashMap<Tile, Img>,
    failure: Option<DetailFailure>,
}

impl<Img> Default for Detail<Img> {
    fn default() -> Self {
        Self {
            images: HashMap::new(),
            failure: None,
        }
    }
}

struct Batch {
    mode: ViewMode,
    candidates: Vec<Tile>,
    missing_at_dispatch: HashSet<Tile>,
}

struct Flight {
    id: JobId,
    cancel: Arc<AtomicBool>,
    recipe: Option<Recipe>,
    thumbnail: Option<ThumbnailTarget>,
    batch: Option<Batch>,
}

impl Flight {
    fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }
}

pub(super) struct PreviewScheduler<Img> {
    snapshot: Option<Box<Snapshot>>,
    visible: HashSet<Tile>,
    next_id: u64,
    recipe_gen: u64,
    flights: [Option<Flight>; 4],
    overviews: [Overview<Img>; 3],
    details: [Detail<Img>; 2],
    engine: Option<(Recipe, Arc<Engine>)>,
    closed: bool,
}

impl<Img> Default for PreviewScheduler<Img> {
    fn default() -> Self {
        Self {
            snapshot: None,
            visible: HashSet::new(),
            next_id: 0,
            recipe_gen: 0,
            flights: Default::default(),
            overviews: Default::default(),
            details: Default::default(),
            engine: None,
            closed: false,
        }
    }
}

impl<Img> PreviewScheduler<Img> {
    pub(super) fn advance(&mut self, event: PreviewEvent<Img>) -> Effects<Img> {
        let mut effects = Effects::default();
        if self.closed {
            return effects;
        }
        match event {
            PreviewEvent::Reconcile {
                snapshot,
                decoded_original,
            } => {
                self.reconcile(snapshot, decoded_original, &mut effects);
            }
            PreviewEvent::Completed(receipt) => self.complete(receipt, &mut effects),
            PreviewEvent::Shutdown => {
                for flight in self.flights.iter_mut().filter_map(Option::take) {
                    flight.cancel();
                }
                for slot in &mut self.overviews {
                    slot.retire(&mut effects);
                    slot.failure = None;
                }
                for detail in &mut self.details {
                    effects
                        .retired
                        .extend(detail.images.drain().map(|(_, image)| image));
                    detail.failure = None;
                }
                self.engine = None;
                self.snapshot = None;
                self.visible.clear();
                self.closed = true;
                effects.changed = true;
            }
        }
        self.admit(&mut effects);
        effects.changed |= !effects.work.is_empty();
        effects
    }

    fn cancel(&self, lane: Lane) {
        if let Some(flight) = &self.flights[lane as usize] {
            flight.cancel();
        }
    }

    fn reconcile(&mut self, next: Box<Snapshot>, decoded: Option<Img>, effects: &mut Effects<Img>) {
        let old = self.snapshot.as_deref();
        if old == Some(next.as_ref()) {
            return;
        }
        effects.changed = true;
        let new_source = old.and_then(|old| old.scene.map(|scene| scene.source))
            != next.scene.map(|scene| scene.source);
        let new_display =
            old.is_some_and(|old| old.active_display_epoch != next.active_display_epoch);
        let new_geometry = old.and_then(|old| old.scene) != next.scene;
        let new_recipe = old.is_some_and(|old| old.recipe.pixel_key() != next.recipe.pixel_key());
        self.recipe_gen += u64::from(new_recipe);

        for lane in Lane::OVERVIEWS {
            let clear = match lane {
                Lane::DefaultOriginal => new_source || new_display,
                _ => new_geometry || new_display,
            };
            if clear || (lane == Lane::Processed && new_recipe) {
                self.cancel(lane);
                let slot = &mut self.overviews[lane as usize];
                slot.failure = None;
                if clear {
                    slot.retire(effects);
                }
            }
        }
        if new_source
            && next.scene.is_some()
            && let Some(image) = decoded
        {
            self.overviews[Lane::DefaultOriginal as usize].publish(0, image, effects);
        }

        let visible: HashSet<_> = next.visible.iter().copied().collect();
        for mode in [ViewMode::Original, ViewMode::Processed] {
            let clear = new_geometry || new_display || (mode == ViewMode::Processed && new_recipe);
            let detail = &mut self.details[mode as usize];
            // A reorder (or removing non-failed tiles) is not new work. Unlock once
            // any failed tile leaves the viewport or a new unattempted tile enters,
            // matching the pre-receipt latch rule in `complete_detail`.
            if clear
                || detail.failure.as_ref().is_some_and(|failed| {
                    !failed.attempted.is_subset(&visible)
                        || visible.difference(&self.visible).any(|tile| {
                            !detail.images.contains_key(tile) && !failed.attempted.contains(tile)
                        })
                })
            {
                detail.failure = None;
            }
            effects.retired.extend(
                detail
                    .images
                    .extract_if(|tile, _| clear || !visible.contains(tile))
                    .map(|(_, image)| image),
            );
        }
        if let Some(flight) = &self.flights[Lane::Detail as usize] {
            let batch = flight.batch.as_ref().expect("detail flight has a batch");
            if new_geometry
                || new_display
                || (batch.mode == ViewMode::Processed && new_recipe)
                || next.exporting
                || !batch.candidates.iter().any(|tile| visible.contains(tile))
            {
                flight.cancel();
            }
        }
        self.visible = visible;
        self.snapshot = Some(next);
    }

    fn current(&self, lane: Lane) -> bool {
        self.overviews[lane as usize]
            .published
            .as_ref()
            .is_some_and(|(generation, _)| {
                lane != Lane::Processed || *generation == self.recipe_gen
            })
    }

    fn admit(&mut self, effects: &mut Effects<Img>) {
        let Some(snapshot) = &self.snapshot else {
            return;
        };
        let Some(scene) = snapshot.scene.filter(|_| !snapshot.load_pending) else {
            return;
        };
        let original = scene.transform.original_lane();
        let recipe = snapshot.recipe;
        for lane in Lane::OVERVIEWS {
            if self.flights[lane as usize].is_some()
                || self.current(lane)
                || self.overviews[lane as usize].failure.is_some()
            {
                continue;
            }
            match lane {
                Lane::DefaultOriginal if original != Lane::DefaultOriginal => continue,
                Lane::TransformedOriginal if original == Lane::DefaultOriginal => continue,
                Lane::Processed
                    if original == Lane::TransformedOriginal
                        && !self.current(original)
                        && self.overviews[original as usize].failure.is_none() =>
                {
                    continue;
                }
                // Don't duplicate a same-key Engine build already in the detail slot.
                Lane::Processed
                    if self.cached_engine(recipe).is_none()
                        && self.flights[Lane::Detail as usize]
                            .as_ref()
                            .is_some_and(|flight| flight.recipe == Some(recipe)) =>
                {
                    continue;
                }
                _ => {}
            }
            self.issue(lane, None, effects);
        }
        let snapshot = self.snapshot.as_ref().expect("admission has a snapshot");
        if snapshot.exporting || self.flights[Lane::Detail as usize].is_some() {
            return;
        }
        for mode in [snapshot.mode, snapshot.mode.other()] {
            let detail = &self.details[mode as usize];
            let missing: Vec<_> = snapshot
                .visible
                .iter()
                .copied()
                .filter(|tile| !detail.images.contains_key(tile))
                .collect();
            if missing.is_empty() {
                continue;
            }
            let base_lane = if mode == ViewMode::Processed {
                Lane::Processed
            } else {
                original
            };
            if self.current(base_lane) && detail.failure.is_none() {
                self.issue(
                    Lane::Detail,
                    Some(Batch {
                        mode,
                        candidates: missing.iter().copied().take(MAX_DETAIL_BATCH).collect(),
                        missing_at_dispatch: missing.into_iter().collect(),
                    }),
                    effects,
                );
            }
            // Preheat the other mode only once the visible detail is complete.
            break;
        }
    }

    fn cached_engine(&self, key: Recipe) -> Option<Arc<Engine>> {
        self.engine
            .as_ref()
            .filter(|(cached, _)| *cached == key)
            .map(|(_, engine)| engine.clone())
    }

    fn issue(&mut self, lane: Lane, batch: Option<Batch>, effects: &mut Effects<Img>) {
        let snapshot = self.snapshot.as_ref().expect("work needs a snapshot");
        self.next_id += 1;
        let id = JobId(self.next_id);
        let cancel = Arc::new(AtomicBool::new(false));
        let recipe = (lane == Lane::Processed
            || batch
                .as_ref()
                .is_some_and(|b| b.mode == ViewMode::Processed))
        .then_some(snapshot.recipe);
        let thumbnail = (lane == Lane::Processed)
            .then(|| snapshot.thumbnail_target.clone())
            .flatten();
        effects.work.push(Work {
            id,
            lane,
            cancel: cancel.clone(),
            scene: snapshot.scene.expect("work needs a source"),
            recipe,
            cached_engine: recipe.and_then(|key| self.cached_engine(key)),
            make_thumbnail: thumbnail.is_some(),
            candidates: batch
                .as_ref()
                .map_or_else(Vec::new, |batch| batch.candidates.clone()),
        });
        self.flights[lane as usize] = Some(Flight {
            id,
            cancel,
            recipe,
            thumbnail,
            batch,
        });
    }

    fn complete(&mut self, receipt: Receipt<Img>, effects: &mut Effects<Img>) {
        let Some(lane) = Lane::ALL.into_iter().find(|&lane| {
            self.flights[lane as usize]
                .as_ref()
                .is_some_and(|flight| flight.id == receipt.id)
        }) else {
            return;
        };
        let flight = self.flights[lane as usize].take().expect("matching flight");
        effects.changed = true;
        if let (Some(key), Some(engine)) = (flight.recipe, receipt.built_engine)
            && self
                .snapshot
                .as_ref()
                .is_some_and(|snapshot| snapshot.recipe == key)
            && self.cached_engine(key).is_none()
        {
            // An old image ticket can still bring the right Engine. It cannot
            // overwrite a hot slot for the current key with a different key.
            self.engine = Some((key, engine));
        }
        if flight.cancelled() || matches!(receipt.outcome, Outcome::Cancelled) {
            return;
        }
        if let Some(batch) = flight.batch {
            self.complete_detail(batch, receipt.attempted, receipt.outcome, effects);
            return;
        }
        let slot = &mut self.overviews[lane as usize];
        match receipt.outcome {
            Outcome::Ready(Product::Overview { image, thumbnail })
                if receipt.attempted.is_empty() =>
            {
                slot.publish(self.recipe_gen, image, effects);
                effects.accepted_thumbnail = flight.thumbnail.zip(thumbnail);
            }
            Outcome::Failed(reason) => slot.failure = Some(reason),
            _ => slot.failure = Some(Failure::MalformedReceipt),
        }
    }

    fn complete_detail(
        &mut self,
        batch: Batch,
        attempted: Vec<Tile>,
        outcome: Outcome<Product<Img>>,
        effects: &mut Effects<Img>,
    ) {
        let attempted_set: HashSet<_> = attempted.iter().copied().collect();
        let valid_attempt = (attempted.len() == 1 || attempted.len() == batch.candidates.len())
            && attempted_set.len() == attempted.len()
            && batch
                .candidates
                .iter()
                .take(attempted.len())
                .all(|tile| attempted_set.contains(tile));
        let detail = &mut self.details[batch.mode as usize];
        let reason = match outcome {
            Outcome::Ready(Product::Detail(images)) if valid_attempt => {
                let ids: HashSet<_> = images.iter().map(|(tile, _)| *tile).collect();
                if ids == attempted_set && ids.len() == images.len() {
                    for (tile, image) in images {
                        if self.visible.contains(&tile)
                            && let Some(old) = detail.images.insert(tile, image)
                        {
                            effects.retired.push(old);
                        }
                    }
                    return;
                }
                Failure::MalformedReceipt
            }
            Outcome::Failed(reason) if valid_attempt => reason,
            _ => Failure::MalformedReceipt,
        };
        if reason == Failure::MalformedReceipt {
            // A protocol error is terminal for this demand: retrying it would
            // only spin. No image in the receipt was published.
            detail.failure = Some(DetailFailure {
                reason,
                attempted: batch
                    .candidates
                    .into_iter()
                    .filter(|tile| self.visible.contains(tile))
                    .collect(),
            });
        } else if attempted_set.is_subset(&self.visible)
            && !self.visible.iter().any(|tile| {
                !detail.images.contains_key(tile) && !batch.missing_at_dispatch.contains(tile)
            })
        {
            detail.failure = Some(DetailFailure {
                reason,
                attempted: attempted_set,
            });
        }
    }

    fn overview_status(&self, lane: Lane, snapshot: &Snapshot) -> OverviewStatus<'_> {
        if self.current(lane) {
            OverviewStatus::Ready
        } else if let Some(error) = &self.overviews[lane as usize].failure {
            OverviewStatus::Failed(error)
        } else if self.flights[lane as usize]
            .as_ref()
            .is_some_and(|flight| !flight.cancelled())
        {
            OverviewStatus::Running
        } else if snapshot.load_pending {
            OverviewStatus::PausedForLoad
        } else {
            OverviewStatus::Waiting
        }
    }

    pub(super) fn present(&self) -> PreviewPresentation<'_, Img> {
        let mode = self
            .snapshot
            .as_ref()
            .map_or(ViewMode::default(), |snapshot| snapshot.mode);
        let detail = &self.details[mode as usize];
        let Some((snapshot, scene)) = self
            .snapshot
            .as_ref()
            .and_then(|snapshot| Some((snapshot, snapshot.scene?)))
        else {
            return PreviewPresentation {
                mode,
                base: None,
                tiles: &detail.images,
                original: OverviewStatus::Absent,
                processed: OverviewStatus::Absent,
                detail: DetailProgress {
                    status: DetailStatus::NotNeeded,
                    ready: 0,
                    total: 0,
                    stride: None,
                },
            };
        };
        let original_lane = scene.transform.original_lane();
        let original = self.overview_status(original_lane, snapshot);
        let processed = self.overview_status(Lane::Processed, snapshot);
        let original_base = self.overviews[original_lane as usize]
            .published
            .as_ref()
            .map(|(_, img)| {
                let kind = if original_lane == Lane::DefaultOriginal {
                    BaseKind::DefaultOriginal
                } else {
                    BaseKind::TransformedOriginal
                };
                (kind, img)
            });
        let base = match mode {
            ViewMode::Original => original_base,
            ViewMode::Processed => self.overviews[Lane::Processed as usize]
                .published
                .as_ref()
                .map(|(generation, img)| {
                    (
                        if *generation == self.recipe_gen {
                            BaseKind::ProcessedCurrent
                        } else {
                            BaseKind::ProcessedFallback
                        },
                        img,
                    )
                })
                .or(original_base),
        };
        let mode_overview = if mode == ViewMode::Original {
            original
        } else {
            processed
        };
        let total = self.visible.len();
        let ready = detail.images.len();
        let detail_running = self.flights[Lane::Detail as usize]
            .as_ref()
            .is_some_and(|flight| {
                !flight.cancelled()
                    && flight
                        .batch
                        .as_ref()
                        .is_some_and(|batch| batch.mode == mode)
            });
        let detail_status = if total == 0 {
            DetailStatus::NotNeeded
        } else if ready == total {
            DetailStatus::Ready
        } else if snapshot.exporting {
            DetailStatus::PausedForExport
        } else if detail_running {
            DetailStatus::Rendering
        } else if snapshot.load_pending {
            DetailStatus::PausedForLoad
        } else if let Some(failed) = &detail.failure {
            DetailStatus::Failed(&failed.reason)
        } else if matches!(mode_overview, OverviewStatus::Failed(_)) {
            DetailStatus::BlockedByOverview
        } else if mode_overview != OverviewStatus::Ready {
            DetailStatus::WaitingForOverview
        } else {
            DetailStatus::Queued
        };
        PreviewPresentation {
            mode,
            base,
            tiles: &detail.images,
            original,
            processed,
            detail: DetailProgress {
                status: detail_status,
                ready,
                total,
                stride: snapshot.visible.first().map(|tile| tile.stride),
            },
        }
    }
}

impl<Img> Drop for PreviewScheduler<Img> {
    fn drop(&mut self) {
        // Fallback for entity teardown after the window/atlas is already gone.
        for flight in self.flights.iter().flatten() {
            flight.cancel();
        }
    }
}
