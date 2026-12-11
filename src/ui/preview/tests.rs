use super::*;
use crate::photo::MeteringMethod;

fn tile(x: u32) -> Tile {
    Tile { x, y: 0, stride: 2 }
}

fn snapshot() -> Snapshot {
    Snapshot {
        scene: Some(Scene {
            source: 1,
            transform: Transform {
                rotation: Rotation::None,
                crop: None,
                size: [4096, 4096],
            },
        }),
        active_display_epoch: 0,
        recipe: Recipe::new(Settings::default(), 0, 0.0),
        visible: Vec::new(),
        mode: ViewMode::Processed,
        load_pending: false,
        exporting: false,
        thumbnail_target: None,
    }
}

#[derive(Default)]
struct Harness(PreviewScheduler<u64>);

impl Harness {
    fn sync(&mut self, snapshot: &Snapshot, decoded_original: Option<u64>) -> Effects<u64> {
        self.0.advance(PreviewEvent::Reconcile {
            snapshot: Box::new(snapshot.clone()),
            decoded_original,
        })
    }

    fn reply(
        &mut self,
        job: &Work,
        outcome: Outcome<Product<u64>>,
        attempted: Vec<Tile>,
        built_engine: Option<Arc<Engine>>,
    ) -> Effects<u64> {
        self.0.advance(PreviewEvent::Completed(Receipt {
            id: job.id,
            outcome,
            attempted,
            built_engine,
        }))
    }

    fn overview(&mut self, job: &Work, image: u64) -> Effects<u64> {
        self.reply(
            job,
            Outcome::Ready(Product::Overview {
                image,
                thumbnail: None,
            }),
            Vec::new(),
            None,
        )
    }

    fn batch(&mut self, job: &Work, images: &[(Tile, u64)]) -> Effects<u64> {
        self.reply(
            job,
            Outcome::Ready(Product::Detail(images.to_vec())),
            images.iter().map(|(tile, _)| *tile).collect(),
            None,
        )
    }

    fn fail(&mut self, job: &Work, reason: Failure, attempted: &[Tile]) -> Effects<u64> {
        self.reply(job, Outcome::Failed(reason), attempted.to_vec(), None)
    }

    fn view(&self) -> PreviewPresentation<'_, u64> {
        self.0.present()
    }

    fn check_base(&self, base: Option<(BaseKind, u64)>) {
        assert_eq!(self.view().base.map(|(kind, image)| (kind, *image)), base);
    }

    fn progress(&self) -> (DetailStatus<'_>, usize, usize, Option<u32>) {
        let detail = self.view().detail;
        (detail.status, detail.ready, detail.total, detail.stride)
    }
}

#[track_caller]
fn only(effects: Effects<u64>, lane: Lane) -> Work {
    assert_eq!(effects.work.len(), 1, "expected only {lane:?}");
    let job = effects.work.into_iter().next().unwrap();
    assert_eq!(job.lane, lane);
    job
}

fn take(effects: &mut Effects<u64>, lane: Lane) -> Work {
    let index = effects
        .work
        .iter()
        .position(|job| job.lane == lane)
        .expect("expected lane");
    effects.work.remove(index)
}

fn is_cancelled(job: &Work) -> bool {
    job.cancel.load(Ordering::Relaxed)
}

fn rotate(s: &mut Snapshot, rotation: Rotation) {
    s.scene.as_mut().unwrap().transform.rotation = rotation;
}

fn engine(key: Recipe) -> Arc<Engine> {
    Arc::new(Engine::new_with_exposure(key.settings, key.seed, key.exposure()).unwrap())
}

#[test]
fn presentation_uses_only_current_geometry_and_the_effective_mode() {
    let mut h = Harness::default();
    let mut s = snapshot();
    let scene = s.scene.take();
    assert!(h.sync(&s, None).work.is_empty());
    assert_eq!(h.view().processed, OverviewStatus::Absent);
    h.check_base(None);
    assert_eq!(h.progress(), (DetailStatus::NotNeeded, 0, 0, None));

    s.scene = scene;
    s.visible = vec![tile(0)];
    let processed = only(h.sync(&s, Some(10)), Lane::Processed);
    h.check_base(Some((BaseKind::DefaultOriginal, 10)));
    assert_eq!(h.view().processed, OverviewStatus::Running);
    assert_eq!(h.view().detail.status, DetailStatus::WaitingForOverview);
    assert!(h.view().tiles.is_empty());
    s.mode = ViewMode::Original;
    let detail = only(h.sync(&s, None), Lane::Detail);
    assert_eq!(h.view().mode, ViewMode::Original);
    assert_eq!(h.view().original, OverviewStatus::Ready);
    assert!(detail.recipe.is_none());
    assert!(h.batch(&detail, &[(tile(0), 11)]).work.is_empty());
    assert_eq!(h.view().tiles.get(&tile(0)), Some(&11));

    rotate(&mut s, Rotation::Cw90);
    let mut effects = h.sync(&s, None);
    let original = take(&mut effects, Lane::TransformedOriginal);
    assert!(effects.work.is_empty());
    assert_eq!(effects.retired, [11]);
    assert!(is_cancelled(&processed));
    h.check_base(None); // Never stretch the untransformed base into the rotated view.
    assert_eq!(h.view().original, OverviewStatus::Running);
    let detail = only(h.overview(&original, 12), Lane::Detail);
    h.check_base(Some((BaseKind::TransformedOriginal, 12)));
    assert_eq!(h.view().detail.status, DetailStatus::Rendering);
    s.exporting = true;
    assert!(h.sync(&s, None).work.is_empty());
    assert!(is_cancelled(&detail));
    assert_eq!(h.view().detail.status, DetailStatus::PausedForExport);
}

#[test]
fn rapid_edits_merge_and_keep_the_old_recipe_until_the_latest_ticket_publishes() {
    let mut h = Harness::default();
    let mut s = snapshot();
    let initial = only(h.sync(&s, Some(10)), Lane::Processed);
    h.overview(&initial, 20);
    h.check_base(Some((BaseKind::ProcessedCurrent, 20)));
    s.recipe.seed = 1;
    let a = only(h.sync(&s, None), Lane::Processed);
    s.recipe.seed = 2;
    assert!(h.sync(&s, None).work.is_empty());
    assert!(is_cancelled(&a));
    s.recipe.seed = 3;
    let effects = h.sync(&s, None);
    assert!(effects.changed && effects.retired.is_empty() && effects.work.is_empty());
    h.check_base(Some((BaseKind::ProcessedFallback, 20)));
    assert_eq!(h.view().processed, OverviewStatus::Waiting);
    let effects = h.overview(&a, 21);
    assert!(effects.retired.is_empty());
    let latest = only(effects, Lane::Processed);
    assert_eq!(latest.recipe.unwrap().seed, 3);
    let duplicate = h.overview(&a, 22);
    assert!(!duplicate.changed && duplicate.retired.is_empty() && duplicate.work.is_empty());
    assert_eq!(h.view().processed, OverviewStatus::Running);
    let effects = h.overview(&latest, 23);
    assert!(effects.changed);
    assert_eq!(effects.retired, [20]);
    h.check_base(Some((BaseKind::ProcessedCurrent, 23)));
}

#[test]
fn transform_aba_source_commit_and_roll_clear_invalidate_all_affected_tickets() {
    let mut h = Harness::default();
    let mut s = snapshot();
    s.mode = ViewMode::Original;
    s.visible = vec![tile(0)];
    rotate(&mut s, Rotation::Cw90);
    let first = only(h.sync(&s, Some(1)), Lane::TransformedOriginal);
    rotate(&mut s, Rotation::Cw270);
    assert!(h.sync(&s, None).work.is_empty());
    rotate(&mut s, Rotation::Cw90);
    assert!(h.sync(&s, None).work.is_empty());
    assert!(is_cancelled(&first));
    let retry = only(h.overview(&first, 100), Lane::TransformedOriginal);
    h.check_base(None);
    let mut effects = h.overview(&retry, 2);
    let processed = take(&mut effects, Lane::Processed);
    let details = take(&mut effects, Lane::Detail);
    // Same path/reload: the decoder's applied revision is what changes.
    s.scene.as_mut().unwrap().source += 1;
    let mut effects = h.sync(&s, Some(3));
    assert_eq!(effects.retired, [1, 2]);
    assert!(is_cancelled(&processed) && is_cancelled(&details));
    let reloaded = take(&mut effects, Lane::TransformedOriginal);
    assert!(h.batch(&details, &[(tile(0), 200)]).retired.is_empty());
    assert!(h.overview(&processed, 300).work.is_empty());
    h.check_base(None);
    s.scene = None;
    s.visible.clear();
    assert_eq!(h.sync(&s, None).retired, [3]);
    assert!(is_cancelled(&reloaded));
    assert!(h.overview(&reloaded, 400).retired.is_empty());
    assert_eq!(h.view().original, OverviewStatus::Absent);
}

#[test]
fn only_an_active_icc_change_clears_old_overviews_and_tiles() {
    let mut h = Harness::default();
    let mut s = snapshot();
    s.visible = vec![tile(0)];
    let old = only(h.sync(&s, Some(1)), Lane::Processed);
    // Cancelling an ICC selection/load or clearing an error does not change the facts.
    assert!(!h.sync(&s, None).changed);
    assert!(!is_cancelled(&old));
    let detail = only(h.overview(&old, 2), Lane::Detail);
    let preheat = only(h.batch(&detail, &[(tile(0), 3)]), Lane::Detail);
    s.active_display_epoch += 1;
    let mut effects = h.sync(&s, None);
    assert_eq!(effects.retired, [1, 2, 3]);
    let default = take(&mut effects, Lane::DefaultOriginal);
    let processed = take(&mut effects, Lane::Processed);
    h.check_base(None);
    assert!(h.view().tiles.is_empty());
    assert!(is_cancelled(&preheat));
    assert!(h.batch(&preheat, &[(tile(0), 4)]).retired.is_empty());
    // Reset back to sRGB while both ICC conversions are in flight.
    s.active_display_epoch += 1;
    assert!(h.sync(&s, None).work.is_empty());
    assert!(is_cancelled(&default) && is_cancelled(&processed));
    let fresh = only(h.overview(&processed, 5), Lane::Processed);
    let default = only(h.overview(&default, 6), Lane::DefaultOriginal);
    h.check_base(None);
    h.overview(&default, 7);
    h.check_base(Some((BaseKind::DefaultOriginal, 7)));
    only(h.overview(&fresh, 8), Lane::Detail);
    h.check_base(Some((BaseKind::ProcessedCurrent, 8)));
}

#[test]
fn lane_failures_are_terminal_and_do_not_poison_other_lanes() {
    let mut h = Harness::default();
    let mut s = snapshot();
    rotate(&mut s, Rotation::Cw90);
    s.visible = vec![tile(0)];
    let transformed = only(h.sync(&s, Some(1)), Lane::TransformedOriginal);
    let processed = only(h.fail(&transformed, Failure::Render, &[]), Lane::Processed);
    assert_eq!(h.view().original, OverviewStatus::Failed(&Failure::Render));
    h.check_base(None);
    s.mode = ViewMode::Original;
    assert!(h.sync(&s, None).work.is_empty());
    h.check_base(None);
    assert_eq!(h.view().detail.status, DetailStatus::BlockedByOverview);
    let error = Failure::Engine("invalid recipe".into());
    assert!(
        h.fail(&processed, Failure::Engine("invalid recipe".into()), &[])
            .work
            .is_empty()
    );
    assert_eq!(h.view().processed, OverviewStatus::Failed(&error));
    s.mode = ViewMode::Processed;
    assert!(h.sync(&s, None).work.is_empty());
    assert_eq!(h.view().detail.status, DetailStatus::BlockedByOverview);
    s.recipe.seed = 1;
    let processed = only(h.sync(&s, None), Lane::Processed);
    let detail = only(h.overview(&processed, 2), Lane::Detail);
    assert!(
        h.fail(
            &detail,
            Failure::Engine("detail construction".into()),
            &[tile(0)]
        )
        .work
        .is_empty()
    );
    assert_eq!(h.view().processed, OverviewStatus::Ready);
    assert!(matches!(
        h.view().detail.status,
        DetailStatus::Failed(Failure::Engine(_))
    ));
    h.check_base(Some((BaseKind::ProcessedCurrent, 2)));

    // DefaultOriginal is only scheduled when the untransformed view is active;
    // changing display ICC while rotated does not eagerly build an invisible base.
    s.active_display_epoch += 1;
    let transformed_after_icc = only(h.sync(&s, None), Lane::TransformedOriginal);
    s.scene.as_mut().unwrap().transform.rotation = Rotation::None;
    let mut effects = h.sync(&s, None);
    assert!(is_cancelled(&transformed_after_icc));
    let default = take(&mut effects, Lane::DefaultOriginal);
    let processed = take(&mut effects, Lane::Processed);
    assert!(effects.work.is_empty());
    s.active_display_epoch += 1;
    assert!(h.sync(&s, None).work.is_empty());
    assert!(is_cancelled(&default) && is_cancelled(&processed));
    let default = only(
        h.reply(&default, Outcome::Cancelled, vec![], None),
        Lane::DefaultOriginal,
    );
    let processed = only(
        h.reply(&processed, Outcome::Cancelled, vec![], None),
        Lane::Processed,
    );
    assert!(!is_cancelled(&default));
    assert!(h.fail(&default, Failure::Render, &[]).work.is_empty());
    assert_eq!(h.view().original, OverviewStatus::Failed(&Failure::Render));
    let details = only(h.overview(&processed, 3), Lane::Detail);
    assert!(
        h.fail(&details, Failure::Render, &[tile(0)])
            .work
            .is_empty()
    );
}

#[test]
fn engine_slot_reuses_exact_keys_but_rejects_an_obsolete_build() {
    let mut h = Harness::default();
    let mut s = snapshot();
    s.recipe.settings.auto_exposure.enabled = false;
    let initial = only(h.sync(&s, Some(1)), Lane::Processed);
    let hot = engine(s.recipe);
    assert!(initial.cached_engine.is_none());
    h.reply(
        &initial,
        Outcome::Ready(Product::Overview {
            image: 2,
            thumbnail: None,
        }),
        vec![],
        Some(hot.clone()),
    );
    s.recipe = Recipe::new(s.recipe.settings, s.recipe.seed, -0.0);
    s.visible = vec![tile(0)];
    let detail = only(h.sync(&s, None), Lane::Detail);
    assert!(Arc::ptr_eq(detail.cached_engine.as_ref().unwrap(), &hot));
    s.active_display_epoch += 1;
    let mut effects = h.sync(&s, None);
    let default = take(&mut effects, Lane::DefaultOriginal);
    let overview = take(&mut effects, Lane::Processed);
    assert!(Arc::ptr_eq(overview.cached_engine.as_ref().unwrap(), &hot));
    h.reply(&detail, Outcome::Cancelled, vec![tile(0)], None);
    h.overview(&default, 3);
    let detail = only(h.overview(&overview, 4), Lane::Detail);
    s.visible.clear();
    s.scene.as_mut().unwrap().source += 1;
    let overview = only(h.sync(&s, Some(5)), Lane::Processed);
    assert!(Arc::ptr_eq(overview.cached_engine.as_ref().unwrap(), &hot));
    h.reply(&detail, Outcome::Cancelled, vec![tile(0)], None);
    h.overview(&overview, 6);

    // Disabled metering method doesn't change pixels, but is part of the Engine key.
    s.recipe.settings.auto_exposure.method = MeteringMethod::Average;
    s.visible = vec![tile(0)];
    let detail = only(h.sync(&s, None), Lane::Detail);
    assert!(detail.cached_engine.is_none());
    h.check_base(Some((BaseKind::ProcessedCurrent, 6)));
    let stale = engine(s.recipe);
    s.recipe.seed += 1;
    s.recipe.settings.auto_exposure.enabled = true;
    s.recipe = Recipe::new(s.recipe.settings, s.recipe.seed, 0.5);
    let overview = only(h.sync(&s, None), Lane::Processed);
    assert!(overview.cached_engine.is_none() && is_cancelled(&detail));
    let hot = engine(s.recipe);
    assert!(
        h.reply(
            &overview,
            Outcome::Ready(Product::Overview {
                image: 7,
                thumbnail: None
            }),
            vec![],
            Some(hot.clone())
        )
        .work
        .is_empty()
    );
    let next = only(
        h.reply(&detail, Outcome::Cancelled, vec![tile(0)], Some(stale)),
        Lane::Detail,
    );
    assert!(Arc::ptr_eq(next.cached_engine.as_ref().unwrap(), &hot));
    s.recipe = Recipe::new(s.recipe.settings, s.recipe.seed, 1.0);
    assert!(
        only(h.sync(&s, None), Lane::Processed)
            .cached_engine
            .is_none()
    );
}

#[test]
fn visible_mode_gets_the_shared_slot_and_comparison_does_not_cancel_a_batch() {
    let mut h = Harness::default();
    let mut s = snapshot();
    s.visible = (0..14).map(tile).collect();
    let overview = only(h.sync(&s, Some(1)), Lane::Processed);
    assert_eq!(
        h.progress(),
        (DetailStatus::WaitingForOverview, 0, 14, Some(2))
    );
    let a = only(h.overview(&overview, 2), Lane::Detail);
    assert!(a.recipe.is_some());
    assert_eq!(a.candidates, (0..12).map(tile).collect::<Vec<_>>());
    assert_eq!(h.progress(), (DetailStatus::Rendering, 0, 14, Some(2)));
    s.mode = ViewMode::Original;
    assert!(h.sync(&s, None).work.is_empty());
    assert_eq!(h.progress(), (DetailStatus::Queued, 0, 14, Some(2)));
    assert!(!is_cancelled(&a));
    s.mode = ViewMode::Processed;
    h.sync(&s, None);
    let batch = a
        .candidates
        .iter()
        .map(|tile| (*tile, u64::from(tile.x) + 10))
        .rev()
        .collect::<Vec<_>>();
    let b = only(h.batch(&a, &batch), Lane::Detail);
    assert_eq!(h.progress(), (DetailStatus::Rendering, 12, 14, Some(2)));
    assert_eq!(b.candidates, [tile(12), tile(13)]);
    let c = only(h.batch(&b, &[(tile(12), 22)]), Lane::Detail);
    assert_eq!(c.candidates, [tile(13)]);
    assert_eq!(h.progress(), (DetailStatus::Rendering, 13, 14, Some(2)));
    let preheat = only(h.batch(&c, &[(tile(13), 23)]), Lane::Detail);
    assert!(preheat.recipe.is_none());
    assert_eq!(preheat.candidates[0], tile(0));
    assert_eq!(h.progress(), (DetailStatus::Ready, 14, 14, Some(2)));
    s.visible.clear();
    assert_eq!(h.sync(&s, None).retired.len(), 14);
    assert_eq!(h.progress(), (DetailStatus::NotNeeded, 0, 0, None));
}

#[test]
fn pan_only_publishes_overlap_and_failure_latches_ignore_order_and_old_missing_tiles() {
    let mut h = Harness::default();
    let mut s = snapshot();
    s.visible = vec![tile(0), tile(1), tile(2), tile(3)];
    let overview = only(h.sync(&s, Some(1)), Lane::Processed);
    let a = only(h.overview(&overview, 2), Lane::Detail);
    s.visible = vec![tile(1), tile(2), tile(3), tile(4)];
    assert!(h.sync(&s, None).work.is_empty());
    assert!(!is_cancelled(&a));
    let effects = h.batch(
        &a,
        &[(tile(0), 10), (tile(1), 11), (tile(2), 12), (tile(3), 13)],
    );
    assert!(effects.retired.is_empty()); // Tile 0 was never published.
    let b = only(effects, Lane::Detail);
    assert_eq!(h.progress(), (DetailStatus::Rendering, 3, 4, Some(2)));
    assert_eq!(b.candidates, [tile(4)]);
    s.visible = vec![tile(3), tile(4), tile(5)];
    let mut effects = h.sync(&s, None);
    effects.retired.sort_unstable();
    assert_eq!(effects.retired, [11, 12]);
    assert_eq!(h.view().tiles.get(&tile(3)), Some(&13));
    let c = only(h.fail(&b, Failure::Render, &[tile(4)]), Lane::Detail);
    assert_eq!(c.candidates, [tile(4), tile(5)]);
    s.visible = vec![tile(3), tile(5)];
    h.sync(&s, None);
    let d = only(
        h.fail(&c, Failure::Render, &[tile(4), tile(5)]),
        Lane::Detail,
    );
    assert_eq!(d.candidates, [tile(5)]); // Partial offscreen failure cannot lock the new demand.
    s.visible = vec![tile(3), tile(5), tile(6)];
    h.sync(&s, None);
    let e = only(h.fail(&d, Failure::Render, &[tile(5)]), Lane::Detail);
    assert!(h.fail(&e, Failure::Render, &[tile(5)]).work.is_empty());
    assert_eq!(
        h.view().detail.status,
        DetailStatus::Failed(&Failure::Render)
    );
    s.visible.reverse();
    assert!(h.sync(&s, None).work.is_empty());
    s.visible.retain(|t| t.x != 3);
    assert_eq!(h.sync(&s, None).retired, [13]);
    assert!(matches!(h.view().detail.status, DetailStatus::Failed(_)));
    // Panning the failed tile offscreen unlocks the remaining unattempted tile,
    // symmetric with pre-receipt offscreen filtering.
    s.visible.retain(|t| t.x != 5);
    let retry_unattempted = only(h.sync(&s, None), Lane::Detail);
    assert_eq!(retry_unattempted.candidates, [tile(6)]);
    assert!(
        h.fail(&retry_unattempted, Failure::Render, &[tile(6)])
            .work
            .is_empty()
    );
    assert!(matches!(h.view().detail.status, DetailStatus::Failed(_)));
    s.visible.insert(0, tile(7));
    let next = only(h.sync(&s, None), Lane::Detail);
    assert_eq!(next.candidates[0], tile(7));
    s.visible.iter_mut().for_each(|tile| tile.stride = 1);
    assert!(h.sync(&s, None).work.is_empty() && is_cancelled(&next));
    let new_stride = only(
        h.reply(&next, Outcome::Cancelled, vec![], None),
        Lane::Detail,
    );
    assert_eq!(new_stride.candidates[0].stride, 1);
}

#[test]
fn pending_load_accepts_old_work_but_export_cancels_only_detail_and_then_resumes() {
    let mut h = Harness::default();
    let mut s = snapshot();
    s.visible = vec![tile(0)];
    let overview = only(h.sync(&s, Some(1)), Lane::Processed);
    s.load_pending = true;
    let effects = h.sync(&s, None);
    assert!(effects.work.is_empty() && !is_cancelled(&overview));
    assert!(h.overview(&overview, 2).work.is_empty());
    h.check_base(Some((BaseKind::ProcessedCurrent, 2)));
    assert_eq!(h.view().detail.status, DetailStatus::PausedForLoad);
    s.load_pending = false; // Failure/return to the current frame releases the gate.
    let detail = only(h.sync(&s, None), Lane::Detail);
    s.load_pending = true;
    assert!(h.sync(&s, None).work.is_empty() && !is_cancelled(&detail));
    assert_eq!(h.view().detail.status, DetailStatus::Rendering);
    assert!(h.batch(&detail, &[(tile(0), 3)]).work.is_empty());
    assert_eq!(h.progress(), (DetailStatus::Ready, 1, 1, Some(2)));

    // A WB decode committed, but a deferred roll switch already queued the next load.
    s.scene.as_mut().unwrap().source += 1;
    let effects = h.sync(&s, Some(4));
    assert_eq!(effects.retired, [1, 2, 3]);
    assert!(effects.work.is_empty());
    h.check_base(Some((BaseKind::DefaultOriginal, 4)));
    s.load_pending = false;
    let overview = only(h.sync(&s, None), Lane::Processed);
    let detail = only(h.overview(&overview, 5), Lane::Detail);
    s.exporting = true;
    s.recipe.seed += 1;
    rotate(&mut s, Rotation::Cw90);
    let original = only(h.sync(&s, None), Lane::TransformedOriginal);
    assert!(is_cancelled(&detail));
    let overview = only(h.overview(&original, 6), Lane::Processed);
    assert!(h.overview(&overview, 7).work.is_empty());
    assert_eq!(h.view().detail.status, DetailStatus::PausedForExport);
    s.exporting = false;
    assert!(h.sync(&s, None).work.is_empty()); // Cancellation hasn't been acknowledged yet.
    let next = only(h.batch(&detail, &[(tile(0), 8)]), Lane::Detail);
    assert!(next.recipe.is_some());
    h.check_base(Some((BaseKind::ProcessedCurrent, 7)));
}

#[test]
fn export_pauses_in_flight_detail_without_cancelling_either_overview() {
    let mut h = Harness::default();
    let mut s = snapshot();
    s.mode = ViewMode::Original;
    s.visible = vec![tile(0)];
    s.active_display_epoch = 1;
    let mut effects = h.sync(&s, None);
    let default = take(&mut effects, Lane::DefaultOriginal);
    let processed = take(&mut effects, Lane::Processed);
    let detail = only(h.overview(&default, 1), Lane::Detail);
    assert_eq!(h.view().processed, OverviewStatus::Running);
    s.exporting = true;
    assert!(h.sync(&s, None).work.is_empty());
    assert!(is_cancelled(&detail) && !is_cancelled(&processed));
    assert!(h.overview(&processed, 2).work.is_empty());
    assert_eq!(h.view().processed, OverviewStatus::Ready);
    assert_eq!(h.view().detail.status, DetailStatus::PausedForExport);
    h.check_base(Some((BaseKind::DefaultOriginal, 1)));
    assert!(
        h.reply(&detail, Outcome::Cancelled, vec![tile(0)], None)
            .work
            .is_empty()
    );
    s.exporting = false;
    assert!(only(h.sync(&s, None), Lane::Detail).recipe.is_none());
}

#[test]
fn recipe_changes_unlock_processed_detail_but_leave_original_failure_latched() {
    let mut h = Harness::default();
    let mut s = snapshot();
    s.mode = ViewMode::Original;
    s.visible = vec![tile(0)];
    let mut effects = h.sync(&s, Some(1));
    let processed = take(&mut effects, Lane::Processed);
    let original_detail = take(&mut effects, Lane::Detail);
    assert!(
        h.fail(&original_detail, Failure::Render, &[tile(0)])
            .work
            .is_empty()
    );
    h.overview(&processed, 2);
    s.mode = ViewMode::Processed;
    let processed_detail = only(h.sync(&s, None), Lane::Detail);
    assert!(
        h.fail(&processed_detail, Failure::Render, &[tile(0)])
            .work
            .is_empty()
    );
    s.recipe.seed += 1;
    let processed = only(h.sync(&s, None), Lane::Processed);
    let detail = only(h.overview(&processed, 3), Lane::Detail);
    assert!(detail.recipe.is_some());
    s.mode = ViewMode::Original;
    assert!(h.sync(&s, None).work.is_empty());
    assert_eq!(
        h.view().detail.status,
        DetailStatus::Failed(&Failure::Render)
    );
    h.check_base(Some((BaseKind::DefaultOriginal, 1)));
}

#[test]
fn shutdown_retires_each_published_image_once_and_ignores_late_callbacks() {
    let mut h = Harness::default();
    let mut s = snapshot();
    s.visible = vec![tile(0), tile(1)];
    let overview = only(h.sync(&s, Some(1)), Lane::Processed);
    let detail = only(h.overview(&overview, 2), Lane::Detail);
    let detail = only(h.batch(&detail, &[(tile(0), 3)]), Lane::Detail);
    let effects = h.0.advance(PreviewEvent::Shutdown);
    assert_eq!(effects.retired, [1, 2, 3]);
    assert!(effects.work.is_empty() && is_cancelled(&detail));
    h.check_base(None);
    assert!(h.view().tiles.is_empty());
    assert!(!h.0.advance(PreviewEvent::Shutdown).changed);
    assert!(!h.batch(&detail, &[(tile(1), 4)]).changed);
    assert!(!h.sync(&s, Some(5)).changed);
}

#[test]
fn thumbnail_handoff_uses_the_accepted_overviews_original_opaque_target() {
    let mut h = Harness::default();
    let mut s = snapshot();
    let outgoing = ThumbnailTarget {
        roll_revision: 2,
        path: "outgoing.tif".into(),
    };
    s.thumbnail_target = Some(outgoing.clone());
    let a = only(h.sync(&s, Some(1)), Lane::Processed);
    assert!(a.make_thumbnail);
    s.recipe.seed += 1;
    h.sync(&s, None);
    let stale = h.reply(
        &a,
        Outcome::Ready(Product::Overview {
            image: 2,
            thumbnail: Some(20),
        }),
        vec![],
        None,
    );
    assert!(stale.accepted_thumbnail.is_none() && stale.retired.is_empty());
    let b = only(stale, Lane::Processed);
    s.load_pending = true;
    s.thumbnail_target = Some(ThumbnailTarget {
        roll_revision: 3,
        path: "next.tif".into(),
    });
    assert!(h.sync(&s, None).work.is_empty());
    // The roll owns revision validation; navigation alone doesn't reject valid pixels.
    let accepted = h.reply(
        &b,
        Outcome::Ready(Product::Overview {
            image: 3,
            thumbnail: Some(30),
        }),
        vec![],
        None,
    );
    assert_eq!(accepted.accepted_thumbnail, Some((outgoing, 30)));
    s.load_pending = false;
    s.thumbnail_target = None; // Crop draft (also the no-roll snapshot).
    s.recipe.seed += 1;
    let c = only(h.sync(&s, None), Lane::Processed);
    assert!(!c.make_thumbnail);
    let effects = h.reply(
        &c,
        Outcome::Ready(Product::Overview {
            image: 4,
            thumbnail: Some(40),
        }),
        vec![],
        None,
    );
    assert!(effects.accepted_thumbnail.is_none());
    assert_eq!(effects.retired, [3]);
}

#[test]
fn malformed_detail_receipts_publish_nothing_and_clear_the_matching_slot() {
    let a = tile(0);
    let b = tile(1);
    for (attempted, images) in [
        (vec![a, b], vec![(a, 10)]),
        (vec![a], vec![(a, 10), (b, 11)]),
        (vec![a, b], vec![(a, 10), (a, 11)]),
        (vec![a, b], vec![(a, 10), (tile(9), 11)]),
        (vec![a, a], vec![(a, 10), (b, 11)]),
        (vec![b], vec![(b, 11)]),
        (vec![], vec![]),
    ] {
        let mut h = Harness::default();
        let mut s = snapshot();
        s.visible = vec![a, b];
        let overview = only(h.sync(&s, Some(1)), Lane::Processed);
        let detail = only(h.overview(&overview, 2), Lane::Detail);
        assert!(!h.batch(&overview, &[(a, 90)]).changed); // Wrong ID (old lane ticket).
        assert_eq!(h.view().detail.status, DetailStatus::Rendering);
        let effects = h.reply(
            &detail,
            Outcome::Ready(Product::Detail(images)),
            attempted,
            None,
        );
        assert!(effects.changed && effects.retired.is_empty() && effects.work.is_empty());
        assert!(h.view().tiles.is_empty());
        assert_eq!(
            h.progress(),
            (
                DetailStatus::Failed(&Failure::MalformedReceipt),
                0,
                2,
                Some(2)
            )
        );
        assert_eq!(h.view().processed, OverviewStatus::Ready);
        s.visible.insert(0, tile(2));
        let next = only(h.sync(&s, None), Lane::Detail);
        assert!(
            h.fail(&next, Failure::Interrupted, &[tile(2)])
                .work
                .is_empty()
        );
        assert_eq!(
            h.view().detail.status,
            DetailStatus::Failed(&Failure::Interrupted)
        );
    }
}
