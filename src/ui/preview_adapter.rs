//! Darkroom adapter: snapshot transactions, execute work off-thread, and consume effects.

use super::{
    Darkroom, PREVIEW_MAX_SIDE,
    canvas::TILE_SIDE,
    filmstrip::preview_thumbnail,
    preview::{
        Effects, Failure, Lane, Outcome, PreviewEvent, Product, Receipt, Recipe, Scene, Snapshot,
        Transform, Work,
    },
    render_image,
};
use crate::{
    engine::Engine,
    photo::{DisplayProfile, Photo},
};
use futures_channel::oneshot;
use gpui::{BackgroundExecutor, Context, RenderImage, Window};
use image::RgbaImage;
use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

type PreviewImage = Arc<RenderImage>;

impl Darkroom {
    pub(super) fn reconcile_preview(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.reconcile_preview_with_decode(None, window, cx);
    }

    pub(super) fn reconcile_preview_with_decode(
        &mut self,
        decoded_original: Option<PreviewImage>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let scene = self
            .session
            .photo()
            .zip(self.active_rect())
            .map(|(loaded, rect)| Scene {
                source: loaded.revision,
                transform: Transform {
                    rotation: self.active_rotation(),
                    crop: self.active_crop(),
                    size: [rect.width, rect.height],
                },
            });
        let snapshot = Snapshot {
            scene,
            active_display_epoch: self.active_display_epoch,
            recipe: Recipe::new(
                self.session.settings(),
                self.session.effect_seed(),
                self.session.effective_auto_exposure_ev(),
            ),
            visible: self.visible_tiles(),
            mode: self.visible_mode(),
            load_pending: self.session.load_pending(),
            exporting: self.export.is_running(),
            thumbnail_target: self
                .session
                .photo()
                .and_then(|loaded| self.preview_thumb_target(&loaded.path)),
        };
        self.dispatch_preview(
            PreviewEvent::Reconcile {
                snapshot: Box::new(snapshot),
                decoded_original: decoded_original.filter(|_| self.display_profile.is_none()),
            },
            window,
            cx,
        );
    }

    pub(super) fn dispatch_preview(
        &mut self,
        event: PreviewEvent<PreviewImage>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Effects {
            retired,
            work,
            accepted_thumbnail,
            changed,
        } = self.preview.advance(event);
        for image in retired {
            let _ = window.drop_image(image);
        }
        for job in work {
            let source = self
                .session
                .photo()
                .filter(|loaded| loaded.revision == job.scene.source)
                .map(|loaded| (loaded.photo.clone(), loaded.original_srgb.clone()));
            let profile = self.display_profile.clone();
            let receiver = submit(cx.background_executor(), job, move |job, receipt| {
                let Some((photo, original)) = source else {
                    return Outcome::Failed(Failure::Interrupted);
                };
                execute(job, &photo, &original, profile.as_deref(), receipt)
            });
            cx.spawn_in(window, async move |view, cx| {
                if let Ok(receipt) = receiver.await {
                    let _ = cx.update(|window, cx| {
                        view.update(cx, |this, cx| {
                            this.dispatch_preview(PreviewEvent::Completed(receipt), window, cx);
                        })
                    });
                }
            })
            .detach();
        }
        if let Some((target, image)) = accepted_thumbnail {
            self.store_preview_thumb(target, image, window);
        }
        if changed {
            cx.notify();
        }
    }
}

fn submit(
    executor: &BackgroundExecutor,
    job: Work,
    run: impl FnOnce(&Work, &mut Receipt<PreviewImage>) -> Outcome<Product<PreviewImage>>
    + Send
    + 'static,
) -> oneshot::Receiver<Receipt<PreviewImage>> {
    let (sender, receiver) = oneshot::channel();
    let mut completion = Completion {
        sender: Some(sender),
        cancel: job.cancel.clone(),
        receipt: Some(Receipt {
            id: job.id,
            outcome: Outcome::Failed(Failure::Interrupted),
            attempted: job.candidates.first().copied().into_iter().collect(),
            built_engine: None,
        }),
    };
    // Own the guard before submitting: dropping an unpolled future also sends
    // a receipt. Catch panics before unwinding into the platform executor.
    executor
        .spawn(async move {
            let _ = catch_unwind(AssertUnwindSafe(|| {
                let receipt = completion.receipt.as_mut().expect("unacknowledged job");
                receipt.outcome = run(&job, receipt);
            }));
            drop(completion);
        })
        .detach();
    receiver
}

struct Completion {
    sender: Option<oneshot::Sender<Receipt<PreviewImage>>>,
    cancel: Arc<AtomicBool>,
    receipt: Option<Receipt<PreviewImage>>,
}

impl Drop for Completion {
    fn drop(&mut self) {
        if let (Some(sender), Some(mut receipt)) = (self.sender.take(), self.receipt.take()) {
            if self.cancel.load(Ordering::Relaxed) {
                receipt.outcome = Outcome::Cancelled;
            }
            let _ = sender.send(receipt);
        }
    }
}

fn render_outcome<T>(image: Option<T>, cancel: &AtomicBool) -> Outcome<T> {
    if cancel.load(Ordering::Relaxed) {
        Outcome::Cancelled
    } else if let Some(image) = image {
        Outcome::Ready(image)
    } else {
        Outcome::Failed(Failure::Render)
    }
}

fn execute(
    job: &Work,
    photo: &Photo,
    original: &RgbaImage,
    profile: Option<&DisplayProfile>,
    receipt: &mut Receipt<PreviewImage>,
) -> Outcome<Product<PreviewImage>> {
    let cancelled = || job.cancel.load(Ordering::Relaxed);
    if cancelled() {
        return Outcome::Cancelled;
    }
    if job.cached_engine.is_none()
        && let Some(key) = job.recipe
    {
        match Engine::new_with_exposure(key.settings, key.seed, key.exposure()) {
            Ok(engine) => receipt.built_engine = Some(Arc::new(engine)),
            Err(error) => return Outcome::Failed(Failure::Engine(error)),
        }
    }
    let engine = job
        .cached_engine
        .as_deref()
        .or(receipt.built_engine.as_deref());
    if cancelled() {
        return Outcome::Cancelled;
    }
    let Transform {
        rotation,
        crop,
        size,
    } = job.scene.transform;
    match job.lane {
        Lane::DefaultOriginal => render_outcome(
            Some(Product::Overview {
                image: render_image(original.clone(), profile),
                thumbnail: None,
            }),
            &job.cancel,
        ),
        Lane::TransformedOriginal | Lane::Processed => {
            let output = photo
                .preview_cancellable(PREVIEW_MAX_SIDE, rotation, crop, engine, &job.cancel)
                .filter(|_| !cancelled())
                .map(|image| Product::Overview {
                    thumbnail: job
                        .make_thumbnail
                        .then(|| preview_thumbnail(&image, profile)),
                    image: render_image(image, profile),
                });
            render_outcome(output, &job.cancel)
        }
        Lane::Detail => {
            let Some(first) = job.candidates.first() else {
                return Outcome::Failed(Failure::MalformedReceipt);
            };
            let rect = crop.unwrap_or_else(|| photo.rotated_full_rect(rotation));
            if engine.is_some_and(|engine| {
                photo.prefers_preview_batch(rotation, rect, first.stride, engine, TILE_SIDE)
            }) {
                receipt.attempted.clone_from(&job.candidates);
            }
            let regions: Vec<_> = receipt
                .attempted
                .iter()
                .map(|tile| tile.region(size))
                .collect();
            let images = if let [region] = regions.as_slice() {
                photo
                    .preview_region(rotation, crop, *region, engine, &job.cancel)
                    .map(|image| vec![image])
            } else {
                photo.preview_regions_batch(rotation, crop, &regions, engine, &job.cancel)
            };
            let output = match images {
                Some(images) if images.len() == receipt.attempted.len() => receipt
                    .attempted
                    .iter()
                    .copied()
                    .zip(images)
                    .map(|(tile, image)| {
                        (!cancelled()).then(|| (tile, render_image(image, profile)))
                    })
                    .collect::<Option<Vec<_>>>()
                    .map(Product::Detail),
                Some(_) => return Outcome::Failed(Failure::MalformedReceipt),
                None => None,
            };
            render_outcome(output, &job.cancel)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adapter_runs_off_thread_and_acknowledges_a_panicking_worker() {
        use super::super::preview::PreviewScheduler;
        use crate::{
            engine::Settings,
            photo::{InputEncoding, Rotation},
        };
        use std::thread;

        let mut scheduler = PreviewScheduler::<u64>::default();
        let effects = scheduler.advance(PreviewEvent::Reconcile {
            snapshot: Box::new(Snapshot {
                scene: Some(Scene {
                    source: 1,
                    transform: Transform {
                        rotation: Rotation::None,
                        crop: None,
                        size: [8, 8],
                    },
                }),
                active_display_epoch: 0,
                recipe: Recipe::new(Settings::default(), 5, 0.0),
                visible: Vec::new(),
                mode: Default::default(),
                load_pending: false,
                exporting: false,
                thumbnail_target: None,
            }),
            decoded_original: None,
        });
        let [default, processed]: [Work; 2] =
            effects.work.try_into().ok().expect("two overview lanes");
        let executor = gpui::background_executor();
        let owner = thread::current().id();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("small.png");
        let pixels = RgbaImage::from_pixel(8, 8, image::Rgba([80, 100, 120, 255]));
        pixels.save(&path).unwrap();
        let photo = Photo::open(&path, InputEncoding::Srgb).unwrap();
        let id = processed.id;
        let receipt = executor
            .block(submit(&executor, processed, move |job, receipt| {
                assert_ne!(thread::current().id(), owner);
                execute(job, &photo, &pixels, None, receipt)
            }))
            .unwrap();
        assert_eq!(receipt.id, id);
        assert!(receipt.built_engine.is_some());
        assert!(matches!(
            receipt.outcome,
            Outcome::Ready(Product::Overview { .. })
        ));

        let id = default.id;
        let receipt = executor
            .block(submit(&executor, default, |_, _| panic!("worker aborted")))
            .unwrap();
        assert_eq!(receipt.id, id);
        assert!(matches!(
            receipt.outcome,
            Outcome::Failed(Failure::Interrupted)
        ));
    }

    #[test]
    fn absent_worker_output_is_a_failure_unless_cancelled() {
        let token = AtomicBool::new(false);
        assert!(matches!(
            render_outcome::<u64>(None, &token),
            Outcome::Failed(Failure::Render)
        ));
        token.store(true, Ordering::Relaxed);
        assert!(matches!(
            render_outcome::<u64>(None, &token),
            Outcome::Cancelled
        ));
    }
}
