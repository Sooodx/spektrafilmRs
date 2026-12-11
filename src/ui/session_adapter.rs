//! GPUI adapter for darkroom session transactions and the single load worker.

use super::{
    Darkroom, Settings,
    load::LoadOutcome,
    preview::ViewMode,
    render_image,
    session::{DarkroomSession, SessionEffects},
};
use gpui::{Context, FocusHandle, RenderImage, Window};
use std::{sync::Arc, time::Instant};

struct SessionPresentationBefore<'a> {
    settings: Settings,
    slider_focus: Option<&'a FocusHandle>,
}

impl Darkroom {
    pub(super) fn update_session(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
        update: impl FnOnce(&mut DarkroomSession) -> SessionEffects,
    ) {
        self.session_transaction(window, cx, |session| (update(session), ()));
    }

    pub(super) fn session_transaction<R>(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
        update: impl FnOnce(&mut DarkroomSession) -> (SessionEffects, R),
    ) -> R {
        let before = SessionPresentationBefore {
            settings: self.session.settings(),
            slider_focus: None,
        };
        let (effects, result) = update(&mut self.session);
        self.apply_session_effects(effects, before, None, window, cx);
        result
    }

    pub(super) fn update_slider_settings(
        &mut self,
        settings: Settings,
        slider_focus: &FocusHandle,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let before = SessionPresentationBefore {
            settings: self.session.settings(),
            slider_focus: Some(slider_focus),
        };
        let effects = self.session.update_settings(settings);
        self.apply_session_effects(effects, before, None, window, cx);
    }

    fn apply_session_effects(
        &mut self,
        effects: SessionEffects,
        before: SessionPresentationBefore<'_>,
        decoded_original: Option<Arc<RenderImage>>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let draft_changed_framing = effects.clear_crop_editor
            && self.crop_editor.take().is_some_and(|draft| {
                draft.rotation != self.session.rotation() || self.session.crop().is_some()
            });
        if effects.reset_framing || draft_changed_framing {
            self.canvas.reset_framing();
        }
        if effects.reset_view_mode {
            self.view_mode = ViewMode::Processed;
        }
        if effects.end_edit_gesture {
            self.release_edit_gesture();
        }
        if effects.reset_filmstrip {
            self.reset_filmstrip(window);
        }
        if effects.reset_roll_scroll {
            self.reset_roll_scroll();
        }
        if effects.reveal_active_frame {
            self.reveal_active_frame(window);
        }
        if effects.star_update {
            self.save_roll_stars(window, cx);
        }
        self.sync_settings_controls(
            before.settings,
            before
                .slider_focus
                .is_some_and(|focus| focus.is_focused(window)),
            window,
        );
        if effects.start_load {
            self.start_load(window, cx);
        }
        if effects.reconcile_preview {
            self.reconcile_preview_with_decode(
                decoded_original.filter(|_| effects.accepted_photo),
                window,
                cx,
            );
        }
        if effects.changed {
            cx.notify();
        }
    }

    fn start_load(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.load_running {
            return;
        }
        let now = Instant::now();
        let Some(request) = self.session.take_ready_load(now) else {
            let Some(delay) = self.session.next_load_delay(now) else {
                return;
            };
            self.load_running = true;
            let timer = cx.background_executor().timer(delay);
            cx.spawn_in(window, async move |view, cx| {
                timer.await;
                let _ = cx.update(|window, cx| {
                    view.update(cx, |this, cx| {
                        this.load_running = false;
                        this.start_load(window, cx);
                        cx.notify();
                    })
                });
            })
            .detach();
            return;
        };
        self.load_running = true;
        let revision = request.revision;
        let job = cx.background_executor().spawn(async move {
            let result = request.decode();
            let original = match &result {
                Ok(LoadOutcome::Photo(loaded, _)) => {
                    Some(render_image((*loaded.original_srgb).clone(), None))
                }
                _ => None,
            };
            (result, original)
        });
        cx.spawn_in(window, async move |view, cx| {
            let (result, original) = job.await;
            let _ = cx.update(|window, cx| {
                view.update(cx, |this, cx| {
                    this.load_running = false;
                    let before = SessionPresentationBefore {
                        settings: this.session.settings(),
                        slider_focus: None,
                    };
                    let effects = this.session.finish_load(revision, result, Instant::now());
                    if !effects.changed {
                        // A stale receipt still releases the shell's busy flag.
                        cx.notify();
                    }
                    this.apply_session_effects(effects, before, original, window, cx);
                })
            });
        })
        .detach();
    }
}
