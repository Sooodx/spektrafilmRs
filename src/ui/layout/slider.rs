use super::{ACCENT, ButtonStyle, Darkroom, HOVER, LINE, MUTED, SECONDARY, button};
use crate::{engine::Settings, photo::RawWhiteBalance};
use gpui::{
    App, Bounds, Context, Div, FocusHandle, HitboxBehavior, KeyDownEvent, MouseButton,
    MouseDownEvent, MouseMoveEvent, MouseUpEvent, Pixels, ScrollHandle, Subscription, Window,
    canvas, div, fill, point, prelude::*, px, rgb, size, transparent_black,
};
use std::{cell::Cell, rc::Rc};

#[derive(Clone, Copy)]
pub(super) enum Adjustment {
    Camera,
    Print,
    Yellow,
    Magenta,
    Kelvin,
    Tint,
}

impl Adjustment {
    fn label(self) -> &'static str {
        match self {
            Self::Camera => "相机曝光",
            Self::Print => "印相曝光",
            Self::Yellow => "黄滤色补偿",
            Self::Magenta => "品红滤色补偿",
            Self::Kelvin => "色温",
            Self::Tint => "色调",
        }
    }

    fn setting(self, settings: &mut Settings) -> Option<&mut f64> {
        Some(match self {
            Self::Camera => &mut settings.camera_ev,
            Self::Print => &mut settings.print_ev,
            Self::Yellow => &mut settings.yellow,
            Self::Magenta => &mut settings.magenta,
            Self::Kelvin | Self::Tint => return None,
        })
    }

    fn current(self, darkroom: &Darkroom) -> f64 {
        let mut settings = darkroom.settings;
        match self {
            Self::Kelvin => f64::from(darkroom.custom_white_balance().0),
            Self::Tint => f64::from(darkroom.custom_white_balance().1),
            _ => *self.setting(&mut settings).unwrap(),
        }
    }

    fn step(self) -> f64 {
        match self {
            Self::Camera | Self::Print => 0.25,
            Self::Kelvin => 50.,
            _ => 1.,
        }
    }

    fn range(self) -> (f64, f64) {
        match self {
            Self::Camera | Self::Print => (-8., 8.),
            Self::Yellow | Self::Magenta => (-40., 40.),
            Self::Kelvin => (2500., 10000.),
            Self::Tint => (-100., 100.),
        }
    }

    fn reference(self) -> f64 {
        match self {
            Self::Kelvin => f64::from(super::super::DEFAULT_CUSTOM_WHITE_BALANCE.0),
            _ => 0.,
        }
    }

    fn format(self, value: f64) -> String {
        match self {
            Self::Camera | Self::Print => format!("{value:+.2} EV"),
            Self::Yellow | Self::Magenta => format!("{value:+.0} CC"),
            Self::Kelvin => format!("{value:.0} K"),
            Self::Tint => format!("{value:+.0}"),
        }
    }
}

struct SliderState {
    focus: FocusHandle,
    dragging: Rc<Cell<bool>>,
    row_bounds: Rc<Cell<Bounds<Pixels>>>,
    _activation: Subscription,
    _focus: Subscription,
}

impl SliderState {
    fn new(scroll: ScrollHandle, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let focus = cx.focus_handle().tab_index(0).tab_stop(true);
        let row_bounds = Rc::new(Cell::new(Bounds::<Pixels>::default()));
        let bounds = row_bounds.clone();
        let focus_subscription = cx.on_focus(&focus, window, move |_, window, cx| {
            let row = bounds.get();
            let viewport = scroll.bounds();
            let delta = if row.top() < viewport.top() {
                viewport.top() - row.top()
            } else if row.bottom() > viewport.bottom() {
                viewport.bottom() - row.bottom()
            } else {
                return;
            };
            scroll.set_offset(scroll.offset() + point(px(0.), delta));
            // GPUI delivers focus changes during drawing, so refresh after that frame.
            window.defer(cx, |window, _| window.refresh());
        });
        let activation = cx.observe_window_activation(window, |slider, window, _| {
            if !window.is_window_active() {
                slider.dragging.set(false);
            }
        });
        Self {
            focus,
            dragging: Rc::default(),
            row_bounds,
            _activation: activation,
            _focus: focus_subscription,
        }
    }
}

impl Darkroom {
    pub(super) fn adjustment(
        &self,
        adjustment: Adjustment,
        scroll: &ScrollHandle,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Div {
        let label = adjustment.label();
        let state =
            window.use_keyed_state(("adjustment", adjustment as usize), cx, |window, cx| {
                SliderState::new(scroll.clone(), window, cx)
            });
        let state = state.read(cx);
        let focus = state.focus.clone();
        let dragging = state.dragging.clone();
        let row_bounds = state.row_bounds.clone();
        let value = adjustment.current(self);
        let (min, max) = adjustment.range();
        let value_text = adjustment.format(value);
        let [minus, plus] = [(0usize, "−", -1., value > min), (1, "+", 1., value < max)].map(
            |(index, symbol, sign, enabled)| {
                button(
                    (label, index),
                    symbol,
                    ButtonStyle::Normal,
                    enabled,
                    cx.listener(move |this, _, window, cx| {
                        let value = adjustment.current(this);
                        this.set_adjustment(
                            adjustment,
                            value + sign * adjustment.step(),
                            window,
                            cx,
                        );
                    }),
                )
                .w(px(30.))
                .h(px(22.))
                .px_0()
                .text_base()
            },
        );

        let view = cx.weak_entity();
        let track = canvas::<gpui::Hitbox>(
            |bounds, window, _| window.insert_hitbox(bounds, HitboxBehavior::Normal),
            {
                let focus = focus.clone();
                let dragging = dragging.clone();
                move |bounds, hitbox, window, _| {
                    let track = Track::new(bounds);
                    track.paint(bounds, adjustment, value, window);
                    let set_from_pointer = move |x, window: &mut Window, cx: &mut App| {
                        let value = track.value_at(x, adjustment);
                        let _ = view.update(cx, |this, cx| {
                            this.set_adjustment(adjustment, value, window, cx);
                        });
                    };
                    window.on_mouse_event({
                        let focus = focus.clone();
                        let dragging = dragging.clone();
                        let set_from_pointer = set_from_pointer.clone();
                        move |event: &MouseDownEvent, phase, window, cx| {
                            if event.button == MouseButton::Left {
                                if phase.capture() {
                                    dragging.set(false);
                                } else if hitbox.is_hovered(window) {
                                    window.focus(&focus);
                                    dragging.set(true);
                                    set_from_pointer(event.position.x, window, cx);
                                    cx.stop_propagation();
                                }
                            }
                        }
                    });
                    // Capture at window scope so the originating slider keeps the gesture
                    // when the pointer leaves its track or crosses another adjustment.
                    window.on_mouse_event({
                        let focus = focus.clone();
                        let dragging = dragging.clone();
                        let set_from_pointer = set_from_pointer.clone();
                        move |event: &MouseMoveEvent, phase, window, cx| {
                            if phase.capture() && dragging.get() {
                                if event.dragging() && focus.is_focused(window) {
                                    set_from_pointer(event.position.x, window, cx);
                                } else {
                                    dragging.set(false);
                                }
                            }
                        }
                    });
                    window.on_mouse_event(move |event: &MouseUpEvent, phase, window, cx| {
                        if phase.capture()
                            && event.button == MouseButton::Left
                            && dragging.replace(false)
                            && focus.is_focused(window)
                        {
                            set_from_pointer(event.position.x, window, cx);
                        }
                    });
                }
            },
        )
        .size_full();

        div()
            .on_children_prepainted(move |children, _, _| {
                if let [label, controls] = children.as_slice() {
                    row_bounds.set(label.union(controls));
                }
            })
            .flex()
            .flex_col()
            .child(
                div()
                    .flex()
                    .justify_between()
                    .items_center()
                    .line_height(px(16.))
                    .child(div().text_color(rgb(SECONDARY)).child(label))
                    .child(div().text_xs().child(value_text)),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_1()
                    .child(minus)
                    .child(
                        div()
                            .id(&focus)
                            .track_focus(&focus)
                            .flex_1()
                            .min_w_0()
                            .h(px(22.))
                            .cursor_pointer()
                            .rounded_md()
                            .border_1()
                            .border_color(transparent_black())
                            .hover(|style| style.bg(rgb(HOVER)))
                            .focus(|style| style.border_color(rgb(ACCENT)))
                            .on_key_down(cx.listener(
                                move |this, event: &KeyDownEvent, window, cx| {
                                    let key = event.keystroke.key.as_str();
                                    if key == "tab" {
                                        dragging.set(false);
                                        return;
                                    }
                                    if event.keystroke.modifiers.modified() {
                                        return;
                                    }
                                    let value = adjustment.current(this);
                                    let next = match key {
                                        "left" | "down" => value - adjustment.step(),
                                        "right" | "up" => value + adjustment.step(),
                                        "home" => min,
                                        "end" => max,
                                        _ => return,
                                    };
                                    this.set_adjustment(adjustment, next, window, cx);
                                    cx.stop_propagation();
                                },
                            ))
                            .child(track),
                    )
                    .child(plus),
            )
    }

    fn set_adjustment(
        &mut self,
        adjustment: Adjustment,
        value: f64,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let (min, max) = adjustment.range();
        let value = value.clamp(min, max);
        if let Some(current) = adjustment.setting(&mut self.settings) {
            if *current != value {
                *current = value;
                self.request_preview(window, cx);
            }
            return;
        }
        let Some(RawWhiteBalance::Custom {
            mut kelvin,
            mut tint,
        }) = self.raw_white_balance()
        else {
            return;
        };
        match adjustment {
            Adjustment::Kelvin => kelvin = value.round() as u16,
            Adjustment::Tint => tint = value.round() as i16,
            _ => return,
        }
        self.select_raw_white_balance(RawWhiteBalance::Custom { kelvin, tint }, window, cx);
    }
}

#[derive(Clone, Copy)]
struct Track {
    left: Pixels,
    width: Pixels,
}

impl Track {
    fn new(bounds: Bounds<Pixels>) -> Self {
        let inset = px(7.).min(bounds.size.width / 2.);
        Self {
            left: bounds.left() + inset,
            width: (bounds.size.width - inset * 2.).max(px(1.)),
        }
    }

    fn value_at(self, x: Pixels, adjustment: Adjustment) -> f64 {
        let (min, max) = adjustment.range();
        let fraction = f64::from((x - self.left) / self.width).clamp(0., 1.);
        let step = adjustment.step();
        min + (fraction * (max - min) / step).round() * step
    }

    fn x_for(self, value: f64, adjustment: Adjustment) -> Pixels {
        let (min, max) = adjustment.range();
        let fraction = ((value - min) / (max - min)).clamp(0., 1.);
        self.left + self.width * fraction as f32
    }

    fn paint(
        self,
        bounds: Bounds<Pixels>,
        adjustment: Adjustment,
        value: f64,
        window: &mut Window,
    ) {
        let y = bounds.center().y;
        let center = self.x_for(adjustment.reference(), adjustment);
        let thumb = self.x_for(value, adjustment);
        let mut bar = fill(
            Bounds::new(point(self.left, y - px(2.)), size(self.width, px(4.))),
            rgb(LINE),
        );
        bar.corner_radii = px(2.).into();
        window.paint_quad(bar);
        window.paint_quad(fill(
            Bounds::new(point(center - px(0.5), y - px(4.)), size(px(1.), px(8.))),
            rgb(MUTED),
        ));
        if thumb != center {
            window.paint_quad(fill(
                Bounds::new(
                    point(thumb.min(center), y - px(2.)),
                    size((thumb - center).abs(), px(4.)),
                ),
                rgb(ACCENT),
            ));
        }
        let mut knob = fill(
            Bounds::new(point(thumb - px(5.), y - px(5.)), size(px(10.), px(10.))),
            rgb(ACCENT),
        );
        knob.corner_radii = px(5.).into();
        window.paint_quad(knob);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slider_positions_clamp_and_round_to_the_adjustment_step() {
        let track = Track::new(Bounds::new(
            point(px(100.), px(50.)),
            size(px(214.), px(26.)),
        ));
        let adjustments = [
            (Adjustment::Camera, -8., 8., 0.25),
            (Adjustment::Print, -8., 8., 0.25),
            (Adjustment::Yellow, -40., 40., 1.),
            (Adjustment::Magenta, -40., 40., 1.),
            (Adjustment::Kelvin, 2500., 10000., 50.),
            (Adjustment::Tint, -100., 100., 1.),
        ];
        for (adjustment, min, max, step) in adjustments {
            assert_eq!(track.value_at(px(50.), adjustment), min);
            let reference = adjustment.reference();
            assert_eq!(
                track.value_at(track.x_for(reference, adjustment), adjustment),
                reference
            );
            assert_eq!(track.value_at(px(400.), adjustment), max);
            let count = ((max - min) / step) as usize;
            for tick in 0..=count {
                let value = min + tick as f64 * step;
                let x = track.x_for(value, adjustment);
                assert_eq!(track.value_at(x, adjustment), value);
                let off_tick = x + px(200. * 0.4 / count as f32);
                assert_eq!(track.value_at(off_tick, adjustment), value);
            }
        }
    }
}
