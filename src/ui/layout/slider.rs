use super::{
    ACCENT, CONTROL, Darkroom, HOVER, LINE, MUTED, PANEL, SECONDARY, SELECTED, SUBTLE_LINE, TEXT,
    stepper_button,
};
use crate::{edit::EditInput, engine::Settings, photo::RawWhiteBalance};
use gpui::{
    Bounds, Context, Div, FocusHandle, HitboxBehavior, KeyDownEvent, MouseButton, MouseDownEvent,
    MouseMoveEvent, MouseUpEvent, Pixels, ScrollHandle, Subscription, WeakEntity, Window, canvas,
    div, fill, point, prelude::*, px, rgb, size, transparent_black,
};
use std::{cell::Cell, rc::Rc};

#[derive(Clone, Copy)]
pub(super) enum Adjustment {
    Camera,
    Print,
    Yellow,
    Magenta,
    PreflashExposure,
    PreflashYellow,
    PreflashMagenta,
    PrintGamma,
    PrintGammaFast,
    PrintGammaSlow,
    PrintDeveloperExhaustion,
    PrintGammaRed,
    PrintGammaGreen,
    PrintGammaBlue,
    Kelvin,
    Tint,
    CameraDiffusionStrength,
    CameraDiffusionScale,
    CameraDiffusionWarmth,
    HalationAmount,
    HalationScale,
    ScatterAmount,
    ScatterScale,
    DirDiffusionScale,
    GrainSize,
    GrainBlur,
    EnlargerDiffusionStrength,
    EnlargerDiffusionScale,
    EnlargerDiffusionWarmth,
    PrintGlarePercent,
    PrintGlareRoughness,
    ScannerWhiteLevel,
    ScannerBlackLevel,
    ScannerUnsharpSigma,
    ScannerUnsharpAmount,
}

impl Adjustment {
    fn label(self) -> &'static str {
        match self {
            Self::Camera => "相机曝光",
            Self::Print => "印相曝光",
            Self::Yellow => "黄滤色补偿",
            Self::Magenta => "品红滤色补偿",
            Self::PreflashExposure => "预闪曝光",
            Self::PreflashYellow => "预闪黄滤色",
            Self::PreflashMagenta => "预闪品红滤色",
            Self::PrintGamma => "整体反差",
            Self::PrintGammaFast => "高光反差",
            Self::PrintGammaSlow => "暗部反差",
            Self::PrintDeveloperExhaustion => "显影液耗竭",
            Self::PrintGammaRed => "红通道反差",
            Self::PrintGammaGreen => "绿通道反差",
            Self::PrintGammaBlue => "蓝通道反差",
            Self::Kelvin => "色温",
            Self::Tint => "色调",
            Self::CameraDiffusionStrength | Self::EnlargerDiffusionStrength => "柔光强度",
            Self::CameraDiffusionScale | Self::EnlargerDiffusionScale => "扩散尺度",
            Self::CameraDiffusionWarmth | Self::EnlargerDiffusionWarmth => "光晕暖度",
            Self::HalationAmount => "晕光强度",
            Self::HalationScale => "晕光尺度",
            Self::ScatterAmount => "散射强度",
            Self::ScatterScale => "散射尺度",
            Self::DirDiffusionScale => "扩散尺度",
            Self::GrainSize => "颗粒尺度",
            Self::GrainBlur => "颗粒柔化",
            Self::PrintGlarePercent => "眩光强度",
            Self::PrintGlareRoughness => "眩光粗糙度",
            Self::ScannerWhiteLevel => "白点目标",
            Self::ScannerBlackLevel => "黑点目标",
            Self::ScannerUnsharpSigma => "锐化半径",
            Self::ScannerUnsharpAmount => "锐化强度",
        }
    }

    fn setting(self, settings: &mut Settings) -> Option<&mut f64> {
        Some(match self {
            Self::Camera => &mut settings.camera_ev,
            Self::Print => &mut settings.print_ev,
            Self::Yellow => &mut settings.yellow,
            Self::Magenta => &mut settings.magenta,
            Self::PreflashExposure => &mut settings.preflash.exposure,
            Self::PreflashYellow => &mut settings.preflash.yellow,
            Self::PreflashMagenta => &mut settings.preflash.magenta,
            Self::PrintGamma => &mut settings.print_curve_morph.gamma_factor,
            Self::PrintGammaFast => &mut settings.print_curve_morph.gamma_factor_fast,
            Self::PrintGammaSlow => &mut settings.print_curve_morph.gamma_factor_slow,
            Self::PrintDeveloperExhaustion => &mut settings.print_curve_morph.developer_exhaustion,
            Self::PrintGammaRed => &mut settings.print_curve_morph.gamma_factor_red,
            Self::PrintGammaGreen => &mut settings.print_curve_morph.gamma_factor_green,
            Self::PrintGammaBlue => &mut settings.print_curve_morph.gamma_factor_blue,
            Self::Kelvin | Self::Tint => return None,
            Self::CameraDiffusionStrength => &mut settings.spatial.camera_diffusion.strength,
            Self::CameraDiffusionScale => &mut settings.spatial.camera_diffusion.spatial_scale,
            Self::CameraDiffusionWarmth => &mut settings.spatial.camera_diffusion.halo_warmth,
            Self::HalationAmount => &mut settings.spatial.halation_amount,
            Self::HalationScale => &mut settings.spatial.halation_scale,
            Self::ScatterAmount => &mut settings.spatial.scatter_amount,
            Self::ScatterScale => &mut settings.spatial.scatter_scale,
            Self::DirDiffusionScale => &mut settings.spatial.dir_diffusion_scale,
            Self::GrainSize => &mut settings.spatial.grain_size,
            Self::GrainBlur => &mut settings.spatial.grain_blur,
            Self::EnlargerDiffusionStrength => &mut settings.spatial.enlarger_diffusion.strength,
            Self::EnlargerDiffusionScale => &mut settings.spatial.enlarger_diffusion.spatial_scale,
            Self::EnlargerDiffusionWarmth => &mut settings.spatial.enlarger_diffusion.halo_warmth,
            Self::PrintGlarePercent => &mut settings.spatial.print_glare_percent,
            Self::PrintGlareRoughness => &mut settings.spatial.print_glare_roughness,
            Self::ScannerWhiteLevel => &mut settings.scanner.white_level,
            Self::ScannerBlackLevel => &mut settings.scanner.black_level,
            Self::ScannerUnsharpSigma => &mut settings.scanner.unsharp_sigma,
            Self::ScannerUnsharpAmount => &mut settings.scanner.unsharp_amount,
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
            Self::CameraDiffusionStrength | Self::EnlargerDiffusionStrength => 0.125,
            Self::PreflashExposure | Self::ScannerWhiteLevel | Self::ScannerBlackLevel => 0.005,
            Self::PrintGamma | Self::PrintGammaFast | Self::PrintGammaSlow => 0.05,
            Self::PrintDeveloperExhaustion
            | Self::PrintGammaRed
            | Self::PrintGammaGreen
            | Self::PrintGammaBlue => 0.02,
            Self::Kelvin => 50.,
            Self::HalationAmount => 0.1,
            Self::CameraDiffusionScale
            | Self::CameraDiffusionWarmth
            | Self::EnlargerDiffusionScale
            | Self::EnlargerDiffusionWarmth
            | Self::HalationScale
            | Self::ScatterAmount
            | Self::ScatterScale
            | Self::DirDiffusionScale
            | Self::GrainSize
            | Self::GrainBlur
            | Self::PrintGlareRoughness
            | Self::ScannerUnsharpSigma
            | Self::ScannerUnsharpAmount => 0.05,
            Self::PrintGlarePercent => 0.01,
            _ => 1.,
        }
    }

    fn range(self) -> (f64, f64) {
        match self {
            Self::Camera | Self::Print => (-8., 8.),
            Self::Yellow | Self::Magenta => (-40., 40.),
            Self::PreflashExposure => (0.0, 0.20),
            Self::PreflashYellow | Self::PreflashMagenta => (-50.0, 50.0),
            Self::PrintGamma
            | Self::PrintGammaFast
            | Self::PrintGammaSlow
            | Self::PrintGammaRed
            | Self::PrintGammaGreen
            | Self::PrintGammaBlue => (0.5, 2.0),
            Self::PrintDeveloperExhaustion => (0.0, 1.0),
            Self::Kelvin => (2500., 10000.),
            Self::Tint => (-100., 100.),
            Self::CameraDiffusionStrength | Self::EnlargerDiffusionStrength => (0.0, 2.0),
            Self::CameraDiffusionScale
            | Self::EnlargerDiffusionScale
            | Self::HalationScale
            | Self::ScatterScale
            | Self::DirDiffusionScale => (0.25, 3.0),
            Self::CameraDiffusionWarmth | Self::EnlargerDiffusionWarmth => (-1.5, 1.5),
            Self::HalationAmount | Self::ScannerUnsharpSigma => (0.0, 5.0),
            Self::ScatterAmount | Self::PrintGlarePercent => (0.0, 1.0),
            Self::GrainSize => (0.25, 4.0),
            Self::GrainBlur | Self::PrintGlareRoughness => (0.0, 2.0),
            Self::ScannerWhiteLevel => (0.55, 1.0),
            Self::ScannerBlackLevel => (0.0, 0.45),
            Self::ScannerUnsharpAmount => (0.0, 3.0),
        }
    }

    fn reference(self) -> f64 {
        match self {
            Self::Kelvin => f64::from(super::super::DEFAULT_CUSTOM_WHITE_BALANCE.0),
            Self::CameraDiffusionStrength | Self::EnlargerDiffusionStrength => 0.25,
            Self::PrintGamma
            | Self::PrintGammaFast
            | Self::PrintGammaSlow
            | Self::PrintGammaRed
            | Self::PrintGammaGreen
            | Self::PrintGammaBlue
            | Self::CameraDiffusionScale
            | Self::EnlargerDiffusionScale
            | Self::HalationAmount
            | Self::HalationScale
            | Self::ScatterAmount
            | Self::ScatterScale
            | Self::DirDiffusionScale
            | Self::GrainSize => 1.0,
            Self::GrainBlur => 0.65,
            Self::PrintGlarePercent => 0.03,
            Self::PrintGlareRoughness | Self::ScannerUnsharpSigma | Self::ScannerUnsharpAmount => {
                0.7
            }
            Self::ScannerWhiteLevel => 0.98,
            Self::ScannerBlackLevel => 0.01,
            _ => 0.,
        }
    }

    fn clean(self, value: f64) -> f64 {
        let rounded = match self {
            Self::PreflashExposure
            | Self::CameraDiffusionStrength
            | Self::EnlargerDiffusionStrength
            | Self::ScannerWhiteLevel
            | Self::ScannerBlackLevel => (value * 1000.0).round() / 1000.0,
            Self::HalationAmount => (value * 10.0).round() / 10.0,
            Self::PrintGamma
            | Self::PrintGammaFast
            | Self::PrintGammaSlow
            | Self::PrintDeveloperExhaustion
            | Self::PrintGammaRed
            | Self::PrintGammaGreen
            | Self::PrintGammaBlue
            | Self::CameraDiffusionScale
            | Self::CameraDiffusionWarmth
            | Self::EnlargerDiffusionScale
            | Self::EnlargerDiffusionWarmth
            | Self::HalationScale
            | Self::ScatterAmount
            | Self::ScatterScale
            | Self::DirDiffusionScale
            | Self::GrainSize
            | Self::GrainBlur
            | Self::PrintGlarePercent
            | Self::PrintGlareRoughness
            | Self::ScannerUnsharpSigma
            | Self::ScannerUnsharpAmount => (value * 100.0).round() / 100.0,
            _ => value,
        };
        if rounded == 0.0 { 0.0 } else { rounded }
    }

    fn format(self, value: f64) -> String {
        match self {
            Self::Camera | Self::Print => format!("{value:+.2} EV"),
            Self::Yellow | Self::Magenta | Self::PreflashYellow | Self::PreflashMagenta => {
                format!("{value:+.0} CC")
            }
            Self::PreflashExposure | Self::ScannerWhiteLevel | Self::ScannerBlackLevel => {
                format!("{value:.3}")
            }
            Self::PrintGamma
            | Self::PrintGammaFast
            | Self::PrintGammaSlow
            | Self::PrintGammaRed
            | Self::PrintGammaGreen
            | Self::PrintGammaBlue
            | Self::CameraDiffusionScale
            | Self::EnlargerDiffusionScale => format!("×{value:.2}"),
            Self::PrintDeveloperExhaustion => format!("{:.0}%", value * 100.0),
            Self::Kelvin => format!("{value:.0} K"),
            Self::Tint => format!("{value:+.0}"),
            Self::CameraDiffusionStrength | Self::EnlargerDiffusionStrength => {
                super::spatial::format_diffusion_strength(value)
            }
            Self::CameraDiffusionWarmth | Self::EnlargerDiffusionWarmth => {
                let value = if value == 0.0 { 0.0 } else { value };
                format!("{value:+.2}")
            }
            Self::HalationAmount => format!("{value:.1}×"),
            Self::HalationScale
            | Self::ScatterScale
            | Self::DirDiffusionScale
            | Self::GrainSize => format!("{value:.2}×"),
            Self::ScatterAmount => format!("{:.0}%", value * 100.0),
            Self::GrainBlur | Self::ScannerUnsharpSigma => format!("{value:.2} px"),
            Self::PrintGlarePercent => format!("{value:.2}%"),
            Self::PrintGlareRoughness | Self::ScannerUnsharpAmount => format!("{value:.2}"),
        }
    }
}

struct SliderState {
    focus: FocusHandle,
    dragging: Rc<Cell<bool>>,
    row_bounds: Rc<Cell<Bounds<Pixels>>>,
    _blur: Subscription,
    _focus: Subscription,
}

impl SliderState {
    fn new(
        scroll: ScrollHandle,
        darkroom: WeakEntity<Darkroom>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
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
        let blurred_focus = focus.clone();
        let blur = cx.on_blur(&focus, window, move |slider, window, cx| {
            if slider.dragging.get() {
                let dragging = slider.dragging.clone();
                let focus = blurred_focus.clone();
                let darkroom = darkroom.clone();
                window.defer(cx, move |window, cx| {
                    if dragging.get() && !focus.is_focused(window) {
                        let _ = darkroom.update(cx, |this, cx| this.commit_edit_gesture(cx));
                    }
                });
            }
        });
        Self {
            focus,
            dragging: Rc::default(),
            row_bounds,
            _blur: blur,
            _focus: focus_subscription,
        }
    }
}

impl Darkroom {
    pub(super) fn adjustment(
        &self,
        adjustment: Adjustment,
        enabled: bool,
        scroll: &ScrollHandle,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Div {
        let label = adjustment.label();
        let view = cx.weak_entity();
        let state =
            window.use_keyed_state(("adjustment", adjustment as usize), cx, |window, cx| {
                SliderState::new(scroll.clone(), view.clone(), window, cx)
            });
        let state = state.read(cx);
        let focus = state.focus.clone();
        let dragging = state.dragging.clone();
        let row_bounds = state.row_bounds.clone();
        let value = adjustment.current(self);
        let (min, max) = adjustment.range();
        let value_text = adjustment.format(value);
        let modified = (value - adjustment.reference()).abs() > 1e-9;
        let [minus, plus] = [
            ("adjustment-minus", false, -1., value > min),
            ("adjustment-plus", true, 1., value < max),
        ]
        .map(|(id_prefix, is_plus, sign, can_step)| {
            let focus = focus.clone();
            stepper_button(
                (id_prefix, adjustment as usize),
                is_plus,
                20.,
                enabled && can_step,
                cx.listener(move |this, _, window, cx| {
                    let value = adjustment.current(this);
                    this.set_discrete_adjustment(
                        adjustment,
                        value + sign * adjustment.step(),
                        &focus,
                        window,
                        cx,
                    );
                }),
            )
        });

        let track = canvas::<Option<gpui::Hitbox>>(
            move |bounds, window, _| {
                enabled.then(|| window.insert_hitbox(bounds, HitboxBehavior::Normal))
            },
            {
                let focus = focus.clone();
                let dragging = dragging.clone();
                move |bounds, hitbox, window, _| {
                    let track = Track::new(bounds);
                    track.paint(bounds, adjustment, value, enabled, window);
                    let Some(hitbox) = hitbox else { return };
                    let set_from_pointer = {
                        let focus = focus.clone();
                        move |this: &mut Darkroom,
                              x,
                              window: &mut Window,
                              cx: &mut Context<Self>| {
                            let value = track.value_at(x, adjustment);
                            this.set_adjustment(adjustment, value, &focus, window, cx);
                        }
                    };
                    window.on_mouse_event({
                        let focus = focus.clone();
                        let dragging = dragging.clone();
                        let view = view.clone();
                        let set_from_pointer = set_from_pointer.clone();
                        move |event: &MouseDownEvent, phase, window, cx| {
                            if phase.capture() {
                                if dragging.get() {
                                    let _ =
                                        view.update(cx, |this, cx| this.commit_edit_gesture(cx));
                                }
                            } else if event.button == MouseButton::Left && hitbox.is_hovered(window)
                            {
                                window.focus(&focus);
                                let _ = view.update(cx, |this, cx| {
                                    if event.click_count == 2 {
                                        this.set_discrete_adjustment(
                                            adjustment,
                                            adjustment.reference(),
                                            &focus,
                                            window,
                                            cx,
                                        );
                                    } else {
                                        this.begin_edit_gesture(dragging.clone(), cx);
                                        set_from_pointer(this, event.position.x, window, cx);
                                    }
                                });
                                cx.stop_propagation();
                            }
                        }
                    });
                    // Capture at window scope so the originating slider keeps the gesture
                    // when the pointer leaves its track or crosses another adjustment.
                    window.on_mouse_event({
                        let focus = focus.clone();
                        let dragging = dragging.clone();
                        let view = view.clone();
                        let set_from_pointer = set_from_pointer.clone();
                        move |event: &MouseMoveEvent, phase, window, cx| {
                            if phase.capture() && dragging.get() {
                                let _ = view.update(cx, |this, cx| {
                                    if event.dragging() && focus.is_focused(window) {
                                        set_from_pointer(this, event.position.x, window, cx);
                                    } else {
                                        this.commit_edit_gesture(cx);
                                    }
                                });
                            }
                        }
                    });
                    window.on_mouse_event(move |event: &MouseUpEvent, phase, window, cx| {
                        if phase.capture() && event.button == MouseButton::Left && dragging.get() {
                            let _ = view.update(cx, |this, cx| {
                                if focus.is_focused(window) {
                                    set_from_pointer(this, event.position.x, window, cx);
                                }
                                this.commit_edit_gesture(cx);
                            });
                        }
                    });
                }
            },
        )
        .size_full();

        div()
            .when(enabled, |row| {
                row.on_children_prepainted(move |children, _, _| {
                    if let [label, controls] = children.as_slice() {
                        row_bounds.set(label.union(controls));
                    }
                })
            })
            .flex()
            .flex_col()
            .mt(px(3.))
            .gap(px(2.))
            .child(
                div()
                    .flex()
                    .justify_between()
                    .items_center()
                    .line_height(px(16.))
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(if enabled {
                                if modified { TEXT } else { SECONDARY }
                            } else {
                                MUTED
                            }))
                            .child(label),
                    )
                    .child(
                        div()
                            .id(("adjustment-value", adjustment as usize))
                            .text_xs()
                            .px(px(6.))
                            .py(px(1.))
                            .rounded_full()
                            .when(enabled && modified, |value| {
                                value.bg(rgb(SELECTED)).text_color(rgb(ACCENT))
                            })
                            .when(enabled && !modified, |value| {
                                value.text_color(rgb(SECONDARY))
                            })
                            .when(enabled, |value| {
                                let focus = focus.clone();
                                value
                                    .cursor_pointer()
                                    .hover(|style| style.bg(rgb(HOVER)).text_color(rgb(TEXT)))
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(
                                            move |this, event: &MouseDownEvent, window, cx| {
                                                if event.click_count == 2 {
                                                    this.set_discrete_adjustment(
                                                        adjustment,
                                                        adjustment.reference(),
                                                        &focus,
                                                        window,
                                                        cx,
                                                    );
                                                    cx.stop_propagation();
                                                }
                                            },
                                        ),
                                    )
                            })
                            .when(!enabled, |value| value.text_color(rgb(MUTED)))
                            .child(value_text),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(4.))
                    .child(minus)
                    .child(
                        div()
                            .id(&focus)
                            .flex_1()
                            .min_w_0()
                            .h(px(22.))
                            .rounded_full()
                            .border_1()
                            .border_color(transparent_black())
                            .when(enabled, |track| {
                                let key_focus = focus.clone();
                                track
                                    .track_focus(&focus)
                                    .cursor_pointer()
                                    .hover(|style| style.bg(rgb(CONTROL)))
                                    .focus(|style| style.border_color(rgb(ACCENT)))
                                    .on_key_down(cx.listener(
                                        move |this, event: &KeyDownEvent, window, cx| {
                                            let key = event.keystroke.key.as_str();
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
                                            this.set_discrete_adjustment(
                                                adjustment, next, &key_focus, window, cx,
                                            );
                                            cx.stop_propagation();
                                        },
                                    ))
                            })
                            .child(track),
                    )
                    .child(plus),
            )
    }

    fn set_discrete_adjustment(
        &mut self,
        adjustment: Adjustment,
        value: f64,
        source_focus: &FocusHandle,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.commit_edit_gesture(cx);
        self.set_adjustment(adjustment, value, source_focus, window, cx);
        self.record_history();
    }

    fn set_adjustment(
        &mut self,
        adjustment: Adjustment,
        value: f64,
        source_focus: &FocusHandle,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let (min, max) = adjustment.range();
        let value = adjustment.clean(value.clamp(min, max));
        let old_preflash = self.settings.preflash;
        if let Some(current) = adjustment.setting(&mut self.settings) {
            if *current != value {
                *current = value;
                if !source_focus.is_focused(window)
                    && super::print_advanced_controls_disabled_transition(
                        old_preflash,
                        self.settings.preflash,
                        self.settings.output_path,
                        self.settings.output_path,
                    )
                {
                    window.focus(&self.focus);
                }
                self.reconcile_preview(window, cx);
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
        if self.queue_edit_input(EditInput::Raw(RawWhiteBalance::Custom { kelvin, tint })) {
            self.start_edit_input_load(window, cx);
            self.reconcile_preview(window, cx);
            cx.notify();
        }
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
        adjustment.clean(min + (fraction * (max - min) / step).round() * step)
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
        enabled: bool,
        window: &mut Window,
    ) {
        let y = bounds.center().y;
        let center = self.x_for(adjustment.reference(), adjustment);
        let thumb = self.x_for(value, adjustment);
        let mut bar = fill(
            Bounds::new(point(self.left, y - px(1.5)), size(self.width, px(3.))),
            rgb(if enabled { LINE } else { SUBTLE_LINE }),
        );
        bar.corner_radii = px(1.5).into();
        window.paint_quad(bar);

        let mut tick = fill(
            Bounds::new(point(center - px(0.5), y - px(3.5)), size(px(1.), px(7.))),
            rgb(MUTED),
        );
        tick.corner_radii = px(0.5).into();
        window.paint_quad(tick);

        if thumb != center {
            let mut active = fill(
                Bounds::new(
                    point(thumb.min(center), y - px(1.5)),
                    size((thumb - center).abs(), px(3.)),
                ),
                rgb(if enabled { ACCENT } else { LINE }),
            );
            active.corner_radii = px(1.5).into();
            window.paint_quad(active);
        }

        // Crisp dark collar + bright circular thumb for optical separation from the track.
        let mut collar = fill(
            Bounds::new(point(thumb - px(6.5), y - px(6.5)), size(px(13.), px(13.))),
            rgb(PANEL),
        );
        collar.corner_radii = px(6.5).into();
        window.paint_quad(collar);

        let mut knob = fill(
            Bounds::new(point(thumb - px(5.), y - px(5.)), size(px(10.), px(10.))),
            rgb(if enabled { ACCENT } else { MUTED }),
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
            (Adjustment::PreflashExposure, 0.0, 0.20, 0.005),
            (Adjustment::PreflashYellow, -50.0, 50.0, 1.0),
            (Adjustment::PreflashMagenta, -50.0, 50.0, 1.0),
            (Adjustment::PrintGamma, 0.5, 2.0, 0.05),
            (Adjustment::PrintGammaFast, 0.5, 2.0, 0.05),
            (Adjustment::PrintGammaSlow, 0.5, 2.0, 0.05),
            (Adjustment::PrintDeveloperExhaustion, 0.0, 1.0, 0.02),
            (Adjustment::PrintGammaRed, 0.5, 2.0, 0.02),
            (Adjustment::PrintGammaGreen, 0.5, 2.0, 0.02),
            (Adjustment::PrintGammaBlue, 0.5, 2.0, 0.02),
            (Adjustment::Kelvin, 2500., 10000., 50.),
            (Adjustment::Tint, -100., 100., 1.),
            (Adjustment::CameraDiffusionStrength, 0.0, 2.0, 0.125),
            (Adjustment::CameraDiffusionScale, 0.25, 3.0, 0.05),
            (Adjustment::CameraDiffusionWarmth, -1.5, 1.5, 0.05),
            (Adjustment::HalationAmount, 0.0, 5.0, 0.1),
            (Adjustment::HalationScale, 0.25, 3.0, 0.05),
            (Adjustment::ScatterAmount, 0.0, 1.0, 0.05),
            (Adjustment::ScatterScale, 0.25, 3.0, 0.05),
            (Adjustment::DirDiffusionScale, 0.25, 3.0, 0.05),
            (Adjustment::GrainSize, 0.25, 4.0, 0.05),
            (Adjustment::GrainBlur, 0.0, 2.0, 0.05),
            (Adjustment::EnlargerDiffusionStrength, 0.0, 2.0, 0.125),
            (Adjustment::EnlargerDiffusionScale, 0.25, 3.0, 0.05),
            (Adjustment::EnlargerDiffusionWarmth, -1.5, 1.5, 0.05),
            (Adjustment::PrintGlarePercent, 0.0, 1.0, 0.01),
            (Adjustment::PrintGlareRoughness, 0.0, 2.0, 0.05),
            (Adjustment::ScannerWhiteLevel, 0.55, 1.0, 0.005),
            (Adjustment::ScannerBlackLevel, 0.0, 0.45, 0.005),
            (Adjustment::ScannerUnsharpSigma, 0.0, 5.0, 0.05),
            (Adjustment::ScannerUnsharpAmount, 0.0, 3.0, 0.05),
        ];
        for (adjustment, min, max, step) in adjustments {
            assert_eq!(track.value_at(px(50.), adjustment), min);
            let reference = adjustment.reference();
            assert_eq!(
                track.value_at(track.x_for(reference, adjustment), adjustment),
                reference
            );
            assert_eq!(track.value_at(px(400.), adjustment), max);
            let count = ((max - min) / step).round() as usize;
            for tick in 0..=count {
                let value = adjustment.clean(min + tick as f64 * step);
                let x = track.x_for(value, adjustment);
                assert_eq!(track.value_at(x, adjustment), value);
                let off_tick = x + px(200. * 0.4 / count as f32);
                assert_eq!(track.value_at(off_tick, adjustment), value);
            }
        }

        // Loaded preflash values above 0.20 clamp the thumb to max while displaying the exact value.
        assert_eq!(
            track.x_for(0.35, Adjustment::PreflashExposure),
            track.x_for(0.20, Adjustment::PreflashExposure)
        );
        assert_eq!(Adjustment::PreflashExposure.format(0.0), "0.000");
        assert_eq!(Adjustment::PreflashExposure.format(0.015), "0.015");
        assert_eq!(Adjustment::PreflashExposure.format(0.35), "0.350");
        assert_eq!(Adjustment::PreflashExposure.reference(), 0.0);
        assert_eq!(Adjustment::PreflashYellow.format(0.0), "+0 CC");
        assert_eq!(Adjustment::PreflashYellow.format(-25.0), "-25 CC");
        assert_eq!(Adjustment::PreflashMagenta.format(12.0), "+12 CC");
        assert_eq!(Adjustment::PrintGamma.reference(), 1.0);
        assert_eq!(Adjustment::PrintGammaFast.reference(), 1.0);
        assert_eq!(Adjustment::PrintGammaSlow.reference(), 1.0);
        assert_eq!(Adjustment::PrintGammaRed.reference(), 1.0);
        assert_eq!(Adjustment::PrintGammaGreen.reference(), 1.0);
        assert_eq!(Adjustment::PrintGammaBlue.reference(), 1.0);
        assert_eq!(Adjustment::PrintDeveloperExhaustion.reference(), 0.0);
        assert_eq!(Adjustment::PrintGamma.format(1.0), "×1.00");
        assert_eq!(Adjustment::PrintGammaFast.format(1.35), "×1.35");
        assert_eq!(Adjustment::PrintGammaSlow.format(0.75), "×0.75");
        assert_eq!(Adjustment::PrintDeveloperExhaustion.format(0.0), "0%");
        assert_eq!(Adjustment::PrintDeveloperExhaustion.format(0.36), "36%");
        assert_eq!(Adjustment::PrintDeveloperExhaustion.format(1.0), "100%");
        assert_eq!(Adjustment::PrintGammaRed.format(1.06), "×1.06");
        assert_eq!(Adjustment::PrintGammaGreen.format(0.94), "×0.94");
        assert_eq!(Adjustment::PrintGammaBlue.format(1.12), "×1.12");

        assert_eq!(Adjustment::CameraDiffusionStrength.reference(), 0.25);
        assert_eq!(Adjustment::CameraDiffusionScale.reference(), 1.0);
        assert_eq!(Adjustment::CameraDiffusionWarmth.reference(), 0.0);
        assert_eq!(Adjustment::EnlargerDiffusionStrength.reference(), 0.25);
        assert_eq!(Adjustment::EnlargerDiffusionScale.reference(), 1.0);
        assert_eq!(Adjustment::EnlargerDiffusionWarmth.reference(), 0.0);
        for strength in [
            Adjustment::CameraDiffusionStrength,
            Adjustment::EnlargerDiffusionStrength,
        ] {
            assert_eq!(strength.format(0.0), "0");
            assert_eq!(strength.format(0.125), "1/8");
            assert_eq!(strength.format(0.25), "1/4");
            assert_eq!(strength.format(0.5), "1/2");
            assert_eq!(strength.format(1.0), "1");
            assert_eq!(strength.format(1.5), "1.5");
            assert_eq!(strength.format(2.0), "2");
        }
        for scale in [
            Adjustment::CameraDiffusionScale,
            Adjustment::EnlargerDiffusionScale,
        ] {
            assert_eq!(scale.format(0.25), "×0.25");
            assert_eq!(scale.format(1.0), "×1.00");
            assert_eq!(scale.format(3.0), "×3.00");
        }
        for warmth in [
            Adjustment::CameraDiffusionWarmth,
            Adjustment::EnlargerDiffusionWarmth,
        ] {
            assert_eq!(warmth.format(-1.5), "-1.50");
            assert_eq!(warmth.format(0.0), "+0.00");
            assert_eq!(warmth.format(-0.0), "+0.00");
            assert_eq!(warmth.format(0.75), "+0.75");
        }

        assert_eq!(Adjustment::HalationAmount.format(1.0), "1.0×");
        assert_eq!(Adjustment::HalationScale.format(1.25), "1.25×");
        assert_eq!(Adjustment::ScatterAmount.format(0.35), "35%");
        assert_eq!(Adjustment::ScatterScale.format(0.75), "0.75×");
        assert_eq!(Adjustment::DirDiffusionScale.format(1.0), "1.00×");
        assert_eq!(Adjustment::GrainSize.format(1.0), "1.00×");
        assert_eq!(Adjustment::GrainBlur.format(0.65), "0.65 px");
        assert_eq!(Adjustment::PrintGlarePercent.format(0.03), "0.03%");
        assert_eq!(Adjustment::PrintGlareRoughness.format(0.7), "0.70");

        assert_eq!(Adjustment::ScannerWhiteLevel.reference(), 0.98);
        assert_eq!(Adjustment::ScannerBlackLevel.reference(), 0.01);
        assert_eq!(Adjustment::ScannerUnsharpSigma.reference(), 0.7);
        assert_eq!(Adjustment::ScannerUnsharpAmount.reference(), 0.7);
        assert_eq!(Adjustment::ScannerWhiteLevel.format(0.55), "0.550");
        assert_eq!(Adjustment::ScannerWhiteLevel.format(0.98), "0.980");
        assert_eq!(Adjustment::ScannerWhiteLevel.format(1.0), "1.000");
        assert_eq!(Adjustment::ScannerBlackLevel.format(0.0), "0.000");
        assert_eq!(Adjustment::ScannerBlackLevel.format(0.01), "0.010");
        assert_eq!(Adjustment::ScannerBlackLevel.format(0.45), "0.450");
        assert_eq!(Adjustment::ScannerUnsharpSigma.format(0.0), "0.00 px");
        assert_eq!(Adjustment::ScannerUnsharpSigma.format(0.7), "0.70 px");
        assert_eq!(Adjustment::ScannerUnsharpSigma.format(5.0), "5.00 px");
        assert_eq!(Adjustment::ScannerUnsharpAmount.format(0.0), "0.00");
        assert_eq!(Adjustment::ScannerUnsharpAmount.format(0.7), "0.70");
        assert_eq!(Adjustment::ScannerUnsharpAmount.format(3.0), "3.00");
    }
}
