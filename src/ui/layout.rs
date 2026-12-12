mod materials;
mod print_advanced;
mod scanner;
mod slider;
mod spatial;

pub(super) use materials::{FilmCategory, PaperCategory, sync_film_category, sync_paper_category};
pub(super) use spatial::next_effect_seed;

use super::{
    Darkroom, EditSaveState, ExportFormat, PresetState, ViewMode,
    crop::{CropAspect, CropEditor},
    file_name,
    policy::InspectorPolicy,
    preview::{
        BaseKind, DetailProgress, DetailStatus, Failure, OverviewStatus, PreviewPresentation,
    },
    white_balance_label,
};
use crate::{
    edit::EditInput,
    engine::{
        DiffusionFilterFamily, DiffusionFilterSettings, FILM_INFOS, FilmInfo, FilmKind,
        OutputColorSpace, OutputPath, PAPER_INFOS,
    },
    photo::{CropRect, DisplayProfile, InputEncoding, MeteringMethod, RawWhiteBalance, Rotation},
};
use gpui::{
    ClickEvent, Context, Div, ElementId, ExternalPaths, FontWeight, IntoElement, KeyDownEvent,
    KeyUpEvent, MouseButton, MouseDownEvent, Render, RenderImage, ScrollHandle, Stateful, Window,
    div, img, prelude::*, px, rgb, rgba, transparent_black,
};
use materials::{film_indices, paper_indices};
use print_advanced::{print_advanced_status_summary, print_rgb_gamma_status};
use scanner::scanner_status_summary;
use slider::Adjustment;
use spatial::{
    DIFFUSION_FAMILY_ROWS, FilmFormatPreset, custom_film_format_label, film_halation_prior_note,
    format_effect_seed, show_effect_seed_row, spatial_status_summary,
};
use std::path::Path;
use std::sync::{Arc, LazyLock};

const FILM_LIST_SCROLL_THRESHOLD: usize = 6;
const FILM_LIST_MAX_HEIGHT: f32 = 216.;
const PAPER_LIST_SCROLL_THRESHOLD: usize = 6;
const PAPER_LIST_MAX_HEIGHT: f32 = 196.;

pub(super) const SHELL: u32 = 0x1c1d1a;
pub(super) const PANEL: u32 = 0x242620;
pub(super) const CANVAS: u32 = 0x131411;
pub(super) const LINE: u32 = 0x3b3e34;
pub(super) const SUBTLE_LINE: u32 = 0x2f322a;
pub(super) const CONTROL: u32 = 0x2d3027;
const SURFACE_SUBTLE: u32 = 0x292c24;
const HOVER: u32 = 0x3a3e32;
pub(super) const TEXT: u32 = 0xf0f0e7;
pub(super) const SECONDARY: u32 = 0xb4b7a8;
pub(super) const MUTED: u32 = 0x929688;
const DISABLED_ICON: u32 = 0x575b4f;
pub(super) const ACCENT: u32 = 0xdbeda4;
const ACCENT_HOVER: u32 = 0xe6f5be;
pub(super) const SELECTED: u32 = 0x38412a;
const SELECTED_LINE: u32 = 0x64754a;
pub(super) const ERROR: u32 = 0xffac99;

fn preview_failure(label: &str, reason: &Failure) -> String {
    match reason {
        Failure::Engine(error) => format!("{label}失败：{error}"),
        Failure::Render => format!("{label}不可用"),
        Failure::Interrupted => format!("{label}意外中断"),
        Failure::MalformedReceipt => format!("{label}结果无效"),
    }
}

fn preview_label<Img>(preview: &PreviewPresentation<'_, Img>) -> Option<String> {
    let overview = match preview.mode {
        ViewMode::Original => match preview.original {
            OverviewStatus::Failed(reason) => Some(preview_failure("原图预览", reason)),
            OverviewStatus::Waiting | OverviewStatus::Running => Some("正在生成原图预览".into()),
            OverviewStatus::PausedForLoad => Some("原图预览等待照片加载".into()),
            _ => None,
        },
        ViewMode::Processed => {
            processed_preview_label(preview.processed, preview.base.map(|(kind, _)| kind))
        }
    };
    overview.or_else(|| detail_preview_label(&preview.detail))
}

fn processed_preview_label(status: OverviewStatus<'_>, base: Option<BaseKind>) -> Option<String> {
    let action = match status {
        OverviewStatus::Failed(_) => "成片预览失败",
        OverviewStatus::PausedForLoad => "成片预览等待照片加载",
        OverviewStatus::Waiting | OverviewStatus::Running
            if base == Some(BaseKind::ProcessedFallback) =>
        {
            "正在更新成片"
        }
        OverviewStatus::Waiting | OverviewStatus::Running => "正在生成成片",
        _ => return None,
    };
    let fallback = match base {
        Some(BaseKind::ProcessedFallback) => " · 显示上一版成片",
        Some(BaseKind::DefaultOriginal | BaseKind::TransformedOriginal) => " · 当前显示原图",
        _ => "",
    };
    Some(format!("{action}{fallback}"))
}

fn detail_preview_label(detail: &DetailProgress<'_>) -> Option<String> {
    match detail.status {
        DetailStatus::Rendering => Some(format!(
            "正在渲染 1∶{} 细节 · {}/{}",
            detail.stride.unwrap_or(1),
            detail.ready,
            detail.total,
        )),
        DetailStatus::Failed(reason) => Some(preview_failure("细节预览", reason)),
        DetailStatus::PausedForLoad => Some("细节预览等待照片加载".into()),
        DetailStatus::PausedForExport => Some("导出期间暂停细节预览".into()),
        DetailStatus::Queued => Some("细节预览排队中".into()),
        _ => None,
    }
}

impl Render for Darkroom {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.prefetch_roll_thumbnails(window, cx);
        div()
            .id("darkroom")
            .track_focus(&self.focus)
            .relative()
            .flex()
            .flex_col()
            .size_full()
            .bg(rgb(SHELL))
            .text_color(rgb(TEXT))
            .text_sm()
            .on_key_down(cx.listener(Self::key_down))
            .on_key_up(cx.listener(Self::key_up))
            .on_drop(cx.listener(|this, paths: &ExternalPaths, window, cx| {
                if this.has_open_dialog() {
                    cx.stop_propagation();
                    return;
                }
                if let [path] = paths.paths() {
                    this.load(path.clone(), window, cx);
                } else if !paths.paths().is_empty() {
                    this.set_load_error(Some("一次只能打开一个文件或目录".into()), window, cx);
                }
            }))
            .child(self.toolbar(cx))
            .child(
                div()
                    .flex()
                    .flex_1()
                    .min_h_0()
                    .child(self.workspace(cx))
                    .child(self.inspector(window, cx)),
            )
            .children(self.filmstrip(window, cx))
            .child(self.status_bar(cx))
            .children(self.render_modal(window, cx))
    }
}

impl Darkroom {
    fn key_down(&mut self, event: &KeyDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        let key = event.keystroke.key.as_str();
        let modifiers = &event.keystroke.modifiers;
        if !self.active_modal.is_none() {
            match key {
                "escape" => self.close_modal(cx),
                "enter"
                    if matches!(self.active_modal, super::modals::ActiveModal::SingleExport)
                        && !event.is_held
                        && !modifiers.modified() =>
                {
                    self.choose_export(window, cx);
                }
                _ => {}
            }
            cx.stop_propagation();
            return;
        }
        if self.dialog_open {
            cx.stop_propagation();
            return;
        }
        if self.crop_editor.is_none() && self.session.roll().is_some() && !modifiers.modified() {
            match key {
                "left" => self.step_roll(false, window, cx),
                "right" => self.step_roll(true, window, cx),
                "s" | "S" if !event.is_held => self.toggle_active_star(window, cx),
                "g" | "G" if !event.is_held => self.toggle_filmstrip(window, cx),
                _ => {}
            }
            if matches!(key, "left" | "right" | "s" | "S" | "g" | "G") {
                cx.stop_propagation();
                return;
            }
        }
        if self.crop_editor.is_some() && !modifiers.modified() {
            match key {
                "enter" => {
                    if !event.is_held {
                        self.apply_crop_mode(window, cx);
                    }
                    cx.stop_propagation();
                    return;
                }
                "escape" => {
                    self.cancel_crop_mode(window, cx);
                    cx.stop_propagation();
                    return;
                }
                _ => {}
            }
        }
        if key == "tab" {
            self.commit_edit_gesture(window, cx);
        }
        let actions = self.capabilities();
        let can_zoom = actions.can_zoom;
        if key == "tab" && !modifiers.control && !modifiers.alt && !modifiers.platform {
            if modifiers.shift {
                window.focus_prev();
            } else {
                window.focus_next();
            }
            cx.stop_propagation();
        } else if key == "space" && !modifiers.modified() && self.session.photo().is_some() {
            self.set_compare_held(true, window, cx);
            cx.stop_propagation();
        } else if !event.is_held
            && !modifiers.modified()
            && key.eq_ignore_ascii_case("c")
            && actions.can_edit_crop
        {
            if self.crop_editor.is_some() {
                self.cancel_crop_mode(window, cx);
            } else {
                self.enter_crop_mode(window, cx);
            }
            cx.stop_propagation();
        } else if modifiers.secondary() && !modifiers.alt {
            match (key, modifiers.shift) {
                (key, false) if !event.is_held && key.eq_ignore_ascii_case("z") => {
                    self.undo(window, cx);
                }
                (key, true) if !event.is_held && key.eq_ignore_ascii_case("z") => {
                    self.redo(window, cx);
                }
                (key, false) if !event.is_held && key.eq_ignore_ascii_case("y") => {
                    self.redo(window, cx);
                }
                ("o" | "O", false) if !event.is_held => self.choose_photo(window, cx),
                ("o" | "O", true) if !event.is_held && actions.can_choose_directory => {
                    self.choose_directory(window, cx);
                }
                ("s", false) if !event.is_held => self.open_export_dialog(window, cx),
                ("0", false) if !event.is_held && can_zoom => self.fit_canvas(window, cx),
                ("1", false) if !event.is_held && can_zoom => self.native_canvas(window, cx),
                ("=" | "+", _) if can_zoom => self.zoom_canvas(1.25, None, window, cx),
                ("-" | "_", _) if can_zoom => self.zoom_canvas(1.0 / 1.25, None, window, cx),
                _ => return,
            }
            cx.stop_propagation();
        }
    }

    fn key_up(&mut self, event: &KeyUpEvent, window: &mut Window, cx: &mut Context<Self>) {
        if self.has_open_dialog() {
            cx.stop_propagation();
            return;
        }
        if event.keystroke.key == "space" {
            self.set_compare_held(false, window, cx);
        }
    }

    fn toolbar(&self, cx: &Context<Self>) -> Div {
        let actions = self.capabilities();
        div()
            .flex()
            .items_center()
            .justify_between()
            .flex_none()
            .h(px(52.))
            .px_3()
            .bg(rgb(PANEL))
            .border_b_1()
            .border_color(rgb(LINE))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_1p5()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_1p5()
                            .child(img(app_logo()).size(px(24.)))
                            .child(
                                div()
                                    .text_size(px(18.))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .child("spektrafilm"),
                            ),
                    )
                    .child(div().w(px(1.)).h_4().bg(rgb(LINE)))
                    .child(
                        button(
                            "open-photo",
                            "打开…",
                            ButtonStyle::Normal,
                            actions.can_choose_file,
                            cx.listener(|this, _, window, cx| this.choose_photo(window, cx)),
                        )
                        .px_2(),
                    )
                    .child(
                        button(
                            "open-directory",
                            "打开目录…",
                            ButtonStyle::Normal,
                            actions.can_choose_directory,
                            cx.listener(|this, _, window, cx| this.choose_directory(window, cx)),
                        )
                        .px_2(),
                    )
                    .child(div().w(px(1.)).h_4().bg(rgb(LINE)))
                    .child(
                        div()
                            .flex()
                            .gap_1()
                            .child(
                                button(
                                    "undo-edit",
                                    "撤销",
                                    ButtonStyle::Normal,
                                    actions.can_undo,
                                    cx.listener(|this, _, window, cx| this.undo(window, cx)),
                                )
                                .px_2(),
                            )
                            .child(
                                button(
                                    "redo-edit",
                                    "重做",
                                    ButtonStyle::Normal,
                                    actions.can_redo,
                                    cx.listener(|this, _, window, cx| this.redo(window, cx)),
                                )
                                .px_2(),
                            ),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_1()
                    .child(
                        button(
                            "toolbar-contact-sheet",
                            "接触印相…",
                            ButtonStyle::Normal,
                            actions.can_contact_sheet,
                            cx.listener(|this, _, window, cx| this.open_contact_sheet(window, cx)),
                        )
                        .px_2(),
                    )
                    .child(
                        button(
                            "toolbar-batch-export",
                            "批量导出…",
                            ButtonStyle::Normal,
                            actions.can_batch_export,
                            cx.listener(|this, _, window, cx| this.open_batch_export(window, cx)),
                        )
                        .px_2(),
                    )
                    .child(
                        button(
                            "save-edit",
                            "保存编辑记录…",
                            ButtonStyle::Normal,
                            actions.can_save_edit,
                            cx.listener(|this, _, window, cx| this.choose_save_edit(window, cx)),
                        )
                        .px_2(),
                    )
                    .child(
                        button(
                            "export-photo",
                            if self.export.is_running() {
                                "正在导出…"
                            } else {
                                "导出成片…"
                            },
                            ButtonStyle::Primary,
                            actions.can_export,
                            cx.listener(|this, _, window, cx| this.open_export_dialog(window, cx)),
                        )
                        .px_2(),
                    ),
            )
    }

    fn workspace(&self, cx: &Context<Self>) -> Div {
        let (title, detail) = match self.session.photo() {
            Some(loaded) => {
                let [orig_width, orig_height] = [loaded.photo.width(), loaded.photo.height()];
                let (width, height) = loaded.photo.rotated_dimensions(self.session.rotation());
                let dimensions = self.session.crop().map_or_else(
                    || format!("{width} × {height} 像素"),
                    |rect| {
                        format!(
                            "{} × {} 像素（原图 {orig_width} × {orig_height}）",
                            rect.width, rect.height
                        )
                    },
                );
                let rotation_note = if self.session.rotation() != Rotation::None {
                    format!(" · 旋转 {}°", self.session.rotation().degrees())
                } else {
                    String::new()
                };
                (
                    file_name(&loaded.path),
                    format!(
                        "{dimensions}{rotation_note} · {} 位/通道 · {}",
                        loaded.photo.bits_per_channel,
                        loaded.photo.input_color.label(),
                    ),
                )
            }
            None => ("照片预览".into(), "适应窗口".into()),
        };
        let has_photo = self.session.photo().is_some();
        let can_zoom = self.capabilities().can_zoom;
        let presentation = self.preview.present();
        let compare = segmented_group().children(
            [
                ("show-original", "原图", ViewMode::Original),
                ("show-processed", "成片", ViewMode::Processed),
            ]
            .map(|(id, label, mode)| {
                segment_button(
                    id,
                    label,
                    mode == presentation.mode,
                    has_photo,
                    cx.listener(move |this, _, window, cx| {
                        this.view_mode = mode;
                        this.reconcile_preview(window, cx);
                    }),
                )
            }),
        );
        let zoom_presets = segmented_group().children([
            segment_button(
                "fit-canvas",
                "适应",
                self.canvas_is_fit(),
                can_zoom,
                cx.listener(|this, _, window, cx| this.fit_canvas(window, cx)),
            ),
            segment_button(
                "native-canvas",
                "1∶1",
                self.canvas_is_native(),
                can_zoom,
                cx.listener(|this, _, window, cx| this.native_canvas(window, cx)),
            ),
        ]);
        let zoom_steps = div()
            .flex()
            .items_center()
            .gap(px(4.))
            .child(stepper_button(
                "zoom-out",
                false,
                26.,
                can_zoom,
                cx.listener(|this, _, window, cx| this.zoom_canvas(1.0 / 1.25, None, window, cx)),
            ))
            .child(stepper_button(
                "zoom-in",
                true,
                26.,
                can_zoom,
                cx.listener(|this, _, window, cx| this.zoom_canvas(1.25, None, window, cx)),
            ));
        let header = div()
            .flex()
            .flex_none()
            .flex_wrap()
            .items_center()
            .justify_between()
            .gap_x_4()
            .gap_y_2()
            .min_h(px(58.))
            .px_4()
            .py_2()
            .border_b_1()
            .border_color(rgb(LINE))
            .bg(rgb(PANEL))
            .child(
                div()
                    .flex_1()
                    .min_w(px(160.))
                    .flex()
                    .flex_col()
                    .gap_1()
                    .child(
                        div()
                            .flex()
                            .min_w_0()
                            .items_center()
                            .gap_2()
                            .child(
                                div()
                                    .truncate()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .child(title),
                            )
                            .children(self.roll_workspace_controls(cx)),
                    )
                    .child(
                        div()
                            .truncate()
                            .text_xs()
                            .text_color(rgb(SECONDARY))
                            .child(detail),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_none()
                    .items_center()
                    .flex_wrap()
                    .gap_2()
                    .child(zoom_presets)
                    .child(zoom_steps)
                    .child(div().w(px(1.)).h_4().bg(rgb(LINE)))
                    .child(compare),
            );

        let mut canvas = div()
            .relative()
            .flex()
            .flex_1()
            .min_h_0()
            .min_w_0()
            .items_center()
            .justify_center()
            .overflow_hidden()
            .p_4()
            .bg(rgb(CANVAS));
        if has_photo {
            canvas = canvas
                .cursor(self.canvas_cursor())
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(|this, event: &MouseDownEvent, window, cx| {
                        this.canvas_mouse_down(event.position, window, cx)
                    }),
                )
                .on_scroll_wheel(cx.listener(Self::scroll_canvas))
                .child(self.photo_canvas(cx).size_full());
            if let Some(label) = preview_label(&presentation) {
                canvas = canvas.child(
                    div()
                        .absolute()
                        .bottom_3()
                        .right_3()
                        .px_2()
                        .py_1()
                        .rounded_md()
                        .bg(rgb(PANEL))
                        .text_xs()
                        .whitespace_nowrap()
                        .text_color(rgb(SECONDARY))
                        .child(label),
                );
            }
        } else {
            let loading = self.session.load_pending();
            canvas = canvas.child(
                div()
                    .flex()
                    .flex_col()
                    .items_center()
                    .gap_2()
                    .child(img(app_logo()).size(px(72.)).mb_2())
                    .child(
                        div()
                            .text_size(px(19.))
                            .font_weight(FontWeight::SEMIBOLD)
                            .child(if loading {
                                "正在打开文件…"
                            } else {
                                "拖入照片或编辑记录"
                            }),
                    )
                    .child(div().text_color(rgb(SECONDARY)).child(if loading {
                        "正在准备原图预览"
                    } else {
                        "支持 TIFF、EXR、JPEG、PNG、DNG、CR2、RW2 和 .spektrafilm.json"
                    })),
            );
        }

        div()
            .flex()
            .flex_col()
            .flex_1()
            .min_w_0()
            .min_h_0()
            .p_4()
            .child(
                div()
                    .flex()
                    .flex_col()
                    .size_full()
                    .overflow_hidden()
                    .rounded_lg()
                    .border_1()
                    .border_color(rgb(LINE))
                    .child(header)
                    .child(canvas),
            )
    }

    fn inspector(&self, window: &mut Window, cx: &mut Context<Self>) -> Div {
        let darkroom_scroll = window
            .use_state(cx, |_, _| ScrollHandle::new())
            .read(cx)
            .clone();
        let crop_scroll = window
            .use_state(cx, |_, _| ScrollHandle::new())
            .read(cx)
            .clone();
        let editing_crop = self.crop_editor.is_some();
        let can_edit_crop = self.capabilities().can_edit_crop;
        let header = div()
            .flex()
            .items_center()
            .justify_between()
            .flex_none()
            .h(px(54.))
            .px_4()
            .border_b_1()
            .border_color(rgb(LINE))
            .child(
                segmented_group()
                    .child(segment_button(
                        "inspector-tab-darkroom",
                        "暗房",
                        !editing_crop,
                        true,
                        cx.listener(|this, _, window, cx| {
                            if this.crop_editor.is_some() {
                                this.apply_crop_mode(window, cx);
                            }
                        }),
                    ))
                    .child(segment_button(
                        "inspector-tab-crop",
                        crop_tab_label(self.session.crop().is_some(), self.session.rotation()),
                        editing_crop,
                        can_edit_crop,
                        cx.listener(|this, _, window, cx| {
                            if this.crop_editor.is_none() {
                                this.enter_crop_mode(window, cx);
                            }
                        }),
                    )),
            )
            .child(if editing_crop {
                button(
                    "crop-reset",
                    "重置裁切",
                    ButtonStyle::Normal,
                    can_edit_crop,
                    cx.listener(|this, _, window, cx| this.reset_crop(window, cx)),
                )
            } else {
                button(
                    "reset-settings",
                    "重置调整",
                    ButtonStyle::Normal,
                    true,
                    cx.listener(|this, _, window, cx| this.reset_settings(window, cx)),
                )
            });

        let (scroll_id, scroll, body) = if let Some(editor) = &self.crop_editor {
            (
                "inspector-crop-scroll",
                &crop_scroll,
                self.crop_inspector(editor, cx),
            )
        } else {
            (
                "inspector-scroll",
                &darkroom_scroll,
                self.darkroom_inspector(&darkroom_scroll, window, cx),
            )
        };

        div()
            .flex()
            .flex_col()
            .flex_none()
            .w(px(320.))
            .min_h_0()
            .border_l_1()
            .border_color(rgb(LINE))
            .bg(rgb(PANEL))
            .child(header)
            .child(
                div()
                    .id(scroll_id)
                    .min_h_0()
                    .flex_1()
                    .overflow_y_scroll()
                    .track_scroll(scroll)
                    .child(body),
            )
            .when(self.session.roll_frame_unsettled(), |panel| {
                panel
                    .relative()
                    .child(div().absolute().inset_0().occlude().bg(rgba(0x1c1d1a50)))
            })
    }

    fn crop_inspector(&self, editor: &CropEditor, cx: &Context<Self>) -> Div {
        let enabled = self.capabilities().can_edit_crop;
        let can_swap = self.session.photo().is_some_and(|loaded| {
            let (width, height) = loaded.photo.rotated_dimensions(editor.rotation);
            editor.can_swap([width, height])
        });
        let aspect_button = |(id, label, aspect): (&'static str, &'static str, CropAspect)| {
            button(
                id,
                label,
                if editor.aspect == aspect {
                    ButtonStyle::Selected
                } else {
                    ButtonStyle::Normal
                },
                enabled,
                cx.listener(move |this, _, _, cx| {
                    if let (Some(loaded), Some(editor)) =
                        (this.session.photo(), &mut this.crop_editor)
                    {
                        let (width, height) = loaded.photo.rotated_dimensions(editor.rotation);
                        editor.select_aspect(aspect, [width, height]);
                        cx.notify();
                    }
                }),
            )
            .flex_1()
            .min_w_0()
            .px_1()
        };
        let aspect_row_1 = [
            ("crop-free", "自由", CropAspect::Free),
            ("crop-original", "原比例", CropAspect::Original),
            ("crop-3-2", "3∶2", CropAspect::Ratio(3, 2)),
        ]
        .map(&aspect_button);
        let aspect_row_2 = [
            ("crop-4-3", "4∶3", CropAspect::Ratio(4, 3)),
            ("crop-1-1", "1∶1", CropAspect::Ratio(1, 1)),
            ("crop-16-9", "16∶9", CropAspect::Ratio(16, 9)),
        ]
        .map(&aspect_button);

        div()
            .flex()
            .flex_col()
            .p_4()
            .child(
                group("当前构图")
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(TEXT))
                            .child(crop_composition_summary(editor.draft, editor.rotation)),
                    )
                    .children(self.session.photo().map(|loaded| {
                        div().text_xs().text_color(rgb(MUTED)).child(format!(
                            "原图 {} × {} 像素",
                            loaded.photo.width(),
                            loaded.photo.height()
                        ))
                    })),
            )
            .child(rule())
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .child(
                        div()
                            .mb_1()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap_2()
                            .child(div().font_weight(FontWeight::SEMIBOLD).child("比例"))
                            .child(
                                button(
                                    "crop-flip",
                                    "横竖翻转",
                                    ButtonStyle::Normal,
                                    enabled && can_swap,
                                    cx.listener(|this, _, _, cx| {
                                        if let (Some(loaded), Some(editor)) =
                                            (this.session.photo(), &mut this.crop_editor)
                                        {
                                            let (width, height) =
                                                loaded.photo.rotated_dimensions(editor.rotation);
                                            editor.swap_orientation([width, height]);
                                            cx.notify();
                                        }
                                    }),
                                )
                                .h(px(24.))
                                .px_2(),
                            ),
                    )
                    .child(div().flex().gap_1().children(aspect_row_1))
                    .child(div().flex().gap_1().children(aspect_row_2)),
            )
            .child(rule())
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .child(
                        div()
                            .mb_1()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap_2()
                            .child(div().font_weight(FontWeight::SEMIBOLD).child("旋转"))
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(MUTED))
                                    .child(format!("当前 {}°", editor.rotation.degrees())),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .gap_2()
                            .child(
                                button(
                                    "crop-rotate-ccw",
                                    "左转 90°",
                                    ButtonStyle::Normal,
                                    enabled,
                                    cx.listener(|this, _, window, cx| {
                                        this.rotate_crop_draft(false, window, cx)
                                    }),
                                )
                                .flex_1(),
                            )
                            .child(
                                button(
                                    "crop-rotate-cw",
                                    "右转 90°",
                                    ButtonStyle::Normal,
                                    enabled,
                                    cx.listener(|this, _, window, cx| {
                                        this.rotate_crop_draft(true, window, cx)
                                    }),
                                )
                                .flex_1(),
                            ),
                    ),
            )
            .child(rule())
            .child(
                div()
                    .flex()
                    .flex_col()
                    .child(inspector_note(
                        "拖拽画布框或手柄调整构图 · Enter 应用 · Esc 取消",
                    ))
                    .child(
                        div()
                            .mt_2()
                            .flex()
                            .gap_2()
                            .child(
                                button(
                                    "crop-cancel",
                                    "取消",
                                    ButtonStyle::Normal,
                                    !self.has_open_dialog(),
                                    cx.listener(|this, _, window, cx| {
                                        this.cancel_crop_mode(window, cx)
                                    }),
                                )
                                .flex_1(),
                            )
                            .child(
                                button(
                                    "crop-apply",
                                    "应用裁切",
                                    ButtonStyle::Primary,
                                    enabled,
                                    cx.listener(|this, _, window, cx| {
                                        this.apply_crop_mode(window, cx)
                                    }),
                                )
                                .flex_1(),
                            ),
                    ),
            )
    }

    fn darkroom_inspector(
        &self,
        scroll: &ScrollHandle,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Div {
        let actions = self.capabilities();
        let printing = InspectorPolicy::for_settings(self.session.settings()).print_enabled;
        let camera = self.adjustment(Adjustment::Camera, true, scroll, window, cx);
        let [print, yellow, magenta] = [Adjustment::Print, Adjustment::Yellow, Adjustment::Magenta]
            .map(|adjustment| self.adjustment(adjustment, printing, scroll, window, cx));
        let paths = [
            ("output-print", "相纸印相", OutputPath::Print),
            ("output-direct-scan", "胶片直扫", OutputPath::DirectScan),
        ]
        .map(|(id, label, path)| {
            segment_button(
                id,
                label,
                self.session.settings().output_path == path,
                true,
                cx.listener(move |this, _, window, cx| this.select_output_path(path, window, cx)),
            )
            .flex_1()
        });
        let input = self.input_controls(scroll, window, cx);
        let presets = collapsible_group(
            "toggle-presets-group",
            "预设",
            self.presets_expanded,
            self.preset_summary(),
            cx.listener(|this, _, _, cx| this.toggle_presets_expanded(cx)),
        )
        .when(self.presets_expanded, |group| {
            group.child(
                div()
                    .flex()
                    .gap_2()
                    .child(
                        button(
                            "apply-preset",
                            "应用预设…",
                            ButtonStyle::Normal,
                            actions.can_apply_preset(),
                            cx.listener(|this, _, window, cx| this.choose_apply_preset(window, cx)),
                        )
                        .flex_1(),
                    )
                    .child(
                        button(
                            "save-preset",
                            "保存预设…",
                            ButtonStyle::Normal,
                            actions.can_save_preset,
                            cx.listener(|this, _, window, cx| this.choose_save_preset(window, cx)),
                        )
                        .flex_1(),
                    ),
            )
        });

        let active_film = &FILM_INFOS[self.session.settings().film];
        let film_tabs = FilmCategory::ALL.map(|category| {
            let count = film_indices(category, &FILM_INFOS).len();
            category_tab(
                category.id(),
                category.label(),
                count,
                self.film_category == category,
                true,
                cx.listener(move |this, _, _, cx| this.select_film_category(category, cx)),
            )
        });
        let films: Vec<_> = film_indices(self.film_category, &FILM_INFOS)
            .into_iter()
            .map(|index| {
                let film = &FILM_INFOS[index];
                option_row(
                    ("film", index),
                    film.name,
                    film.tag,
                    self.session.settings().film == index,
                    true,
                    cx.listener(move |this, _, window, cx| {
                        this.select_material(false, index, window, cx)
                    }),
                )
            })
            .collect();
        let active_paper = &PAPER_INFOS[self.session.settings().paper];
        let paper_tabs = PaperCategory::ALL.map(|category| {
            let count = paper_indices(category, &PAPER_INFOS).len();
            category_tab(
                category.id(),
                category.label(),
                count,
                self.paper_category == category,
                printing,
                cx.listener(move |this, _, _, cx| this.select_paper_category(category, cx)),
            )
        });
        let papers: Vec<_> = paper_indices(self.paper_category, &PAPER_INFOS)
            .into_iter()
            .map(|index| {
                let paper = &PAPER_INFOS[index];
                option_row(
                    ("paper", index),
                    paper.name,
                    paper.tag,
                    self.session.settings().paper == index,
                    printing,
                    cx.listener(move |this, _, window, cx| {
                        this.select_material(true, index, window, cx)
                    }),
                )
            })
            .collect();
        let print_advanced = self.print_advanced_controls(scroll, window, cx);
        let spatial = self.spatial_controls(active_film, scroll, window, cx);
        let scanner = self.scanner_controls(active_film, scroll, window, cx);

        div()
            .flex()
            .flex_col()
            .p_4()
            .child(input)
            .child(rule())
            .child(presets)
            .child(rule())
            .child(
                group("胶片")
                    .child(active_material_summary(
                        active_film.name,
                        active_film.tag,
                        true,
                    ))
                    .child(segmented_group().mt_1().children(film_tabs))
                    .child(material_option_list(
                        "film-list",
                        &self.film_list_scroll,
                        films,
                        FILM_LIST_SCROLL_THRESHOLD,
                        FILM_LIST_MAX_HEIGHT,
                    ))
                    .child(camera)
                    .child(self.light_meter_controls(cx)),
            )
            .child(rule())
            .child(
                group("输出路径")
                    .child(segmented_group().children(paths))
                    .when(
                        printing
                            && FILM_INFOS[self.session.settings().film].kind == FilmKind::Positive,
                        |group| {
                            group
                                .child(inspector_note("反转片印相会呈反相，常规观看请使用胶片直扫"))
                        },
                    ),
            )
            .child(rule())
            .child(
                group("相纸与放大机")
                    .when(!printing, |group| {
                        group.child(inspector_note("直扫模式已停用 · 切回印相后恢复"))
                    })
                    .child(active_material_summary(
                        active_paper.name,
                        active_paper.tag,
                        printing,
                    ))
                    .child(segmented_group().mt_1().children(paper_tabs))
                    .child(material_option_list(
                        "paper-list",
                        &self.paper_list_scroll,
                        papers,
                        PAPER_LIST_SCROLL_THRESHOLD,
                        PAPER_LIST_MAX_HEIGHT,
                    ))
                    .child(print)
                    .child(self.print_exposure_compensation(printing, cx))
                    .child(yellow)
                    .child(magenta),
            )
            .child(rule())
            .child(print_advanced)
            .child(rule())
            .child(spatial)
            .child(rule())
            .child(scanner)
            .child(rule())
            .child(self.display_profile_controls(cx))
    }

    fn input_controls(
        &self,
        scroll: &ScrollHandle,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Div {
        if let Some(loaded) = self.session.photo()
            && let EditInput::Raw(applied) = loaded.input
            && let Some(metadata) = loaded.photo.raw_metadata()
        {
            let selected = self.session.raw_white_balance().unwrap_or(applied);
            let enabled = self.session.accepts_photo_edit();
            let (kelvin, tint) = self.session.custom_white_balance();
            let options = [
                ("相机", RawWhiteBalance::Camera),
                ("日光", RawWhiteBalance::Daylight),
                ("钨丝灯", RawWhiteBalance::Tungsten),
                ("自定义", RawWhiteBalance::Custom { kelvin, tint }),
            ]
            .into_iter()
            .enumerate()
            .map(|(index, (label, balance))| {
                segment_button(
                    ("white-balance", index),
                    label,
                    selected == balance,
                    enabled,
                    cx.listener(move |this, _, window, cx| {
                        this.select_edit_input(EditInput::Raw(balance), window, cx);
                    }),
                )
                .flex_1()
                .px_1()
            });
            let model = metadata.camera_model.as_deref().unwrap_or("未知机型");
            let effective = if applied == RawWhiteBalance::Camera && metadata.camera_wb_fallback {
                "日光（相机白平衡不可用）".into()
            } else {
                white_balance_label(applied)
            };
            let mut controls = group("RAW 白平衡")
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(SECONDARY))
                        .child(format!("{model} · {}", loaded.photo.input_color.label())),
                )
                .children(
                    loaded
                        .photo
                        .exif_summary()
                        .map(|summary| div().text_xs().text_color(rgb(MUTED)).child(summary)),
                )
                .child(div().text_xs().child(format!("当前白平衡 · {effective}")))
                .child(segmented_group().mt_1().children(options));
            if enabled && matches!(selected, RawWhiteBalance::Custom { .. }) {
                controls = controls
                    .child(self.adjustment(Adjustment::Kelvin, true, scroll, window, cx))
                    .child(self.adjustment(Adjustment::Tint, true, scroll, window, cx));
            }
            return controls;
        }

        let encodings = [
            InputEncoding::Srgb,
            InputEncoding::LinearSrgb,
            InputEncoding::LinearProPhoto,
        ]
        .into_iter()
        .enumerate()
        .map(|(index, encoding)| {
            let enabled = self.session.can_select_encoding();
            button(
                ("encoding", index),
                encoding.label(),
                if self.session.selected_encoding() == encoding {
                    ButtonStyle::Selected
                } else {
                    ButtonStyle::Normal
                },
                enabled,
                cx.listener(move |this, _, window, cx| this.select_encoding(encoding, window, cx)),
            )
            .w_full()
            .justify_start()
        });
        let exif_summary = self
            .session
            .photo()
            .and_then(|loaded| loaded.photo.exif_summary());
        group("无 ICC 时的输入色彩")
            .children(
                exif_summary.map(|summary| div().text_xs().text_color(rgb(MUTED)).child(summary)),
            )
            .children(encodings)
    }

    fn preset_summary(&self) -> String {
        match &self.preset {
            PresetState::Saving => "正在保存…".into(),
            PresetState::Loading => "正在读取…".into(),
            PresetState::Saved(_) => "已保存".into(),
            PresetState::Applied { name, .. } => name.clone(),
            PresetState::Idle | PresetState::Failed(_) => "导入 / 保存".into(),
        }
    }

    fn print_advanced_controls(
        &self,
        scroll: &ScrollHandle,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Div {
        let preflash = self.session.settings().preflash;
        let morph = self.session.settings().print_curve_morph;
        let output_path = self.session.settings().output_path;
        let summary = print_advanced_status_summary(preflash, morph, output_path);
        let header = collapsible_group(
            "toggle-print-advanced-group",
            "印相进阶",
            self.print_advanced_expanded,
            summary,
            cx.listener(|this, _, window, cx| this.toggle_print_advanced_expanded(window, cx)),
        );
        if !self.print_advanced_expanded {
            return header;
        }
        let policy = InspectorPolicy::for_settings(self.session.settings());
        let printing = policy.print_enabled;
        let preflash_filter_enabled = policy.preflash_filters_enabled;
        let preflash_block = div()
            .mt_1()
            .pt_2()
            .border_t_1()
            .border_color(rgb(LINE))
            .flex()
            .flex_col()
            .gap_1()
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .text_xs()
                    .child(
                        div()
                            .flex_none()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(if printing { TEXT } else { MUTED }))
                            .child("预闪"),
                    )
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .truncate()
                            .text_right()
                            .text_color(rgb(MUTED))
                            .child(if !printing {
                                "直扫已停用"
                            } else if preflash.is_active() {
                                "滤色已启用"
                            } else {
                                "曝光为 0 时关闭"
                            }),
                    ),
            )
            .child(self.adjustment(Adjustment::PreflashExposure, printing, scroll, window, cx))
            .child(self.adjustment(
                Adjustment::PreflashYellow,
                preflash_filter_enabled,
                scroll,
                window,
                cx,
            ))
            .child(self.adjustment(
                Adjustment::PreflashMagenta,
                preflash_filter_enabled,
                scroll,
                window,
                cx,
            ));

        let rgb_status = print_rgb_gamma_status(morph);
        let rgb_toggle_row = div()
            .mt_1()
            .flex()
            .items_center()
            .justify_between()
            .gap_2()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .min_w_0()
                    .child(
                        div()
                            .flex_none()
                            .text_color(rgb(if printing { SECONDARY } else { MUTED }))
                            .child("三色通道反差"),
                    )
                    .child(
                        div()
                            .flex_none()
                            .text_xs()
                            .text_color(rgb(if printing && rgb_status == "已调" {
                                ACCENT
                            } else {
                                MUTED
                            }))
                            .child(rgb_status),
                    ),
            )
            .child(
                button(
                    "toggle-print-rgb-gamma",
                    if self.print_rgb_gamma_expanded {
                        "收起"
                    } else {
                        "展开"
                    },
                    if self.print_rgb_gamma_expanded {
                        ButtonStyle::Selected
                    } else {
                        ButtonStyle::Normal
                    },
                    printing,
                    cx.listener(|this, _, window, cx| {
                        this.toggle_print_rgb_gamma_expanded(window, cx);
                    }),
                )
                .h(px(26.))
                .px_2(),
            );

        let mut morph_block = div()
            .mt_2()
            .pt_2()
            .border_t_1()
            .border_color(rgb(LINE))
            .flex()
            .flex_col()
            .gap_1()
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .text_xs()
                    .child(
                        div()
                            .flex_none()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(if printing { TEXT } else { MUTED }))
                            .child("相纸曲线形变"),
                    )
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .truncate()
                            .text_right()
                            .text_color(rgb(MUTED))
                            .child(if !printing {
                                "直扫已停用"
                            } else if morph.is_default() {
                                "默认曲线"
                            } else {
                                "已调整"
                            }),
                    ),
            )
            .child(self.adjustment(Adjustment::PrintGamma, printing, scroll, window, cx))
            .child(self.adjustment(Adjustment::PrintGammaFast, printing, scroll, window, cx))
            .child(self.adjustment(Adjustment::PrintGammaSlow, printing, scroll, window, cx))
            .child(self.adjustment(
                Adjustment::PrintDeveloperExhaustion,
                printing,
                scroll,
                window,
                cx,
            ))
            .child(rgb_toggle_row);
        if self.print_rgb_gamma_expanded {
            morph_block = morph_block
                .child(self.adjustment(Adjustment::PrintGammaRed, printing, scroll, window, cx))
                .child(self.adjustment(Adjustment::PrintGammaGreen, printing, scroll, window, cx))
                .child(self.adjustment(Adjustment::PrintGammaBlue, printing, scroll, window, cx));
        }

        header
            .when(!printing, |group| {
                group.child(inspector_note("直扫模式已停用 · 切回印相后恢复"))
            })
            .child(preflash_block)
            .child(morph_block)
    }

    fn spatial_controls(
        &self,
        active_film: &FilmInfo,
        scroll: &ScrollHandle,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Div {
        let spatial = self.session.settings().spatial;
        let output_path = self.session.settings().output_path;
        let summary = spatial_status_summary(spatial, output_path);
        let header = collapsible_group(
            "toggle-spatial-group",
            "质感与空间效果",
            self.spatial_expanded,
            summary.clone(),
            cx.listener(|this, _, window, cx| this.toggle_spatial_expanded(window, cx)),
        );
        if !self.spatial_expanded {
            return header;
        }
        let policy = InspectorPolicy::for_settings(self.session.settings());
        let printing = policy.print_enabled;
        let enabled = policy.spatial_enabled;
        let selected_format = FilmFormatPreset::from_mm(spatial.film_format_mm);
        let custom_format = custom_film_format_label(spatial.film_format_mm);
        let format_buttons = FilmFormatPreset::ALL.map(|preset| {
            segment_button(
                preset.id(),
                preset.label(),
                selected_format == Some(preset),
                enabled,
                cx.listener(move |this, _, window, cx| {
                    this.select_film_format(preset.mm(), window, cx);
                }),
            )
            .flex_1()
            .px_1()
        });

        let mut capture_stage = div()
            .mt_2()
            .pt_2()
            .border_t_1()
            .border_color(rgb(LINE))
            .flex()
            .flex_col()
            .gap_1()
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .text_xs()
                    .child(
                        div()
                            .flex_none()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(if enabled { TEXT } else { MUTED }))
                            .child("拍摄 · 乳剂"),
                    )
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .truncate()
                            .text_right()
                            .text_color(rgb(MUTED))
                            .child(film_halation_prior_note(active_film)),
                    ),
            )
            .child(self.diffusion_filter_controls(
                false,
                "镜头柔光滤镜",
                spatial.camera_diffusion,
                policy,
                [
                    Adjustment::CameraDiffusionStrength,
                    Adjustment::CameraDiffusionScale,
                    Adjustment::CameraDiffusionWarmth,
                ],
                scroll,
                window,
                cx,
            ))
            .child(toggle_row(
                "spatial-halation-toggle",
                "背反射晕光",
                spatial.halation_enabled,
                enabled,
                cx.listener(|this, _, window, cx| this.toggle_halation(window, cx)),
            ));
        if spatial.halation_enabled {
            capture_stage = capture_stage
                .child(self.adjustment(
                    Adjustment::HalationAmount,
                    policy.halation_controls_enabled,
                    scroll,
                    window,
                    cx,
                ))
                .child(self.adjustment(
                    Adjustment::HalationScale,
                    policy.halation_controls_enabled,
                    scroll,
                    window,
                    cx,
                ));
        }
        capture_stage = capture_stage.child(toggle_row(
            "spatial-scatter-toggle",
            "乳剂散射",
            spatial.scatter_enabled,
            enabled,
            cx.listener(|this, _, window, cx| this.toggle_scatter(window, cx)),
        ));
        if spatial.scatter_enabled {
            capture_stage = capture_stage
                .child(self.adjustment(
                    Adjustment::ScatterAmount,
                    policy.scatter_controls_enabled,
                    scroll,
                    window,
                    cx,
                ))
                .child(self.adjustment(
                    Adjustment::ScatterScale,
                    policy.scatter_controls_enabled,
                    scroll,
                    window,
                    cx,
                ));
        }

        let develop_hint = match (
            spatial.dir_diffusion_enabled,
            spatial.grain_enabled,
            spatial.grain_sublayers,
        ) {
            (true, true, true) => "DIR 扩散 · 3 亚层",
            (true, true, false) => "DIR 扩散 · 单层颗粒",
            (true, false, _) => "DIR 偶合剂扩散",
            (false, true, true) => "3 亚层 · 染料云",
            (false, true, false) => "单层颗粒",
            (false, false, _) => "显影效应与颗粒",
        };
        let mut develop_stage = div()
            .mt_2()
            .pt_2()
            .border_t_1()
            .border_color(rgb(LINE))
            .flex()
            .flex_col()
            .gap_1()
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .text_xs()
                    .child(
                        div()
                            .flex_none()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(if enabled { TEXT } else { MUTED }))
                            .child("显影"),
                    )
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .truncate()
                            .text_right()
                            .text_color(rgb(MUTED))
                            .child(develop_hint),
                    ),
            )
            .child(toggle_row(
                "spatial-dir-diffusion-toggle",
                "偶合剂空间扩散",
                spatial.dir_diffusion_enabled,
                enabled,
                cx.listener(|this, _, window, cx| this.toggle_dir_diffusion(window, cx)),
            ));
        if spatial.dir_diffusion_enabled {
            develop_stage = develop_stage.child(self.adjustment(
                Adjustment::DirDiffusionScale,
                policy.dir_diffusion_controls_enabled,
                scroll,
                window,
                cx,
            ));
        }
        develop_stage = develop_stage.child(toggle_row(
            "spatial-grain-toggle",
            "胶片颗粒",
            spatial.grain_enabled,
            enabled,
            cx.listener(|this, _, window, cx| this.toggle_grain(window, cx)),
        ));
        if spatial.grain_enabled {
            develop_stage = develop_stage
                .child(toggle_row(
                    "spatial-grain-sublayers-toggle",
                    "亚层与染料云",
                    spatial.grain_sublayers,
                    policy.grain_controls_enabled,
                    cx.listener(|this, _, window, cx| this.toggle_grain_sublayers(window, cx)),
                ))
                .child(self.adjustment(
                    Adjustment::GrainSize,
                    policy.grain_controls_enabled,
                    scroll,
                    window,
                    cx,
                ))
                .child(self.adjustment(
                    Adjustment::GrainBlur,
                    policy.grain_controls_enabled,
                    scroll,
                    window,
                    cx,
                ));
        }

        let print_enabled = policy.spatial_print_enabled;
        let print_hint = if !printing {
            "直扫模式已停用"
        } else {
            match (
                spatial.enlarger_diffusion.enabled,
                spatial.print_glare_enabled,
            ) {
                (true, true) => "放大机柔光 · 眩光",
                (true, false) => "放大机柔光",
                (false, true) => "表面微反射",
                (false, false) => "柔光与微反射",
            }
        };
        let mut print_stage = div()
            .mt_2()
            .pt_2()
            .border_t_1()
            .border_color(rgb(LINE))
            .flex()
            .flex_col()
            .gap_1()
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .text_xs()
                    .child(
                        div()
                            .flex_none()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(if print_enabled { TEXT } else { MUTED }))
                            .child("印相"),
                    )
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .truncate()
                            .text_right()
                            .text_color(rgb(MUTED))
                            .child(print_hint),
                    ),
            )
            .when(!printing, |stage| {
                stage.child(inspector_note("直扫模式已停用 · 切回印相后恢复"))
            })
            .child(self.diffusion_filter_controls(
                true,
                "放大机柔光滤镜",
                spatial.enlarger_diffusion,
                policy,
                [
                    Adjustment::EnlargerDiffusionStrength,
                    Adjustment::EnlargerDiffusionScale,
                    Adjustment::EnlargerDiffusionWarmth,
                ],
                scroll,
                window,
                cx,
            ))
            .child(toggle_row(
                "spatial-print-glare-toggle",
                "相纸眩光",
                spatial.print_glare_enabled,
                print_enabled,
                cx.listener(|this, _, window, cx| this.toggle_print_glare(window, cx)),
            ));
        if spatial.print_glare_enabled {
            print_stage = print_stage
                .child(self.adjustment(
                    Adjustment::PrintGlarePercent,
                    policy.print_glare_controls_enabled,
                    scroll,
                    window,
                    cx,
                ))
                .child(self.adjustment(
                    Adjustment::PrintGlareRoughness,
                    policy.print_glare_controls_enabled,
                    scroll,
                    window,
                    cx,
                ));
        }

        let seed_row = show_effect_seed_row(spatial, output_path).then(|| {
            div()
                .mt_2()
                .pt_2()
                .border_t_1()
                .border_color(rgb(LINE))
                .flex()
                .items_center()
                .justify_between()
                .gap_2()
                .child(
                    div()
                        .flex_none()
                        .text_color(rgb(if enabled { SECONDARY } else { MUTED }))
                        .child("随机种子"),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap_2()
                        .min_w_0()
                        .child(
                            div()
                                .truncate()
                                .text_xs()
                                .text_color(rgb(MUTED))
                                .child(format_effect_seed(self.session.effect_seed())),
                        )
                        .child(
                            button(
                                "spatial-randomize-seed",
                                "换一组",
                                ButtonStyle::Normal,
                                enabled,
                                cx.listener(|this, _, window, cx| {
                                    this.randomize_effect_seed(window, cx);
                                }),
                            )
                            .px_2(),
                        ),
                )
        });

        header
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .truncate()
                            .text_xs()
                            .text_color(rgb(if enabled { TEXT } else { MUTED }))
                            .child(format!("当前 · {summary}")),
                    )
                    .child(button(
                        "spatial-bypass",
                        if spatial.bypass {
                            "已旁路"
                        } else {
                            "总旁路"
                        },
                        if spatial.bypass {
                            ButtonStyle::Selected
                        } else {
                            ButtonStyle::Normal
                        },
                        true,
                        cx.listener(|this, _, window, cx| this.toggle_spatial_bypass(window, cx)),
                    )),
            )
            .when(spatial.bypass, |group| {
                group.child(inspector_note("已旁路全部空间效果 · 原参数已保留"))
            })
            .child(
                div()
                    .mt_1()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .text_xs()
                    .child(
                        div()
                            .text_color(rgb(if enabled { SECONDARY } else { MUTED }))
                            .child("画幅尺度"),
                    )
                    .children(custom_format.map(|label| div().text_color(rgb(MUTED)).child(label))),
            )
            .child(segmented_group().children(format_buttons))
            .child(capture_stage)
            .child(develop_stage)
            .child(print_stage)
            .children(seed_row)
    }

    #[allow(clippy::too_many_arguments)]
    fn diffusion_filter_controls(
        &self,
        is_enlarger: bool,
        title: &'static str,
        settings: DiffusionFilterSettings,
        policy: InspectorPolicy,
        adjustments: [Adjustment; 3],
        scroll: &ScrollHandle,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Div {
        let (enabled, controls_enabled) = if is_enlarger {
            (
                policy.spatial_print_enabled,
                policy.enlarger_diffusion_controls_enabled,
            )
        } else {
            (
                policy.spatial_enabled,
                policy.camera_diffusion_controls_enabled,
            )
        };
        let toggle_id = if is_enlarger {
            "spatial-enlarger-diffusion-toggle"
        } else {
            "spatial-camera-diffusion-toggle"
        };
        let family_prefix = if is_enlarger {
            "spatial-enlarger-diffusion-family"
        } else {
            "spatial-camera-diffusion-family"
        };
        let mut container = div().flex().flex_col().gap_1().child(toggle_row(
            toggle_id,
            title,
            settings.enabled,
            enabled,
            cx.listener(move |this, _, window, cx| {
                if is_enlarger {
                    this.toggle_enlarger_diffusion(window, cx);
                } else {
                    this.toggle_camera_diffusion(window, cx);
                }
            }),
        ));
        if settings.enabled {
            let mut family_grid = div().flex().flex_col().gap_1();
            for row in DIFFUSION_FAMILY_ROWS {
                let buttons = row.map(|family| {
                    let index = DiffusionFilterFamily::ALL
                        .iter()
                        .position(|&candidate| candidate == family)
                        .unwrap_or(0);
                    button(
                        (family_prefix, index),
                        family.label(),
                        if settings.family == family {
                            ButtonStyle::Selected
                        } else {
                            ButtonStyle::Normal
                        },
                        controls_enabled,
                        cx.listener(move |this, _, window, cx| {
                            if is_enlarger {
                                this.select_enlarger_diffusion_family(family, window, cx);
                            } else {
                                this.select_camera_diffusion_family(family, window, cx);
                            }
                        }),
                    )
                    .flex_1()
                    .min_w_0()
                    .px_1()
                });
                family_grid = family_grid.child(div().flex().gap_1().children(buttons));
            }
            container = container
                .child(family_grid)
                .child(self.adjustment(adjustments[0], controls_enabled, scroll, window, cx))
                .child(self.adjustment(adjustments[1], controls_enabled, scroll, window, cx))
                .child(self.adjustment(adjustments[2], controls_enabled, scroll, window, cx));
        }
        container
    }

    fn scanner_controls(
        &self,
        active_film: &FilmInfo,
        scroll: &ScrollHandle,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Div {
        let scanner = self.session.settings().scanner;
        let output_path = self.session.settings().output_path;
        let film_kind = active_film.kind;
        let summary = scanner_status_summary(scanner, output_path, film_kind);
        let header = collapsible_group(
            "toggle-scanner-group",
            "扫描与锐化",
            self.scanner_expanded,
            summary,
            cx.listener(|this, _, window, cx| this.toggle_scanner_expanded(window, cx)),
        );
        if !self.scanner_expanded {
            return header;
        }

        let policy = InspectorPolicy::for_settings(self.session.settings());
        let bw_applicable = policy.scanner_bw_enabled;
        let bw_hint = if !bw_applicable {
            "负片直扫已停用"
        } else {
            match (scanner.white_correction, scanner.black_correction) {
                (true, true) => "黑白点已启用",
                (true, false) => "白点已启用",
                (false, true) => "黑点已启用",
                (false, false) => "参考灰阶映射",
            }
        };
        let bw_block = div()
            .mt_1()
            .pt_2()
            .border_t_1()
            .border_color(rgb(LINE))
            .flex()
            .flex_col()
            .gap_1()
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .text_xs()
                    .child(
                        div()
                            .flex_none()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(if bw_applicable { TEXT } else { MUTED }))
                            .child("黑白点参考校正"),
                    )
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .truncate()
                            .text_right()
                            .text_color(rgb(MUTED))
                            .child(bw_hint),
                    ),
            )
            .when(!bw_applicable, |block| {
                block.child(inspector_note(
                    "负片直扫不适用黑白点校正 · 切回印相或反转片后生效",
                ))
            })
            .child(toggle_row(
                "scanner-white-correction-toggle",
                "白点校正",
                scanner.white_correction,
                bw_applicable,
                cx.listener(|this, _, window, cx| this.toggle_white_correction(window, cx)),
            ))
            .child(self.adjustment(
                Adjustment::ScannerWhiteLevel,
                policy.scanner_white_level_enabled,
                scroll,
                window,
                cx,
            ))
            .child(toggle_row(
                "scanner-black-correction-toggle",
                "黑点校正",
                scanner.black_correction,
                bw_applicable,
                cx.listener(|this, _, window, cx| this.toggle_black_correction(window, cx)),
            ))
            .child(self.adjustment(
                Adjustment::ScannerBlackLevel,
                policy.scanner_black_level_enabled,
                scroll,
                window,
                cx,
            ));

        let usm_hint = if scanner.is_unsharp_active() {
            "已启用"
        } else if scanner.unsharp_enabled {
            "参数为 0 时关闭"
        } else {
            "已关闭"
        };
        let usm_block = div()
            .mt_2()
            .pt_2()
            .border_t_1()
            .border_color(rgb(LINE))
            .flex()
            .flex_col()
            .gap_1()
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .text_xs()
                    .child(
                        div()
                            .flex_none()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(TEXT))
                            .child("扫描仪锐化（USM）"),
                    )
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .truncate()
                            .text_right()
                            .text_color(rgb(MUTED))
                            .child(usm_hint),
                    ),
            )
            .child(toggle_row(
                "scanner-unsharp-toggle",
                "启用 USM 锐化",
                scanner.unsharp_enabled,
                true,
                cx.listener(|this, _, window, cx| this.toggle_unsharp_mask(window, cx)),
            ))
            .child(self.adjustment(
                Adjustment::ScannerUnsharpSigma,
                policy.scanner_unsharp_controls_enabled,
                scroll,
                window,
                cx,
            ))
            .child(self.adjustment(
                Adjustment::ScannerUnsharpAmount,
                policy.scanner_unsharp_controls_enabled,
                scroll,
                window,
                cx,
            ));

        header.child(bw_block).child(usm_block)
    }

    fn light_meter_controls(&self, cx: &Context<Self>) -> Div {
        let auto_exposure = self.session.settings().auto_exposure;
        let metered_ev = self
            .session
            .metered_ev()
            .filter(|_| self.session.photo().is_some());
        let readout_color = if is_metered_ev_muted(metered_ev, auto_exposure.enabled) {
            MUTED
        } else {
            SECONDARY
        };
        let row = div()
            .mt_1()
            .flex()
            .items_center()
            .justify_between()
            .gap_2()
            .child(
                button(
                    "metering-method-toggle",
                    format!(
                        "测光 · {} {}",
                        auto_exposure.method.label(),
                        if self.metering_picker_open {
                            "▾"
                        } else {
                            "▸"
                        }
                    ),
                    ButtonStyle::Normal,
                    true,
                    cx.listener(|this, _, _, cx| this.toggle_metering_picker(cx)),
                )
                .h(px(24.))
                .px_2()
                .rounded_full(),
            )
            .child(
                div()
                    .flex()
                    .flex_none()
                    .items_center()
                    .gap_2()
                    .child(
                        div()
                            .text_xs()
                            .whitespace_nowrap()
                            .text_color(rgb(readout_color))
                            .child(format_metered_ev(metered_ev)),
                    )
                    .child(
                        button(
                            "toggle-auto-exposure",
                            div()
                                .flex()
                                .items_center()
                                .gap(px(5.))
                                .child(div().w(px(6.)).h(px(6.)).rounded_full().bg(rgb(
                                    if auto_exposure.enabled {
                                        ACCENT
                                    } else {
                                        DISABLED_ICON
                                    },
                                )))
                                .child("自动曝光"),
                            if auto_exposure.enabled {
                                ButtonStyle::Selected
                            } else {
                                ButtonStyle::Normal
                            },
                            self.capabilities().can_toggle_auto_exposure,
                            cx.listener(|this, _, window, cx| {
                                this.toggle_auto_exposure(window, cx)
                            }),
                        )
                        .h(px(24.))
                        .px_2()
                        .rounded_full(),
                    ),
            );
        let picker = self.metering_picker_open.then(|| {
            let options =
                segmented_group().children(UI_METERING_METHODS.into_iter().map(|method| {
                    segment_button(
                        method.id(),
                        method.label(),
                        auto_exposure.method == method,
                        true,
                        cx.listener(move |this, _, window, cx| {
                            this.select_metering_method(method, window, cx);
                        }),
                    )
                    .flex_1()
                    .min_w_0()
                    .px_1()
                }));
            div().mt_1().flex().flex_col().gap_1().child(options).when(
                self.session.crop().is_some(),
                |box_div| {
                    box_div.child(
                        div()
                            .px_1()
                            .text_xs()
                            .text_color(rgb(MUTED))
                            .child("按当前裁切区域测光"),
                    )
                },
            )
        });
        div().flex().flex_col().gap_1().child(row).children(picker)
    }

    pub(super) fn export_dialog(&self, cx: &Context<Self>) -> Option<Stateful<Div>> {
        let rect = self.active_rect()?;
        let dimensions = crop_composition_summary(rect, self.session.rotation());
        let sub_label =
            |label: &'static str| div().text_xs().text_color(rgb(SECONDARY)).child(label);
        let format_rows = EXPORT_FORMAT_ROWS.into_iter().map(|row| {
            div().flex().gap_1().children(row.into_iter().map(|format| {
                button(
                    ElementId::Name(format!("export-format-{}", format.id()).into()),
                    format.label(),
                    if self.export_format == format {
                        ButtonStyle::Selected
                    } else {
                        ButtonStyle::Normal
                    },
                    true,
                    cx.listener(move |this, _, _, cx| {
                        if this.export_format != format {
                            this.export_format = format;
                            cx.notify();
                        }
                    }),
                )
                .flex_1()
                .min_w_0()
                .px_2()
            }))
        });
        let color_space_rows = OUTPUT_COLOR_SPACE_ROWS.into_iter().map(|row| {
            div()
                .flex()
                .gap_1()
                .children(row.iter().copied().map(|color_space| {
                    button(
                        ElementId::Name(format!("export-color-space-{}", color_space.id()).into()),
                        color_space.label(),
                        if self.export_color_space == color_space {
                            ButtonStyle::Selected
                        } else {
                            ButtonStyle::Normal
                        },
                        true,
                        cx.listener(move |this, _, _, cx| {
                            if this.export_color_space != color_space {
                                this.export_color_space = color_space;
                                cx.notify();
                            }
                        }),
                    )
                    .flex_1()
                    .min_w_0()
                    .px_1()
                }))
        });

        let card = div()
            .id("export-dialog")
            .occlude()
            .on_click(|_, _, cx| cx.stop_propagation())
            .flex()
            .flex_col()
            .gap_2()
            .w_full()
            .max_w(px(420.))
            .p_5()
            .rounded_xl()
            .border_1()
            .border_color(rgb(LINE))
            .bg(rgb(PANEL))
            .child(
                div()
                    .text_lg()
                    .font_weight(FontWeight::SEMIBOLD)
                    .child("导出成片"),
            )
            .child(div().text_xs().text_color(rgb(SECONDARY)).child(dimensions))
            .child(
                div()
                    .mt_2()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .child(sub_label("格式"))
                    .children(format_rows)
                    .child(sub_label("输出色域").mt_2())
                    .children(color_space_rows)
                    .child(
                        inspector_note(export_spec_summary(
                            self.export_format,
                            self.export_color_space,
                        ))
                        .mt_1(),
                    ),
            )
            .child(
                div()
                    .mt_2()
                    .flex()
                    .justify_end()
                    .gap_2()
                    .child(button(
                        "cancel-export-dialog",
                        "取消",
                        ButtonStyle::Normal,
                        true,
                        cx.listener(|this, _, _, cx| this.close_modal(cx)),
                    ))
                    .child(button(
                        "confirm-export-dialog",
                        "选择保存位置…",
                        ButtonStyle::Primary,
                        true,
                        cx.listener(|this, _, window, cx| this.choose_export(window, cx)),
                    )),
            );

        Some(card)
    }

    fn display_profile_controls(&self, cx: &Context<Self>) -> Div {
        let actions = self.capabilities();
        let status_color = if self.display_profile_loading {
            ACCENT
        } else if self.display_profile.is_some() {
            TEXT
        } else {
            SECONDARY
        };
        group("显示器色彩")
            .child(
                div()
                    .truncate()
                    .text_xs()
                    .text_color(rgb(status_color))
                    .child(display_profile_status(
                        self.display_profile.as_deref(),
                        self.display_profile_loading,
                    )),
            )
            .child(
                div()
                    .mt_1()
                    .flex()
                    .gap_2()
                    .child(
                        button(
                            "choose-display-icc",
                            "选择 ICC…",
                            ButtonStyle::Normal,
                            actions.can_choose_display_profile,
                            cx.listener(|this, _, window, cx| {
                                this.choose_display_profile(window, cx)
                            }),
                        )
                        .flex_1(),
                    )
                    .child(
                        button(
                            "reset-display-icc",
                            "恢复默认",
                            ButtonStyle::Normal,
                            actions.can_reset_display_profile,
                            cx.listener(|this, _, window, cx| {
                                this.reset_display_profile(window, cx)
                            }),
                        )
                        .flex_1(),
                    ),
            )
            .child(inspector_note("仅影响画布显示，不改变导出像素").mt_1())
            .children(
                self.display_profile_error
                    .as_ref()
                    .map(|error| div().text_xs().text_color(rgb(ERROR)).child(error.clone())),
            )
    }

    fn print_exposure_compensation(&self, enabled: bool, cx: &Context<Self>) -> Div {
        toggle_row(
            "print-exposure-compensation",
            "印相曝光补偿（中灰）",
            self.session.settings().print_exposure_compensation,
            enabled,
            cx.listener(|this, _, window, cx| {
                this.toggle_print_exposure_compensation(window, cx);
            }),
        )
    }

    fn status_bar(&self, cx: &Context<Self>) -> Div {
        let actions = self.capabilities();
        let preview = self.preview.present();
        let (status, color) = if let Some(error) = self.session.load_error() {
            (error.to_owned(), ERROR)
        } else if let Some(status) = self.session.load_status() {
            (status, ACCENT)
        } else if let OverviewStatus::Failed(reason) = preview.processed {
            (preview_failure("成片预览", reason), ERROR)
        } else if let OverviewStatus::Failed(reason) = preview.original {
            (preview_failure("原图预览", reason), ERROR)
        } else if matches!(
            preview.processed,
            OverviewStatus::Waiting | OverviewStatus::Running
        ) {
            ("正在更新成片预览…".into(), ACCENT)
        } else if self.session.photo().is_some() {
            (self.canvas_status(), SECONDARY)
        } else {
            ("等待打开照片或编辑记录".into(), MUTED)
        };
        let edit_save = match &self.edit_save {
            EditSaveState::Idle => None,
            EditSaveState::Running => Some(("正在保存编辑记录…".into(), ACCENT)),
            EditSaveState::Complete(path) => {
                Some((format!("已保存编辑记录 · {}", path.display()), ACCENT))
            }
            EditSaveState::Failed(error) => Some((error.clone(), ERROR)),
        };
        let preset = match &self.preset {
            PresetState::Idle => None,
            PresetState::Saving => Some(("正在保存预设…".into(), ACCENT)),
            PresetState::Loading => Some(("正在读取预设…".into(), ACCENT)),
            PresetState::Saved(path) => Some((format!("已保存预设 · {}", path.display()), ACCENT)),
            PresetState::Applied {
                name,
                ignored_raw_wb,
            } => {
                let warning = if *ignored_raw_wb {
                    "（非 RAW 照片已忽略白平衡）"
                } else {
                    ""
                };
                Some((format!("已应用预设 · {name}{warning}"), ACCENT))
            }
            PresetState::Failed(error) => Some((error.clone(), ERROR)),
        };
        let export = self.export.status();

        div()
            .flex()
            .flex_col()
            .flex_none()
            .gap_1()
            .px_5()
            .py_2()
            .text_xs()
            .border_t_1()
            .border_color(rgb(LINE))
            .bg(rgb(PANEL))
            .children(self.session.missing_edit().map(|record| {
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .text_color(rgb(ERROR))
                            .child(format!("找不到原片 · {}", record.source.display())),
                    )
                    .child(button(
                        "relocate-source",
                        "重新定位原片…",
                        ButtonStyle::Normal,
                        actions.can_relocate,
                        cx.listener(|this, _, window, cx| this.choose_relocation(window, cx)),
                    ))
                    .child(button(
                        "cancel-relocation",
                        "取消",
                        ButtonStyle::Normal,
                        actions.can_relocate,
                        cx.listener(|this, _, window, cx| this.cancel_relocation(window, cx)),
                    ))
            }))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_4()
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .when(color != ERROR, |d| d.truncate())
                            .text_color(rgb(color))
                            .child(status),
                    )
                    .when(
                        self.session.photo().is_some() || self.session.roll().is_some(),
                        |row| {
                            row.child(div().flex_none().text_color(rgb(MUTED)).child(
                                if self.session.roll().is_some() {
                                    "←→ 切图 · S 标星 · G 底片条 · 空格对比"
                                } else {
                                    "按住空格查看原图"
                                },
                            ))
                        },
                    ),
            )
            .children(edit_save.into_iter().chain(preset).map(|(text, color)| {
                div()
                    .when(color != ERROR, |d| d.truncate())
                    .text_color(rgb(color))
                    .child(text)
            }))
            .children(
                self.session
                    .roll()
                    .and_then(|roll| roll.warning.as_ref())
                    .map(|warning| {
                        div()
                            .text_color(rgb(ERROR))
                            .truncate()
                            .child(warning.clone())
                    }),
            )
            .children(export.map(|export| {
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .child(
                        div()
                            .min_w_0()
                            .flex_1()
                            .when(export.color != ERROR, |d| d.truncate())
                            .text_color(rgb(export.color))
                            .child(export.text),
                    )
                    .when(export.can_cancel, |row| {
                        row.child(button(
                            "cancel-export",
                            "取消导出",
                            ButtonStyle::Normal,
                            true,
                            cx.listener(|this, _, _, cx| this.cancel_export(cx)),
                        ))
                    })
                    .when(export.has_details, |row| {
                        row.child(button(
                            "view-export-report",
                            "查看明细",
                            ButtonStyle::Normal,
                            actions.can_open_job_dialog,
                            cx.listener(|this, _, window, cx| this.open_job_report(window, cx)),
                        ))
                    })
            }))
    }
}

#[derive(Clone, Copy)]
pub(super) enum ButtonStyle {
    Normal,
    Primary,
    Selected,
}

pub(super) fn button(
    id: impl Into<ElementId>,
    label: impl IntoElement,
    style: ButtonStyle,
    enabled: bool,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut gpui::App) + 'static,
) -> Stateful<Div> {
    let (background, border, text, hover, hover_border) = if enabled {
        match style {
            ButtonStyle::Normal => (CONTROL, LINE, SECONDARY, HOVER, 0x4b4f43),
            ButtonStyle::Primary => (ACCENT, ACCENT, 0x202518, ACCENT_HOVER, ACCENT_HOVER),
            ButtonStyle::Selected => (SELECTED, SELECTED_LINE, ACCENT, 0x434e33, SELECTED_LINE),
        }
    } else {
        (PANEL, SUBTLE_LINE, MUTED, PANEL, SUBTLE_LINE)
    };
    let primary = matches!(style, ButtonStyle::Primary);
    div()
        .id(id)
        .flex()
        .items_center()
        .justify_center()
        .h(px(28.))
        .px_3()
        .rounded_md()
        .border_1()
        .border_color(rgb(border))
        .bg(rgb(background))
        .text_color(rgb(text))
        .text_xs()
        .when(primary, |d| d.font_weight(FontWeight::MEDIUM))
        .whitespace_nowrap()
        .child(label)
        .when(enabled, |d| {
            d.cursor_pointer()
                .hover(move |s| s.bg(rgb(hover)).border_color(rgb(hover_border)))
                .on_click(on_click)
        })
}

pub(super) fn stepper_button(
    id: impl Into<ElementId>,
    is_plus: bool,
    diameter: f32,
    enabled: bool,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut gpui::App) + 'static,
) -> Stateful<Div> {
    let bar_len = if diameter >= 24. { 10. } else { 8. };
    let thickness = 1.5;
    let offset = (bar_len - thickness) / 2.;
    let icon_color = if enabled { SECONDARY } else { DISABLED_ICON };
    let icon = div()
        .relative()
        .w(px(bar_len))
        .h(px(bar_len))
        .child(
            div()
                .absolute()
                .left_0()
                .top(px(offset))
                .w(px(bar_len))
                .h(px(thickness))
                .rounded_full()
                .bg(rgb(icon_color)),
        )
        .when(is_plus, |glyph| {
            glyph.child(
                div()
                    .absolute()
                    .top_0()
                    .left(px(offset))
                    .w(px(thickness))
                    .h(px(bar_len))
                    .rounded_full()
                    .bg(rgb(icon_color)),
            )
        });

    div()
        .id(id)
        .flex()
        .flex_none()
        .items_center()
        .justify_center()
        .w(px(diameter))
        .h(px(diameter))
        .rounded_full()
        .border_1()
        .border_color(if enabled {
            rgb(SUBTLE_LINE).into()
        } else {
            transparent_black()
        })
        .bg(if enabled {
            rgb(SURFACE_SUBTLE).into()
        } else {
            transparent_black()
        })
        .child(icon)
        .when(enabled, |d| {
            d.cursor_pointer()
                .hover(|s| s.bg(rgb(HOVER)).border_color(rgb(LINE)))
                .on_click(on_click)
        })
}

pub(super) fn segmented_group() -> Div {
    div()
        .flex()
        .items_center()
        .gap(px(2.))
        .p(px(2.))
        .rounded_lg()
        .bg(rgb(SHELL))
        .border_1()
        .border_color(rgb(SUBTLE_LINE))
}

pub(super) fn segment_button(
    id: impl Into<ElementId>,
    label: impl IntoElement,
    selected: bool,
    enabled: bool,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut gpui::App) + 'static,
) -> Stateful<Div> {
    div()
        .id(id)
        .flex()
        .items_center()
        .justify_center()
        .h(px(24.))
        .px_2()
        .rounded_md()
        .border_1()
        .text_xs()
        .whitespace_nowrap()
        .when(enabled && selected, |d| {
            d.bg(rgb(SELECTED))
                .border_color(rgb(SELECTED_LINE))
                .text_color(rgb(ACCENT))
                .font_weight(FontWeight::MEDIUM)
        })
        .when(enabled && !selected, |d| {
            d.bg(transparent_black())
                .border_color(transparent_black())
                .text_color(rgb(SECONDARY))
        })
        .when(!enabled, |d| {
            d.bg(transparent_black())
                .border_color(transparent_black())
                .text_color(rgb(MUTED))
        })
        .child(label)
        .when(enabled, |d| {
            d.cursor_pointer()
                .when(!selected, |d| {
                    d.hover(|s| s.bg(rgb(CONTROL)).text_color(rgb(TEXT)))
                })
                .on_click(on_click)
        })
}

fn active_material_summary(name: &'static str, tag: &'static str, enabled: bool) -> Div {
    div()
        .flex()
        .items_center()
        .justify_between()
        .gap_2()
        .text_xs()
        .child(
            div()
                .flex_1()
                .min_w_0()
                .truncate()
                .text_color(rgb(if enabled { TEXT } else { MUTED }))
                .child(format!("当前 · {name}")),
        )
        .child(div().flex_none().text_color(rgb(MUTED)).child(tag))
}

fn category_tab(
    id: &'static str,
    label: &'static str,
    count: usize,
    selected: bool,
    enabled: bool,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut gpui::App) + 'static,
) -> Stateful<Div> {
    let count_color = if enabled && selected {
        SECONDARY
    } else {
        MUTED
    };
    segment_button(
        id,
        div()
            .flex()
            .items_center()
            .justify_center()
            .gap_1()
            .min_w_0()
            .child(div().truncate().child(label))
            .child(
                div()
                    .flex_none()
                    .text_color(rgb(count_color))
                    .child(count.to_string()),
            ),
        selected,
        enabled,
        on_click,
    )
    .flex_1()
    .min_w_0()
    .px_1()
}

fn material_option_list(
    id: &'static str,
    scroll: &ScrollHandle,
    rows: Vec<Stateful<Div>>,
    scroll_threshold: usize,
    max_height: f32,
) -> Div {
    let scrollable = rows.len() > scroll_threshold;
    let list = div().flex().flex_col().gap(px(2.)).children(rows);
    if scrollable {
        div()
            .rounded_lg()
            .border_1()
            .border_color(rgb(SUBTLE_LINE))
            .bg(rgb(SHELL))
            .p_1()
            .child(
                div()
                    .id(id)
                    .max_h(px(max_height))
                    .overflow_y_scroll()
                    .track_scroll(scroll)
                    // Keep wheel events over the list from scrolling the inspector.
                    .occlude()
                    .child(list),
            )
    } else {
        div()
            .rounded_lg()
            .border_1()
            .border_color(rgb(SUBTLE_LINE))
            .bg(rgb(SHELL))
            .p_1()
            .child(list)
    }
}

fn option_row(
    id: impl Into<ElementId>,
    label: &'static str,
    tag: &'static str,
    selected: bool,
    enabled: bool,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut gpui::App) + 'static,
) -> Stateful<Div> {
    let tag_color = if enabled && selected {
        SECONDARY
    } else {
        MUTED
    };
    div()
        .id(id)
        .flex()
        .flex_none()
        .items_center()
        .justify_between()
        .gap_2()
        .w_full()
        .h(px(28.))
        .px_2()
        .rounded_md()
        .border_1()
        .text_xs()
        .when(enabled && selected, |d| {
            d.bg(rgb(SELECTED))
                .border_color(rgb(SELECTED_LINE))
                .text_color(rgb(ACCENT))
                .font_weight(FontWeight::MEDIUM)
        })
        .when(enabled && !selected, |d| {
            d.bg(transparent_black())
                .border_color(transparent_black())
                .text_color(rgb(SECONDARY))
        })
        .when(!enabled, |d| {
            d.bg(transparent_black())
                .border_color(transparent_black())
                .text_color(rgb(MUTED))
        })
        .child(div().min_w_0().truncate().child(label))
        .child(div().flex_none().text_color(rgb(tag_color)).child(tag))
        .when(enabled, |d| {
            d.cursor_pointer()
                .when(!selected, |d| {
                    d.hover(|s| s.bg(rgb(CONTROL)).text_color(rgb(TEXT)))
                })
                .on_click(on_click)
        })
}

pub(super) fn toggle_row(
    id: impl Into<ElementId>,
    label: &'static str,
    selected: bool,
    enabled: bool,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut gpui::App) + 'static,
) -> Div {
    let (track_bg, track_border, thumb_bg) = if enabled {
        if selected {
            (ACCENT, ACCENT, 0x1c1f16)
        } else {
            (SHELL, LINE, SECONDARY)
        }
    } else {
        (SHELL, SUBTLE_LINE, DISABLED_ICON)
    };
    let switch = div()
        .id(id)
        .flex()
        .flex_none()
        .items_center()
        .when(selected, |d| d.justify_end())
        .when(!selected, |d| d.justify_start())
        .w(px(34.))
        .h(px(18.))
        .p(px(2.))
        .rounded_full()
        .border_1()
        .border_color(rgb(track_border))
        .bg(rgb(track_bg))
        .child(div().w(px(12.)).h(px(12.)).rounded_full().bg(rgb(thumb_bg)))
        .when(enabled, |d| {
            d.cursor_pointer()
                .hover(move |s| {
                    if selected {
                        s.bg(rgb(ACCENT_HOVER)).border_color(rgb(ACCENT_HOVER))
                    } else {
                        s.bg(rgb(CONTROL)).border_color(rgb(MUTED))
                    }
                })
                .on_click(on_click)
        });
    div()
        .flex()
        .items_center()
        .justify_between()
        .mt_1()
        .py(px(2.))
        .gap_2()
        .child(
            div()
                .text_xs()
                .text_color(rgb(if enabled {
                    if selected { TEXT } else { SECONDARY }
                } else {
                    MUTED
                }))
                .child(label),
        )
        .child(switch)
}

pub(super) fn inspector_note(text: impl IntoElement) -> Div {
    div().text_xs().text_color(rgb(MUTED)).child(text)
}

fn group(title: &'static str) -> Div {
    div()
        .flex()
        .flex_col()
        .gap_1()
        .child(div().mb_1().font_weight(FontWeight::SEMIBOLD).child(title))
}

fn collapsible_group(
    id: impl Into<ElementId>,
    title: &'static str,
    expanded: bool,
    collapsed_summary: String,
    on_toggle: impl Fn(&ClickEvent, &mut Window, &mut gpui::App) + 'static,
) -> Div {
    let chevron = if expanded { "▾" } else { "▸" };
    div().flex().flex_col().gap_1().child(
        div()
            .id(id)
            .flex()
            .items_center()
            .justify_between()
            .gap_2()
            .px_1()
            .py_1()
            .mx(px(-4.))
            .rounded_md()
            .cursor_pointer()
            .hover(|s| s.bg(rgb(HOVER)))
            .on_click(on_toggle)
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_1()
                    .flex_none()
                    .font_weight(FontWeight::SEMIBOLD)
                    .child(div().w(px(12.)).text_color(rgb(MUTED)).child(chevron))
                    .child(title),
            )
            .when(!expanded, |header| {
                header.child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .truncate()
                        .text_right()
                        .text_xs()
                        .text_color(rgb(MUTED))
                        .child(collapsed_summary),
                )
            }),
    )
}

fn rule() -> Div {
    div().my_3().h(px(1.)).bg(rgb(SUBTLE_LINE))
}

const UI_METERING_METHODS: [MeteringMethod; 3] = [
    MeteringMethod::CenterWeighted,
    MeteringMethod::HighlightWeighted,
    MeteringMethod::Average,
];

pub(super) const EXPORT_FORMAT_ROWS: [[ExportFormat; 2]; 2] = [
    [ExportFormat::Tiff16, ExportFormat::Tiff32F],
    [ExportFormat::Exr, ExportFormat::Jpeg],
];

pub(super) const OUTPUT_COLOR_SPACE_ROWS: [&[OutputColorSpace]; 2] = [
    &[
        OutputColorSpace::Srgb,
        OutputColorSpace::DisplayP3,
        OutputColorSpace::AdobeRgb,
    ],
    &[OutputColorSpace::Rec2020, OutputColorSpace::ProPhotoRgb],
];

pub(super) fn export_spec_summary(format: ExportFormat, color_space: OutputColorSpace) -> String {
    match format {
        ExportFormat::Tiff16 => {
            format!("16 位整数 · 编码曲线 · 内嵌 {} ICC", color_space.label())
        }
        ExportFormat::Tiff32F => {
            format!("32 位浮点 · 线性光 · 内嵌 {} 线性 ICC", color_space.label())
        }
        ExportFormat::Exr => {
            format!("32 位浮点 · 线性光 · 写入 {} 原色色度", color_space.label())
        }
        ExportFormat::Jpeg => {
            format!("8 位整数 · 编码曲线 · 内嵌 {} ICC", color_space.label())
        }
    }
}

fn format_metered_ev(ev: Option<f64>) -> String {
    match ev {
        Some(ev) if ev.is_finite() => {
            let display = if ev.abs() < 0.005 { 0.0 } else { ev };
            format!("{display:+.2} EV")
        }
        Some(_) => "+0.00 EV".into(),
        None => "—".into(),
    }
}

fn is_metered_ev_muted(metered_ev: Option<f64>, auto_exposure_enabled: bool) -> bool {
    metered_ev.is_none() || !auto_exposure_enabled
}

pub(super) fn is_icc_profile_path(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("icc") || ext.eq_ignore_ascii_case("icm"))
}

fn display_profile_status(profile: Option<&DisplayProfile>, loading: bool) -> String {
    if loading {
        "正在加载显示器 ICC…".into()
    } else if let Some(profile) = profile {
        profile.name().to_owned()
    } else {
        "默认 sRGB".into()
    }
}

fn crop_tab_label(has_crop: bool, rotation: Rotation) -> &'static str {
    if has_crop || rotation != Rotation::None {
        "裁切 •"
    } else {
        "裁切"
    }
}

fn crop_composition_summary(draft: CropRect, rotation: Rotation) -> String {
    if rotation == Rotation::None {
        format!("{} × {} 像素", draft.width, draft.height)
    } else {
        format!(
            "{} × {} 像素 · 旋转 {}°",
            draft.width,
            draft.height,
            rotation.degrees()
        )
    }
}

const APP_ICON_ICO: &[u8] = include_bytes!("../../assets/spektrafilm.ico");

fn ico_png_frame(ico: &[u8]) -> Option<&[u8]> {
    const PNG_SIG: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
    if ico.len() < 6 || u16::from_le_bytes([ico[2], ico[3]]) != 1 {
        return None;
    }
    let count = usize::from(u16::from_le_bytes([ico[4], ico[5]]));
    if 6 + count * 16 > ico.len() {
        return None;
    }
    (0..count)
        .filter_map(|idx| {
            let entry = &ico[6 + idx * 16..6 + (idx + 1) * 16];
            let size = u32::from_le_bytes(entry[8..12].try_into().ok()?) as usize;
            let offset = u32::from_le_bytes(entry[12..16].try_into().ok()?) as usize;
            let slice = ico.get(offset..offset.checked_add(size)?)?;
            slice.starts_with(PNG_SIG).then_some(slice)
        })
        .max_by_key(|slice| slice.len())
}

fn app_logo() -> Arc<RenderImage> {
    static LOGO: LazyLock<Arc<RenderImage>> = LazyLock::new(|| {
        let png = ico_png_frame(APP_ICON_ICO).expect("spektrafilm.ico contains 256px PNG frame");
        let rgba = image::load_from_memory_with_format(png, image::ImageFormat::Png)
            .expect("valid embedded app logo PNG")
            .into_rgba8();
        super::render_image(rgba, None)
    });
    LOGO.clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crop_tab_label_marks_active_crop_or_rotation() {
        assert_eq!(crop_tab_label(false, Rotation::None), "裁切");
        assert_eq!(crop_tab_label(true, Rotation::None), "裁切 •");
        assert_eq!(crop_tab_label(false, Rotation::Cw90), "裁切 •");
        assert_eq!(crop_tab_label(true, Rotation::R180), "裁切 •");
        assert_eq!(crop_tab_label(false, Rotation::Cw270), "裁切 •");
    }

    #[test]
    fn crop_composition_summary_formats_dimensions_and_optional_rotation() {
        let draft = CropRect {
            x: 10,
            y: 20,
            width: 3000,
            height: 2000,
        };
        assert_eq!(
            crop_composition_summary(draft, Rotation::None),
            "3000 × 2000 像素"
        );
        assert_eq!(
            crop_composition_summary(draft, Rotation::Cw90),
            "3000 × 2000 像素 · 旋转 90°"
        );
        assert_eq!(
            crop_composition_summary(draft, Rotation::R180),
            "3000 × 2000 像素 · 旋转 180°"
        );
        assert_eq!(
            crop_composition_summary(draft, Rotation::Cw270),
            "3000 × 2000 像素 · 旋转 270°"
        );
    }

    #[test]
    fn format_metered_ev_handles_none_zero_signed_and_non_finite_values() {
        assert_eq!(format_metered_ev(None), "—");
        assert_eq!(format_metered_ev(Some(0.0)), "+0.00 EV");
        assert_eq!(format_metered_ev(Some(-0.0)), "+0.00 EV");
        assert_eq!(format_metered_ev(Some(-0.004)), "+0.00 EV");
        assert_eq!(format_metered_ev(Some(0.84)), "+0.84 EV");
        assert_eq!(format_metered_ev(Some(-1.23)), "-1.23 EV");
        assert_eq!(format_metered_ev(Some(12.5)), "+12.50 EV");
        assert_eq!(format_metered_ev(Some(-12.5)), "-12.50 EV");
        assert_eq!(format_metered_ev(Some(f64::NAN)), "+0.00 EV");
        assert_eq!(format_metered_ev(Some(f64::INFINITY)), "+0.00 EV");
    }

    #[test]
    fn metered_ev_readout_is_muted_when_missing_or_auto_exposure_is_off() {
        assert!(is_metered_ev_muted(None, false));
        assert!(is_metered_ev_muted(None, true));
        assert!(is_metered_ev_muted(Some(0.0), false));
        assert!(is_metered_ev_muted(Some(2.35), false));
        assert!(!is_metered_ev_muted(Some(0.0), true));
        assert!(!is_metered_ev_muted(Some(2.35), true));
        assert!(!is_metered_ev_muted(Some(-1.23), true));
    }

    #[test]
    fn ui_metering_methods_expose_the_three_streamlined_modes() {
        assert_eq!(
            UI_METERING_METHODS,
            [
                MeteringMethod::CenterWeighted,
                MeteringMethod::HighlightWeighted,
                MeteringMethod::Average,
            ]
        );
        let unique_ids: std::collections::HashSet<&str> = UI_METERING_METHODS
            .iter()
            .map(|method| {
                assert!(!method.id().is_empty());
                assert!(!method.label().is_empty());
                method.id()
            })
            .collect();
        assert_eq!(unique_ids.len(), UI_METERING_METHODS.len());
    }

    #[test]
    fn export_format_rows_cover_all_formats_exactly_once() {
        let flattened: Vec<ExportFormat> = EXPORT_FORMAT_ROWS
            .iter()
            .flat_map(|row| row.iter().copied())
            .collect();
        assert_eq!(EXPORT_FORMAT_ROWS.map(|row| row.len()), [2, 2]);
        assert_eq!(flattened.len(), ExportFormat::ALL.len());

        let unique: std::collections::HashSet<ExportFormat> = flattened.iter().copied().collect();
        assert_eq!(unique.len(), ExportFormat::ALL.len());
        for format in ExportFormat::ALL {
            assert!(unique.contains(&format), "missing {format:?}");
        }

        let unique_ids: std::collections::HashSet<&str> = flattened
            .iter()
            .map(|format| {
                assert!(!format.id().is_empty());
                assert!(!format.label().is_empty());
                format.id()
            })
            .collect();
        assert_eq!(unique_ids.len(), ExportFormat::ALL.len());
    }

    #[test]
    fn output_color_space_rows_cover_all_color_spaces_exactly_once() {
        assert_eq!(
            OUTPUT_COLOR_SPACE_ROWS.map(<[OutputColorSpace]>::len),
            [3, 2]
        );
        let flattened: Vec<OutputColorSpace> = OUTPUT_COLOR_SPACE_ROWS
            .iter()
            .flat_map(|row| row.iter().copied())
            .collect();
        assert_eq!(flattened.len(), OutputColorSpace::ALL.len());

        let unique: std::collections::HashSet<OutputColorSpace> =
            flattened.iter().copied().collect();
        assert_eq!(unique.len(), OutputColorSpace::ALL.len());
        for color_space in OutputColorSpace::ALL {
            assert!(unique.contains(&color_space), "missing {color_space:?}");
        }

        let unique_ids: std::collections::HashSet<&str> = flattened
            .iter()
            .map(|color_space| {
                assert!(!color_space.id().is_empty());
                assert!(!color_space.label().is_empty());
                color_space.id()
            })
            .collect();
        assert_eq!(unique_ids.len(), OutputColorSpace::ALL.len());
    }

    #[test]
    fn export_spec_summary_describes_bit_depth_linearity_and_color_metadata() {
        assert_eq!(
            export_spec_summary(ExportFormat::Tiff16, OutputColorSpace::Srgb),
            "16 位整数 · 编码曲线 · 内嵌 sRGB ICC"
        );
        assert_eq!(
            export_spec_summary(ExportFormat::Tiff32F, OutputColorSpace::DisplayP3),
            "32 位浮点 · 线性光 · 内嵌 Display P3 线性 ICC"
        );
        assert_eq!(
            export_spec_summary(ExportFormat::Exr, OutputColorSpace::Rec2020),
            "32 位浮点 · 线性光 · 写入 Rec.2020 原色色度"
        );
        assert_eq!(
            export_spec_summary(ExportFormat::Jpeg, OutputColorSpace::AdobeRgb),
            "8 位整数 · 编码曲线 · 内嵌 Adobe RGB ICC"
        );
        assert_eq!(
            export_spec_summary(ExportFormat::Tiff32F, OutputColorSpace::ProPhotoRgb),
            "32 位浮点 · 线性光 · 内嵌 ProPhoto RGB 线性 ICC"
        );

        for format in ExportFormat::ALL {
            for color_space in OutputColorSpace::ALL {
                let summary = export_spec_summary(format, color_space);
                assert!(summary.contains(color_space.label()), "{summary}");
                if format.is_linear() {
                    assert!(summary.contains("32 位浮点"), "{summary}");
                    assert!(summary.contains("线性光"), "{summary}");
                } else {
                    assert!(summary.contains("编码曲线"), "{summary}");
                }
                match format {
                    ExportFormat::Tiff16 => {
                        assert!(summary.contains("16 位整数"), "{summary}");
                        assert!(summary.ends_with("ICC"), "{summary}");
                    }
                    ExportFormat::Tiff32F => {
                        assert!(summary.ends_with("线性 ICC"), "{summary}");
                    }
                    ExportFormat::Exr => {
                        assert!(summary.ends_with("原色色度"), "{summary}");
                    }
                    ExportFormat::Jpeg => {
                        assert!(summary.contains("8 位整数"), "{summary}");
                        assert!(summary.ends_with("ICC"), "{summary}");
                    }
                }
            }
        }
    }

    #[test]
    fn icc_profile_path_accepts_icc_and_icm_case_insensitively() {
        assert!(is_icc_profile_path(Path::new("display.icc")));
        assert!(is_icc_profile_path(Path::new("display.icm")));
        assert!(is_icc_profile_path(Path::new("STUDIO.ICC")));
        assert!(is_icc_profile_path(Path::new("Monitor.ICM")));
        assert!(is_icc_profile_path(Path::new("/profiles/sRGB.Icc")));
        assert!(!is_icc_profile_path(Path::new("photo.tiff")));
        assert!(!is_icc_profile_path(Path::new("edit.spektrafilm.json")));
        assert!(!is_icc_profile_path(Path::new("profile_without_extension")));
        assert!(!is_icc_profile_path(Path::new(".icc")));
    }

    #[test]
    fn display_profile_status_formats_loading_default_and_loaded_profile() {
        assert_eq!(display_profile_status(None, false), "默认 sRGB");
        assert_eq!(display_profile_status(None, true), "正在加载显示器 ICC…");

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("Studio P3.icc");
        let mut icc = moxcms::ColorProfile::new_display_p3();
        icc.description = Some(moxcms::ProfileText::PlainString("Studio P3".into()));
        std::fs::write(&path, icc.encode().unwrap()).unwrap();
        let profile = DisplayProfile::load(&path).unwrap();

        assert_eq!(
            display_profile_status(Some(&profile), true),
            "正在加载显示器 ICC…"
        );
        assert_eq!(
            display_profile_status(Some(&profile), false),
            profile.name()
        );
        assert_eq!(display_profile_status(Some(&profile), false), "Studio P3");
    }

    #[test]
    fn embedded_app_icon_contains_all_multi_dpi_sizes_and_renders_256px_logo() {
        assert_eq!(&APP_ICON_ICO[0..4], &[0, 0, 1, 0]);
        let count = usize::from(u16::from_le_bytes([APP_ICON_ICO[4], APP_ICON_ICO[5]]));
        let sizes: Vec<u16> = (0..count)
            .map(|idx| {
                let entry = &APP_ICON_ICO[6 + idx * 16..6 + (idx + 1) * 16];
                let w = if entry[0] == 0 {
                    256
                } else {
                    u16::from(entry[0])
                };
                let h = if entry[1] == 0 {
                    256
                } else {
                    u16::from(entry[1])
                };
                assert_eq!(w, h);
                w
            })
            .collect();
        assert_eq!(sizes, vec![16, 24, 32, 48, 64, 128, 256]);

        let logo = app_logo();
        assert_eq!(
            logo.size(0),
            gpui::size(gpui::DevicePixels(256), gpui::DevicePixels(256))
        );
    }

    #[test]
    fn preview_label_maps_semantic_states_to_localized_copy() {
        let tiles = std::collections::HashMap::new();
        let make = |mode, base, original, processed, detail| PreviewPresentation::<u64> {
            mode,
            base,
            tiles: &tiles,
            original,
            processed,
            detail,
        };
        let idle = DetailProgress {
            status: DetailStatus::NotNeeded,
            ready: 0,
            total: 0,
            stride: None,
        };

        assert_eq!(
            preview_label(&make(
                ViewMode::Processed,
                Some((BaseKind::ProcessedFallback, &1)),
                OverviewStatus::Ready,
                OverviewStatus::Running,
                DetailProgress { ..idle },
            ))
            .as_deref(),
            Some("正在更新成片 · 显示上一版成片"),
        );
        assert_eq!(
            preview_label(&make(
                ViewMode::Processed,
                Some((BaseKind::DefaultOriginal, &1)),
                OverviewStatus::Ready,
                OverviewStatus::Failed(&Failure::Render),
                DetailProgress { ..idle },
            ))
            .as_deref(),
            Some("成片预览失败 · 当前显示原图"),
        );
        assert_eq!(
            preview_label(&make(
                ViewMode::Processed,
                Some((BaseKind::ProcessedCurrent, &1)),
                OverviewStatus::Ready,
                OverviewStatus::Ready,
                DetailProgress {
                    status: DetailStatus::Rendering,
                    ready: 2,
                    total: 6,
                    stride: Some(2),
                },
            ))
            .as_deref(),
            Some("正在渲染 1∶2 细节 · 2/6"),
        );
        assert_eq!(
            preview_label(&make(
                ViewMode::Processed,
                Some((BaseKind::ProcessedCurrent, &1)),
                OverviewStatus::Ready,
                OverviewStatus::Ready,
                DetailProgress {
                    status: DetailStatus::PausedForExport,
                    ready: 1,
                    total: 4,
                    stride: Some(1),
                },
            ))
            .as_deref(),
            Some("导出期间暂停细节预览"),
        );
        let engine_err = Failure::Engine("invalid".into());
        assert_eq!(
            preview_label(&make(
                ViewMode::Original,
                None,
                OverviewStatus::Failed(&engine_err),
                OverviewStatus::Ready,
                DetailProgress { ..idle },
            ))
            .as_deref(),
            Some("原图预览失败：invalid"),
        );
    }
}
