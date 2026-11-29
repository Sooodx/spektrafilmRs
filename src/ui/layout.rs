mod materials;
mod slider;
mod spatial;

pub(super) use materials::{FilmCategory, PaperCategory, sync_film_category, sync_paper_category};
pub(super) use spatial::{next_effect_seed, spatial_controls_disabled_transition};

use super::{
    Darkroom, EditSaveState, ExportFormat, ExportState, PresetState, ViewMode,
    crop::{CropAspect, CropEditor},
    file_name,
    load::LoadInput,
    white_balance_label,
};
use crate::{
    edit::EditInput,
    engine::{FILM_INFOS, FilmInfo, FilmKind, OutputPath, PAPER_INFOS},
    photo::{InputEncoding, RawWhiteBalance},
};
use gpui::{
    ClickEvent, Context, Div, ElementId, ExternalPaths, FontWeight, IntoElement, KeyDownEvent,
    KeyUpEvent, MouseButton, MouseDownEvent, Render, ScrollHandle, Stateful, Window, div,
    prelude::*, px, rgb,
};
use materials::{film_indices, paper_indices};
use slider::Adjustment;
use spatial::{
    FilmFormatPreset, custom_film_format_label, film_halation_prior_note, format_effect_seed,
    show_effect_seed_row, spatial_status_summary,
};

const FILM_LIST_SCROLL_THRESHOLD: usize = 6;
const FILM_LIST_MAX_HEIGHT: f32 = 216.;
const PAPER_LIST_SCROLL_THRESHOLD: usize = 6;
const PAPER_LIST_MAX_HEIGHT: f32 = 196.;

const SHELL: u32 = 0x1c1d1a;
const PANEL: u32 = 0x242620;
const CANVAS: u32 = 0x131411;
const LINE: u32 = 0x3b3e34;
const CONTROL: u32 = 0x2d3027;
const HOVER: u32 = 0x3a3e32;
const TEXT: u32 = 0xf0f0e7;
const SECONDARY: u32 = 0xb4b7a8;
const MUTED: u32 = 0x929688;
pub(super) const ACCENT: u32 = 0xdbeda4;
const ACCENT_HOVER: u32 = 0xe6f5be;
const SELECTED: u32 = 0x38412a;
const SELECTED_LINE: u32 = 0x64754a;
const ERROR: u32 = 0xffac99;

impl Render for Darkroom {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .id("darkroom")
            .track_focus(&self.focus)
            .flex()
            .flex_col()
            .size_full()
            .bg(rgb(SHELL))
            .text_color(rgb(TEXT))
            .text_sm()
            .on_key_down(cx.listener(Self::key_down))
            .on_key_up(cx.listener(Self::key_up))
            .on_drop(cx.listener(|this, paths: &ExternalPaths, window, cx| {
                if let [path] = paths.paths() {
                    this.load(path.clone(), window, cx);
                } else if !paths.paths().is_empty() {
                    this.load_error = Some("一次只能打开一个文件".into());
                    cx.notify();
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
            .child(self.status_bar(cx))
    }
}

impl Darkroom {
    fn key_down(&mut self, event: &KeyDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        let key = event.keystroke.key.as_str();
        let modifiers = &event.keystroke.modifiers;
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
            self.commit_edit_gesture(cx);
        }
        if key == "tab" && !modifiers.control && !modifiers.alt && !modifiers.platform {
            if modifiers.shift {
                window.focus_prev();
            } else {
                window.focus_next();
            }
            cx.stop_propagation();
        } else if key == "space" && !modifiers.modified() && self.photo.is_some() {
            self.set_compare_held(true, cx);
            cx.stop_propagation();
        } else if !event.is_held && modifiers.secondary() && !modifiers.alt {
            match (key, modifiers.shift) {
                (key, false) if key.eq_ignore_ascii_case("z") => self.undo(window, cx),
                (key, true) if key.eq_ignore_ascii_case("z") => self.redo(window, cx),
                (key, false) if key.eq_ignore_ascii_case("y") => self.redo(window, cx),
                ("o", false) => self.choose_photo(window, cx),
                ("s", false) => self.choose_export(window, cx),
                _ => return,
            }
            cx.stop_propagation();
        }
    }

    fn key_up(&mut self, event: &KeyUpEvent, _: &mut Window, cx: &mut Context<Self>) {
        if event.keystroke.key == "space" {
            self.set_compare_held(false, cx);
        }
    }

    fn toolbar(&self, cx: &Context<Self>) -> Div {
        div()
            .flex()
            .items_center()
            .justify_between()
            .flex_none()
            .h(px(58.))
            .px_5()
            .bg(rgb(PANEL))
            .border_b_1()
            .border_color(rgb(LINE))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_5()
                    .child(
                        div()
                            .text_size(px(19.))
                            .font_weight(FontWeight::SEMIBOLD)
                            .child("spektrafilm"),
                    )
                    .child(div().w(px(1.)).h_5().bg(rgb(LINE)))
                    .child(button(
                        "open-photo",
                        "打开…",
                        ButtonStyle::Normal,
                        !self.dialog_open,
                        cx.listener(|this, _, window, cx| this.choose_photo(window, cx)),
                    ))
                    .child(div().w(px(1.)).h_5().bg(rgb(LINE)))
                    .child(
                        div()
                            .flex()
                            .gap_2()
                            .child(button(
                                "undo-edit",
                                "撤销",
                                ButtonStyle::Normal,
                                self.can_undo(),
                                cx.listener(|this, _, window, cx| this.undo(window, cx)),
                            ))
                            .child(button(
                                "redo-edit",
                                "重做",
                                ButtonStyle::Normal,
                                self.can_redo(),
                                cx.listener(|this, _, window, cx| this.redo(window, cx)),
                            )),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(button(
                        "save-edit",
                        "保存编辑记录…",
                        ButtonStyle::Normal,
                        self.can_save_edit(),
                        cx.listener(|this, _, window, cx| this.choose_save_edit(window, cx)),
                    ))
                    .child(button(
                        "export-photo",
                        if matches!(self.export, ExportState::Running { .. }) {
                            "正在导出…"
                        } else {
                            "导出成片…"
                        },
                        ButtonStyle::Primary,
                        self.can_export(),
                        cx.listener(|this, _, window, cx| this.choose_export(window, cx)),
                    )),
            )
    }

    fn workspace(&self, cx: &Context<Self>) -> Div {
        let (title, detail) = match &self.photo {
            Some(loaded) => {
                let [width, height] = [loaded.photo.width(), loaded.photo.height()];
                let dimensions = self.crop.map_or_else(
                    || format!("{width} × {height} 像素"),
                    |rect| {
                        format!(
                            "{} × {} 像素（原图 {width} × {height}）",
                            rect.width, rect.height
                        )
                    },
                );
                (
                    file_name(&loaded.path),
                    format!(
                        "{dimensions} · {} 位/通道 · {}",
                        loaded.photo.bits_per_channel,
                        loaded.photo.input_color.label(),
                    ),
                )
            }
            None => ("照片预览".into(), "适应窗口".into()),
        };
        let has_photo = self.photo.is_some();
        let editing_crop = self.crop_editor.is_some();
        let can_zoom = has_photo && !editing_crop;
        let visible_mode = self.visible_mode();
        let compare = [
            ("show-original", "原图", ViewMode::Original),
            ("show-processed", "成片", ViewMode::Processed),
        ]
        .map(|(id, label, mode)| {
            button(
                id,
                label,
                if mode == visible_mode {
                    ButtonStyle::Selected
                } else {
                    ButtonStyle::Normal
                },
                has_photo,
                cx.listener(move |this, _, _, cx| {
                    this.view_mode = mode;
                    cx.notify();
                }),
            )
        });
        let zoom = [
            button(
                "fit-canvas",
                "适应",
                if self.canvas_is_fit() {
                    ButtonStyle::Selected
                } else {
                    ButtonStyle::Normal
                },
                can_zoom,
                cx.listener(|this, _, window, cx| this.fit_canvas(window, cx)),
            ),
            button(
                "native-canvas",
                "1∶1",
                if self.canvas_is_native() {
                    ButtonStyle::Selected
                } else {
                    ButtonStyle::Normal
                },
                can_zoom,
                cx.listener(|this, _, window, cx| this.native_canvas(window, cx)),
            ),
            button(
                "zoom-out",
                "−",
                ButtonStyle::Normal,
                can_zoom,
                cx.listener(|this, _, window, cx| this.zoom_canvas(1.0 / 1.25, None, window, cx)),
            )
            .w(px(26.))
            .px_0(),
            button(
                "zoom-in",
                "+",
                ButtonStyle::Normal,
                can_zoom,
                cx.listener(|this, _, window, cx| this.zoom_canvas(1.25, None, window, cx)),
            )
            .w(px(26.))
            .px_0(),
        ];
        let header = div()
            .flex()
            .flex_none()
            .flex_wrap()
            .items_center()
            .justify_between()
            .gap_x_4()
            .gap_y_2()
            .min_h(px(62.))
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
                            .truncate()
                            .font_weight(FontWeight::SEMIBOLD)
                            .child(title),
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
                    .gap_1()
                    .children(zoom)
                    .child(div().mx_1().w(px(1.)).h_5().bg(rgb(LINE)))
                    .children(compare)
                    .child(div().mx_1().w(px(1.)).h_5().bg(rgb(LINE)))
                    .child(button(
                        "toggle-crop",
                        "裁切",
                        if editing_crop || self.crop.is_some() {
                            ButtonStyle::Selected
                        } else {
                            ButtonStyle::Normal
                        },
                        self.can_edit_crop(),
                        cx.listener(|this, _, window, cx| {
                            if this.crop_editor.is_some() {
                                this.cancel_crop_mode(window, cx);
                            } else {
                                this.enter_crop_mode(window, cx);
                            }
                        }),
                    ))
                    .when(self.crop.is_some() && !editing_crop, |row| {
                        row.child(
                            button(
                                "reset-crop",
                                "重置裁切",
                                ButtonStyle::Normal,
                                self.can_edit_crop(),
                                cx.listener(|this, _, window, cx| this.reset_crop(window, cx)),
                            )
                            .px_2(),
                        )
                    }),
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
            let preview_label = if self.active_crop().is_some() && self.cropped_original.is_none() {
                Some("正在生成裁切预览")
            } else {
                match (
                    visible_mode,
                    self.processed.is_some(),
                    self.preview_error.is_some(),
                    self.preview_pending || self.preview_running,
                ) {
                    (ViewMode::Processed, false, true, _) => Some("成片不可用 · 当前显示原图"),
                    (ViewMode::Processed, false, false, _) => Some("正在生成成片 · 当前显示原图"),
                    (ViewMode::Processed, true, true, _) => Some("更新失败 · 显示上一版成片"),
                    (ViewMode::Processed, true, false, true) => Some("正在更新成片"),
                    _ => None,
                }
            };
            let preview_label = preview_label.or_else(|| {
                (self.loads.pending().is_none() && self.canvas_detail_pending(visible_mode))
                    .then_some("正在生成细节预览")
            });
            if let Some(label) = preview_label {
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
            let loading = self.loads.pending().is_some();
            canvas = canvas.child(
                div()
                    .flex()
                    .flex_col()
                    .items_center()
                    .gap_2()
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
                        "支持 TIFF、JPEG、PNG、DNG、CR2、RW2 和 .spektrafilm.json"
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
                    .children(
                        self.crop_editor
                            .as_ref()
                            .map(|editor| self.crop_bar(editor, cx)),
                    )
                    .child(canvas),
            )
    }

    fn crop_bar(&self, editor: &CropEditor, cx: &Context<Self>) -> Div {
        let enabled = self.can_edit_crop();
        let aspect_buttons = [
            ("crop-free", "自由", CropAspect::Free),
            ("crop-original", "原比例", CropAspect::Original),
            ("crop-3-2", "3∶2", CropAspect::Ratio(3, 2)),
            ("crop-4-3", "4∶3", CropAspect::Ratio(4, 3)),
            ("crop-1-1", "1∶1", CropAspect::Ratio(1, 1)),
            ("crop-16-9", "16∶9", CropAspect::Ratio(16, 9)),
        ]
        .map(|(id, label, aspect)| {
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
                    if let (Some(loaded), Some(editor)) = (&this.photo, &mut this.crop_editor) {
                        editor.select_aspect(aspect, [loaded.photo.width(), loaded.photo.height()]);
                        cx.notify();
                    }
                }),
            )
            .px_2()
        });
        let can_swap = self
            .photo
            .as_ref()
            .is_some_and(|loaded| editor.can_swap([loaded.photo.width(), loaded.photo.height()]));
        div()
            .flex()
            .flex_none()
            .flex_wrap()
            .items_center()
            .justify_between()
            .gap_2()
            .px_4()
            .py_2()
            .border_b_1()
            .border_color(rgb(LINE))
            .bg(rgb(PANEL))
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap_1()
                    .children(aspect_buttons)
                    .child(
                        button(
                            "crop-flip",
                            "横竖翻转",
                            ButtonStyle::Normal,
                            enabled && can_swap,
                            cx.listener(|this, _, _, cx| {
                                if let (Some(loaded), Some(editor)) =
                                    (&this.photo, &mut this.crop_editor)
                                {
                                    editor.swap_orientation([
                                        loaded.photo.width(),
                                        loaded.photo.height(),
                                    ]);
                                    cx.notify();
                                }
                            }),
                        )
                        .px_2(),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .gap_1()
                    .child(
                        div()
                            .w(px(136.))
                            .text_xs()
                            .text_color(rgb(SECONDARY))
                            .child(format!(
                                "{} × {} 像素",
                                editor.draft.width, editor.draft.height
                            )),
                    )
                    .child(button(
                        "crop-reset",
                        "重置裁切",
                        ButtonStyle::Normal,
                        enabled,
                        cx.listener(|this, _, window, cx| this.reset_crop(window, cx)),
                    ))
                    .child(button(
                        "crop-cancel",
                        "取消",
                        ButtonStyle::Normal,
                        !self.dialog_open,
                        cx.listener(|this, _, window, cx| this.cancel_crop_mode(window, cx)),
                    ))
                    .child(button(
                        "crop-apply",
                        "应用裁切",
                        ButtonStyle::Primary,
                        enabled,
                        cx.listener(|this, _, window, cx| this.apply_crop_mode(window, cx)),
                    )),
            )
    }

    fn inspector(&self, window: &mut Window, cx: &mut Context<Self>) -> Div {
        let scroll = window
            .use_state(cx, |_, _| ScrollHandle::new())
            .read(cx)
            .clone();
        let printing = self.settings.output_path == OutputPath::Print;
        let camera = self.adjustment(Adjustment::Camera, true, &scroll, window, cx);
        let [print, yellow, magenta] = [Adjustment::Print, Adjustment::Yellow, Adjustment::Magenta]
            .map(|adjustment| self.adjustment(adjustment, printing, &scroll, window, cx));
        let paths = [
            ("output-print", "相纸印相", OutputPath::Print),
            ("output-direct-scan", "胶片直扫", OutputPath::DirectScan),
        ]
        .map(|(id, label, path)| {
            button(
                id,
                label,
                if self.settings.output_path == path {
                    ButtonStyle::Selected
                } else {
                    ButtonStyle::Normal
                },
                true,
                cx.listener(move |this, _, window, cx| this.select_output_path(path, window, cx)),
            )
            .flex_1()
        });
        let input = self.input_controls(&scroll, window, cx);
        let presets = group("预设").child(
            div()
                .flex()
                .gap_2()
                .child(
                    button(
                        "apply-preset",
                        "应用预设…",
                        ButtonStyle::Normal,
                        self.can_apply_preset(),
                        cx.listener(|this, _, window, cx| this.choose_apply_preset(window, cx)),
                    )
                    .flex_1(),
                )
                .child(
                    button(
                        "save-preset",
                        "保存预设…",
                        ButtonStyle::Normal,
                        self.can_save_preset(),
                        cx.listener(|this, _, window, cx| this.choose_save_preset(window, cx)),
                    )
                    .flex_1(),
                ),
        );

        let active_film = &FILM_INFOS[self.settings.film];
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
                    self.settings.film == index,
                    true,
                    cx.listener(move |this, _, window, cx| {
                        this.select_material(false, index, window, cx)
                    }),
                )
            })
            .collect();
        let active_paper = &PAPER_INFOS[self.settings.paper];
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
                    self.settings.paper == index,
                    printing,
                    cx.listener(move |this, _, window, cx| {
                        this.select_material(true, index, window, cx)
                    }),
                )
            })
            .collect();
        let formats = [
            ("export-tiff", "TIFF", ExportFormat::Tiff),
            ("export-jpeg", "JPEG", ExportFormat::Jpeg),
        ]
        .map(|(id, label, format)| {
            button(
                id,
                label,
                if self.export_format == format {
                    ButtonStyle::Selected
                } else {
                    ButtonStyle::Normal
                },
                !self.dialog_open,
                cx.listener(move |this, _, _, cx| {
                    this.export_format = format;
                    cx.notify();
                }),
            )
            .flex_1()
        });
        let spatial = self.spatial_controls(active_film, &scroll, window, cx);

        div()
            .flex()
            .flex_col()
            .flex_none()
            .w(px(320.))
            .min_h_0()
            .border_l_1()
            .border_color(rgb(LINE))
            .bg(rgb(PANEL))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .flex_none()
                    .h(px(54.))
                    .px_4()
                    .border_b_1()
                    .border_color(rgb(LINE))
                    .child(div().font_weight(FontWeight::SEMIBOLD).child("暗房参数"))
                    .child(button(
                        "reset-settings",
                        "重置调整",
                        ButtonStyle::Normal,
                        true,
                        cx.listener(|this, _, window, cx| this.reset_settings(window, cx)),
                    )),
            )
            .child(
                div()
                    .id("inspector-scroll")
                    .min_h_0()
                    .flex_1()
                    .overflow_y_scroll()
                    .track_scroll(&scroll)
                    .child(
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
                                    .child(div().mt_1().flex().gap_1().children(film_tabs))
                                    .child(material_option_list(
                                        "film-list",
                                        &self.film_list_scroll,
                                        films,
                                        FILM_LIST_SCROLL_THRESHOLD,
                                        FILM_LIST_MAX_HEIGHT,
                                    ))
                                    .child(camera),
                            )
                            .child(rule())
                            .child(
                                group("输出路径")
                                    .child(div().flex().gap_2().children(paths))
                                    .when(
                                        printing
                                            && FILM_INFOS[self.settings.film].kind
                                                == FilmKind::Positive,
                                        |group| {
                                            group.child(inspector_note(
                                                "反转片印相会呈反相，常规观看请使用胶片直扫",
                                            ))
                                        },
                                    ),
                            )
                            .child(rule())
                            .child(
                                group("相纸与放大机")
                                    .when(!printing, |group| {
                                        group.child(inspector_note(
                                            "直扫模式已停用 · 切回印相后恢复",
                                        ))
                                    })
                                    .child(active_material_summary(
                                        active_paper.name,
                                        active_paper.tag,
                                        printing,
                                    ))
                                    .child(div().mt_1().flex().gap_1().children(paper_tabs))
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
                            .child(spatial)
                            .child(rule())
                            .child(
                                group("全尺寸导出").child(div().flex().gap_2().children(formats)),
                            ),
                    ),
            )
    }

    fn input_controls(
        &self,
        scroll: &ScrollHandle,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Div {
        if let Some(loaded) = &self.photo
            && let EditInput::Raw(applied) = loaded.input
            && let Some(metadata) = loaded.photo.raw_metadata()
        {
            let selected = self.loads.white_balance(applied);
            let enabled = self.loads.accepts_photo_edit();
            let (kelvin, tint) = self.custom_white_balance();
            let options = [
                ("相机", RawWhiteBalance::Camera),
                ("日光", RawWhiteBalance::Daylight),
                ("钨丝灯", RawWhiteBalance::Tungsten),
                ("自定义", RawWhiteBalance::Custom { kelvin, tint }),
            ]
            .into_iter()
            .enumerate()
            .map(|(index, (label, balance))| {
                button(
                    ("white-balance", index),
                    label,
                    if selected == balance {
                        ButtonStyle::Selected
                    } else {
                        ButtonStyle::Normal
                    },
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
                .child(div().text_xs().child(format!("当前白平衡 · {effective}")))
                .child(div().mt_1().flex().gap_1().children(options));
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
            let enabled = self
                .loads
                .pending()
                .is_none_or(|request| request.selectable_encoding().is_some());
            button(
                ("encoding", index),
                encoding.label(),
                if self.selected_encoding() == encoding {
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
        group("无 ICC 时的输入色彩").children(encodings)
    }

    fn spatial_controls(
        &self,
        active_film: &FilmInfo,
        scroll: &ScrollHandle,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Div {
        let spatial = self.settings.spatial;
        let output_path = self.settings.output_path;
        let printing = output_path == OutputPath::Print;
        let enabled = !spatial.bypass;
        let selected_format = FilmFormatPreset::from_mm(spatial.film_format_mm);
        let custom_format = custom_film_format_label(spatial.film_format_mm);
        let format_buttons = FilmFormatPreset::ALL.map(|preset| {
            button(
                preset.id(),
                preset.label(),
                if selected_format == Some(preset) {
                    ButtonStyle::Selected
                } else {
                    ButtonStyle::Normal
                },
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
            .child(toggle_row(
                "spatial-halation-toggle",
                "背反射晕光",
                spatial.halation_enabled,
                enabled,
                cx.listener(|this, _, window, cx| this.toggle_halation(window, cx)),
            ));
        if spatial.halation_enabled {
            capture_stage = capture_stage
                .child(self.adjustment(Adjustment::HalationAmount, enabled, scroll, window, cx))
                .child(self.adjustment(Adjustment::HalationScale, enabled, scroll, window, cx));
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
                .child(self.adjustment(Adjustment::ScatterAmount, enabled, scroll, window, cx))
                .child(self.adjustment(Adjustment::ScatterScale, enabled, scroll, window, cx));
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
                enabled,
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
                    enabled,
                    cx.listener(|this, _, window, cx| this.toggle_grain_sublayers(window, cx)),
                ))
                .child(self.adjustment(Adjustment::GrainSize, enabled, scroll, window, cx))
                .child(self.adjustment(Adjustment::GrainBlur, enabled, scroll, window, cx));
        }

        let print_enabled = enabled && printing;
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
                            .child(if !printing {
                                "直扫模式已停用"
                            } else {
                                "表面微反射"
                            }),
                    ),
            )
            .when(!printing, |stage| {
                stage.child(inspector_note("直扫模式已停用 · 切回印相后恢复"))
            })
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
                    print_enabled,
                    scroll,
                    window,
                    cx,
                ))
                .child(self.adjustment(
                    Adjustment::PrintGlareRoughness,
                    print_enabled,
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
                                .child(format_effect_seed(self.effect_seed)),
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

        group("质感与空间效果")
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
                            .child(format!(
                                "当前 · {}",
                                spatial_status_summary(spatial, output_path)
                            )),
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
            .child(div().flex().gap_1().children(format_buttons))
            .child(capture_stage)
            .child(develop_stage)
            .child(print_stage)
            .children(seed_row)
    }

    fn print_exposure_compensation(&self, enabled: bool, cx: &Context<Self>) -> Div {
        toggle_row(
            "print-exposure-compensation",
            "印相曝光补偿（中灰）",
            self.settings.print_exposure_compensation,
            enabled,
            cx.listener(|this, _, window, cx| {
                this.toggle_print_exposure_compensation(window, cx);
            }),
        )
    }

    fn status_bar(&self, cx: &Context<Self>) -> Div {
        let (status, color) = if let Some(error) = &self.load_error {
            (error.clone(), ERROR)
        } else if let Some(request) = self.loads.pending() {
            let status = match request.input {
                LoadInput::File(_) => format!("正在读取 {}", file_name(&request.path)),
                LoadInput::WhiteBalance(balance) => {
                    format!("正在更新 RAW 白平衡 · {}", white_balance_label(balance))
                }
                LoadInput::InputEncoding(encoding) => {
                    format!("正在更新输入色彩 · {}", encoding.label())
                }
                LoadInput::EditRecord => format!("正在打开编辑记录 · {}", file_name(&request.path)),
                LoadInput::RelocatedSource(_) => {
                    format!("正在读取重新定位的原片 · {}", file_name(&request.path))
                }
            };
            (status, ACCENT)
        } else if let Some(error) = &self.preview_error {
            (error.clone(), ERROR)
        } else if self.preview_pending || self.preview_running {
            ("正在更新成片预览…".into(), ACCENT)
        } else if self.photo.is_some() {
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
        let export = match &self.export {
            ExportState::Idle => None,
            ExportState::Running { progress, height } => {
                let rows = progress.rows();
                let text = if progress.is_cancelled() {
                    "正在取消导出…".into()
                } else if rows == *height {
                    "正在写入成片…".into()
                } else {
                    let percent = 100 * u64::from(rows) / u64::from(*height);
                    format!("正在生成全尺寸成片 · {percent}%")
                };
                Some((text, ACCENT))
            }
            ExportState::Complete(path) => Some((format!("已导出 · {}", path.display()), ACCENT)),
            ExportState::Cancelled => Some(("已取消导出".into(), SECONDARY)),
            ExportState::Failed(error) => Some((error.clone(), ERROR)),
        };
        let can_cancel =
            matches!(&self.export, ExportState::Running { progress, .. } if progress.can_cancel());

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
            .children(self.missing_edit.as_ref().map(|record| {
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
                        self.can_relocate(),
                        cx.listener(|this, _, window, cx| this.choose_relocation(window, cx)),
                    ))
                    .child(button(
                        "cancel-relocation",
                        "取消",
                        ButtonStyle::Normal,
                        self.can_relocate(),
                        cx.listener(|this, _, _, cx| this.cancel_relocation(cx)),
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
                    .when(self.photo.is_some(), |row| {
                        row.child(
                            div()
                                .flex_none()
                                .text_color(rgb(MUTED))
                                .child("按住空格查看原图"),
                        )
                    }),
            )
            .children(edit_save.into_iter().chain(preset).map(|(text, color)| {
                div()
                    .when(color != ERROR, |d| d.truncate())
                    .text_color(rgb(color))
                    .child(text)
            }))
            .children(export.map(|(text, color)| {
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .child(
                        div()
                            .min_w_0()
                            .flex_1()
                            .when(color != ERROR, |d| d.truncate())
                            .text_color(rgb(color))
                            .child(text),
                    )
                    .when(can_cancel, |row| {
                        row.child(button(
                            "cancel-export",
                            "取消导出",
                            ButtonStyle::Normal,
                            true,
                            cx.listener(|this, _, _, cx| this.cancel_export(cx)),
                        ))
                    })
            }))
    }
}

#[derive(Clone, Copy)]
enum ButtonStyle {
    Normal,
    Primary,
    Selected,
}

fn button(
    id: impl Into<ElementId>,
    label: impl IntoElement,
    style: ButtonStyle,
    enabled: bool,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut gpui::App) + 'static,
) -> Stateful<Div> {
    let (background, border, text, hover) = if enabled {
        match style {
            ButtonStyle::Normal => (CONTROL, LINE, SECONDARY, HOVER),
            ButtonStyle::Primary => (ACCENT, ACCENT, 0x22271a, ACCENT_HOVER),
            ButtonStyle::Selected => (SELECTED, SELECTED_LINE, ACCENT, HOVER),
        }
    } else {
        (PANEL, LINE, MUTED, PANEL)
    };
    div()
        .id(id)
        .flex()
        .items_center()
        .justify_center()
        .h(px(30.))
        .px_3()
        .rounded_md()
        .border_1()
        .border_color(rgb(border))
        .bg(rgb(background))
        .text_color(rgb(text))
        .text_xs()
        .whitespace_nowrap()
        .child(label)
        .when(enabled, |d| {
            d.cursor_pointer()
                .hover(move |s| s.bg(rgb(hover)))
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
    button(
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
        if selected {
            ButtonStyle::Selected
        } else {
            ButtonStyle::Normal
        },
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
    let list = div().flex().flex_col().gap_1().children(rows);
    if scrollable {
        div()
            .rounded_md()
            .border_1()
            .border_color(rgb(LINE))
            .bg(rgb(SHELL))
            .p_1()
            .child(
                div()
                    .id(id)
                    .max_h(px(max_height))
                    .overflow_y_scroll()
                    .track_scroll(scroll)
                    .child(list),
            )
    } else {
        list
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
    button(
        id,
        div()
            .flex()
            .items_center()
            .justify_between()
            .gap_2()
            .w_full()
            .min_w_0()
            .child(div().truncate().child(label))
            .child(div().flex_none().text_color(rgb(MUTED)).child(tag)),
        if selected {
            ButtonStyle::Selected
        } else {
            ButtonStyle::Normal
        },
        enabled,
        on_click,
    )
    .flex_none()
    .w_full()
}

fn toggle_row(
    id: impl Into<ElementId>,
    label: &'static str,
    selected: bool,
    enabled: bool,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut gpui::App) + 'static,
) -> Div {
    div()
        .flex()
        .items_center()
        .justify_between()
        .mt_1()
        .gap_2()
        .child(
            div()
                .text_color(rgb(if enabled { SECONDARY } else { MUTED }))
                .child(label),
        )
        .child(button(
            id,
            if selected { "已开启" } else { "已关闭" },
            if selected {
                ButtonStyle::Selected
            } else {
                ButtonStyle::Normal
            },
            enabled,
            on_click,
        ))
}

fn inspector_note(text: &'static str) -> Div {
    div().text_xs().text_color(rgb(MUTED)).child(text)
}

fn group(title: &'static str) -> Div {
    div()
        .flex()
        .flex_col()
        .gap_1()
        .child(div().mb_1().font_weight(FontWeight::SEMIBOLD).child(title))
}

fn rule() -> Div {
    div().my_3().h(px(1.)).bg(rgb(LINE))
}
