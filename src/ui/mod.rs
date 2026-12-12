mod canvas;
mod crop;
mod filmstrip;
mod layout;
mod load;
mod modals;
mod preview;
mod preview_adapter;
mod session;
mod session_adapter;

use crate::{
    batch::{BatchProgress, BatchReport},
    contact_sheet::{ContactSheetProgress, ContactSheetReport},
    storage::{ProtectionError, WriteTarget, protect_source},
};
use crate::{
    edit::{EditInput, EditPreset, EditRecord, PRESET_SUFFIX, is_edit_record_path, is_preset_path},
    engine::{
        DiffusionFilterFamily, Engine, FILM_INFOS, OutputColorSpace, OutputPath, PAPER_INFOS,
        Settings,
    },
    photo::{
        CropRect, DisplayProfile, ExportFormat, ExportProgress, InputEncoding, MeteringMethod,
        Photo, Rotation,
    },
};
use canvas::CanvasState;
use crop::CropEditor;
use filmstrip::{FilmstripState, PendingMetadata};
use gpui::{Context, FocusHandle, PathPromptOptions, Point, RenderImage, ScrollHandle, Window};
use image::{Frame, RgbaImage};
use layout::{
    FilmCategory, PaperCategory, is_icc_profile_path, next_effect_seed,
    print_advanced_controls_disabled_transition, scanner_bw_applicable,
    scanner_controls_disabled_transition, spatial_controls_disabled_transition, sync_film_category,
    sync_paper_category,
};
use load::{PREVIEW_MAX_SIDE, file_name, white_balance_label};
use modals::{ActiveModal, BatchExportDialogState, ContactSheetDialogState};
use preview::{PreviewEvent, PreviewScheduler, ViewMode};
use session::DarkroomSession;
use std::{
    cell::Cell,
    collections::HashMap,
    path::{Path, PathBuf},
    rc::Rc,
    sync::Arc,
    time::Instant,
};

const EDIT_RECORD_SUFFIX: &str = ".spektrafilm.json";

pub(crate) struct Darkroom {
    focus: FocusHandle,
    session: DarkroomSession,
    filmstrip: Option<FilmstripState>,
    film_category: FilmCategory,
    paper_category: PaperCategory,
    film_list_scroll: ScrollHandle,
    paper_list_scroll: ScrollHandle,
    dragging_slider: Option<Rc<Cell<bool>>>,
    view_mode: ViewMode,
    compare_held: bool,
    canvas: CanvasState,
    crop_editor: Option<CropEditor>,
    presets_expanded: bool,
    print_advanced_expanded: bool,
    print_rgb_gamma_expanded: bool,
    spatial_expanded: bool,
    scanner_expanded: bool,
    metering_picker_open: bool,
    export_format: ExportFormat,
    export_color_space: OutputColorSpace,
    active_modal: ActiveModal,
    modal_revision: u64,
    contact_dialog: ContactSheetDialogState,
    batch_dialog: BatchExportDialogState,
    export_revision: u64,
    thumb_workers: usize,
    metadata_saves: HashMap<PathBuf, Arc<PendingMetadata>>,
    display_profile: Option<Arc<DisplayProfile>>,
    display_profile_loading: bool,
    display_profile_error: Option<String>,
    display_profile_request: u64,
    // Only successful activation or removal invalidates rendered display pixels.
    active_display_epoch: u64,
    dialog_open: bool,

    load_running: bool,

    preview: PreviewScheduler<Arc<RenderImage>>,

    export: ExportState,
    edit_save: EditSaveState,
    preset: PresetState,
}

enum OpenSelection {
    File,
    Relocate,
}

enum ExportState {
    Idle,
    Single {
        progress: Arc<ExportProgress>,
        height: u32,
    },
    ContactSheet {
        progress: Arc<ContactSheetProgress>,
    },
    Batch {
        progress: Arc<BatchProgress>,
    },
    CompleteSingle(PathBuf),
    CompleteContactSheet(ContactSheetReport),
    CompleteBatch(BatchReport),
    Cancelled(String),
    Failed(String),
}

impl ExportState {
    fn is_running(&self) -> bool {
        matches!(
            self,
            Self::Single { .. } | Self::ContactSheet { .. } | Self::Batch { .. }
        )
    }
}

enum EditSaveState {
    Idle,
    Running,
    Complete(PathBuf),
    Failed(String),
}

enum PresetState {
    Idle,
    Saving,
    Loading,
    Saved(PathBuf),
    Applied { name: String, ignored_raw_wb: bool },
    Failed(String),
}

impl Darkroom {
    pub(crate) fn new(path: Option<PathBuf>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let focus = cx.focus_handle();
        window.focus(&focus);
        cx.observe_window_activation(window, |this, window, cx| {
            if !window.is_window_active() {
                this.set_compare_held(false, window, cx);
                this.commit_edit_gesture(window, cx);
                if this.stop_canvas_drag() {
                    cx.notify();
                }
            }
        })
        .detach();

        let view = cx.weak_entity();
        window.on_window_should_close(cx, move |window, cx| {
            let _ = view.update(cx, |this, cx| {
                this.dispatch_preview(PreviewEvent::Shutdown, window, cx)
            });
            true
        });
        cx.on_release(|this, _| {
            // Programmatic teardown may bypass the close hook; the atlas is gone.
            drop(this.preview.advance(PreviewEvent::Shutdown));
            // The last click may still be in the metadata debounce when the window closes.
            for pending in this.metadata_saves.values() {
                let _ = pending.save();
            }
        })
        .detach();

        let session = DarkroomSession::default();
        let settings = session.settings();
        let mut this = Self {
            focus,
            session,
            filmstrip: None,
            film_category: FilmCategory::of(&FILM_INFOS[settings.film]),
            paper_category: PaperCategory::of(&PAPER_INFOS[settings.paper]),
            film_list_scroll: ScrollHandle::new(),
            paper_list_scroll: ScrollHandle::new(),
            dragging_slider: None,
            view_mode: ViewMode::Processed,
            compare_held: false,
            canvas: CanvasState::default(),
            crop_editor: None,
            presets_expanded: false,
            print_advanced_expanded: false,
            print_rgb_gamma_expanded: false,
            spatial_expanded: false,
            scanner_expanded: false,
            metering_picker_open: false,
            export_format: ExportFormat::Tiff16,
            export_color_space: OutputColorSpace::Srgb,
            active_modal: ActiveModal::None,
            modal_revision: 0,
            contact_dialog: ContactSheetDialogState::default(),
            batch_dialog: BatchExportDialogState::default(),
            export_revision: 0,
            thumb_workers: 0,
            metadata_saves: HashMap::new(),
            display_profile: None,
            display_profile_loading: false,
            display_profile_error: None,
            display_profile_request: 0,
            active_display_epoch: 0,
            dialog_open: false,
            load_running: false,
            preview: PreviewScheduler::default(),
            export: ExportState::Idle,
            edit_save: EditSaveState::Idle,
            preset: PresetState::Idle,
        };
        if let Some(path) = path {
            this.load(path, window, cx);
        }
        this
    }

    fn has_open_dialog(&self) -> bool {
        self.dialog_open || !self.active_modal.is_none()
    }

    fn choose_photo(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.choose_input_file(OpenSelection::File, window, cx);
    }

    fn can_relocate(&self) -> bool {
        !self.has_open_dialog() && self.session.can_relocate()
    }

    fn choose_relocation(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.can_relocate() {
            self.choose_input_file(OpenSelection::Relocate, window, cx);
        }
    }

    fn cancel_relocation(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.can_relocate() {
            self.update_session(window, cx, DarkroomSession::cancel_relocation);
        }
    }

    fn choose_input_file(
        &mut self,
        action: OpenSelection,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.has_open_dialog() {
            return;
        }
        self.commit_edit_gesture(window, cx);
        self.dialog_open = true;
        self.set_load_error(None, window, cx);
        cx.notify();

        let roll_revision = self.session.roll_revision();
        let open_revision = self.session.open_revision();
        let selection = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some(
                match action {
                    OpenSelection::File => "打开照片、编辑记录或预设",
                    OpenSelection::Relocate => "重新定位原片",
                }
                .into(),
            ),
        });
        cx.spawn_in(window, async move |view, cx| {
            let result = match selection.await {
                Ok(Ok(paths)) => Ok(paths.and_then(|paths| paths.into_iter().next())),
                Ok(Err(error)) => Err(format!("无法打开文件选择器：{error}")),
                Err(_) => Err("文件选择器意外关闭".into()),
            };
            let _ = cx.update(|window, cx| {
                view.update(cx, |this, cx| {
                    this.dialog_open = false;
                    if this.session.roll_revision() == roll_revision
                        && (matches!(action, OpenSelection::File)
                            || this.session.open_revision() == open_revision)
                    {
                        match (action, result) {
                            (OpenSelection::File, Ok(Some(path))) => this.load(path, window, cx),
                            (OpenSelection::Relocate, Ok(Some(path))) => {
                                this.commit_edit_gesture(window, cx);
                                this.update_session(window, cx, |session| {
                                    session.relocate(path, Instant::now())
                                });
                            }
                            (_, Ok(None)) => {}
                            (_, Err(error)) => this.set_load_error(Some(error), window, cx),
                        }
                    }
                    cx.notify();
                })
            });
        })
        .detach();
    }

    fn select_encoding(
        &mut self,
        encoding: InputEncoding,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.commit_edit_gesture(window, cx);
        self.update_session(window, cx, |session| {
            session.select_encoding(encoding, Instant::now())
        });
    }

    fn set_load_error(
        &mut self,
        error: Option<String>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.update_session(window, cx, |session| session.set_load_error(error));
    }

    fn load(&mut self, path: PathBuf, window: &mut Window, cx: &mut Context<Self>) {
        if path.is_dir() {
            self.open_roll(path, window, cx);
            return;
        }
        if is_preset_path(&path) {
            if self.can_apply_preset() {
                self.apply_preset_path(path, window, cx);
            } else {
                self.set_load_error(
                    Some(
                        if self.has_open_dialog() {
                            "请先关闭当前对话框后再应用预设"
                        } else if self.crop_editor.is_some() {
                            "请先完成裁切，再应用预设"
                        } else if matches!(self.preset, PresetState::Saving | PresetState::Loading)
                        {
                            "请等待当前预设操作完成后再应用预设"
                        } else if self.session.photo().is_none() && !self.session.load_pending() {
                            "请先打开照片，再应用预设"
                        } else {
                            "请等待当前照片加载完成后再应用预设"
                        }
                        .into(),
                    ),
                    window,
                    cx,
                );
            }
            return;
        }
        if self.session.roll_frame_index(&path).is_some() && !self.can_navigate_roll() {
            return;
        }
        self.commit_edit_gesture(window, cx);
        self.update_session(window, cx, |session| {
            session.open_file(path, Instant::now())
        });
    }

    fn begin_edit_gesture(
        &mut self,
        dragging: Rc<Cell<bool>>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.release_edit_gesture();
        dragging.set(true);
        self.dragging_slider = Some(dragging);
        self.update_session(window, cx, DarkroomSession::begin_edit_gesture);
    }

    fn release_edit_gesture(&mut self) {
        if let Some(dragging) = self.dragging_slider.take() {
            dragging.set(false);
        }
    }

    fn commit_edit_gesture(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.dragging_slider.is_some() {
            self.release_edit_gesture();
            self.update_session(window, cx, DarkroomSession::commit_edit_gesture);
        }
    }

    fn can_undo(&self) -> bool {
        !self.has_open_dialog() && self.session.can_undo()
    }

    fn can_redo(&self) -> bool {
        !self.has_open_dialog() && self.session.can_redo()
    }

    fn undo(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.commit_edit_gesture(window, cx);
        if self.can_undo() {
            self.update_session(window, cx, |session| session.undo(Instant::now()));
        }
    }

    fn redo(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.commit_edit_gesture(window, cx);
        if self.can_redo() {
            self.update_session(window, cx, |session| session.redo(Instant::now()));
        }
    }

    fn active_rotation(&self) -> Rotation {
        self.crop_editor
            .as_ref()
            .map_or(self.session.rotation(), |editor| editor.rotation)
    }

    fn active_crop(&self) -> Option<CropRect> {
        self.session.crop().filter(|_| self.crop_editor.is_none())
    }

    fn active_rect(&self) -> Option<CropRect> {
        let loaded = self.session.photo()?;
        Some(
            self.active_crop()
                .unwrap_or_else(|| loaded.photo.rotated_full_rect(self.active_rotation())),
        )
    }

    fn toggle_presets_expanded(&mut self, cx: &mut Context<Self>) {
        self.presets_expanded = !self.presets_expanded;
        cx.notify();
    }

    fn toggle_print_advanced_expanded(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.commit_edit_gesture(window, cx);
        self.print_advanced_expanded = !self.print_advanced_expanded;
        if !self.print_advanced_expanded {
            window.focus(&self.focus);
        }
        cx.notify();
    }

    fn toggle_print_rgb_gamma_expanded(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.session.settings().output_path == OutputPath::DirectScan {
            return;
        }
        self.commit_edit_gesture(window, cx);
        self.print_rgb_gamma_expanded = !self.print_rgb_gamma_expanded;
        if !self.print_rgb_gamma_expanded {
            window.focus(&self.focus);
        }
        cx.notify();
    }

    fn toggle_spatial_expanded(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.commit_edit_gesture(window, cx);
        self.spatial_expanded = !self.spatial_expanded;
        if !self.spatial_expanded {
            window.focus(&self.focus);
        }
        cx.notify();
    }

    fn toggle_scanner_expanded(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.commit_edit_gesture(window, cx);
        self.scanner_expanded = !self.scanner_expanded;
        if !self.scanner_expanded {
            window.focus(&self.focus);
        }
        cx.notify();
    }

    fn select_metering_method(
        &mut self,
        method: MeteringMethod,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.session.settings().auto_exposure.method != method {
            self.commit_edit_gesture(window, cx);
            let mut settings = self.session.settings();
            settings.auto_exposure.method = method;
            self.update_session(window, cx, |session| session.update_settings(settings));
        }
    }

    fn toggle_metering_picker(&mut self, cx: &mut Context<Self>) {
        self.metering_picker_open = !self.metering_picker_open;
        cx.notify();
    }

    fn can_toggle_auto_exposure(&self) -> bool {
        !self.has_open_dialog() && self.crop_editor.is_none()
    }

    fn toggle_auto_exposure(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.can_toggle_auto_exposure() {
            return;
        }
        self.commit_edit_gesture(window, cx);
        let mut settings = self.session.settings();
        settings.auto_exposure.enabled = !settings.auto_exposure.enabled;
        self.update_session(window, cx, |session| session.update_settings(settings));
    }

    fn can_edit_crop(&self) -> bool {
        !self.has_open_dialog() && self.session.can_edit_photo()
    }

    fn enter_crop_mode(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.can_edit_crop() || self.crop_editor.is_some() {
            return;
        }
        self.commit_edit_gesture(window, cx);
        let Some(rect) = self.active_rect() else {
            return;
        };
        self.crop_editor = Some(CropEditor::new(rect, self.session.rotation()));
        self.canvas.reset_framing();
        window.focus(&self.focus);
        self.update_canvas(window, cx);
    }

    fn rotate_crop_draft(&mut self, clockwise: bool, window: &mut Window, cx: &mut Context<Self>) {
        if !self.can_edit_crop() {
            return;
        }
        let (Some(loaded), Some(editor)) = (self.session.photo(), &mut self.crop_editor) else {
            return;
        };
        let (width, height) = loaded.photo.rotated_dimensions(editor.rotation);
        if clockwise {
            editor.rotate_cw([width, height]);
        } else {
            editor.rotate_ccw([width, height]);
        }
        self.canvas.reset_framing();
        self.update_canvas(window, cx);
    }

    fn apply_crop_mode(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.can_edit_crop() {
            return;
        }
        if let Some(editor) = &self.crop_editor {
            self.finish_crop(editor.rotation, Some(editor.draft), window, cx);
        }
    }

    fn cancel_crop_mode(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(draft) = self.crop_editor.take() {
            if draft.rotation != self.session.rotation() || self.session.crop().is_some() {
                self.canvas.reset_framing();
            }
            self.update_canvas(window, cx);
        }
    }

    fn reset_crop(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.can_edit_crop() {
            return;
        }
        self.commit_edit_gesture(window, cx);
        if let Some(editor) = &mut self.crop_editor {
            if let Some(loaded) = self.session.photo() {
                let rotation_changed = editor.rotation != Rotation::None;
                editor.reset(loaded.photo.rotated_full_rect(Rotation::None));
                if rotation_changed {
                    self.canvas.reset_framing();
                    self.update_canvas(window, cx);
                } else {
                    cx.notify();
                }
            }
        } else if self.session.crop().is_some() || self.session.rotation() != Rotation::None {
            self.finish_crop(Rotation::None, None, window, cx);
        }
    }

    fn finish_crop(
        &mut self,
        next_rotation: Rotation,
        next_crop: Option<CropRect>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.commit_edit_gesture(window, cx);
        self.update_session(window, cx, |session| {
            session.commit_crop(next_rotation, next_crop)
        });
    }

    fn select_edit_input(&mut self, input: EditInput, window: &mut Window, cx: &mut Context<Self>) {
        self.commit_edit_gesture(window, cx);
        self.update_session(window, cx, |session| {
            session.select_edit_input(input, Instant::now())
        });
    }

    fn select_material(
        &mut self,
        paper: bool,
        index: usize,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if paper && self.session.settings().output_path == OutputPath::DirectScan {
            return;
        }
        self.commit_edit_gesture(window, cx);
        let mut settings = self.session.settings();
        if paper && settings.paper != index {
            settings.paper = index;
            settings.reset_filters();
        } else if !paper && settings.film != index {
            settings.select_film(index);
        }
        if settings != self.session.settings() {
            self.update_session(window, cx, |session| session.update_settings(settings));
        }
    }

    fn select_film_category(&mut self, category: FilmCategory, cx: &mut Context<Self>) {
        if self.film_category != category {
            self.film_category = category;
            self.film_list_scroll.set_offset(Point::default());
            cx.notify();
        }
    }

    fn select_paper_category(&mut self, category: PaperCategory, cx: &mut Context<Self>) {
        if self.session.settings().output_path == OutputPath::DirectScan {
            return;
        }
        if self.paper_category != category {
            self.paper_category = category;
            self.paper_list_scroll.set_offset(Point::default());
            cx.notify();
        }
    }

    fn select_output_path(
        &mut self,
        path: OutputPath,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.commit_edit_gesture(window, cx);
        if self.session.settings().output_path != path {
            let settings = Settings {
                output_path: path,
                ..self.session.settings()
            };
            self.update_session(window, cx, |session| session.update_settings(settings));
        }
    }

    fn sync_settings_controls(
        &mut self,
        old: Settings,
        keep_slider_focus: bool,
        window: &mut Window,
    ) {
        let settings = self.session.settings();
        if old == settings {
            return;
        }
        if (old.output_path == OutputPath::Print && settings.output_path == OutputPath::DirectScan)
            || spatial_controls_disabled_transition(
                old.spatial,
                settings.spatial,
                old.output_path,
                settings.output_path,
            )
            || (!keep_slider_focus
                && print_advanced_controls_disabled_transition(
                    old.preflash,
                    settings.preflash,
                    old.output_path,
                    settings.output_path,
                ))
            || scanner_controls_disabled_transition(old, settings)
        {
            window.focus(&self.focus);
        }
        let next_film_category =
            sync_film_category(self.film_category, old.film, settings.film, &FILM_INFOS);
        if next_film_category != self.film_category {
            self.film_category = next_film_category;
            self.film_list_scroll.set_offset(Point::default());
        }
        let next_paper_category =
            sync_paper_category(self.paper_category, old.paper, settings.paper, &PAPER_INFOS);
        if next_paper_category != self.paper_category {
            self.paper_category = next_paper_category;
            self.paper_list_scroll.set_offset(Point::default());
        }
    }

    fn reset_settings(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.commit_edit_gesture(window, cx);
        let settings = reset_settings_for_path(self.session.settings());
        if self.session.settings() != settings {
            self.update_session(window, cx, |session| session.update_settings(settings));
        }
    }

    fn toggle_print_exposure_compensation(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.session.settings().output_path == OutputPath::DirectScan {
            return;
        }
        self.commit_edit_gesture(window, cx);
        let mut settings = self.session.settings();
        settings.print_exposure_compensation = !settings.print_exposure_compensation;
        self.update_session(window, cx, |session| session.update_settings(settings));
    }

    fn toggle_spatial_bypass(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.commit_edit_gesture(window, cx);
        let mut settings = self.session.settings();
        settings.spatial.bypass = !settings.spatial.bypass;
        self.update_session(window, cx, |session| session.update_settings(settings));
    }

    fn select_film_format(&mut self, mm: f64, window: &mut Window, cx: &mut Context<Self>) {
        if self.session.settings().spatial.bypass
            || self.session.settings().spatial.film_format_mm == mm
        {
            return;
        }
        self.commit_edit_gesture(window, cx);
        let mut settings = self.session.settings();
        settings.spatial.film_format_mm = mm;
        self.update_session(window, cx, |session| session.update_settings(settings));
    }

    fn toggle_camera_diffusion(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.session.settings().spatial.bypass {
            return;
        }
        self.commit_edit_gesture(window, cx);
        let mut settings = self.session.settings();
        settings.spatial.camera_diffusion.enabled = !settings.spatial.camera_diffusion.enabled;
        self.update_session(window, cx, |session| session.update_settings(settings));
    }

    fn select_camera_diffusion_family(
        &mut self,
        family: DiffusionFilterFamily,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.session.settings().spatial.bypass
            || !self.session.settings().spatial.camera_diffusion.enabled
            || self.session.settings().spatial.camera_diffusion.family == family
        {
            return;
        }
        self.commit_edit_gesture(window, cx);
        let mut settings = self.session.settings();
        settings.spatial.camera_diffusion.family = family;
        self.update_session(window, cx, |session| session.update_settings(settings));
    }

    fn toggle_halation(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.session.settings().spatial.bypass {
            return;
        }
        self.commit_edit_gesture(window, cx);
        let mut settings = self.session.settings();
        settings.spatial.halation_enabled = !settings.spatial.halation_enabled;
        self.update_session(window, cx, |session| session.update_settings(settings));
    }

    fn toggle_scatter(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.session.settings().spatial.bypass {
            return;
        }
        self.commit_edit_gesture(window, cx);
        let mut settings = self.session.settings();
        settings.spatial.scatter_enabled = !settings.spatial.scatter_enabled;
        self.update_session(window, cx, |session| session.update_settings(settings));
    }

    fn toggle_dir_diffusion(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.session.settings().spatial.bypass {
            return;
        }
        self.commit_edit_gesture(window, cx);
        let mut settings = self.session.settings();
        settings.spatial.dir_diffusion_enabled = !settings.spatial.dir_diffusion_enabled;
        self.update_session(window, cx, |session| session.update_settings(settings));
    }

    fn toggle_grain(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.session.settings().spatial.bypass {
            return;
        }
        self.commit_edit_gesture(window, cx);
        let mut settings = self.session.settings();
        settings.spatial.grain_enabled = !settings.spatial.grain_enabled;
        self.update_session(window, cx, |session| session.update_settings(settings));
    }

    fn toggle_grain_sublayers(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.session.settings().spatial.bypass {
            return;
        }
        self.commit_edit_gesture(window, cx);
        let mut settings = self.session.settings();
        settings.spatial.grain_sublayers = !settings.spatial.grain_sublayers;
        self.update_session(window, cx, |session| session.update_settings(settings));
    }

    fn toggle_enlarger_diffusion(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.session.settings().spatial.bypass
            || self.session.settings().output_path == OutputPath::DirectScan
        {
            return;
        }
        self.commit_edit_gesture(window, cx);
        let mut settings = self.session.settings();
        settings.spatial.enlarger_diffusion.enabled = !settings.spatial.enlarger_diffusion.enabled;
        self.update_session(window, cx, |session| session.update_settings(settings));
    }

    fn select_enlarger_diffusion_family(
        &mut self,
        family: DiffusionFilterFamily,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.session.settings().spatial.bypass
            || self.session.settings().output_path == OutputPath::DirectScan
            || !self.session.settings().spatial.enlarger_diffusion.enabled
            || self.session.settings().spatial.enlarger_diffusion.family == family
        {
            return;
        }
        self.commit_edit_gesture(window, cx);
        let mut settings = self.session.settings();
        settings.spatial.enlarger_diffusion.family = family;
        self.update_session(window, cx, |session| session.update_settings(settings));
    }

    fn toggle_print_glare(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.session.settings().spatial.bypass
            || self.session.settings().output_path == OutputPath::DirectScan
        {
            return;
        }
        self.commit_edit_gesture(window, cx);
        let mut settings = self.session.settings();
        settings.spatial.print_glare_enabled = !settings.spatial.print_glare_enabled;
        self.update_session(window, cx, |session| session.update_settings(settings));
    }

    fn randomize_effect_seed(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.session.settings().spatial.bypass {
            return;
        }
        self.commit_edit_gesture(window, cx);
        let seed = next_effect_seed(self.session.effect_seed());
        self.update_session(window, cx, |session| session.update_effect_seed(seed));
    }

    fn toggle_white_correction(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !scanner_bw_applicable(
            self.session.settings().output_path,
            FILM_INFOS[self.session.settings().film].kind,
        ) {
            return;
        }
        self.commit_edit_gesture(window, cx);
        let mut settings = self.session.settings();
        settings.scanner.white_correction = !settings.scanner.white_correction;
        self.update_session(window, cx, |session| session.update_settings(settings));
    }

    fn toggle_black_correction(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !scanner_bw_applicable(
            self.session.settings().output_path,
            FILM_INFOS[self.session.settings().film].kind,
        ) {
            return;
        }
        self.commit_edit_gesture(window, cx);
        let mut settings = self.session.settings();
        settings.scanner.black_correction = !settings.scanner.black_correction;
        self.update_session(window, cx, |session| session.update_settings(settings));
    }

    fn toggle_unsharp_mask(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.commit_edit_gesture(window, cx);
        let mut settings = self.session.settings();
        settings.scanner.unsharp_enabled = !settings.scanner.unsharp_enabled;
        self.update_session(window, cx, |session| session.update_settings(settings));
    }

    fn set_compare_held(&mut self, held: bool, window: &mut Window, cx: &mut Context<Self>) {
        if self.compare_held != held {
            self.compare_held = held;
            self.reconcile_preview(window, cx);
        }
    }

    fn visible_mode(&self) -> ViewMode {
        if self.compare_held {
            ViewMode::Original
        } else {
            self.view_mode
        }
    }

    fn can_export(&self) -> bool {
        self.crop_editor.is_none()
            && !self.has_open_dialog()
            && !self.session.load_pending()
            && !self.session.roll_frame_unsettled()
            && self.session.photo().is_some()
            && !self.export.is_running()
    }

    fn can_save_edit(&self) -> bool {
        self.crop_editor.is_none()
            && !self.has_open_dialog()
            && !self.load_running
            && !self.session.load_pending()
            && !self.session.roll_frame_unsettled()
            && self.session.photo().is_some()
            && !matches!(self.edit_save, EditSaveState::Running)
    }

    fn choose_save_edit(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.commit_edit_gesture(window, cx);
        let Some(loaded) = self.session.photo().filter(|_| self.can_save_edit()) else {
            return;
        };
        let record = EditRecord {
            source: loaded.path.clone(),
            parameters: self.session.edit_parameters().expect("savable photo"),
        };
        let stem = record
            .source
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy();
        let suggestion = format!("{stem}{EDIT_RECORD_SUFFIX}");
        let directory = dialog_directory(&record.source);
        let selection = cx.prompt_for_new_path(directory, Some(&suggestion));
        let roll_revision = self.session.roll_revision();
        self.dialog_open = true;
        cx.notify();

        cx.spawn_in(window, async move |view, cx| {
            let result = match selection.await {
                Ok(Ok(path)) => Ok(path),
                Ok(Err(error)) => Err(format!("无法打开保存对话框：{error}")),
                Err(_) => Err("保存对话框意外关闭".into()),
            };
            let started = view.update(cx, |this, cx| {
                this.dialog_open = false;
                let path = match result {
                    Ok(Some(path)) => {
                        this.edit_save = EditSaveState::Running;
                        Some(path)
                    }
                    Ok(None) => None,
                    Err(error) => {
                        this.edit_save = EditSaveState::Failed(error);
                        None
                    }
                };
                cx.notify();
                path
            });
            let Ok(Some(path)) = started else {
                return;
            };

            let record_source = record.source.clone();
            let result = cx
                .background_executor()
                .spawn(async move { save_edit_record(&record, path) })
                .await;
            let _ = cx.update(|window, cx| {
                view.update(cx, |this, cx| {
                    this.edit_save = match result {
                        Ok(path) => {
                            this.update_session(window, cx, |session| {
                                session.mark_sidecar(roll_revision, &record_source, &path)
                            });
                            EditSaveState::Complete(path)
                        }
                        Err(error) => EditSaveState::Failed(format!("保存编辑记录失败：{error}")),
                    };
                    cx.notify();
                })
            });
        })
        .detach();
    }

    fn can_save_preset(&self) -> bool {
        !self.has_open_dialog()
            && !self.load_running
            && !self.session.load_pending()
            && !self.session.roll_frame_unsettled()
            && self.session.photo().is_some()
            && !matches!(self.preset, PresetState::Saving | PresetState::Loading)
    }

    fn can_apply_preset(&self) -> bool {
        self.crop_editor.is_none()
            && !self.has_open_dialog()
            && self.session.can_edit_photo()
            && !matches!(self.preset, PresetState::Saving | PresetState::Loading)
    }

    fn choose_save_preset(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.commit_edit_gesture(window, cx);
        let Some(loaded) = self.session.photo().filter(|_| self.can_save_preset()) else {
            return;
        };
        let source = loaded.path.clone();
        let preset =
            EditPreset::from_parameters(self.session.edit_parameters().expect("savable photo"));
        let suggestion = match preset.default_file_name() {
            Ok(name) => name,
            Err(error) => {
                self.preset = PresetState::Failed(format!("保存预设失败：{error}"));
                cx.notify();
                return;
            }
        };
        let directory = dialog_directory(&source);
        let selection = cx.prompt_for_new_path(directory, Some(&suggestion));
        self.dialog_open = true;
        self.preset = PresetState::Idle;
        cx.notify();

        cx.spawn_in(window, async move |view, cx| {
            let result = match selection.await {
                Ok(Ok(path)) => Ok(path),
                Ok(Err(error)) => Err(format!("无法打开保存对话框：{error}")),
                Err(_) => Err("保存对话框意外关闭".into()),
            };
            let started = view.update(cx, |this, cx| {
                this.dialog_open = false;
                let path = match result {
                    Ok(Some(path)) => {
                        this.preset = PresetState::Saving;
                        Some(path)
                    }
                    Ok(None) => None,
                    Err(error) => {
                        this.preset = PresetState::Failed(error);
                        None
                    }
                };
                cx.notify();
                path
            });
            let Ok(Some(path)) = started else {
                return;
            };

            let result = cx
                .background_executor()
                .spawn(async move { save_preset(&preset, &source, path) })
                .await;
            let _ = view.update(cx, |this, cx| {
                this.preset = match result {
                    Ok(path) => PresetState::Saved(path),
                    Err(error) => PresetState::Failed(format!("保存预设失败：{error}")),
                };
                cx.notify();
            });
        })
        .detach();
    }

    fn choose_apply_preset(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.commit_edit_gesture(window, cx);
        if !self.can_apply_preset() {
            return;
        }
        let session = self.session.photo_session();
        let selection = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("应用预设".into()),
        });
        self.dialog_open = true;
        self.preset = PresetState::Idle;
        cx.notify();

        cx.spawn_in(window, async move |view, cx| {
            let result = match selection.await {
                Ok(Ok(paths)) => Ok(paths.and_then(|paths| paths.into_iter().next())),
                Ok(Err(error)) => Err(format!("无法打开文件选择器：{error}")),
                Err(_) => Err("文件选择器意外关闭".into()),
            };
            let _ = cx.update(|window, cx| {
                view.update(cx, |this, cx| {
                    this.dialog_open = false;
                    if this.session.photo_session() == session && this.can_apply_preset() {
                        match result {
                            Ok(Some(path)) => this.apply_preset_path(path, window, cx),
                            Ok(None) => {}
                            Err(error) => this.preset = PresetState::Failed(error),
                        }
                    }
                    cx.notify();
                })
            });
        })
        .detach();
    }

    fn apply_preset_path(&mut self, path: PathBuf, window: &mut Window, cx: &mut Context<Self>) {
        self.commit_edit_gesture(window, cx);
        if !self.can_apply_preset() {
            if self.session.photo().is_none() {
                self.preset = PresetState::Failed("请先打开照片，再应用预设".into());
                cx.notify();
            }
            return;
        }
        self.preset = PresetState::Loading;
        self.set_load_error(None, window, cx);
        cx.notify();

        let session = self.session.photo_session();
        let open_revision = self.session.open_revision();
        let name = file_name(&path);
        let job = cx
            .background_executor()
            .spawn(async move { EditPreset::read(&path) });
        cx.spawn_in(window, async move |view, cx| {
            let result = job.await;
            let _ = cx.update(|window, cx| {
                view.update(cx, |this, cx| {
                    if this.session.photo_session() != session
                        || this.session.open_revision() != open_revision
                        || !this.session.can_edit_photo()
                    {
                        this.preset = PresetState::Idle;
                        cx.notify();
                        return;
                    }
                    if this.crop_editor.is_some() {
                        this.preset = PresetState::Failed("请先完成裁切，再应用预设".into());
                        cx.notify();
                        return;
                    }
                    match result {
                        Ok(preset) => {
                            this.commit_edit_gesture(window, cx);
                            let ignored_raw_wb = this.session_transaction(window, cx, |session| {
                                session.apply_preset(preset, Instant::now())
                            });
                            this.preset = PresetState::Applied {
                                name,
                                ignored_raw_wb,
                            };
                        }
                        Err(error) => {
                            this.preset = PresetState::Failed(format!("应用预设失败：{error}"));
                        }
                    }
                    cx.notify();
                })
            });
        })
        .detach();
    }

    fn open_export_dialog(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.can_export() {
            self.open_modal(ActiveModal::SingleExport, window, cx);
        }
    }

    fn choose_export(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.dialog_open || !matches!(self.active_modal, ActiveModal::SingleExport) {
            return;
        }
        let Some(loaded) = self.session.photo() else {
            return;
        };
        let source = loaded.path.clone();
        let photo = loaded.photo.clone();
        let settings = self.session.settings();
        let effect_seed = self.session.effect_seed();
        let auto_exposure_ev = self.session.effective_auto_exposure_ev();
        let format = self.export_format;
        let color_space = self.export_color_space;
        let rotation = self.session.rotation();
        let crop = self.session.crop();
        let stem = source.file_stem().unwrap_or_default().to_string_lossy();
        let suggestion = format!("{stem}-暗房.{}", format.extension());
        let selection = cx.prompt_for_new_path(dialog_directory(&source), Some(&suggestion));
        self.close_modal(cx);
        self.dialog_open = true;
        let photo_session = self.session.photo_session();
        let modal_revision = self.modal_revision;
        cx.notify();

        cx.spawn_in(window, async move |view, cx| {
            let result = match selection.await {
                Ok(Ok(path)) => Ok(path),
                Ok(Err(error)) => Err(format!("无法打开保存对话框：{error}")),
                Err(_) => Err("保存对话框意外关闭".into()),
            };
            let _ = cx.update(|window, cx| {
                view.update(cx, |this, cx| {
                    this.dialog_open = false;
                    cx.notify();
                    if this.session.photo_session() != photo_session
                        || this.modal_revision != modal_revision
                        || !this.can_export()
                    {
                        return;
                    }
                    let path = match result {
                        Ok(Some(path)) => path,
                        Ok(None) => return,
                        Err(error) => {
                            this.export = ExportState::Failed(error);
                            return;
                        }
                    };
                    let progress = Arc::new(ExportProgress::default());
                    let height = crop
                        .map_or_else(|| photo.rotated_dimensions(rotation).1, |rect| rect.height);
                    this.run_export_job(
                        ExportState::Single {
                            progress: progress.clone(),
                            height,
                        },
                        move || match export_photo(
                            &photo,
                            settings,
                            effect_seed,
                            auto_exposure_ev,
                            &source,
                            path,
                            format,
                            color_space,
                            rotation,
                            crop,
                            &progress,
                        ) {
                            Ok(path) => ExportState::CompleteSingle(path),
                            Err(_) if progress.is_cancelled() => {
                                ExportState::Cancelled("已取消导出".into())
                            }
                            Err(error) => ExportState::Failed(format!("导出失败：{error}")),
                        },
                        window,
                        cx,
                    );
                })
            });
        })
        .detach();
    }

    fn choose_display_profile(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.has_open_dialog() || self.display_profile_loading {
            return;
        }
        self.commit_edit_gesture(window, cx);
        self.dialog_open = true;
        self.display_profile_error = None;
        cx.notify();

        self.display_profile_request += 1;
        let revision = self.display_profile_request;
        let selection = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("选择显示器 ICC 配置".into()),
        });
        cx.spawn_in(window, async move |view, cx| {
            let result = match selection.await {
                Ok(Ok(paths)) => Ok(paths.and_then(|paths| paths.into_iter().next())),
                Ok(Err(error)) => Err(format!("无法打开文件选择器：{error}")),
                Err(_) => Err("文件选择器意外关闭".into()),
            };
            let _ = cx.update(|window, cx| {
                view.update(cx, |this, cx| {
                    this.dialog_open = false;
                    if this.display_profile_request == revision {
                        match result {
                            Ok(Some(path)) => {
                                if !is_icc_profile_path(&path) {
                                    this.display_profile_error =
                                        Some("请选择 .icc 或 .icm 显示器配置文件".into());
                                } else {
                                    this.load_display_profile(path, window, cx);
                                }
                            }
                            Ok(None) => {}
                            Err(error) => this.display_profile_error = Some(error),
                        }
                    }
                    cx.notify();
                })
            });
        })
        .detach();
    }

    fn load_display_profile(&mut self, path: PathBuf, window: &mut Window, cx: &mut Context<Self>) {
        let revision = self.display_profile_request;
        self.display_profile_loading = true;
        self.display_profile_error = None;
        cx.notify();

        let job = cx
            .background_executor()
            .spawn(async move { DisplayProfile::load(&path) });
        cx.spawn_in(window, async move |view, cx| {
            let result = job.await;
            let _ = cx.update(|window, cx| {
                view.update(cx, |this, cx| {
                    if this.display_profile_request != revision {
                        return;
                    }
                    this.display_profile_loading = false;
                    match result {
                        Ok(profile) => {
                            this.display_profile = Some(profile);
                            this.display_profile_error = None;
                            this.active_display_epoch += 1;
                            this.reconcile_preview(window, cx);
                        }
                        Err(error) => {
                            this.display_profile_error = Some(error);
                            cx.notify();
                        }
                    }
                })
            });
        })
        .detach();
    }

    fn reset_display_profile(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.has_open_dialog() {
            return;
        }
        let had_profile = self.display_profile.take().is_some();
        let had_error = self.display_profile_error.take().is_some();
        let was_loading = std::mem::replace(&mut self.display_profile_loading, false);
        if had_profile || had_error || was_loading {
            self.display_profile_request += 1;
            if had_profile {
                self.active_display_epoch += 1;
                self.reconcile_preview(window, cx);
            }
            cx.notify();
        }
    }
}

pub(super) fn render_image(
    mut image: RgbaImage,
    display_profile: Option<&DisplayProfile>,
) -> Arc<RenderImage> {
    if let Some(profile) = display_profile {
        profile.apply_rgba(&mut image);
    }
    for pixel in image.pixels_mut() {
        pixel.0.swap(0, 2);
    }
    Arc::new(RenderImage::new(vec![Frame::new(image)]))
}

#[allow(clippy::too_many_arguments)]
fn export_photo(
    photo: &Photo,
    settings: Settings,
    effect_seed: u64,
    auto_exposure_ev: f64,
    source: &Path,
    mut path: PathBuf,
    format: ExportFormat,
    color_space: OutputColorSpace,
    rotation: Rotation,
    crop: Option<CropRect>,
    progress: &ExportProgress,
) -> Result<PathBuf, String> {
    let needs_extension = path
        .extension()
        .is_none_or(|extension| extension.is_empty());
    if needs_extension {
        path.set_extension(format.extension());
    }
    if !format.accepts(&path) {
        return Err(format.extension_error().into());
    }

    let target = WriteTarget::resolve(&path).map_err(|error| error.message("输出"))?;
    let check_source = || {
        protect_source(source, &target).map_err(|error| match error {
            ProtectionError::Conflict => "请选择与原图不同的文件名".into(),
            ProtectionError::Io(error) => format!("无法检查输出路径 · {error}"),
        })
    };
    check_source()?;

    let engine = Engine::new_with_exposure(settings, effect_seed, auto_exposure_ev)?;
    // The save dialog could only confirm overwrite for the exact path it returned.
    photo
        .export_checked(
            &target,
            &engine,
            format,
            color_space,
            rotation,
            crop,
            !needs_extension,
            progress,
            check_source,
        )
        .map_err(String::from)?;
    Ok(path)
}

fn save_edit_record(record: &EditRecord, mut path: PathBuf) -> Result<PathBuf, String> {
    let replace_existing = is_edit_record_path(&path);
    if !replace_existing {
        path.as_mut_os_string().push(EDIT_RECORD_SUFFIX);
    }
    // The save dialog could only confirm overwrite for the exact path it returned.
    record.write(&path, replace_existing)?;
    Ok(path)
}

fn save_preset(preset: &EditPreset, source: &Path, mut path: PathBuf) -> Result<PathBuf, String> {
    let replace_existing = is_preset_path(&path);
    if !replace_existing {
        path.as_mut_os_string().push(PRESET_SUFFIX);
    }
    // The save dialog could only confirm overwrite for the exact path it returned.
    preset.write(&path, Some(source), replace_existing)?;
    Ok(path)
}

fn reset_settings_for_path(mut settings: Settings) -> Settings {
    let defaults = Settings::default();
    settings.auto_exposure = defaults.auto_exposure;
    settings.camera_ev = defaults.camera_ev;
    if settings.output_path == OutputPath::Print {
        settings.print_ev = defaults.print_ev;
        settings.print_exposure_compensation = defaults.print_exposure_compensation;
        settings.reset_filters();
        settings.preflash = defaults.preflash;
        settings.print_curve_morph = defaults.print_curve_morph;
        settings.spatial = defaults.spatial;
    } else {
        let enlarger_diffusion = settings.spatial.enlarger_diffusion;
        let print_glare_enabled = settings.spatial.print_glare_enabled;
        let print_glare_percent = settings.spatial.print_glare_percent;
        let print_glare_roughness = settings.spatial.print_glare_roughness;
        settings.spatial = defaults.spatial;
        settings.spatial.enlarger_diffusion = enlarger_diffusion;
        settings.spatial.print_glare_enabled = print_glare_enabled;
        settings.spatial.print_glare_percent = print_glare_percent;
        settings.spatial.print_glare_roughness = print_glare_roughness;
    }
    if scanner_bw_applicable(settings.output_path, FILM_INFOS[settings.film].kind) {
        settings.scanner = defaults.scanner;
    } else {
        settings.scanner.unsharp_enabled = defaults.scanner.unsharp_enabled;
        settings.scanner.unsharp_sigma = defaults.scanner.unsharp_sigma;
        settings.scanner.unsharp_amount = defaults.scanner.unsharp_amount;
    }
    settings
}

fn dialog_directory(path: &Path) -> &Path {
    path.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{edit::EditParameters, photo::RawWhiteBalance};

    fn export_jpeg(source: &Path, selected: PathBuf) -> Result<PathBuf, String> {
        let photo = Photo::open(source, InputEncoding::Srgb).unwrap();
        export_photo(
            &photo,
            Settings::default(),
            0,
            0.,
            source,
            selected,
            ExportFormat::Jpeg,
            OutputColorSpace::Srgb,
            Rotation::None,
            None,
            &ExportProgress::default(),
        )
    }

    #[test]
    fn export_checks_the_completed_name_before_encoding() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("photo.jpg");
        image::RgbImage::new(8, 6).save(&source).unwrap();
        let original = std::fs::read(&source).unwrap();
        assert_eq!(
            export_jpeg(&source, dir.path().join("photo")),
            Err("请选择与原图不同的文件名".into())
        );
        assert_eq!(std::fs::read(source).unwrap(), original);
    }

    #[test]
    fn export_never_replaces_an_unconfirmed_completed_name() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("photo.jpg");
        image::RgbImage::new(8, 6).save(&source).unwrap();
        let out = dir.path().join("copy.jpg");
        std::fs::write(&out, b"existing").unwrap();
        let error = export_jpeg(&source, dir.path().join("copy")).unwrap_err();
        assert_ne!(error, "请选择与原图不同的文件名");
        assert_eq!(std::fs::read(&out).unwrap(), b"existing");
        assert_eq!(export_jpeg(&source, out.clone()).unwrap(), out);
        assert_eq!(image::image_dimensions(out).unwrap(), (8, 6));
    }

    #[test]
    fn export_rejects_hard_links_to_the_source() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("photo.jpg");
        image::RgbImage::new(8, 6).save(&source).unwrap();
        let out = dir.path().join("copy.jpg");
        std::fs::hard_link(&source, &out).unwrap();
        assert_eq!(
            export_jpeg(&source, out),
            Err("请选择与原图不同的文件名".into())
        );
    }

    #[cfg(unix)]
    #[test]
    fn export_checks_parent_aliases_but_returns_the_display_path() {
        use std::os::unix::fs::symlink;
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("photo.jpg");
        image::RgbImage::new(8, 6).save(&source).unwrap();
        let alias = dir.path().join("alias");
        symlink(dir.path(), &alias).unwrap();
        assert_eq!(
            export_jpeg(&source, alias.join("photo.jpg")),
            Err("请选择与原图不同的文件名".into())
        );
        let out = export_jpeg(&source, alias.join("copy")).unwrap();
        assert_eq!(out, alias.join("copy.jpg"));
        assert!(dir.path().join("copy.jpg").is_file());
        let link = alias.join("loop.jpg");
        symlink(&link, &link).unwrap();
        assert!(
            export_jpeg(&source, link)
                .unwrap_err()
                .starts_with("无法检查输出路径")
        );
    }

    #[test]
    fn edit_save_only_replaces_the_exact_path_confirmed_by_the_dialog() {
        let directory = tempfile::tempdir().unwrap();
        let selected = directory.path().join("copy.v1");
        let expected = directory.path().join("copy.v1.spektrafilm.json");
        let mut record = EditRecord {
            source: directory.path().join("photo.png"),
            parameters: EditParameters {
                settings: Settings::default(),
                input: EditInput::Raster(InputEncoding::Srgb),
                rotation: Rotation::None,
                crop: None,
                effect_seed: 0,
            },
        };
        let saved = save_edit_record(&record, selected.clone()).unwrap();
        assert_eq!(saved, expected);
        assert!(!selected.exists());

        record.parameters.settings.camera_ev = 1.25;
        assert!(save_edit_record(&record, selected).is_err());
        let previous = EditRecord::read(&saved).unwrap();
        assert_eq!(previous.parameters.settings.camera_ev, 0.0);

        assert_eq!(save_edit_record(&record, saved.clone()).unwrap(), saved);
        let updated = EditRecord::read(&saved).unwrap();
        assert_eq!(updated.parameters.settings.camera_ev, 1.25);
    }

    #[test]
    fn preset_save_only_replaces_the_exact_path_confirmed_by_the_dialog() {
        let directory = tempfile::tempdir().unwrap();
        let source = directory.path().join("photo.png");
        let selected = directory.path().join("copy.v1");
        let expected = directory.path().join("copy.v1.spektrafilm-preset.json");
        let mut preset = EditPreset::from_parameters(EditParameters {
            settings: Settings::default(),
            input: EditInput::Raw(RawWhiteBalance::Daylight),
            rotation: Rotation::None,
            crop: None,
            effect_seed: 0,
        });
        let saved = save_preset(&preset, &source, selected.clone()).unwrap();
        assert_eq!(saved, expected);
        assert!(!selected.exists());

        preset.settings.camera_ev = 1.25;
        assert_eq!(
            save_preset(&preset, &source, selected),
            Err("预设目标已存在".into())
        );
        assert_eq!(EditPreset::read(&saved).unwrap().settings.camera_ev, 0.0);

        let confirmed = directory.path().join("copy.v1.SPEKTRAFILM-PRESET.JSON");
        std::fs::rename(&saved, &confirmed).unwrap();
        assert_eq!(
            save_preset(&preset, &source, confirmed.clone()).unwrap(),
            confirmed
        );
        assert_eq!(EditPreset::read(&confirmed).unwrap(), preset);
    }

    #[test]
    fn reset_settings_resets_print_advanced_in_print_mode_and_preserves_it_in_direct_scan() {
        use crate::engine::{
            FilmKind, PreflashSettings, PrintCurveMorphSettings, ScannerSettings, SpatialSettings,
        };

        let custom_preflash = PreflashSettings {
            exposure: 0.045,
            yellow: 12.0,
            magenta: -8.0,
        };
        let custom_morph = PrintCurveMorphSettings {
            gamma_factor: 1.25,
            gamma_factor_fast: 1.1,
            gamma_factor_slow: 0.9,
            gamma_factor_red: 1.04,
            gamma_factor_green: 0.96,
            gamma_factor_blue: 1.08,
            developer_exhaustion: 0.2,
        };
        let custom_camera_diffusion = crate::engine::DiffusionFilterSettings {
            enabled: true,
            family: DiffusionFilterFamily::ProMist,
            strength: 0.5,
            spatial_scale: 1.4,
            halo_warmth: 0.25,
        };
        let custom_enlarger_diffusion = crate::engine::DiffusionFilterSettings {
            enabled: true,
            family: DiffusionFilterFamily::CineBloom,
            strength: 0.75,
            spatial_scale: 1.2,
            halo_warmth: -0.3,
        };
        let custom_spatial = SpatialSettings {
            camera_diffusion: custom_camera_diffusion,
            halation_enabled: true,
            enlarger_diffusion: custom_enlarger_diffusion,
            print_glare_enabled: true,
            print_glare_percent: 0.12,
            print_glare_roughness: 1.1,
            ..SpatialSettings::default()
        };
        let custom_scanner = ScannerSettings {
            white_correction: true,
            black_correction: true,
            white_level: 0.92,
            black_level: 0.05,
            unsharp_enabled: true,
            unsharp_sigma: 1.4,
            unsharp_amount: 1.1,
        };

        let print_edited = Settings {
            film: 2,
            paper: 3,
            output_path: OutputPath::Print,
            auto_exposure: crate::engine::AutoExposureSettings {
                enabled: false,
                method: MeteringMethod::HighlightWeighted,
            },
            camera_ev: 1.5,
            print_ev: -0.75,
            print_exposure_compensation: false,
            yellow: 10.0,
            magenta: -5.0,
            preflash: custom_preflash,
            print_curve_morph: custom_morph,
            spatial: custom_spatial,
            scanner: custom_scanner,
        };
        assert_eq!(FILM_INFOS[print_edited.film].kind, FilmKind::Negative);
        let print_reset = reset_settings_for_path(print_edited);
        assert_eq!(print_reset.film, 2);
        assert_eq!(print_reset.paper, 3);
        assert_eq!(print_reset.output_path, OutputPath::Print);
        assert_eq!(
            print_reset.auto_exposure,
            crate::engine::AutoExposureSettings::default()
        );
        assert_eq!(print_reset.camera_ev, 0.0);
        assert_eq!(print_reset.print_ev, 0.0);
        assert!(print_reset.print_exposure_compensation);
        assert_eq!(print_reset.yellow, 0.0);
        assert_eq!(print_reset.magenta, 0.0);
        assert_eq!(print_reset.preflash, PreflashSettings::default());
        assert_eq!(
            print_reset.print_curve_morph,
            PrintCurveMorphSettings::default()
        );
        assert_eq!(print_reset.spatial, SpatialSettings::default());
        assert_eq!(print_reset.scanner, ScannerSettings::default());

        // Negative DirectScan preserves inactive print and B/W scanner fields, while resetting USM.
        let scan_edited = Settings {
            output_path: OutputPath::DirectScan,
            ..print_edited
        };
        let scan_reset = reset_settings_for_path(scan_edited);
        assert_eq!(scan_reset.output_path, OutputPath::DirectScan);
        assert_eq!(scan_reset.camera_ev, 0.0);
        assert_eq!(scan_reset.print_ev, -0.75);
        assert!(!scan_reset.print_exposure_compensation);
        assert_eq!(scan_reset.yellow, 10.0);
        assert_eq!(scan_reset.magenta, -5.0);
        assert_eq!(scan_reset.preflash, custom_preflash);
        assert_eq!(scan_reset.print_curve_morph, custom_morph);
        let expected_direct_scan_spatial = SpatialSettings {
            enlarger_diffusion: custom_enlarger_diffusion,
            print_glare_enabled: true,
            print_glare_percent: 0.12,
            print_glare_roughness: 1.1,
            ..SpatialSettings::default()
        };
        assert_eq!(scan_reset.spatial, expected_direct_scan_spatial);
        assert_eq!(
            scan_reset.scanner,
            ScannerSettings {
                white_correction: true,
                black_correction: true,
                white_level: 0.92,
                black_level: 0.05,
                ..ScannerSettings::default()
            }
        );

        // Positive DirectScan resets all scanner fields (both B/W and USM) while preserving print fields.
        let positive_film = FILM_INFOS
            .iter()
            .position(|film| film.kind == FilmKind::Positive)
            .unwrap();
        let positive_scan_edited = Settings {
            film: positive_film,
            output_path: OutputPath::DirectScan,
            ..print_edited
        };
        let positive_scan_reset = reset_settings_for_path(positive_scan_edited);
        assert_eq!(positive_scan_reset.film, positive_film);
        assert_eq!(positive_scan_reset.output_path, OutputPath::DirectScan);
        assert_eq!(positive_scan_reset.camera_ev, 0.0);
        assert_eq!(positive_scan_reset.print_ev, -0.75);
        assert_eq!(positive_scan_reset.preflash, custom_preflash);
        assert_eq!(positive_scan_reset.print_curve_morph, custom_morph);
        assert_eq!(positive_scan_reset.spatial, expected_direct_scan_spatial);
        assert_eq!(positive_scan_reset.scanner, ScannerSettings::default());
    }

    #[test]
    fn dialog_directory_falls_back_to_current_directory() {
        assert_eq!(dialog_directory(Path::new("photo.png")), Path::new("."));
        assert_eq!(
            dialog_directory(Path::new("rolls/photo.png")),
            Path::new("rolls")
        );
    }
}
