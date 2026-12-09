mod canvas;
mod crop;
mod filmstrip;
mod layout;
mod load;
mod modals;

use crate::{
    batch::{BatchProgress, BatchReport},
    contact_sheet::{ContactSheetProgress, ContactSheetReport},
};
use crate::{
    edit::{
        EditHistory, EditInput, EditParameters, EditPreset, EditRecord, PRESET_SUFFIX,
        is_edit_record_path, is_preset_path,
    },
    engine::{
        DiffusionFilterFamily, Engine, FILM_INFOS, OutputColorSpace, OutputPath, PAPER_INFOS,
        Settings,
    },
    photo::{
        CropRect, DisplayProfile, ExportFormat, ExportProgress, InputColor, InputEncoding,
        MeteringMethod, Photo, RawWhiteBalance, Rotation,
    },
};
use canvas::CanvasState;
use crop::CropEditor;
use filmstrip::{PendingMetadata, RollSession};
use gpui::{Context, FocusHandle, PathPromptOptions, Point, RenderImage, ScrollHandle, Window};
use image::{Frame, RgbaImage};
use layout::{
    FilmCategory, PaperCategory, is_icc_profile_path, next_effect_seed,
    print_advanced_controls_disabled_transition, scanner_bw_applicable,
    scanner_controls_disabled_transition, spatial_controls_disabled_transition, sync_film_category,
    sync_paper_category,
};
use load::{LoadInput, LoadOutcome, LoadQueue, LoadRequest, LoadedPhoto};
use modals::{ActiveModal, BatchExportDialogState, ContactSheetDialogState};
use std::{
    cell::Cell,
    collections::HashMap,
    path::{Path, PathBuf},
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

const PREVIEW_MAX_SIDE: u32 = 800;
const DEFAULT_CUSTOM_WHITE_BALANCE: (u16, i16) = (5500, 0);
const EDIT_RECORD_SUFFIX: &str = ".spektrafilm.json";

pub(crate) struct Darkroom {
    focus: FocusHandle,
    photo: Option<LoadedPhoto>,
    photo_session: u64,
    encoding: InputEncoding,
    settings: Settings,
    effect_seed: u64,
    film_category: FilmCategory,
    paper_category: PaperCategory,
    film_list_scroll: ScrollHandle,
    paper_list_scroll: ScrollHandle,
    history: EditHistory,
    dragging_slider: Option<Rc<Cell<bool>>>,
    view_mode: ViewMode,
    compare_held: bool,
    canvas: CanvasState,
    rotation: Rotation,
    crop: Option<CropRect>,
    cropped_original: Option<Arc<RenderImage>>,
    crop_editor: Option<CropEditor>,
    presets_expanded: bool,
    print_advanced_expanded: bool,
    print_rgb_gamma_expanded: bool,
    spatial_expanded: bool,
    scanner_expanded: bool,
    metering_picker_open: bool,
    metered_ev: Option<f64>,
    export_format: ExportFormat,
    export_color_space: OutputColorSpace,
    active_modal: ActiveModal,
    modal_revision: u64,
    contact_dialog: ContactSheetDialogState,
    batch_dialog: BatchExportDialogState,
    export_revision: u64,
    roll: Option<RollSession>,
    roll_revision: u64,
    roll_scanning: bool,
    thumb_workers: usize,
    metadata_saves: HashMap<PathBuf, Arc<PendingMetadata>>,
    display_profile: Option<Arc<DisplayProfile>>,
    display_profile_loading: bool,
    display_profile_error: Option<String>,
    display_profile_revision: u64,
    dialog_open: bool,

    loads: LoadQueue,
    load_running: bool,
    load_error: Option<String>,
    missing_edit: Option<EditRecord>,
    custom_white_balance: (u16, i16),

    processed: Option<Arc<RenderImage>>,
    preview_revision: u64,
    preview_pending: bool,
    preview_running: bool,
    preview_cancel: Option<Arc<AtomicBool>>,
    preview_error: Option<String>,

    export: ExportState,
    edit_save: EditSaveState,
    preset: PresetState,
}

enum OpenSelection {
    File,
    Relocate(Box<EditParameters>),
}

#[derive(Clone, Copy, Eq, Hash, PartialEq)]
enum ViewMode {
    Original,
    Processed,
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
                this.set_compare_held(false, cx);
                this.commit_edit_gesture(cx);
                if this.stop_canvas_drag() {
                    cx.notify();
                }
            }
        })
        .detach();

        cx.on_release(|this, _| {
            // The last click may still be in the metadata debounce when the window closes.
            for pending in this.metadata_saves.values() {
                let _ = pending.save();
            }
        })
        .detach();

        let settings = Settings::default();
        let mut this = Self {
            focus,
            photo: None,
            photo_session: 0,
            encoding: InputEncoding::Srgb,
            settings,
            effect_seed: 0,
            film_category: FilmCategory::of(&FILM_INFOS[settings.film]),
            paper_category: PaperCategory::of(&PAPER_INFOS[settings.paper]),
            film_list_scroll: ScrollHandle::new(),
            paper_list_scroll: ScrollHandle::new(),
            history: EditHistory::default(),
            dragging_slider: None,
            view_mode: ViewMode::Processed,
            compare_held: false,
            canvas: CanvasState::default(),
            rotation: Rotation::None,
            crop: None,
            cropped_original: None,
            crop_editor: None,
            presets_expanded: false,
            print_advanced_expanded: false,
            print_rgb_gamma_expanded: false,
            spatial_expanded: false,
            scanner_expanded: false,
            metering_picker_open: false,
            metered_ev: None,
            export_format: ExportFormat::Tiff16,
            export_color_space: OutputColorSpace::Srgb,
            active_modal: ActiveModal::None,
            modal_revision: 0,
            contact_dialog: ContactSheetDialogState::default(),
            batch_dialog: BatchExportDialogState::default(),
            export_revision: 0,
            roll: None,
            roll_revision: 0,
            roll_scanning: false,
            thumb_workers: 0,
            metadata_saves: HashMap::new(),
            display_profile: None,
            display_profile_loading: false,
            display_profile_error: None,
            display_profile_revision: 0,
            dialog_open: false,
            loads: LoadQueue::default(),
            load_running: false,
            load_error: None,
            missing_edit: None,
            custom_white_balance: DEFAULT_CUSTOM_WHITE_BALANCE,
            processed: None,
            preview_revision: 0,
            preview_pending: false,
            preview_running: false,
            preview_cancel: None,
            preview_error: None,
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
        !self.has_open_dialog() && self.loads.pending().is_none() && self.missing_edit.is_some()
    }

    fn choose_relocation(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(record) = self.missing_edit.as_ref().filter(|_| self.can_relocate()) {
            self.choose_input_file(
                OpenSelection::Relocate(Box::new(record.parameters)),
                window,
                cx,
            );
        }
    }

    fn cancel_relocation(&mut self, cx: &mut Context<Self>) {
        if self.can_relocate() {
            self.missing_edit = None;
            self.load_error = None;
            cx.notify();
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
        self.commit_edit_gesture(cx);
        self.dialog_open = true;
        self.load_error = None;
        cx.notify();

        let roll_revision = self.roll_revision;
        let open_revision = self.loads.open_revision();
        let selection = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some(
                match action {
                    OpenSelection::File => "打开照片、编辑记录或预设",
                    OpenSelection::Relocate(_) => "重新定位原片",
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
                    if this.roll_revision == roll_revision
                        && (matches!(action, OpenSelection::File)
                            || this.loads.open_revision() == open_revision)
                    {
                        match (action, result) {
                            (OpenSelection::File, Ok(Some(path))) => this.load(path, window, cx),
                            (OpenSelection::Relocate(parameters), Ok(Some(path))) => {
                                this.commit_edit_gesture(cx);
                                this.loads.relocate(path, *parameters, Instant::now());
                                this.start_load(window, cx);
                            }
                            (_, Ok(None)) => {}
                            (_, Err(error)) => this.load_error = Some(error),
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
        if let Some(request) = self.loads.pending()
            && !self.loads.accepts_photo_edit()
        {
            if request
                .selectable_encoding()
                .is_some_and(|selected| selected != encoding)
            {
                self.queue_open(request.path.clone(), encoding, window, cx);
            }
        } else if self
            .photo
            .as_ref()
            .is_some_and(|loaded| matches!(loaded.photo.input_color, InputColor::Assumed(_)))
        {
            self.select_edit_input(EditInput::Raster(encoding), window, cx);
        } else if self.encoding != encoding {
            self.encoding = encoding;
            cx.notify();
        }
    }

    fn selected_encoding(&self) -> InputEncoding {
        self.loads
            .pending()
            .and_then(LoadRequest::selectable_encoding)
            .unwrap_or(self.encoding)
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
                self.load_error = Some(
                    if self.has_open_dialog() {
                        "请先关闭当前对话框后再应用预设"
                    } else if self.crop_editor.is_some() {
                        "请先完成裁切，再应用预设"
                    } else if matches!(self.preset, PresetState::Saving | PresetState::Loading) {
                        "请等待当前预设操作完成后再应用预设"
                    } else if self.photo.is_none() && self.loads.pending().is_none() {
                        "请先打开照片，再应用预设"
                    } else {
                        "请等待当前照片加载完成后再应用预设"
                    }
                    .into(),
                );
                cx.notify();
            }
            return;
        }
        let encoding = self.selected_encoding();
        if let Some(index) = self.roll_frame_index(&path) {
            self.select_roll_frame(index, window, cx);
            return;
        }
        self.close_roll(window, cx);
        self.missing_edit = None;
        self.queue_open(path, encoding, window, cx);
    }

    fn queue_open(
        &mut self,
        path: PathBuf,
        encoding: InputEncoding,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.commit_edit_gesture(cx);
        if self.loads.pending().is_some() && self.loads.accepts_photo_edit() {
            // The displayed photo may remain if the new file fails to open.
            self.reconcile_applied_input();
        }
        self.loads.open(path, encoding, Instant::now());
        self.load_error = None;
        self.start_load(window, cx);
        cx.notify();
    }

    fn raw_white_balance(&self) -> Option<RawWhiteBalance> {
        let EditInput::Raw(applied) = self.photo.as_ref()?.input else {
            return None;
        };
        Some(self.loads.white_balance(applied))
    }

    fn custom_white_balance(&self) -> (u16, i16) {
        match self.raw_white_balance() {
            Some(RawWhiteBalance::Custom { kelvin, tint }) => (kelvin, tint),
            _ => self.custom_white_balance,
        }
    }

    fn remember_custom_white_balance(&mut self, input: EditInput) {
        if let EditInput::Raw(RawWhiteBalance::Custom { kelvin, tint }) = input {
            self.custom_white_balance = (kelvin, tint);
        }
    }

    fn reconcile_applied_input(&mut self) {
        if let Some(loaded) = &self.photo {
            let input = loaded.input;
            self.history.reconcile_failed_input(input);
            self.remember_custom_white_balance(input);
        }
    }

    fn edit_parameters(&self) -> Option<EditParameters> {
        let loaded = self.photo.as_ref()?;
        let input = match (&loaded.photo.input_color, loaded.input) {
            (InputColor::Assumed(applied), _) => {
                EditInput::Raster(self.loads.input_encoding(*applied))
            }
            (_, EditInput::Raw(applied)) => EditInput::Raw(self.loads.white_balance(applied)),
            (_, input) => input,
        };
        Some(EditParameters {
            settings: self.settings,
            input,
            rotation: self.rotation,
            crop: self.crop,
            effect_seed: self.effect_seed,
        })
    }

    fn begin_edit_gesture(&mut self, dragging: Rc<Cell<bool>>, cx: &mut Context<Self>) {
        self.commit_edit_gesture(cx);
        dragging.set(true);
        self.dragging_slider = Some(dragging);
        self.history.begin_gesture();
    }

    fn commit_edit_gesture(&mut self, cx: &mut Context<Self>) {
        if let Some(dragging) = self.dragging_slider.take() {
            dragging.set(false);
            if let Some(after) = self.edit_parameters()
                && self.history.commit_gesture(after)
            {
                cx.notify();
            }
        }
    }

    fn record_history(&mut self) {
        if let Some(next) = self.edit_parameters() {
            self.history.record(next);
        }
    }

    fn can_navigate_history(&self) -> bool {
        self.photo.is_some()
            && !self.has_open_dialog()
            && !self.roll_frame_unsettled()
            && self.loads.accepts_photo_edit()
    }

    fn can_undo(&self) -> bool {
        self.can_navigate_history() && self.history.can_undo()
    }

    fn can_redo(&self) -> bool {
        self.can_navigate_history() && self.history.can_redo()
    }

    fn undo(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.commit_edit_gesture(cx);
        if self.can_undo()
            && let Some(parameters) = self.history.undo()
        {
            self.restore_edit(parameters, window, cx);
        }
    }

    fn redo(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.commit_edit_gesture(cx);
        if self.can_redo()
            && let Some(parameters) = self.history.redo()
        {
            self.restore_edit(parameters, window, cx);
        }
    }

    fn restore_edit(
        &mut self,
        parameters: EditParameters,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let old_rotation = self.rotation;
        let old_crop = self.crop;
        let old_active_rotation = self.active_rotation();
        let old_active_crop = self.active_crop();
        self.crop_editor = None;
        self.rotation = parameters.rotation;
        self.crop = parameters.crop;
        if old_rotation != self.rotation || old_crop != self.crop {
            self.refresh_metered_ev();
        }
        let reframe =
            old_active_rotation != self.active_rotation() || old_active_crop != self.active_crop();
        if reframe {
            self.refresh_cropped_original(window, cx);
            self.invalidate_crop_view(window);
        }

        self.remember_custom_white_balance(parameters.input);
        let input_changed = self.queue_edit_input(parameters.input);
        let settings_changed = self.settings != parameters.settings;
        let seed_changed = self.effect_seed != parameters.effect_seed;
        self.effect_seed = parameters.effect_seed;
        self.set_settings(parameters.settings, window);
        if reframe || settings_changed || seed_changed {
            self.request_preview(window, cx);
        }
        if reframe {
            self.update_canvas(window, cx);
        }
        if input_changed {
            self.refresh_edit_input(window, cx);
        }
        cx.notify();
    }

    fn active_rotation(&self) -> Rotation {
        self.crop_editor
            .as_ref()
            .map_or(self.rotation, |editor| editor.rotation)
    }

    fn active_crop(&self) -> Option<CropRect> {
        self.crop.filter(|_| self.crop_editor.is_none())
    }

    fn active_rect(&self) -> Option<CropRect> {
        let loaded = self.photo.as_ref()?;
        Some(
            self.active_crop()
                .unwrap_or_else(|| loaded.photo.rotated_full_rect(self.active_rotation())),
        )
    }

    fn needs_transformed_original(&self) -> bool {
        self.active_crop().is_some() || self.active_rotation() != Rotation::None
    }

    fn toggle_presets_expanded(&mut self, cx: &mut Context<Self>) {
        self.presets_expanded = !self.presets_expanded;
        cx.notify();
    }

    fn toggle_print_advanced_expanded(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.commit_edit_gesture(cx);
        self.print_advanced_expanded = !self.print_advanced_expanded;
        if !self.print_advanced_expanded {
            window.focus(&self.focus);
        }
        cx.notify();
    }

    fn toggle_print_rgb_gamma_expanded(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.settings.output_path == OutputPath::DirectScan {
            return;
        }
        self.commit_edit_gesture(cx);
        self.print_rgb_gamma_expanded = !self.print_rgb_gamma_expanded;
        if !self.print_rgb_gamma_expanded {
            window.focus(&self.focus);
        }
        cx.notify();
    }

    fn toggle_spatial_expanded(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.commit_edit_gesture(cx);
        self.spatial_expanded = !self.spatial_expanded;
        if !self.spatial_expanded {
            window.focus(&self.focus);
        }
        cx.notify();
    }

    fn toggle_scanner_expanded(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.commit_edit_gesture(cx);
        self.scanner_expanded = !self.scanner_expanded;
        if !self.scanner_expanded {
            window.focus(&self.focus);
        }
        cx.notify();
    }

    fn refresh_metered_ev(&mut self) {
        self.metered_ev = self.photo.as_ref().and_then(|loaded| {
            loaded
                .photo
                .measure_auto_exposure(self.rotation, self.crop, self.settings.auto_exposure.method)
                .ok()
        });
    }

    pub(super) fn effective_auto_exposure_ev(&self) -> f64 {
        if self.settings.auto_exposure.enabled {
            self.metered_ev.unwrap_or(0.0)
        } else {
            0.0
        }
    }

    fn select_metering_method(
        &mut self,
        method: MeteringMethod,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.settings.auto_exposure.method != method {
            self.commit_edit_gesture(cx);
            let mut settings = self.settings;
            settings.auto_exposure.method = method;
            self.set_settings(settings, window);
            self.record_history();
            if self.settings.auto_exposure.enabled {
                self.request_preview(window, cx);
            } else {
                cx.notify();
            }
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
        self.commit_edit_gesture(cx);
        let mut settings = self.settings;
        settings.auto_exposure.enabled = !settings.auto_exposure.enabled;
        self.set_settings(settings, window);
        if settings.auto_exposure.enabled && self.metered_ev.is_none() {
            self.refresh_metered_ev();
        }
        self.record_history();
        self.request_preview(window, cx);
    }

    fn can_edit_crop(&self) -> bool {
        self.photo.is_some()
            && !self.has_open_dialog()
            && !self.roll_frame_unsettled()
            && self.loads.accepts_photo_edit()
    }

    fn enter_crop_mode(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.can_edit_crop() || self.crop_editor.is_some() {
            return;
        }
        self.commit_edit_gesture(cx);
        let Some(rect) = self.active_rect() else {
            return;
        };
        self.crop_editor = Some(CropEditor::new(rect, self.rotation));
        self.canvas.reset_framing();
        window.focus(&self.focus);
        if self.crop.is_some() {
            self.refresh_cropped_original(window, cx);
            self.invalidate_crop_view(window);
            self.request_preview(window, cx);
        }
        self.update_canvas(window, cx);
    }

    fn rotate_crop_draft(&mut self, clockwise: bool, window: &mut Window, cx: &mut Context<Self>) {
        if !self.can_edit_crop() {
            return;
        }
        let (Some(loaded), Some(editor)) = (&self.photo, &mut self.crop_editor) else {
            return;
        };
        let (width, height) = loaded.photo.rotated_dimensions(editor.rotation);
        if clockwise {
            editor.rotate_cw([width, height]);
        } else {
            editor.rotate_ccw([width, height]);
        }
        self.refresh_cropped_original(window, cx);
        self.invalidate_crop_view(window);
        self.request_preview(window, cx);
        self.update_canvas(window, cx);
    }

    fn apply_crop_mode(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.can_edit_crop() {
            return;
        }
        let (Some(loaded), Some(editor)) = (&self.photo, &self.crop_editor) else {
            return;
        };
        let rotation = editor.rotation;
        let (width, height) = loaded.photo.rotated_dimensions(rotation);
        match editor.draft.validate_for(width, height) {
            Ok(crop) => self.finish_crop(rotation, crop, window, cx),
            Err(error) => {
                self.load_error = Some(error);
                cx.notify();
            }
        }
    }

    fn cancel_crop_mode(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.crop_editor.is_some() {
            self.finish_crop(self.rotation, self.crop, window, cx);
        }
    }

    fn reset_crop(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.can_edit_crop() {
            return;
        }
        self.commit_edit_gesture(cx);
        if let Some(editor) = &mut self.crop_editor {
            if let Some(loaded) = &self.photo {
                let rotation_changed = editor.rotation != Rotation::None;
                editor.reset(loaded.photo.rotated_full_rect(Rotation::None));
                if rotation_changed {
                    self.refresh_cropped_original(window, cx);
                    self.invalidate_crop_view(window);
                    self.request_preview(window, cx);
                    self.update_canvas(window, cx);
                } else {
                    cx.notify();
                }
            }
        } else if self.crop.is_some() || self.rotation != Rotation::None {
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
        let old_active_rotation = self.active_rotation();
        let old_active_crop = self.active_crop();
        self.crop_editor = None;
        let changed = self.rotation != next_rotation || self.crop != next_crop;
        if changed {
            self.commit_edit_gesture(cx);
            self.rotation = next_rotation;
            self.crop = next_crop;
            self.refresh_metered_ev();
            self.record_history();
        }
        let view_changed = old_active_rotation != next_rotation || old_active_crop != next_crop;
        if view_changed {
            self.refresh_cropped_original(window, cx);
            self.invalidate_crop_view(window);
            self.request_preview(window, cx);
        }
        self.update_canvas(window, cx);
    }

    fn invalidate_crop_view(&mut self, window: &mut Window) {
        self.canvas.reset_framing();
        self.canvas.invalidate(true, window);
        if let Some(old) = self.processed.take() {
            let _ = window.drop_image(old);
        }
    }

    fn refresh_cropped_original(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(old) = self.cropped_original.take() {
            let _ = window.drop_image(old);
        }
        let rotation = self.active_rotation();
        let crop = self.active_crop();
        if crop.is_none() && rotation == Rotation::None {
            return;
        }
        let Some(loaded) = &self.photo else {
            return;
        };
        let photo = loaded.photo.clone();
        let revision = loaded.revision;
        let display_profile = self.display_profile.clone();
        let profile_revision = self.display_profile_revision;
        let job = cx.background_executor().spawn(async move {
            photo
                .preview_cancellable(
                    PREVIEW_MAX_SIDE,
                    rotation,
                    crop,
                    None,
                    &AtomicBool::new(false),
                )
                .map(|image| render_image(image, display_profile.as_deref()))
        });
        cx.spawn_in(window, async move |view, cx| {
            let overview = job.await;
            let _ = cx.update(|window, cx| {
                view.update(cx, |this, cx| {
                    if this.active_rotation() == rotation
                        && this.active_crop() == crop
                        && this.display_profile_revision == profile_revision
                        && this
                            .photo
                            .as_ref()
                            .is_some_and(|loaded| loaded.revision == revision)
                        && this.cropped_original.is_none()
                    {
                        this.cropped_original = overview;
                        this.start_preview(window, cx);
                        cx.notify();
                    }
                })
            });
        })
        .detach();
    }

    fn select_edit_input(&mut self, input: EditInput, window: &mut Window, cx: &mut Context<Self>) {
        self.commit_edit_gesture(cx);
        if self.queue_edit_input(input) {
            self.record_history();
            self.refresh_edit_input(window, cx);
        }
    }

    fn queue_edit_input(&mut self, input: EditInput) -> bool {
        let Some(loaded) = &self.photo else {
            return false;
        };
        let now = Instant::now();
        let changed = match (input, loaded.input, &loaded.photo.input_color) {
            (EditInput::Raw(balance), EditInput::Raw(applied), _) => self
                .loads
                .select_white_balance(&loaded.path, applied, balance, now),
            (EditInput::Raster(encoding), _, InputColor::Assumed(applied)) => self
                .loads
                .select_input_encoding(&loaded.path, *applied, encoding, now),
            _ => false,
        };
        if changed {
            self.remember_custom_white_balance(input);
        }
        changed
    }

    fn refresh_edit_input(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.load_error = None;
        self.start_load(window, cx);
        self.start_preview(window, cx);
        self.start_detail(window, cx);
        cx.notify();
    }

    fn start_load(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.load_running {
            return;
        }
        let Some(request) = self.loads.pending() else {
            return;
        };

        self.load_running = true;
        let now = Instant::now();
        if request.ready_at > now {
            let delay = cx.background_executor().timer(request.ready_at - now);
            cx.spawn_in(window, async move |view, cx| {
                delay.await;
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
        }
        let request = request.clone();
        let revision = request.revision;
        let job = cx
            .background_executor()
            .spawn(async move { request.decode() });
        cx.spawn_in(window, async move |view, cx| {
            let result = job.await;
            let _ = cx.update(|window, cx| {
                view.update(cx, |this, cx| {
                    this.load_running = false;

                    let Some(request) = this.loads.finish(revision) else {
                        this.start_load(window, cx);
                        cx.notify();
                        return;
                    };
                    let result = result.and_then(|outcome| {
                        // Same-photo reloads retain draft and history coordinates.
                        if request.input.is_photo_edit()
                            && let LoadOutcome::Photo(next, _) = &outcome
                            && this.photo.as_ref().is_some_and(|current| {
                                current.photo.rotated_full_rect(Rotation::None)
                                    != next.photo.rotated_full_rect(Rotation::None)
                            })
                        {
                            return Err("原片尺寸已改变，请重新打开照片".into());
                        }
                        Ok(outcome)
                    });
                    match result {
                        Ok(LoadOutcome::Photo(photo, parameters)) => {
                            this.apply_photo(photo, request.input, parameters, window, cx);
                        }
                        Ok(LoadOutcome::MissingSource(record)) => {
                            this.missing_edit = Some(record);
                            this.start_preview(window, cx);
                        }
                        Err(error) => {
                            if matches!(
                                request.input,
                                LoadInput::WhiteBalance(_) | LoadInput::InputEncoding(_)
                            ) {
                                this.reconcile_applied_input();
                            }
                            this.load_error = Some(error);
                            this.start_preview(window, cx);
                        }
                    }
                    this.complete_deferred_switch(window, cx);
                    this.update_canvas(window, cx);
                })
            });
        })
        .detach();
    }

    fn apply_photo(
        &mut self,
        mut photo: LoadedPhoto,
        request: LoadInput,
        parameters: Option<EditParameters>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let opened = !request.is_photo_edit();
        let roll_frame = matches!(request, LoadInput::RollFrame { .. });
        let restored = parameters.is_some();
        if roll_frame && !restored {
            self.set_settings(Settings::default(), window);
        }
        if opened {
            self.photo_session += 1;
            self.commit_edit_gesture(cx);
            let rotation = parameters.map_or(Rotation::None, |parameters| parameters.rotation);
            let crop = parameters.and_then(|parameters| parameters.crop);
            let different_file = self.photo.as_ref().is_none_or(|old| old.path != photo.path);
            if different_file {
                self.view_mode = ViewMode::Processed;
            }
            let next_rect = crop.unwrap_or_else(|| photo.photo.rotated_full_rect(rotation));
            if different_file
                || self.active_rect() != Some(next_rect)
                || self.active_rotation() != rotation
                || self.crop_editor.is_some()
            {
                self.canvas.reset_framing();
            }
            self.rotation = rotation;
            self.crop = crop;
            self.effect_seed = parameters.map_or(0, |parameters| parameters.effect_seed);
            self.crop_editor = None;
            self.custom_white_balance = DEFAULT_CUSTOM_WHITE_BALANCE;
        }
        if let Some(parameters) = parameters {
            self.set_settings(parameters.settings, window);
            if let EditInput::Raster(encoding) = parameters.input {
                self.encoding = encoding;
            }
            self.missing_edit = None;
        } else if let LoadInput::File(encoding)
        | LoadInput::InputEncoding(encoding)
        | LoadInput::RollFrame { encoding, .. } = request
        {
            self.encoding = encoding;
        }
        self.remember_custom_white_balance(photo.input);
        if opened {
            self.history.reset(EditParameters {
                settings: self.settings,
                input: photo.input,
                rotation: self.rotation,
                crop: self.crop,
                effect_seed: self.effect_seed,
            });
        }
        if self.display_profile.is_some() {
            photo.original =
                render_image(photo.original_srgb.clone(), self.display_profile.as_deref());
        }
        self.canvas.invalidate(true, window);
        if let Some(old) = self.photo.replace(photo) {
            let _ = window.drop_image(old.original);
        }
        if roll_frame {
            self.restore_roll_frame_history(restored);
        }
        self.refresh_metered_ev();
        self.refresh_cropped_original(window, cx);
        if let Some(old) = self.processed.take() {
            let _ = window.drop_image(old);
        }
        self.request_preview(window, cx);
    }

    fn select_material(
        &mut self,
        paper: bool,
        index: usize,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if paper && self.settings.output_path == OutputPath::DirectScan {
            return;
        }
        self.commit_edit_gesture(cx);
        let mut settings = self.settings;
        if paper && settings.paper != index {
            settings.paper = index;
            settings.reset_filters();
        } else if !paper && settings.film != index {
            settings.select_film(index);
        }
        if settings != self.settings {
            self.set_settings(settings, window);
            self.record_history();
            self.request_preview(window, cx);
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
        if self.settings.output_path == OutputPath::DirectScan {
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
        self.commit_edit_gesture(cx);
        if self.settings.output_path != path {
            let settings = Settings {
                output_path: path,
                ..self.settings
            };
            self.set_settings(settings, window);
            self.record_history();
            self.request_preview(window, cx);
        }
    }

    fn set_settings(&mut self, settings: Settings, window: &mut Window) {
        if (self.settings.output_path == OutputPath::Print
            && settings.output_path == OutputPath::DirectScan)
            || spatial_controls_disabled_transition(
                self.settings.spatial,
                settings.spatial,
                self.settings.output_path,
                settings.output_path,
            )
            || print_advanced_controls_disabled_transition(
                self.settings.preflash,
                settings.preflash,
                self.settings.output_path,
                settings.output_path,
            )
            || scanner_controls_disabled_transition(self.settings, settings)
        {
            window.focus(&self.focus);
        }
        let next_film_category = sync_film_category(
            self.film_category,
            self.settings.film,
            settings.film,
            &FILM_INFOS,
        );
        if next_film_category != self.film_category {
            self.film_category = next_film_category;
            self.film_list_scroll.set_offset(Point::default());
        }
        let next_paper_category = sync_paper_category(
            self.paper_category,
            self.settings.paper,
            settings.paper,
            &PAPER_INFOS,
        );
        if next_paper_category != self.paper_category {
            self.paper_category = next_paper_category;
            self.paper_list_scroll.set_offset(Point::default());
        }
        let metering_method_changed =
            self.settings.auto_exposure.method != settings.auto_exposure.method;
        self.settings = settings;
        if metering_method_changed {
            self.refresh_metered_ev();
        }
    }

    fn reset_settings(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.commit_edit_gesture(cx);
        let settings = reset_settings_for_path(self.settings);
        if self.settings != settings {
            self.set_settings(settings, window);
            self.record_history();
            self.request_preview(window, cx);
        }
    }

    fn toggle_print_exposure_compensation(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.settings.output_path == OutputPath::DirectScan {
            return;
        }
        self.commit_edit_gesture(cx);
        self.settings.print_exposure_compensation = !self.settings.print_exposure_compensation;
        self.record_history();
        self.request_preview(window, cx);
    }

    fn toggle_spatial_bypass(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.commit_edit_gesture(cx);
        let mut settings = self.settings;
        settings.spatial.bypass = !settings.spatial.bypass;
        self.set_settings(settings, window);
        self.record_history();
        self.request_preview(window, cx);
    }

    fn select_film_format(&mut self, mm: f64, window: &mut Window, cx: &mut Context<Self>) {
        if self.settings.spatial.bypass || self.settings.spatial.film_format_mm == mm {
            return;
        }
        self.commit_edit_gesture(cx);
        let mut settings = self.settings;
        settings.spatial.film_format_mm = mm;
        self.set_settings(settings, window);
        self.record_history();
        self.request_preview(window, cx);
    }

    fn toggle_camera_diffusion(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.settings.spatial.bypass {
            return;
        }
        self.commit_edit_gesture(cx);
        let mut settings = self.settings;
        settings.spatial.camera_diffusion.enabled = !settings.spatial.camera_diffusion.enabled;
        self.set_settings(settings, window);
        self.record_history();
        self.request_preview(window, cx);
    }

    fn select_camera_diffusion_family(
        &mut self,
        family: DiffusionFilterFamily,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.settings.spatial.bypass
            || !self.settings.spatial.camera_diffusion.enabled
            || self.settings.spatial.camera_diffusion.family == family
        {
            return;
        }
        self.commit_edit_gesture(cx);
        let mut settings = self.settings;
        settings.spatial.camera_diffusion.family = family;
        self.set_settings(settings, window);
        self.record_history();
        self.request_preview(window, cx);
    }

    fn toggle_halation(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.settings.spatial.bypass {
            return;
        }
        self.commit_edit_gesture(cx);
        let mut settings = self.settings;
        settings.spatial.halation_enabled = !settings.spatial.halation_enabled;
        self.set_settings(settings, window);
        self.record_history();
        self.request_preview(window, cx);
    }

    fn toggle_scatter(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.settings.spatial.bypass {
            return;
        }
        self.commit_edit_gesture(cx);
        let mut settings = self.settings;
        settings.spatial.scatter_enabled = !settings.spatial.scatter_enabled;
        self.set_settings(settings, window);
        self.record_history();
        self.request_preview(window, cx);
    }

    fn toggle_dir_diffusion(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.settings.spatial.bypass {
            return;
        }
        self.commit_edit_gesture(cx);
        let mut settings = self.settings;
        settings.spatial.dir_diffusion_enabled = !settings.spatial.dir_diffusion_enabled;
        self.set_settings(settings, window);
        self.record_history();
        self.request_preview(window, cx);
    }

    fn toggle_grain(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.settings.spatial.bypass {
            return;
        }
        self.commit_edit_gesture(cx);
        let mut settings = self.settings;
        settings.spatial.grain_enabled = !settings.spatial.grain_enabled;
        self.set_settings(settings, window);
        self.record_history();
        self.request_preview(window, cx);
    }

    fn toggle_grain_sublayers(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.settings.spatial.bypass {
            return;
        }
        self.commit_edit_gesture(cx);
        let mut settings = self.settings;
        settings.spatial.grain_sublayers = !settings.spatial.grain_sublayers;
        self.set_settings(settings, window);
        self.record_history();
        self.request_preview(window, cx);
    }

    fn toggle_enlarger_diffusion(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.settings.spatial.bypass || self.settings.output_path == OutputPath::DirectScan {
            return;
        }
        self.commit_edit_gesture(cx);
        let mut settings = self.settings;
        settings.spatial.enlarger_diffusion.enabled = !settings.spatial.enlarger_diffusion.enabled;
        self.set_settings(settings, window);
        self.record_history();
        self.request_preview(window, cx);
    }

    fn select_enlarger_diffusion_family(
        &mut self,
        family: DiffusionFilterFamily,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.settings.spatial.bypass
            || self.settings.output_path == OutputPath::DirectScan
            || !self.settings.spatial.enlarger_diffusion.enabled
            || self.settings.spatial.enlarger_diffusion.family == family
        {
            return;
        }
        self.commit_edit_gesture(cx);
        let mut settings = self.settings;
        settings.spatial.enlarger_diffusion.family = family;
        self.set_settings(settings, window);
        self.record_history();
        self.request_preview(window, cx);
    }

    fn toggle_print_glare(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.settings.spatial.bypass || self.settings.output_path == OutputPath::DirectScan {
            return;
        }
        self.commit_edit_gesture(cx);
        let mut settings = self.settings;
        settings.spatial.print_glare_enabled = !settings.spatial.print_glare_enabled;
        self.set_settings(settings, window);
        self.record_history();
        self.request_preview(window, cx);
    }

    fn randomize_effect_seed(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.settings.spatial.bypass {
            return;
        }
        self.commit_edit_gesture(cx);
        self.effect_seed = next_effect_seed(self.effect_seed);
        self.record_history();
        self.request_preview(window, cx);
    }

    fn toggle_white_correction(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !scanner_bw_applicable(
            self.settings.output_path,
            FILM_INFOS[self.settings.film].kind,
        ) {
            return;
        }
        self.commit_edit_gesture(cx);
        let mut settings = self.settings;
        settings.scanner.white_correction = !settings.scanner.white_correction;
        self.set_settings(settings, window);
        self.record_history();
        self.request_preview(window, cx);
    }

    fn toggle_black_correction(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !scanner_bw_applicable(
            self.settings.output_path,
            FILM_INFOS[self.settings.film].kind,
        ) {
            return;
        }
        self.commit_edit_gesture(cx);
        let mut settings = self.settings;
        settings.scanner.black_correction = !settings.scanner.black_correction;
        self.set_settings(settings, window);
        self.record_history();
        self.request_preview(window, cx);
    }

    fn toggle_unsharp_mask(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.commit_edit_gesture(cx);
        let mut settings = self.settings;
        settings.scanner.unsharp_enabled = !settings.scanner.unsharp_enabled;
        self.set_settings(settings, window);
        self.record_history();
        self.request_preview(window, cx);
    }

    fn request_preview(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.preview_revision += 1;
        self.preview_error = None;
        if let Some(cancelled) = &self.preview_cancel {
            cancelled.store(true, Ordering::Relaxed);
        }
        self.canvas.invalidate(false, window);
        self.preview_pending = self.photo.is_some();
        self.start_preview(window, cx);
        cx.notify();
    }

    fn start_preview(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let rotation = self.active_rotation();
        let crop = self.active_crop();
        if self.preview_running
            || !self.preview_pending
            || self.loads.pending().is_some()
            || (self.needs_transformed_original() && self.cropped_original.is_none())
        {
            return;
        }
        let Some(loaded) = &self.photo else {
            return;
        };

        self.preview_pending = false;
        self.preview_running = true;
        let cancelled = Arc::new(AtomicBool::new(false));
        self.preview_cancel = Some(cancelled.clone());
        let revision = self.preview_revision;
        let photo = loaded.photo.clone();
        let settings = self.settings;
        let effect_seed = self.effect_seed;
        let auto_exposure_ev = self.effective_auto_exposure_ev();
        let display_profile = self.display_profile.clone();
        let thumb_target = self.preview_thumb_target(&loaded.path);
        let make_thumb = thumb_target.is_some();
        let cached = self
            .canvas
            .cached_engine(settings, effect_seed, auto_exposure_ev);
        let job = cx.background_executor().spawn(async move {
            let engine = match cached {
                Some(engine) => engine,
                None => Arc::new(Engine::new_with_exposure(
                    settings,
                    effect_seed,
                    auto_exposure_ev,
                )?),
            };
            let image = photo
                .preview_cancellable(PREVIEW_MAX_SIDE, rotation, crop, Some(&engine), &cancelled)
                .map(|image| {
                    let thumb = make_thumb
                        .then(|| filmstrip::preview_thumbnail(&image, display_profile.as_deref()));
                    (render_image(image, display_profile.as_deref()), thumb)
                });
            Ok::<_, String>((engine, image))
        });
        cx.spawn_in(window, async move |view, cx| {
            let result = job.await;
            let _ = cx.update(|window, cx| {
                view.update(cx, |this, cx| {
                    this.preview_running = false;
                    this.preview_cancel = None;
                    // Edits that arrive during a render replace its queued successor.
                    if revision == this.preview_revision {
                        match result {
                            Ok((engine, image)) => {
                                this.canvas.cache_engine(
                                    settings,
                                    effect_seed,
                                    auto_exposure_ev,
                                    engine,
                                );
                                if let Some((image, thumb)) = image {
                                    if let Some(old) = this.processed.replace(image) {
                                        let _ = window.drop_image(old);
                                    }
                                    if let (Some(target), Some(thumb)) = (thumb_target, thumb) {
                                        this.store_preview_thumb(target, thumb, window);
                                    }
                                }
                            }
                            Err(error) => {
                                this.preview_error = Some(format!("预览失败：{error}"));
                            }
                        }
                    }
                    this.start_preview(window, cx);
                    this.start_detail(window, cx);
                    cx.notify();
                })
            });
        })
        .detach();
    }

    fn set_compare_held(&mut self, held: bool, cx: &mut Context<Self>) {
        if self.compare_held != held {
            self.compare_held = held;
            cx.notify();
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
            && self.loads.pending().is_none()
            && !self.roll_frame_unsettled()
            && self.photo.is_some()
            && !self.export.is_running()
    }

    fn can_save_edit(&self) -> bool {
        self.crop_editor.is_none()
            && !self.has_open_dialog()
            && !self.load_running
            && self.loads.pending().is_none()
            && !self.roll_frame_unsettled()
            && self.photo.is_some()
            && !matches!(self.edit_save, EditSaveState::Running)
    }

    fn choose_save_edit(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.commit_edit_gesture(cx);
        let Some(loaded) = self.photo.as_ref().filter(|_| self.can_save_edit()) else {
            return;
        };
        let record = EditRecord {
            source: loaded.path.clone(),
            parameters: EditParameters {
                settings: self.settings,
                input: loaded.input,
                rotation: self.rotation,
                crop: self.crop,
                effect_seed: self.effect_seed,
            },
        };
        let stem = record
            .source
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy();
        let suggestion = format!("{stem}{EDIT_RECORD_SUFFIX}");
        let directory = dialog_directory(&record.source);
        let selection = cx.prompt_for_new_path(directory, Some(&suggestion));
        let roll_revision = self.roll_revision;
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
            let _ = view.update(cx, |this, cx| {
                this.edit_save = match result {
                    Ok(path) => {
                        if this.roll_revision == roll_revision {
                            this.mark_roll_sidecar(&record_source, &path);
                        }
                        EditSaveState::Complete(path)
                    }
                    Err(error) => EditSaveState::Failed(format!("保存编辑记录失败：{error}")),
                };
                cx.notify();
            });
        })
        .detach();
    }

    fn can_save_preset(&self) -> bool {
        !self.has_open_dialog()
            && !self.load_running
            && self.loads.pending().is_none()
            && !self.roll_frame_unsettled()
            && self.photo.is_some()
            && !matches!(self.preset, PresetState::Saving | PresetState::Loading)
    }

    fn can_apply_preset(&self) -> bool {
        self.crop_editor.is_none()
            && !self.has_open_dialog()
            && self.photo.is_some()
            && self.loads.accepts_photo_edit()
            && !self.roll_frame_unsettled()
            && !matches!(self.preset, PresetState::Saving | PresetState::Loading)
    }

    fn choose_save_preset(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.commit_edit_gesture(cx);
        let Some(loaded) = self.photo.as_ref().filter(|_| self.can_save_preset()) else {
            return;
        };
        let source = loaded.path.clone();
        let preset = EditPreset::from_parameters(EditParameters {
            settings: self.settings,
            input: loaded.input,
            rotation: self.rotation,
            crop: self.crop,
            effect_seed: self.effect_seed,
        });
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
        self.commit_edit_gesture(cx);
        if !self.can_apply_preset() {
            return;
        }
        let session = self.photo_session;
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
                    if this.photo_session == session && this.can_apply_preset() {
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
        self.commit_edit_gesture(cx);
        if !self.can_apply_preset() {
            if self.photo.is_none() {
                self.preset = PresetState::Failed("请先打开照片，再应用预设".into());
                cx.notify();
            }
            return;
        }
        self.preset = PresetState::Loading;
        self.load_error = None;
        cx.notify();

        let session = self.photo_session;
        let open_revision = self.loads.open_revision();
        let name = file_name(&path);
        let job = cx
            .background_executor()
            .spawn(async move { EditPreset::read(&path) });
        cx.spawn_in(window, async move |view, cx| {
            let result = job.await;
            let _ = cx.update(|window, cx| {
                view.update(cx, |this, cx| {
                    if this.photo_session != session
                        || this.loads.open_revision() != open_revision
                        || !this.loads.accepts_photo_edit()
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
                            this.commit_edit_gesture(cx);
                            let Some(current) = this.edit_parameters() else {
                                this.preset = PresetState::Idle;
                                cx.notify();
                                return;
                            };
                            let (target, ignored_raw_wb) = preset.apply_to(current);
                            let input_changed = this.queue_edit_input(target.input);
                            if this.settings != target.settings {
                                this.set_settings(target.settings, window);
                                this.request_preview(window, cx);
                            }
                            this.record_history();
                            if input_changed {
                                this.refresh_edit_input(window, cx);
                            }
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
        let Some(loaded) = &self.photo else { return };
        let source = loaded.path.clone();
        let photo = loaded.photo.clone();
        let settings = self.settings;
        let effect_seed = self.effect_seed;
        let auto_exposure_ev = self.effective_auto_exposure_ev();
        let format = self.export_format;
        let color_space = self.export_color_space;
        let rotation = self.rotation;
        let crop = self.crop;
        let stem = source.file_stem().unwrap_or_default().to_string_lossy();
        let suggestion = format!("{stem}-暗房.{}", format.extension());
        let selection = cx.prompt_for_new_path(dialog_directory(&source), Some(&suggestion));
        self.close_modal(cx);
        self.dialog_open = true;
        let photo_session = self.photo_session;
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
                    if this.photo_session != photo_session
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
        self.commit_edit_gesture(cx);
        self.dialog_open = true;
        self.display_profile_error = None;
        cx.notify();

        let revision = self.display_profile_revision;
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
                    if this.display_profile_revision == revision {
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
        let revision = self.display_profile_revision;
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
                    if this.display_profile_revision != revision {
                        return;
                    }
                    this.display_profile_loading = false;
                    match result {
                        Ok(profile) => {
                            this.display_profile = Some(profile);
                            this.display_profile_error = None;
                            this.display_profile_revision += 1;
                            this.refresh_display_profile(window, cx);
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
            self.display_profile_revision += 1;
            if had_profile {
                self.refresh_display_profile(window, cx);
            } else {
                cx.notify();
            }
        }
    }

    fn refresh_display_profile(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(loaded) = &mut self.photo {
            let next = render_image(
                loaded.original_srgb.clone(),
                self.display_profile.as_deref(),
            );
            let old = std::mem::replace(&mut loaded.original, next);
            let _ = window.drop_image(old);
        }
        self.refresh_cropped_original(window, cx);
        self.canvas.invalidate(true, window);
        self.request_preview(window, cx);
        self.start_detail(window, cx);
    }
}

pub(super) fn render_image(
    image: RgbaImage,
    display_profile: Option<&DisplayProfile>,
) -> Arc<RenderImage> {
    render_prepared_image(prepare_render_image(image, display_profile))
}

fn prepare_render_image(
    mut image: RgbaImage,
    display_profile: Option<&DisplayProfile>,
) -> RgbaImage {
    if let Some(profile) = display_profile {
        profile.apply_rgba(&mut image);
    }
    for pixel in image.pixels_mut() {
        pixel.0.swap(0, 2);
    }
    image
}

fn render_prepared_image(image: RgbaImage) -> Arc<RenderImage> {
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

    if path == source
        || std::fs::canonicalize(&path)
            .is_ok_and(|path| std::fs::canonicalize(source).is_ok_and(|source| path == source))
    {
        return Err("请选择与原图不同的文件名".into());
    }

    let engine = Engine::new_with_exposure(settings, effect_seed, auto_exposure_ev)?;
    // The save dialog could only confirm overwrite for the exact path it returned.
    photo.export(
        &path,
        &engine,
        format,
        color_space,
        rotation,
        crop,
        !needs_extension,
        progress,
    )?;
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

fn file_name(path: &Path) -> String {
    path.file_name()
        .unwrap_or(path.as_os_str())
        .to_string_lossy()
        .into_owned()
}

fn white_balance_label(balance: RawWhiteBalance) -> String {
    match balance {
        RawWhiteBalance::Camera => "相机白平衡".into(),
        RawWhiteBalance::Daylight => "日光".into(),
        RawWhiteBalance::Tungsten => "钨丝灯".into(),
        RawWhiteBalance::Custom { kelvin, tint } => format!("自定义 {kelvin} K · 色调 {tint:+}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
