mod canvas;
mod layout;
mod load;

use crate::{
    edit::{EditInput, EditParameters, EditRecord, is_edit_record_path},
    engine::{Engine, Settings},
    photo::{ExportFormat, ExportProgress, InputColor, InputEncoding, Photo, RawWhiteBalance},
};
use canvas::CanvasState;
use gpui::{Context, FocusHandle, PathPromptOptions, RenderImage, Window};
use image::{Frame, RgbaImage};
use load::{LoadInput, LoadOutcome, LoadQueue, LoadRequest, LoadedPhoto};
use std::{
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

const PREVIEW_MAX_SIDE: u32 = 800;
const DEFAULT_CUSTOM_WHITE_BALANCE: (u16, i16) = (5500, 0);
const EDIT_RECORD_SUFFIX: &str = ".spektrafilm.json";

pub(crate) struct Darkroom {
    focus: FocusHandle,
    photo: Option<LoadedPhoto>,
    encoding: InputEncoding,
    settings: Settings,
    view_mode: ViewMode,
    compare_held: bool,
    canvas: CanvasState,
    export_format: ExportFormat,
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
}

#[derive(Clone, Copy)]
enum OpenSelection {
    File,
    Relocate(EditParameters),
}

#[derive(Clone, Copy, PartialEq)]
enum ViewMode {
    Original,
    Processed,
}

enum ExportState {
    Idle,
    Running {
        progress: Arc<ExportProgress>,
        height: u32,
    },
    Complete(PathBuf),
    Cancelled,
    Failed(String),
}

enum EditSaveState {
    Idle,
    Running,
    Complete(PathBuf),
    Failed(String),
}

impl Darkroom {
    pub(crate) fn new(path: Option<PathBuf>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let focus = cx.focus_handle();
        window.focus(&focus);
        cx.observe_window_activation(window, |this, window, cx| {
            if !window.is_window_active() {
                this.set_compare_held(false, cx);
                if this.canvas.stop_drag() {
                    cx.notify();
                }
            }
        })
        .detach();

        let mut this = Self {
            focus,
            photo: None,
            encoding: InputEncoding::Srgb,
            settings: Settings::default(),
            view_mode: ViewMode::Processed,
            compare_held: false,
            canvas: CanvasState::default(),
            export_format: ExportFormat::Tiff,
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
        };
        if let Some(path) = path {
            this.load(path, window, cx);
        }
        this
    }

    fn choose_photo(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.choose_input_file(OpenSelection::File, window, cx);
    }

    fn can_relocate(&self) -> bool {
        !self.dialog_open && self.loads.pending().is_none() && self.missing_edit.is_some()
    }

    fn choose_relocation(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(record) = self.missing_edit.as_ref().filter(|_| self.can_relocate()) {
            self.choose_input_file(OpenSelection::Relocate(record.parameters), window, cx);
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
        if self.dialog_open {
            return;
        }
        self.dialog_open = true;
        self.load_error = None;
        cx.notify();

        let revision = self.loads.revision();
        let selection = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some(
                match action {
                    OpenSelection::File => "打开照片或编辑记录",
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
                    if revision == this.loads.revision() {
                        match (action, result) {
                            (OpenSelection::File, Ok(Some(path))) => this.load(path, window, cx),
                            (OpenSelection::Relocate(parameters), Ok(Some(path))) => {
                                this.loads.relocate(path, parameters, Instant::now());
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
        if self.selected_encoding() == encoding {
            return;
        }

        let path = match self.loads.pending() {
            Some(request) if request.selectable_encoding().is_some() => Some(&request.path),
            Some(_) => return,
            None => self.photo.as_ref().and_then(|loaded| {
                matches!(loaded.photo.input_color, InputColor::Assumed(_)).then_some(&loaded.path)
            }),
        };
        if let Some(path) = path.cloned() {
            self.queue_open(path, encoding, window, cx);
        } else {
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
        self.missing_edit = None;
        self.queue_open(path, self.selected_encoding(), window, cx);
    }

    fn queue_open(
        &mut self,
        path: PathBuf,
        encoding: InputEncoding,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.loads.open(path, encoding, Instant::now());
        self.load_error = None;
        self.start_load(window, cx);
        cx.notify();
    }

    fn raw_white_balance(&self) -> Option<RawWhiteBalance> {
        let applied = self.photo.as_ref()?.raw_white_balance?;
        Some(self.loads.white_balance(applied))
    }

    fn custom_white_balance(&self) -> (u16, i16) {
        match self.raw_white_balance() {
            Some(RawWhiteBalance::Custom { kelvin, tint }) => (kelvin, tint),
            _ => self.custom_white_balance,
        }
    }

    fn select_raw_white_balance(
        &mut self,
        balance: RawWhiteBalance,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(loaded) = &self.photo else { return };
        let Some(applied) = loaded.raw_white_balance else {
            return;
        };
        if self
            .loads
            .select_white_balance(&loaded.path, applied, balance, Instant::now())
        {
            self.load_error = None;
            self.start_load(window, cx);
            self.start_preview(window, cx);
            self.start_detail(window, cx);
            cx.notify();
        }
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
                    match result {
                        Ok(LoadOutcome::Photo(photo, parameters)) => {
                            this.apply_photo(photo, request.input, parameters, window, cx);
                        }
                        Ok(LoadOutcome::MissingSource(record)) => {
                            this.missing_edit = Some(record);
                            this.start_preview(window, cx);
                        }
                        Err(error) => {
                            this.load_error = Some(error);
                            this.start_preview(window, cx);
                        }
                    }
                    this.update_canvas(window, cx);
                })
            });
        })
        .detach();
    }

    fn apply_photo(
        &mut self,
        photo: LoadedPhoto,
        request: LoadInput,
        parameters: Option<EditParameters>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.photo.as_ref().is_none_or(|old| old.path != photo.path) {
            self.view_mode = ViewMode::Processed;
            self.canvas.reset_framing();
        }
        if let Some(parameters) = parameters {
            self.settings = parameters.settings;
            if let EditInput::Raster(encoding) = parameters.input {
                self.encoding = encoding;
            }
            self.custom_white_balance = DEFAULT_CUSTOM_WHITE_BALANCE;
            self.missing_edit = None;
        } else if let LoadInput::File(encoding) = request {
            self.encoding = encoding;
            self.custom_white_balance = DEFAULT_CUSTOM_WHITE_BALANCE;
        }
        if let Some(RawWhiteBalance::Custom { kelvin, tint }) = photo.raw_white_balance {
            self.custom_white_balance = (kelvin, tint);
        }
        self.canvas.invalidate(true, window);
        if let Some(old) = self.photo.replace(photo) {
            let _ = window.drop_image(old.original);
        }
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
        let material = if paper {
            &mut self.settings.paper
        } else {
            &mut self.settings.film
        };
        if *material != index {
            *material = index;
            let defaults = Settings::default();
            self.settings.yellow = defaults.yellow;
            self.settings.magenta = defaults.magenta;
            self.request_preview(window, cx);
        }
    }

    fn reset_settings(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.settings = Settings {
            film: self.settings.film,
            paper: self.settings.paper,
            ..Settings::default()
        };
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
        if self.preview_running || !self.preview_pending || self.loads.pending().is_some() {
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
        let job = cx.background_executor().spawn(async move {
            let engine = Engine::new(settings)?;
            Ok::<_, String>(
                photo
                    .preview_cancellable(PREVIEW_MAX_SIDE, Some(&engine), &cancelled)
                    .map(render_image),
            )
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
                            Ok(Some(image)) => {
                                if let Some(old) = this.processed.replace(image) {
                                    let _ = window.drop_image(old);
                                }
                            }
                            Ok(None) => {}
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
        !self.dialog_open
            && self.loads.pending().is_none()
            && self.photo.is_some()
            && !matches!(self.export, ExportState::Running { .. })
    }

    fn can_save_edit(&self) -> bool {
        !self.dialog_open
            && !self.load_running
            && self.loads.pending().is_none()
            && self.photo.is_some()
            && !matches!(self.edit_save, EditSaveState::Running)
    }

    fn choose_save_edit(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(loaded) = self.photo.as_ref().filter(|_| self.can_save_edit()) else {
            return;
        };
        let source = loaded.path.clone();
        let input = loaded
            .raw_white_balance
            .map_or(EditInput::Raster(self.encoding), EditInput::Raw);
        let record = EditRecord {
            source,
            parameters: EditParameters {
                settings: self.settings,
                input,
            },
        };
        let stem = record
            .source
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy();
        let suggestion = format!("{stem}{EDIT_RECORD_SUFFIX}");
        let directory = record.source.parent().unwrap_or(Path::new("/"));
        let selection = cx.prompt_for_new_path(directory, Some(&suggestion));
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

            let result = cx
                .background_executor()
                .spawn(async move { save_edit_record(&record, path) })
                .await;
            let _ = view.update(cx, |this, cx| {
                this.edit_save = match result {
                    Ok(path) => EditSaveState::Complete(path),
                    Err(error) => EditSaveState::Failed(format!("保存编辑记录失败：{error}")),
                };
                cx.notify();
            });
        })
        .detach();
    }

    fn choose_export(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(loaded) = self.photo.as_ref().filter(|_| self.can_export()) else {
            return;
        };

        let source = loaded.path.clone();
        let photo = loaded.photo.clone();
        let settings = self.settings;
        let format = self.export_format;
        let stem = source.file_stem().unwrap_or_default().to_string_lossy();
        let suggestion = format!("{stem}-暗房.{}", format.extension());
        let directory = source.parent().unwrap_or(Path::new("/"));
        let selection = cx.prompt_for_new_path(directory, Some(&suggestion));
        self.dialog_open = true;
        cx.notify();

        cx.spawn_in(window, async move |view, cx| {
            let progress = Arc::new(ExportProgress::default());
            let result = match selection.await {
                Ok(Ok(path)) => Ok(path),
                Ok(Err(error)) => Err(format!("无法打开保存对话框：{error}")),
                Err(_) => Err("保存对话框意外关闭".into()),
            };
            let started = view.update(cx, |this, cx| {
                this.dialog_open = false;
                let path = match result {
                    Ok(Some(path)) => {
                        this.export = ExportState::Running {
                            progress: progress.clone(),
                            height: photo.height(),
                        };
                        Some(path)
                    }
                    Ok(None) => None,
                    Err(error) => {
                        this.export = ExportState::Failed(error);
                        None
                    }
                };
                cx.notify();
                path
            });
            let Ok(Some(path)) = started else {
                return;
            };

            let displayed_progress = progress.clone();
            let running_view = view.clone();
            let executor = cx.background_executor().clone();
            let _refresh = cx.spawn(async move |cx| {
                loop {
                    executor.timer(Duration::from_millis(100)).await;
                    let running = running_view.update(cx, |this, cx| {
                        if matches!(&this.export, ExportState::Running { progress, .. }
                            if Arc::ptr_eq(progress, &displayed_progress))
                        {
                            cx.notify();
                            true
                        } else {
                            false
                        }
                    });
                    if !matches!(running, Ok(true)) {
                        break;
                    }
                }
            });
            let export_progress = progress.clone();
            let result = cx
                .background_executor()
                .spawn(async move {
                    export_photo(&photo, settings, &source, path, format, &export_progress)
                })
                .await;
            let _ = view.update(cx, |this, cx| {
                this.export = match result {
                    Ok(path) => ExportState::Complete(path),
                    Err(_) if progress.is_cancelled() => ExportState::Cancelled,
                    Err(error) => ExportState::Failed(format!("导出失败：{error}")),
                };
                cx.notify();
            });
        })
        .detach();
    }

    fn cancel_export(&self, cx: &mut Context<Self>) {
        if let ExportState::Running { progress, .. } = &self.export {
            progress.cancel();
            cx.notify();
        }
    }
}

fn render_image(mut image: RgbaImage) -> Arc<RenderImage> {
    for pixel in image.pixels_mut() {
        pixel.0.swap(0, 2);
    }
    Arc::new(RenderImage::new(vec![Frame::new(image)]))
}

fn export_photo(
    photo: &Photo,
    settings: Settings,
    source: &Path,
    mut path: PathBuf,
    format: ExportFormat,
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

    let engine = Engine::new(settings)?;
    // The save dialog could only confirm overwrite for the exact path it returned.
    photo.export(&path, &engine, format, !needs_extension, progress)?;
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
}
