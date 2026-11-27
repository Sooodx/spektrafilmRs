mod canvas;
mod layout;

use crate::{
    engine::{Engine, Settings},
    photo::{ExportFormat, ExportProgress, InputColor, InputEncoding, Photo},
};
use canvas::CanvasState;
use gpui::{Context, FocusHandle, PathPromptOptions, RenderImage, Window};
use image::{Frame, RgbaImage};
use std::{
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

const PREVIEW_MAX_SIDE: u32 = 800;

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

    load_revision: u64,
    requested_load: Option<LoadRequest>,
    load_running: bool,
    load_error: Option<String>,

    processed: Option<Arc<RenderImage>>,
    preview_revision: u64,
    preview_pending: bool,
    preview_running: bool,
    preview_cancel: Option<Arc<AtomicBool>>,
    preview_error: Option<String>,

    export: ExportState,
}

struct LoadedPhoto {
    path: PathBuf,
    photo: Arc<Photo>,
    original: Arc<RenderImage>,
}

#[derive(Clone)]
struct LoadRequest {
    revision: u64,
    path: PathBuf,
    encoding: InputEncoding,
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
            load_revision: 0,
            requested_load: None,
            load_running: false,
            load_error: None,
            processed: None,
            preview_revision: 0,
            preview_pending: false,
            preview_running: false,
            preview_cancel: None,
            preview_error: None,
            export: ExportState::Idle,
        };
        if let Some(path) = path {
            this.load(path, window, cx);
        }
        this
    }

    fn choose_photo(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.dialog_open {
            return;
        }
        self.dialog_open = true;
        self.load_error = None;
        cx.notify();

        let selection = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("打开照片".into()),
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
                    match result {
                        Ok(Some(path)) => this.load(path, window, cx),
                        Ok(None) => {}
                        Err(error) => this.load_error = Some(error),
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
        if self.encoding == encoding {
            return;
        }
        self.encoding = encoding;

        let path = self
            .requested_load
            .as_ref()
            .map(|request| &request.path)
            .or_else(|| {
                self.photo.as_ref().and_then(|loaded| {
                    matches!(loaded.photo.input_color, InputColor::Assumed(_))
                        .then_some(&loaded.path)
                })
            });
        if let Some(path) = path.cloned() {
            self.load(path, window, cx);
        } else {
            cx.notify();
        }
    }

    fn load(&mut self, path: PathBuf, window: &mut Window, cx: &mut Context<Self>) {
        self.load_revision += 1;
        self.preview_revision += 1;
        self.preview_pending = false;
        if let Some(cancelled) = &self.preview_cancel {
            cancelled.store(true, Ordering::Relaxed);
        }
        self.canvas.invalidate(true, window);
        self.requested_load = Some(LoadRequest {
            revision: self.load_revision,
            path,
            encoding: self.encoding,
        });
        self.load_error = None;
        self.start_load(window, cx);
        cx.notify();
    }

    fn start_load(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.load_running {
            return;
        }
        let Some(request) = self.requested_load.clone() else {
            return;
        };

        self.load_running = true;
        let revision = request.revision;
        let job = cx.background_executor().spawn(async move {
            let path = std::path::absolute(&request.path).unwrap_or(request.path);
            let photo = Arc::new(Photo::open(&path, request.encoding)?);
            let original = render_image(photo.preview(PREVIEW_MAX_SIDE, None));
            Ok::<_, String>(LoadedPhoto {
                path,
                photo,
                original,
            })
        });
        cx.spawn_in(window, async move |view, cx| {
            let result = job.await;
            let _ = cx.update(|window, cx| {
                view.update(cx, |this, cx| {
                    this.load_running = false;

                    if revision != this.load_revision {
                        this.start_load(window, cx);
                        return;
                    }
                    let request = this.requested_load.take().expect("active load request");
                    match result {
                        Ok(photo) => {
                            if this.photo.as_ref().is_none_or(|old| old.path != photo.path) {
                                this.view_mode = ViewMode::Processed;
                                this.canvas.reset_framing();
                            }
                            if let Some(old) = this.photo.replace(photo) {
                                let _ = window.drop_image(old.original);
                            }
                            if let Some(old) = this.processed.take() {
                                let _ = window.drop_image(old);
                            }
                        }
                        Err(error) => {
                            if let Some(loaded) = &this.photo
                                && let InputColor::Assumed(encoding) = loaded.photo.input_color
                            {
                                this.encoding = encoding;
                            }
                            this.load_error =
                                Some(format!("无法读取「{}」：{error}", file_name(&request.path)));
                        }
                    }
                    this.request_preview(window, cx);
                    this.update_canvas(window, cx);
                })
            });
        })
        .detach();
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
        if self.preview_running || !self.preview_pending || self.requested_load.is_some() {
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
            && self.requested_load.is_none()
            && self.photo.is_some()
            && !matches!(self.export, ExportState::Running { .. })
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

fn file_name(path: &Path) -> String {
    path.file_name()
        .unwrap_or(path.as_os_str())
        .to_string_lossy()
        .into_owned()
}
