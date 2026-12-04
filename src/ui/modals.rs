use super::{
    Darkroom, ExportState, file_name,
    layout::{
        ACCENT, ButtonStyle, ERROR, EXPORT_FORMAT_ROWS, LINE, OUTPUT_COLOR_SPACE_ROWS, PANEL,
        SECONDARY, button, inspector_note, segment_button, segmented_group, toggle_row,
    },
    load::matching_sidecar,
};
use crate::{
    batch::{
        BatchAutoExposure, BatchJobItem, BatchOutputConfig, BatchProgress, BatchProgressSnapshot,
        BatchRecipeSource, run_batch, valid_suffix,
    },
    contact_sheet::{
        ContactSheetConfig, ContactSheetFormat, ContactSheetFrame, ContactSheetPagination,
        ContactSheetPhase, ContactSheetProgress, ContactSheetProgressSnapshot, ContactSheetTheme,
        ContactSheetWidth, plan_layout, render_contact_sheet,
    },
    edit::{EditParameters, EditPreset, PRESET_SUFFIX, is_preset_path},
    engine::{FILM_INFOS, OutputColorSpace, OutputPath, PAPER_INFOS},
    photo::{ExportFormat, RawWhiteBalance},
    roll::{Roll, RollFrame},
};
use gpui::{
    Context, Div, ElementId, FontWeight, IntoElement, PathPromptOptions, Window, div, prelude::*,
    px, rgb, rgba,
};
use std::{
    collections::HashMap,
    ffi::OsStr,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

pub(super) enum ActiveModal {
    None,
    SingleExport,
    ContactSheet,
    BatchExport,
    JobReport(JobReportModal),
}

impl ActiveModal {
    pub fn is_none(&self) -> bool {
        matches!(self, Self::None)
    }
}

pub(super) struct JobReportModal {
    title: &'static str,
    failures: Vec<(PathBuf, String)>,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum RollScope {
    #[default]
    Filtered,
    Starred,
    All,
}

impl RollScope {
    const ALL: [Self; 3] = [Self::Filtered, Self::Starred, Self::All];

    fn indices(self, roll: &Roll) -> Vec<usize> {
        match self {
            Self::Filtered => roll.visible_indices(),
            Self::Starred => roll
                .frames
                .iter()
                .enumerate()
                .filter_map(|(index, frame)| frame.starred.then_some(index))
                .collect(),
            Self::All => (0..roll.frames.len()).collect(),
        }
    }

    fn count(self, roll: &Roll) -> usize {
        match self {
            Self::Filtered => match roll.filter {
                crate::roll::RollFilter::All => roll.frames.len(),
                crate::roll::RollFilter::Starred => roll.starred_count(),
            },
            Self::Starred => roll.starred_count(),
            Self::All => roll.frames.len(),
        }
    }

    fn frames(self, roll: &Roll) -> Vec<(usize, RollFrame)> {
        self.indices(roll)
            .into_iter()
            .map(|index| (index + 1, roll.frames[index].clone()))
            .collect()
    }

    fn label(self) -> &'static str {
        match self {
            Self::Filtered => "当前筛选",
            Self::Starred => "已星标",
            Self::All => "全部",
        }
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum RecipeChoice {
    #[default]
    PerFrame,
    CurrentDarkroom,
    PresetFile,
}

struct LoadedPreset {
    path: PathBuf,
    preset: EditPreset,
}

#[derive(Default)]
struct JobOptions {
    scope: RollScope,
    recipe: RecipeChoice,
    preset: Option<LoadedPreset>,
    auto_exposure: BatchAutoExposure,
    pending: bool,
    error: Option<String>,
}

impl JobOptions {
    fn ready(&self) -> bool {
        !self.pending && (self.recipe != RecipeChoice::PresetFile || self.preset.is_some())
    }

    fn recipe_label(&self, current: EditPreset) -> String {
        match self.recipe {
            RecipeChoice::CurrentDarkroom => recipe_summary(current),
            RecipeChoice::PresetFile => self
                .preset
                .as_ref()
                .map_or_else(|| "预设文件".into(), |preset| recipe_summary(preset.preset)),
            RecipeChoice::PerFrame => format!("各图已调参数 · 默认 {}", recipe_summary(current)),
        }
    }
}

pub(super) struct ContactSheetDialogState {
    options: JobOptions,
    columns: u32,
    theme: ContactSheetTheme,
    pagination: ContactSheetPagination,
    width: ContactSheetWidth,
    header: bool,
    captions: bool,
    exif: bool,
    stars: bool,
    overwrite: bool,
    format: ContactSheetFormat,
    color_space: OutputColorSpace,
}

impl Default for ContactSheetDialogState {
    fn default() -> Self {
        Self {
            options: JobOptions::default(),
            columns: 5,
            theme: ContactSheetTheme::default(),
            pagination: ContactSheetPagination::default(),
            width: ContactSheetWidth::default(),
            header: true,
            captions: true,
            exif: true,
            stars: true,
            overwrite: true,
            format: ContactSheetFormat::default(),
            color_space: OutputColorSpace::Srgb,
        }
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum BatchSuffixPreset {
    #[default]
    None,
    Darkroom,
    PresetName,
}

pub(super) struct BatchExportDialogState {
    options: JobOptions,
    external: Option<Roll>,
    output_dir: Option<PathBuf>,
    suffix: BatchSuffixPreset,
    overwrite: bool,
    format: ExportFormat,
    color_space: OutputColorSpace,
}

impl Default for BatchExportDialogState {
    fn default() -> Self {
        Self {
            options: JobOptions {
                recipe: RecipeChoice::PresetFile,
                ..JobOptions::default()
            },
            external: None,
            output_dir: None,
            suffix: BatchSuffixPreset::None,
            overwrite: false,
            format: ExportFormat::Tiff16,
            color_space: OutputColorSpace::Srgb,
        }
    }
}

impl BatchExportDialogState {
    fn suffix(&self) -> Option<String> {
        match self.suffix {
            BatchSuffixPreset::None => Some(String::new()),
            BatchSuffixPreset::Darkroom => Some("-暗房".into()),
            BatchSuffixPreset::PresetName => self
                .options
                .preset
                .as_ref()
                .map(|preset| preset_suffix(&preset.path)),
        }
    }

    fn validate(&self, count: usize, in_roll: bool) -> Result<(), &'static str> {
        if self.options.pending {
            Err("正在读取选择的文件或目录…")
        } else if count == 0 {
            Err(if in_roll {
                "当前范围没有可导出的照片"
            } else {
                "请选择包含照片的源目录"
            })
        } else if !self.options.ready() {
            Err("请先选择一个预设")
        } else if self.options.recipe == RecipeChoice::PerFrame && !in_roll {
            Err("请为源目录选择预设或当前暗房参数")
        } else if self.output_dir.is_none() {
            Err("请选择输出目录")
        } else if self.suffix().is_none() {
            Err("请为文件名后缀选择预设")
        } else {
            Ok(())
        }
    }
}

fn contact_sheet_filename(root: &Path, format: ContactSheetFormat) -> String {
    let extension = format.extension();
    root.file_name().map_or_else(
        || format!("接触印相.{extension}"),
        |name| format!("{}-接触印相.{extension}", name.to_string_lossy()),
    )
}

fn preset_suffix(path: &Path) -> String {
    let name = file_name(path);
    let stem = name
        .get(..name.len().saturating_sub(PRESET_SUFFIX.len()))
        .unwrap_or_default();
    let sanitized: String = stem
        .chars()
        .map(|c| {
            if c.is_control() || ['/', '\\', ':'].contains(&c) {
                '-'
            } else {
                c
            }
        })
        .collect();
    let sanitized = sanitized.trim_matches([' ', '.', '-']);
    let suffix = format!(
        "-{}",
        if sanitized.is_empty() {
            "预设"
        } else {
            sanitized
        }
    );
    debug_assert!(valid_suffix(OsStr::new(&suffix)));
    suffix
}

fn recipe_summary(preset: EditPreset) -> String {
    let film = FILM_INFOS[preset.settings.film].name;
    let output = match preset.settings.output_path {
        OutputPath::Print => PAPER_INFOS[preset.settings.paper].name,
        OutputPath::DirectScan => "胶片直扫",
    };
    format!("{film} · {output}")
}

struct JobRecipe {
    choice: RecipeChoice,
    preset: Option<EditPreset>,
    current: EditPreset,
    overrides: HashMap<PathBuf, EditParameters>,
}

impl JobRecipe {
    fn resolve(
        self,
        frames: impl Iterator<Item = RollFrame>,
        cancelled: impl Fn() -> bool,
    ) -> BatchRecipeSource {
        let Self {
            choice,
            preset,
            current,
            mut overrides,
        } = self;
        match choice {
            RecipeChoice::CurrentDarkroom => BatchRecipeSource::Preset(current),
            RecipeChoice::PresetFile => {
                BatchRecipeSource::Preset(preset.expect("validated preset"))
            }
            RecipeChoice::PerFrame => {
                for frame in frames
                    .take_while(|_| !cancelled())
                    .filter(|frame| frame.has_sidecar)
                {
                    if !overrides.contains_key(&frame.path)
                        && let Some(parameters) = matching_sidecar(&frame.path)
                    {
                        overrides.insert(frame.path, parameters);
                    }
                }
                BatchRecipeSource::PerFrameWithFallback {
                    overrides,
                    fallback: preset.unwrap_or(current),
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
enum JobDialog {
    ContactSheet,
    BatchExport,
}

impl JobDialog {
    fn options(self, room: &Darkroom) -> &JobOptions {
        match self {
            Self::ContactSheet => &room.contact_dialog.options,
            Self::BatchExport => &room.batch_dialog.options,
        }
    }

    fn options_mut(self, room: &mut Darkroom) -> &mut JobOptions {
        match self {
            Self::ContactSheet => &mut room.contact_dialog.options,
            Self::BatchExport => &mut room.batch_dialog.options,
        }
    }

    fn is_open(self, modal: &ActiveModal) -> bool {
        matches!(
            (self, modal),
            (Self::ContactSheet, ActiveModal::ContactSheet)
                | (Self::BatchExport, ActiveModal::BatchExport)
        )
    }
}

impl Darkroom {
    fn can_open_job_dialog(&self) -> bool {
        !self.export.is_running() && !self.has_open_dialog() && self.crop_editor.is_none()
    }

    pub(super) fn can_contact_sheet(&self) -> bool {
        self.can_open_job_dialog()
            && self
                .roll
                .as_ref()
                .is_some_and(|session| !session.roll.frames.is_empty())
    }

    pub(super) fn can_batch_export(&self) -> bool {
        self.can_open_job_dialog()
    }

    pub(super) fn open_modal(
        &mut self,
        modal: ActiveModal,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.commit_edit_gesture(cx);
        self.set_compare_held(false, cx);
        self.canvas.stop_drag();
        self.modal_revision += 1;
        self.active_modal = modal;
        window.focus(&self.focus);
        cx.notify();
    }

    pub(super) fn close_modal(&mut self, cx: &mut Context<Self>) {
        if self.dialog_open || self.active_modal.is_none() {
            return;
        }
        self.modal_revision += 1;
        self.active_modal = ActiveModal::None;
        self.contact_dialog.options.pending = false;
        self.batch_dialog.options.pending = false;
        cx.notify();
    }

    pub(super) fn open_contact_sheet(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.can_contact_sheet() {
            self.open_modal(ActiveModal::ContactSheet, window, cx);
        }
    }

    pub(super) fn open_batch_export(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.can_batch_export() {
            if self.roll.is_none() && self.batch_dialog.options.recipe == RecipeChoice::PerFrame {
                self.batch_dialog.options.recipe = RecipeChoice::PresetFile;
            }
            self.open_modal(ActiveModal::BatchExport, window, cx);
        }
    }

    fn job_recipe(&self, dialog: JobDialog) -> JobRecipe {
        let options = dialog.options(self);
        let current = self
            .edit_parameters()
            .map(EditPreset::from_parameters)
            .unwrap_or(EditPreset {
                settings: self.settings,
                raw_white_balance: None,
            });
        let overrides = if options.recipe == RecipeChoice::PerFrame {
            self.roll.as_ref().map_or_else(HashMap::new, |session| {
                let mut overrides: HashMap<_, _> = session
                    .frame_edits
                    .iter()
                    .filter(|(_, state)| state.is_edited())
                    .map(|(path, state)| (path.clone(), state.parameters))
                    .collect();
                if let Some((path, parameters, edited)) = self.displayed_roll_parameters() {
                    if edited {
                        overrides.insert(path.to_owned(), parameters);
                    } else {
                        overrides.remove(path);
                    }
                }
                overrides
            })
        } else {
            HashMap::new()
        };
        let preset = options
            .preset
            .as_ref()
            .map(|loaded| loaded.preset)
            .filter(|_| {
                options.recipe == RecipeChoice::PresetFile
                    || matches!(dialog, JobDialog::BatchExport)
            });
        JobRecipe {
            choice: options.recipe,
            preset,
            current,
            overrides,
        }
    }

    fn pick_job_path<T: Send + 'static>(
        &mut self,
        dialog: JobDialog,
        prompt: PathPromptOptions,
        load: impl FnOnce(PathBuf) -> Result<T, String> + Send + 'static,
        complete: impl FnOnce(&mut Self, Result<T, String>) + 'static,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.dialog_open || dialog.options(self).pending || !dialog.is_open(&self.active_modal) {
            return;
        }
        self.dialog_open = true;
        let revision = self.modal_revision;
        let roll_revision = self.roll_revision;
        let selection = cx.prompt_for_paths(prompt);
        cx.notify();
        cx.spawn_in(window, async move |view, cx| {
            let selection = match selection.await {
                Ok(Ok(paths)) => Ok(paths.and_then(|paths| paths.into_iter().next())),
                Ok(Err(error)) => Err(format!("无法打开选择器：{error}")),
                Err(_) => Err("选择器意外关闭".into()),
            };
            let path = view.update(cx, |this, cx| {
                this.dialog_open = false;
                cx.notify();
                if this.modal_revision != revision || this.roll_revision != roll_revision {
                    return None;
                }
                let options = dialog.options_mut(this);
                match selection {
                    Ok(path) => {
                        options.pending = path.is_some();
                        if path.is_some() {
                            options.error = None;
                        }
                        path
                    }
                    Err(error) => {
                        options.error = Some(error);
                        None
                    }
                }
            });
            let Ok(Some(path)) = path else { return };
            let result = cx
                .background_executor()
                .spawn(async move { load(path) })
                .await;
            let _ = view.update(cx, |this, cx| {
                if this.modal_revision == revision && this.roll_revision == roll_revision {
                    dialog.options_mut(this).pending = false;
                    complete(this, result);
                    cx.notify();
                }
            });
        })
        .detach();
    }

    fn pick_job_preset(&mut self, dialog: JobDialog, window: &mut Window, cx: &mut Context<Self>) {
        self.pick_job_path(
            dialog,
            PathPromptOptions {
                files: true,
                directories: false,
                multiple: false,
                prompt: Some("选择暗房预设".into()),
            },
            |path| {
                if !is_preset_path(&path) {
                    return Err("请选择 .spektrafilm-preset.json 预设文件".into());
                }
                let preset = EditPreset::read(&path)?;
                Ok(LoadedPreset { path, preset })
            },
            move |this, result| {
                let options = dialog.options_mut(this);
                options.preset = match result {
                    Ok(preset) => Some(preset),
                    Err(error) => {
                        options.error = Some(error);
                        None
                    }
                };
                if matches!(dialog, JobDialog::BatchExport)
                    && this.batch_dialog.options.preset.is_none()
                    && this.batch_dialog.suffix == BatchSuffixPreset::PresetName
                {
                    this.batch_dialog.suffix = BatchSuffixPreset::None;
                }
            },
            window,
            cx,
        );
    }

    fn pick_batch_source(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.pick_job_path(
            JobDialog::BatchExport,
            PathPromptOptions {
                files: false,
                directories: true,
                multiple: false,
                prompt: Some("选择源目录".into()),
            },
            |path| Roll::open(&path),
            |this, result| match result {
                Ok(roll) => this.batch_dialog.external = Some(roll),
                Err(error) => this.batch_dialog.options.error = Some(error),
            },
            window,
            cx,
        );
    }

    fn pick_batch_output(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.pick_job_path(
            JobDialog::BatchExport,
            PathPromptOptions {
                files: false,
                directories: true,
                multiple: false,
                prompt: Some("选择输出目录".into()),
            },
            |path| {
                if path.is_dir() {
                    Ok(path)
                } else {
                    Err("请选择可访问的输出目录".into())
                }
            },
            |this, result| match result {
                Ok(path) => this.batch_dialog.output_dir = Some(path),
                Err(error) => this.batch_dialog.options.error = Some(error),
            },
            window,
            cx,
        );
    }

    fn contact_config(&self) -> Option<ContactSheetConfig> {
        let session = self.roll.as_ref()?;
        let state = &self.contact_dialog;
        let current = EditPreset {
            settings: self.settings,
            raw_white_balance: None,
        };
        Some(ContactSheetConfig {
            title: session.title(),
            recipe_summary: state.options.recipe_label(current),
            columns: state.columns,
            theme: state.theme,
            pagination: state.pagination,
            width_px: state.width.pixels(),
            show_header: state.header,
            show_captions: state.captions,
            show_exif: state.exif,
            show_stars: state.stars,
            format: state.format,
            color_space: state.color_space,
            default_encoding: self.encoding,
            default_raw_wb: RawWhiteBalance::default(),
            auto_exposure: state.options.auto_exposure,
            replace_existing: state.overwrite,
            protected_sources: Vec::new(),
        })
    }

    fn choose_contact_output(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.dialog_open
            || self.export.is_running()
            || !matches!(self.active_modal, ActiveModal::ContactSheet)
            || !self.contact_dialog.options.ready()
        {
            return;
        }
        let Some(session) = &self.roll else { return };
        let Some(mut config) = self.contact_config() else {
            return;
        };
        let scope = self.contact_dialog.options.scope;
        if plan_layout(scope.count(&session.roll), &config).is_err() {
            return;
        }
        let frames = scope.frames(&session.roll);
        config.protected_sources = session
            .roll
            .frames
            .iter()
            .map(|frame| frame.path.clone())
            .collect();
        let recipe = self.job_recipe(JobDialog::ContactSheet);
        let suggestion = contact_sheet_filename(&session.roll.root, config.format);
        let selection = cx.prompt_for_new_path(&session.roll.root, Some(&suggestion));
        let revision = self.modal_revision;
        let roll_revision = session.revision;
        self.contact_dialog.options.error = None;
        self.dialog_open = true;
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
                    if this.modal_revision != revision
                        || this.roll_revision != roll_revision
                        || this.export.is_running()
                    {
                        return;
                    }
                    let mut path = match result {
                        Ok(Some(path)) => path,
                        Ok(None) => return,
                        Err(error) => {
                            this.contact_dialog.options.error = Some(error);
                            return;
                        }
                    };
                    if path.extension().is_none() {
                        path.set_extension(config.format.extension());
                    }
                    let format = config.format.export_format();
                    if !format.accepts(&path) {
                        this.contact_dialog.options.error = Some(format.extension_error().into());
                        return;
                    }

                    let progress = Arc::new(ContactSheetProgress::new(frames.len()));
                    this.close_modal(cx);
                    this.run_export_job(
                        ExportState::ContactSheet {
                            progress: progress.clone(),
                        },
                        move || {
                            let sheet_frames: Vec<_> = frames
                                .iter()
                                .map(|(number, frame)| ContactSheetFrame {
                                    source: frame.path.clone(),
                                    frame_number: *number,
                                    label: frame.file_name.clone(),
                                    starred: frame.starred,
                                })
                                .collect();
                            let recipe = recipe
                                .resolve(frames.into_iter().map(|(_, frame)| frame), || {
                                    progress.is_cancelled()
                                });
                            match render_contact_sheet(
                                &sheet_frames,
                                &recipe,
                                &config,
                                &path,
                                &progress,
                            ) {
                                Ok(report) if report.cancelled => ExportState::Cancelled(format!(
                                    "已取消接触印相 · 已生成 {} 页",
                                    report.output_paths.len()
                                )),
                                Ok(report) => ExportState::CompleteContactSheet(report),
                                Err(error) => ExportState::Failed(format!("接触印相失败：{error}")),
                            }
                        },
                        window,
                        cx,
                    );
                })
            });
        })
        .detach();
    }

    fn batch_source(&self) -> Option<(&Roll, RollScope)> {
        self.roll
            .as_ref()
            .map(|session| (&session.roll, self.batch_dialog.options.scope))
            .or_else(|| {
                self.batch_dialog
                    .external
                    .as_ref()
                    .map(|roll| (roll, RollScope::All))
            })
    }

    fn start_batch_export(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.dialog_open
            || self.export.is_running()
            || !matches!(self.active_modal, ActiveModal::BatchExport)
        {
            return;
        }
        let Some((roll, scope)) = self.batch_source() else {
            return;
        };
        let state = &self.batch_dialog;
        let count = scope.count(roll);
        if state.validate(count, self.roll.is_some()).is_err() {
            return;
        }
        let config = BatchOutputConfig {
            output_dir: state
                .output_dir
                .clone()
                .expect("validated output directory"),
            suffix: state.suffix().expect("validated suffix"),
            format: state.format,
            color_space: state.color_space,
            overwrite: state.overwrite,
            default_encoding: self.encoding,
            default_raw_wb: RawWhiteBalance::default(),
            auto_exposure: state.options.auto_exposure,
            protected_sources: roll.frames.iter().map(|frame| frame.path.clone()).collect(),
        };
        let frames = scope.frames(roll);
        let recipe = self.job_recipe(JobDialog::BatchExport);
        let progress = Arc::new(BatchProgress::new(count));
        self.close_modal(cx);
        self.run_export_job(
            ExportState::Batch {
                progress: progress.clone(),
            },
            move || {
                let items: Vec<_> = frames
                    .iter()
                    .map(|(_, frame)| BatchJobItem {
                        relative_output_stem: frame
                            .path
                            .file_stem()
                            .map(PathBuf::from)
                            .unwrap_or_default(),
                        source: frame.path.clone(),
                    })
                    .collect();
                let recipe = recipe.resolve(frames.into_iter().map(|(_, frame)| frame), || {
                    progress.is_cancelled()
                });
                match run_batch(&items, &recipe, &config, &progress, None) {
                    Ok(report) if report.cancelled => ExportState::Cancelled(format!(
                        "已取消批量导出 · 成功 {}，跳过 {}，失败 {}",
                        report.succeeded,
                        report.skipped,
                        report.failed.len()
                    )),
                    Ok(report) => ExportState::CompleteBatch(report),
                    Err(error) => ExportState::Failed(format!("批量导出失败：{error}")),
                }
            },
            window,
            cx,
        );
    }

    pub(super) fn run_export_job(
        &mut self,
        state: ExportState,
        work: impl FnOnce() -> ExportState + Send + 'static,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.export.is_running() {
            return;
        }
        self.canvas.cancel_running();
        self.export = state;
        self.export_revision += 1;
        let revision = self.export_revision;
        let job = cx.background_executor().spawn(async move { work() });
        cx.notify();
        cx.spawn_in(window, async move |view, cx| {
            let running = view.clone();
            let executor = cx.background_executor().clone();
            let _polling = cx.spawn(async move |cx| {
                loop {
                    executor.timer(Duration::from_millis(100)).await;
                    if !matches!(
                        running.update(cx, |this, cx| {
                            if this.export_revision == revision && this.export.is_running() {
                                cx.notify();
                                true
                            } else {
                                false
                            }
                        }),
                        Ok(true)
                    ) {
                        break;
                    }
                }
            });
            let result = job.await;
            let _ = cx.update(|window, cx| {
                view.update(cx, |this, cx| {
                    if this.export_revision == revision {
                        this.export = result;
                        this.start_preview(window, cx);
                        this.start_detail(window, cx);
                        cx.notify();
                    }
                })
            });
        })
        .detach();
    }

    pub(super) fn cancel_export(&self, cx: &mut Context<Self>) {
        match &self.export {
            ExportState::Single { progress, .. } => progress.cancel(),
            ExportState::ContactSheet { progress } => progress.cancel(),
            ExportState::Batch { progress } => progress.cancel(),
            _ => return,
        }
        cx.notify();
    }

    pub(super) fn open_job_report(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.can_open_job_dialog() {
            return;
        }
        let report = match &self.export {
            ExportState::CompleteContactSheet(report) if !report.failed_frames.is_empty() => {
                JobReportModal {
                    title: "接触印相失败明细",
                    failures: report
                        .failed_frames
                        .iter()
                        .map(|failure| (failure.source.clone(), failure.error.clone()))
                        .collect(),
                }
            }
            ExportState::CompleteBatch(report) if !report.failed.is_empty() => JobReportModal {
                title: "批量导出失败明细",
                failures: report
                    .failed
                    .iter()
                    .map(|failure| (failure.source.clone(), failure.error.clone()))
                    .collect(),
            },
            _ => return,
        };
        self.open_modal(ActiveModal::JobReport(report), window, cx);
    }
}

pub(super) struct ExportStatus {
    pub text: String,
    pub color: u32,
    pub can_cancel: bool,
    pub has_details: bool,
}

impl ExportState {
    pub(super) fn status(&self) -> Option<ExportStatus> {
        let mut status = ExportStatus {
            text: String::new(),
            color: ACCENT,
            can_cancel: false,
            has_details: false,
        };
        status.text = match self {
            Self::Idle => return None,
            Self::Single { progress, height } => {
                let amount = progress.progress_per_mille(*height);
                status.can_cancel = progress.can_cancel();
                if progress.is_cancelled() {
                    "正在取消导出…".into()
                } else if amount == 1000 {
                    "正在写入成片…".into()
                } else {
                    format!("正在生成全尺寸成片 · {}", percent(amount))
                }
            }
            Self::ContactSheet { progress } => {
                let progress = progress.snapshot();
                status.can_cancel = !progress.cancelled;
                contact_status(&progress)
            }
            Self::Batch { progress } => {
                let progress = progress.snapshot();
                status.can_cancel = !progress.cancelled;
                batch_status(&progress)
            }
            Self::CompleteSingle(path) => format!("已导出 · {}", path.display()),
            Self::CompleteContactSheet(report) => {
                let failed = report.failed_frames.len();
                status.has_details = failed > 0;
                let first = report
                    .output_paths
                    .first()
                    .map_or_else(String::new, |path| format!("（{}）", path.display()));
                let mut text = format!("已生成接触印相 · 共 {} 页", report.output_paths.len());
                if status.has_details {
                    text.push_str(&format!(" · 失败 {failed} 张"));
                }
                text.push_str(&first);
                text
            }
            Self::CompleteBatch(report) => {
                status.has_details = !report.failed.is_empty();
                format!(
                    "批量导出完成 · 成功 {}，跳过 {}，失败 {}",
                    report.succeeded,
                    report.skipped,
                    report.failed.len()
                )
            }
            Self::Cancelled(message) => {
                status.color = SECONDARY;
                message.clone()
            }
            Self::Failed(error) => {
                status.color = ERROR;
                error.clone()
            }
        };
        Some(status)
    }
}

fn percent(amount: u16) -> String {
    format!("{}.{}%", amount / 10, amount % 10)
}

fn contact_status(progress: &ContactSheetProgressSnapshot) -> String {
    if progress.cancelled {
        return "正在取消接触印相…".into();
    }
    let page = progress
        .page
        .unwrap_or_else(|| (progress.written_pages + 1).min(progress.total_pages));
    match progress.phase {
        ContactSheetPhase::Writing => format!(
            "接触印相写入第 {page}/{} 页 · {}",
            progress.total_pages,
            percent(progress.page_write_per_mille.unwrap_or_default())
        ),
        _ => {
            let index = (progress.completed_frames + usize::from(progress.label.is_some()))
                .min(progress.total_frames);
            let count = format!("接触印相 [{index}/{}]", progress.total_frames);
            if progress.total_pages == 0 {
                format!("{count} · 正在准备")
            } else {
                format!(
                    "{count} · 第 {page}/{} 页 · {}",
                    progress.total_pages,
                    progress.label.as_deref().unwrap_or("正在准备")
                )
            }
        }
    }
}

fn batch_status(progress: &BatchProgressSnapshot) -> String {
    if progress.cancelled {
        return "正在取消批量导出…".into();
    }
    let (index, name, amount) = progress.active.as_ref().map_or_else(
        || (progress.completed, "正在准备", 0),
        |item| {
            (
                item.index + 1,
                item.file_name.as_str(),
                item.progress_per_mille,
            )
        },
    );
    format!(
        "批量导出 [{index}/{}] {name} · {}（成功 {} · 跳过 {} · 失败 {}）",
        progress.total,
        percent(amount),
        progress.succeeded,
        progress.skipped,
        progress.failed
    )
}

impl Darkroom {
    pub(super) fn render_modal(&self, window: &Window, cx: &Context<Self>) -> Option<Div> {
        let height = (window.viewport_size().height - px(32.)).min(px(620.));
        let card = match &self.active_modal {
            ActiveModal::None => return None,
            ActiveModal::SingleExport => self.export_dialog(cx)?,
            ActiveModal::ContactSheet => {
                let (body, footer) = self.contact_sheet_dialog(cx);
                dialog_card("contact-sheet-dialog", "接触印相", body, footer)
                    .h(height)
                    .max_w(px(580.))
            }
            ActiveModal::BatchExport => {
                let (body, footer) = self.batch_export_dialog(cx);
                dialog_card("batch-export-dialog", "批量导出", body, footer)
                    .h(height)
                    .max_w(px(580.))
            }
            ActiveModal::JobReport(report) => {
                let body = div().flex().flex_col().gap_2().children(
                    report
                        .failures
                        .iter()
                        .enumerate()
                        .map(|(index, (source, error))| {
                            div()
                                .id(("job-report-item", index))
                                .flex()
                                .flex_col()
                                .gap_1()
                                .rounded_md()
                                .border_1()
                                .border_color(rgb(LINE))
                                .p_2()
                                .child(
                                    div()
                                        .font_weight(FontWeight::MEDIUM)
                                        .child(file_name(source)),
                                )
                                .child(div().text_xs().text_color(rgb(ERROR)).child(error.clone()))
                        }),
                );
                let footer = div().flex().justify_end().child(button(
                    "close-job-report",
                    "关闭",
                    ButtonStyle::Normal,
                    true,
                    cx.listener(|this, _, _, cx| this.close_modal(cx)),
                ));
                dialog_card("job-report-dialog", report.title, body, footer)
                    .h(height)
                    .max_w(px(580.))
            }
        };
        Some(
            div()
                .absolute()
                .inset_0()
                .flex()
                .items_center()
                .justify_center()
                .p_4()
                .child(
                    div()
                        .id("modal-backdrop")
                        .absolute()
                        .inset_0()
                        .bg(rgba(0x000000a0))
                        .occlude()
                        .on_click(cx.listener(|this, _, _, cx| this.close_modal(cx))),
                )
                .child(card),
        )
    }

    fn contact_sheet_dialog(&self, cx: &Context<Self>) -> (Div, Div) {
        let state = &self.contact_dialog;
        let dialog = JobDialog::ContactSheet;
        let enabled = !self.dialog_open && !state.options.pending;
        let roll = self.roll.as_ref().map(|session| &session.roll);
        let count = roll.map_or(0, |roll| state.options.scope.count(roll));
        let layout = self
            .contact_config()
            .ok_or_else(|| "请先打开拍摄目录".to_string())
            .and_then(|config| plan_layout(count, &config));
        let valid = layout.is_ok() && state.options.ready();
        let note = match &layout {
            Ok(plan) => {
                let dimensions = if let Some(last) = plan.page_heights.last()
                    && *last != plan.first_page_height
                {
                    format!(
                        "每页 {} × {} px · 末页高 {last} px",
                        plan.sheet_width, plan.first_page_height
                    )
                } else {
                    format!("每页 {} × {} px", plan.sheet_width, plan.first_page_height)
                };
                inspector_note(format!(
                    "将生成 {} 页 · {count} 张 · {dimensions}",
                    plan.pages
                ))
            }
            Err(error) => inspector_note(error.clone()).text_color(rgb(ERROR)),
        };

        type ToggleValue = fn(&mut ContactSheetDialogState) -> &mut bool;
        let toggles: [(_, _, _, ToggleValue); 5] = [
            ("sheet-header", "页眉信息", state.header, |state| {
                &mut state.header
            }),
            (
                "sheet-captions",
                "帧号与文件名",
                state.captions,
                |state| &mut state.captions,
            ),
            ("sheet-exif", "EXIF 拍摄参数", state.exif, |state| {
                &mut state.exif
            }),
            ("sheet-stars", "星标角标", state.stars, |state| {
                &mut state.stars
            }),
            (
                "sheet-overwrite",
                "允许覆盖已有分页文件",
                state.overwrite,
                |state| &mut state.overwrite,
            ),
        ];
        let body = div()
            .flex()
            .flex_col()
            .gap_3()
            .children(roll.map(|roll| {
                field(
                    "照片范围",
                    scope_choices(roll, dialog, state.options.scope, enabled, cx),
                )
            }))
            .child(self.recipe_controls(dialog, true, enabled, cx))
            .child(
                div()
                    .flex()
                    .gap_3()
                    .child(field(
                        "每行列数",
                        choices(
                            "sheet-columns",
                            [(4, "4 列"), (5, "5 列"), (6, "6 列")],
                            state.columns,
                            enabled,
                            cx,
                            |this, value| this.contact_dialog.columns = value,
                        ),
                    ))
                    .child(field(
                        "纸面",
                        choices(
                            "sheet-theme",
                            [
                                (ContactSheetTheme::DarkroomBlack, "暗房黑底"),
                                (ContactSheetTheme::ProofLight, "暖白样张"),
                            ],
                            state.theme,
                            enabled,
                            cx,
                            |this, value| this.contact_dialog.theme = value,
                        ),
                    )),
            )
            .child(
                div()
                    .flex()
                    .gap_3()
                    .child(field(
                        "分页",
                        choices(
                            "sheet-pagination",
                            [
                                (ContactSheetPagination::Paged, "自动分页"),
                                (ContactSheetPagination::SingleTall, "单张长图"),
                            ],
                            state.pagination,
                            enabled,
                            cx,
                            |this, value| this.contact_dialog.pagination = value,
                        ),
                    ))
                    .child(field(
                        "宽度",
                        choices(
                            "sheet-width",
                            [
                                (ContactSheetWidth::Standard4000, "4000 px"),
                                (ContactSheetWidth::Print6000, "6000 px"),
                            ],
                            state.width,
                            enabled,
                            cx,
                            |this, value| this.contact_dialog.width = value,
                        ),
                    )),
            )
            .child(field(
                "版面信息",
                div()
                    .flex()
                    .flex_col()
                    .children(toggles.map(|(id, label, selected, setting)| {
                        toggle_row(
                            id,
                            label,
                            selected,
                            enabled,
                            cx.listener(move |this, _, _, cx| {
                                let value = setting(&mut this.contact_dialog);
                                *value = !*value;
                                cx.notify();
                            }),
                        )
                    })),
            ))
            .child(field(
                "文件格式",
                choices(
                    "sheet-format",
                    [
                        (ContactSheetFormat::Jpeg, "JPEG"),
                        (ContactSheetFormat::Tiff16, "TIFF 16 位"),
                    ],
                    state.format,
                    enabled,
                    cx,
                    |this, value| this.contact_dialog.format = value,
                ),
            ))
            .child(field(
                "输出色域",
                color_spaces(dialog, state.color_space, enabled, cx),
            ));

        let note = if state.options.pending {
            inspector_note("正在读取预设…")
        } else if state.options.recipe == RecipeChoice::PresetFile
            && state.options.preset.is_none()
            && layout.is_ok()
        {
            note.child(inspector_note("请先选择一个预设"))
        } else {
            note
        };
        let footer = self.job_footer(
            "选择保存位置…",
            note.children(job_option_error(&state.options)),
            valid,
            enabled,
            cx,
            |this, window, cx| this.choose_contact_output(window, cx),
        );
        (body, footer)
    }

    fn batch_export_dialog(&self, cx: &Context<Self>) -> (Div, Div) {
        let state = &self.batch_dialog;
        let dialog = JobDialog::BatchExport;
        let enabled = !self.dialog_open && !state.options.pending;
        let in_roll = self.roll.is_some();
        let count = self
            .batch_source()
            .map_or(0, |(roll, scope)| scope.count(roll));
        let validation = state.validate(count, in_roll);
        let source = if let Some(session) = &self.roll {
            div()
                .flex()
                .flex_col()
                .gap_1()
                .child(inspector_note(session.title()).truncate())
                .child(scope_choices(
                    &session.roll,
                    dialog,
                    state.options.scope,
                    enabled,
                    cx,
                ))
        } else {
            div()
                .flex()
                .items_center()
                .gap_2()
                .child(button(
                    "batch-source",
                    if state.external.is_some() {
                        "更换源目录…"
                    } else {
                        "选择源目录…"
                    },
                    ButtonStyle::Normal,
                    enabled,
                    cx.listener(|this, _, window, cx| this.pick_batch_source(window, cx)),
                ))
                .children(state.external.as_ref().map(|roll| {
                    inspector_note(format!(
                        "{} · {} 张照片",
                        roll.root.display(),
                        roll.frames.len()
                    ))
                    .truncate()
                }))
        };

        let suffixes = segmented_group().children(
            [
                (BatchSuffixPreset::None, "无后缀"),
                (BatchSuffixPreset::Darkroom, "-暗房"),
                (BatchSuffixPreset::PresetName, "-预设名"),
            ]
            .into_iter()
            .enumerate()
            .map(|(index, (value, label))| {
                segment_button(
                    ("batch-suffix", index),
                    label,
                    value == state.suffix,
                    enabled
                        && (value != BatchSuffixPreset::PresetName
                            || state.options.preset.is_some()),
                    cx.listener(move |this, _, _, cx| {
                        this.batch_dialog.suffix = value;
                        cx.notify();
                    }),
                )
            }),
        );

        let body = div()
            .flex()
            .flex_col()
            .gap_3()
            .child(field("源目录", source))
            .child(self.recipe_controls(dialog, in_roll, enabled, cx))
            .child(field(
                "输出目录",
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(button(
                        "batch-output",
                        "选择输出目录…",
                        ButtonStyle::Normal,
                        enabled,
                        cx.listener(|this, _, window, cx| this.pick_batch_output(window, cx)),
                    ))
                    .children(
                        state
                            .output_dir
                            .as_ref()
                            .map(|path| inspector_note(path.display().to_string()).truncate()),
                    ),
            ))
            .child(field(
                "文件名后缀",
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(suffixes)
                    .children(
                        (state.suffix == BatchSuffixPreset::PresetName)
                            .then(|| state.suffix())
                            .flatten()
                            .map(|suffix| inspector_note(suffix).truncate()),
                    ),
            ))
            .child(field(
                "同名文件",
                choices(
                    "batch-overwrite",
                    [(false, "跳过已存在"), (true, "覆盖已有文件")],
                    state.overwrite,
                    enabled,
                    cx,
                    |this, value| this.batch_dialog.overwrite = value,
                ),
            ))
            .child(field(
                "文件格式",
                div().flex().flex_col().gap_1().children(
                    EXPORT_FORMAT_ROWS
                        .into_iter()
                        .enumerate()
                        .map(|(row, formats)| {
                            choices(
                                if row == 0 {
                                    "batch-format-a"
                                } else {
                                    "batch-format-b"
                                },
                                formats.map(|format| (format, format.label())),
                                state.format,
                                enabled,
                                cx,
                                |this, value| this.batch_dialog.format = value,
                            )
                        }),
                ),
            ))
            .child(field(
                "输出色域",
                color_spaces(dialog, state.color_space, enabled, cx),
            ));

        let note = div()
            .children(
                validation
                    .as_ref()
                    .err()
                    .map(|&message| inspector_note(message)),
            )
            .children(job_option_error(&state.options));
        let footer = self.job_footer(
            format!("开始批量导出 ({count} 张)"),
            note,
            validation.is_ok(),
            enabled,
            cx,
            |this, window, cx| this.start_batch_export(window, cx),
        );
        (body, footer)
    }

    fn recipe_controls(
        &self,
        dialog: JobDialog,
        allow_per_frame: bool,
        enabled: bool,
        cx: &Context<Self>,
    ) -> Div {
        let options = dialog.options(self);
        let recipes = segmented_group().children(
            [
                (RecipeChoice::PerFrame, "各图已调参数"),
                (RecipeChoice::CurrentDarkroom, "当前暗房参数"),
                (RecipeChoice::PresetFile, "预设文件"),
            ]
            .into_iter()
            .enumerate()
            .map(|(index, (value, label))| {
                segment_button(
                    ("job-recipe", index),
                    label,
                    options.recipe == value,
                    enabled && (value != RecipeChoice::PerFrame || allow_per_frame),
                    cx.listener(move |this, _, _, cx| {
                        let options = dialog.options_mut(this);
                        options.recipe = value;
                        options.error = None;
                        cx.notify();
                    }),
                )
            }),
        );
        let recipe = div()
            .flex()
            .flex_col()
            .gap_1()
            .child(recipes)
            .when(options.recipe == RecipeChoice::PresetFile, |body| {
                body.child(
                    div()
                        .flex()
                        .items_center()
                        .gap_2()
                        .child(button(
                            "job-preset-path",
                            "选择预设…",
                            ButtonStyle::Normal,
                            enabled,
                            cx.listener(move |this, _, window, cx| {
                                this.pick_job_preset(dialog, window, cx)
                            }),
                        ))
                        .children(options.preset.as_ref().map(|preset| {
                            div()
                                .flex()
                                .flex_col()
                                .min_w_0()
                                .child(inspector_note(file_name(&preset.path)).truncate())
                                .child(inspector_note(recipe_summary(preset.preset)))
                        })),
                )
            })
            .when(options.recipe == RecipeChoice::PerFrame, |body| {
                let text = match (dialog, &options.preset) {
                    (JobDialog::BatchExport, Some(preset)) => format!(
                        "已调帧保留各自参数与裁切，其余帧使用 {}",
                        file_name(&preset.path)
                    ),
                    _ => "已调帧保留各自参数与裁切，其余帧沿用当前暗房参数".into(),
                };
                body.child(inspector_note(text))
            });
        div()
            .flex()
            .flex_col()
            .gap_3()
            .child(field("参数来源", recipe))
            .child(field(
                "自动曝光",
                choices(
                    "job-auto-exposure",
                    [
                        (BatchAutoExposure::FollowRecipe, "遵循配方"),
                        (BatchAutoExposure::ForceOn, "全部开启"),
                        (BatchAutoExposure::ForceOff, "全部关闭"),
                    ],
                    options.auto_exposure,
                    enabled,
                    cx,
                    move |this, value| dialog.options_mut(this).auto_exposure = value,
                ),
            ))
    }

    fn job_footer(
        &self,
        label: impl IntoElement,
        status: Div,
        valid: bool,
        enabled: bool,
        cx: &Context<Self>,
        confirm: fn(&mut Self, &mut Window, &mut Context<Self>),
    ) -> Div {
        div().flex().flex_col().gap_2().child(status).child(
            div()
                .flex()
                .justify_end()
                .gap_2()
                .child(button(
                    "job-dialog-cancel",
                    "取消",
                    ButtonStyle::Normal,
                    !self.dialog_open,
                    cx.listener(|this, _, _, cx| this.close_modal(cx)),
                ))
                .child(button(
                    "job-dialog-confirm",
                    label,
                    ButtonStyle::Primary,
                    enabled && valid,
                    cx.listener(move |this, _, window, cx| confirm(this, window, cx)),
                )),
        )
    }
}

fn dialog_card(
    id: &'static str,
    title: &'static str,
    body: Div,
    footer: Div,
) -> gpui::Stateful<Div> {
    div()
        .id(id)
        .occlude()
        .on_click(|_, _, cx| cx.stop_propagation())
        .flex()
        .flex_col()
        .gap_3()
        .w_full()
        .min_h_0()
        .p_4()
        .rounded_xl()
        .border_1()
        .border_color(rgb(LINE))
        .bg(rgb(PANEL))
        .child(
            div()
                .flex_none()
                .text_lg()
                .font_weight(FontWeight::SEMIBOLD)
                .child(title),
        )
        .child(
            div()
                .id("modal-body")
                .flex_1()
                .min_h_0()
                .overflow_y_scroll()
                .pr_1()
                .child(body),
        )
        .child(
            footer
                .flex_none()
                .pt_2()
                .border_t_1()
                .border_color(rgb(LINE)),
        )
}

fn job_option_error(options: &JobOptions) -> Option<Div> {
    options.error.as_ref().map(|error| {
        inspector_note(error.clone())
            .truncate()
            .text_color(rgb(ERROR))
    })
}

fn field(title: &'static str, content: impl IntoElement) -> Div {
    div()
        .flex()
        .flex_col()
        .gap_1()
        .items_start()
        .child(div().text_xs().text_color(rgb(SECONDARY)).child(title))
        .child(div().w_full().child(content))
}

fn choices<T: Copy + PartialEq + 'static, L: IntoElement>(
    id: &'static str,
    values: impl IntoIterator<Item = (T, L)>,
    current: T,
    enabled: bool,
    cx: &Context<Darkroom>,
    set: impl Fn(&mut Darkroom, T) + Copy + 'static,
) -> Div {
    segmented_group().children(
        values
            .into_iter()
            .enumerate()
            .map(|(index, (value, label))| {
                segment_button(
                    ElementId::from((id, index)),
                    label,
                    value == current,
                    enabled,
                    cx.listener(move |this, _, _, cx| {
                        set(this, value);
                        cx.notify();
                    }),
                )
            }),
    )
}

fn scope_choices(
    roll: &Roll,
    dialog: JobDialog,
    scope: RollScope,
    enabled: bool,
    cx: &Context<Darkroom>,
) -> Div {
    choices(
        "job-scope",
        RollScope::ALL.map(|scope| (scope, format!("{} ({})", scope.label(), scope.count(roll)))),
        scope,
        enabled,
        cx,
        move |this, value| dialog.options_mut(this).scope = value,
    )
}

fn color_spaces(
    dialog: JobDialog,
    current: OutputColorSpace,
    enabled: bool,
    cx: &Context<Darkroom>,
) -> Div {
    div()
        .flex()
        .flex_col()
        .gap_1()
        .children(
            OUTPUT_COLOR_SPACE_ROWS
                .into_iter()
                .enumerate()
                .map(|(row, colors)| {
                    choices(
                        if row == 0 {
                            "job-color-a"
                        } else {
                            "job-color-b"
                        },
                        colors.iter().copied().map(|color| (color, color.label())),
                        current,
                        enabled,
                        cx,
                        move |this, value| match dialog {
                            JobDialog::ContactSheet => this.contact_dialog.color_space = value,
                            JobDialog::BatchExport => this.batch_dialog.color_space = value,
                        },
                    )
                }),
        )
}

#[cfg(test)]
mod tests;
