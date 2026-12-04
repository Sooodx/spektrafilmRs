use crate::{
    edit::{
        EditInput, EditParameters, EditPreset, EditRecord, is_edit_record_path, open_record_source,
    },
    engine::{Engine, OutputColorSpace, Settings},
    photo::{
        ExportError, ExportFormat, ExportProgress, InputEncoding, Photo, RawWhiteBalance, Rotation,
        is_raw_path,
    },
};
use std::{
    collections::{HashMap, HashSet},
    ffi::OsStr,
    fs, io,
    path::{Component, Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

pub(crate) enum InputRecipe {
    Photo,
    Record(Box<EditRecord>),
}

pub(crate) struct BatchItem {
    pub(crate) path: PathBuf,
    pub(crate) relative_dir: PathBuf,
    pub(crate) recipe: Result<InputRecipe, String>,
}

impl BatchItem {
    fn photo(path: PathBuf, relative_dir: PathBuf) -> Self {
        Self {
            path,
            relative_dir,
            recipe: Ok(InputRecipe::Photo),
        }
    }

    fn error(path: PathBuf, error: String) -> Self {
        Self {
            path,
            relative_dir: PathBuf::new(),
            recipe: Err(error),
        }
    }

    pub(crate) fn sources(&self) -> impl Iterator<Item = &Path> {
        let record_source = match &self.recipe {
            Ok(InputRecipe::Record(record)) => Some(record.source.as_path()),
            _ => None,
        };
        std::iter::once(self.path.as_path()).chain(record_source)
    }
}

pub(crate) fn discover_inputs(
    inputs: &[PathBuf],
    recursive: bool,
    output_dir: Option<&Path>,
) -> Vec<BatchItem> {
    let excluded_dir = output_dir.and_then(|path| path.canonicalize().ok());
    let mut items = Vec::new();
    for path in inputs {
        match path.metadata() {
            Ok(metadata) if metadata.is_dir() => {
                let scan = DirectoryScan {
                    recursive,
                    excluded_dir: excluded_dir.as_deref(),
                };
                scan.walk(path, Path::new(""), &mut items);
            }
            Ok(metadata) if metadata.is_file() && is_edit_record_path(path) => {
                items.push(BatchItem {
                    path: path.clone(),
                    relative_dir: PathBuf::new(),
                    recipe: EditRecord::read(path)
                        .map(|record| InputRecipe::Record(Box::new(record))),
                });
            }
            Ok(metadata) if metadata.is_file() && is_photo_path(path) => {
                items.push(BatchItem::photo(path.clone(), PathBuf::new()));
            }
            Ok(_) => items.push(BatchItem::error(
                path.clone(),
                "需要支持的照片文件、单图编辑记录或目录".into(),
            )),
            Err(error) => items.push(BatchItem::error(
                path.clone(),
                format!("无法访问输入 · {error}"),
            )),
        }
    }
    items
}

pub(crate) fn is_photo_path(path: &Path) -> bool {
    is_raw_path(path)
        || path.extension().is_some_and(|extension| {
            [b"jpg".as_slice(), b"jpeg", b"png", b"tif", b"tiff", b"exr"]
                .into_iter()
                .any(|supported| extension.as_encoded_bytes().eq_ignore_ascii_case(supported))
        })
}

pub(crate) struct DirectoryScan<'a> {
    pub(crate) recursive: bool,
    pub(crate) excluded_dir: Option<&'a Path>,
}

impl DirectoryScan<'_> {
    pub(crate) fn walk(&self, dir: &Path, relative_dir: &Path, items: &mut Vec<BatchItem>) {
        let read_error =
            |error| BatchItem::error(dir.to_owned(), format!("无法扫描目录 · {error}"));
        let entries = match fs::read_dir(dir) {
            Ok(entries) => entries,
            Err(error) => {
                items.push(read_error(error));
                return;
            }
        };
        let mut children = Vec::new();
        for entry in entries {
            match entry {
                Ok(entry) => {
                    let name = entry.file_name();
                    if !name.as_encoded_bytes().starts_with(b".") {
                        children.push((name, entry.path()));
                    }
                }
                Err(error) => items.push(read_error(error)),
            }
        }
        children.sort_unstable_by(|a, b| a.0.cmp(&b.0));

        for (name, path) in children {
            // Only descend into real directories. File symlinks can still name photos.
            match path.symlink_metadata() {
                Ok(metadata) if metadata.is_dir() => {
                    if self.recursive
                        && !self.excluded_dir.is_some_and(|excluded| {
                            path.canonicalize()
                                .is_ok_and(|resolved| resolved == excluded)
                        })
                    {
                        self.walk(&path, &relative_dir.join(name), items);
                    }
                }
                Ok(metadata) if is_photo_path(&path) => {
                    let file_type = metadata.file_type();
                    if file_type.is_file() {
                        items.push(BatchItem::photo(path, relative_dir.to_owned()));
                    } else if file_type.is_symlink() {
                        match path.metadata() {
                            Ok(target) if target.is_file() => {
                                items.push(BatchItem::photo(path, relative_dir.to_owned()));
                            }
                            Ok(_) => {}
                            Err(error) => items
                                .push(BatchItem::error(path, format!("无法访问输入 · {error}"))),
                        }
                    }
                }
                Ok(_) => {}
                Err(error) => {
                    items.push(BatchItem::error(path, format!("无法访问目录项 · {error}")))
                }
            }
        }
    }
}

#[derive(Default)]
pub(crate) struct FileIdentities {
    #[cfg(unix)]
    files: HashSet<(u64, u64)>,
    #[cfg(windows)]
    files: Vec<PathBuf>,
}

impl FileIdentities {
    pub(crate) fn insert(&mut self, path: &Path) {
        if let Ok(metadata) = path.metadata()
            && metadata.is_file()
        {
            #[cfg(unix)]
            self.files.insert(crate::edit::file_identity(&metadata));
            #[cfg(windows)]
            self.files.push(path.to_owned());
        }
    }

    pub(crate) fn contains(&self, path: &Path) -> Result<bool, String> {
        let check_error = |error| format!("无法检查输出路径 · {error}");
        let metadata = match path.metadata() {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(false),
            Err(error) => return Err(check_error(error)),
        };
        #[cfg(unix)]
        return Ok(self.files.contains(&crate::edit::file_identity(&metadata)));
        #[cfg(windows)]
        {
            if metadata.is_file() {
                for source in &self.files {
                    if crate::edit::same_file(source, path).map_err(check_error)? {
                        return Ok(true);
                    }
                }
            }
            Ok(false)
        }
    }
}

#[derive(Default)]
pub(crate) struct ProtectedSources {
    entries: HashSet<PathBuf>,
    identities: FileIdentities,
}

impl ProtectedSources {
    pub(crate) fn new<'a>(sources: impl Iterator<Item = &'a Path>) -> Self {
        let mut protected = Self::default();
        for source in sources {
            if let Ok(path) = std::path::absolute(source) {
                protected.entries.insert(path);
            }
            if let Some(entry) = source.file_name().and_then(|name| {
                parent_dir(source)
                    .canonicalize()
                    .ok()
                    .map(|parent| parent.join(name))
            }) {
                protected.entries.insert(entry);
            }
            protected.identities.insert(source);
        }
        protected
    }

    pub(crate) fn check(&self, destination: &Path) -> Result<(), String> {
        if self.entries.contains(destination) || self.identities.contains(destination)? {
            return Err("输出不能覆盖本批输入、原片或指向它们的文件".into());
        }
        Ok(())
    }
}

#[derive(Default)]
pub(crate) struct OutputClaims {
    paths: HashSet<PathBuf>,
    written: FileIdentities,
}

impl OutputClaims {
    pub(crate) fn claim(&mut self, destination: &Path) -> Result<(), String> {
        // File identity also catches alternate spellings on case-insensitive volumes.
        if !self.paths.insert(destination.to_owned()) || self.written.contains(destination)? {
            return Err("输出路径与本批其他文件冲突".into());
        }
        Ok(())
    }
}

fn parent_dir(path: &Path) -> &Path {
    path.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

pub(crate) fn ensure_output_directory(directory: &Path) -> Result<PathBuf, String> {
    fs::create_dir_all(directory).map_err(|error| format!("无法创建输出目录 · {error}"))?;
    directory
        .canonicalize()
        .map_err(|error| format!("无法定位输出目录 · {error}"))
}

pub(crate) fn open_photo(
    path: &Path,
    encoding: InputEncoding,
    raw_wb: RawWhiteBalance,
) -> Result<Photo, String> {
    Photo::open_with_raw(path, encoding, raw_wb).map_err(|error| format!("无法读取照片 · {error}"))
}

pub(crate) fn valid_suffix(suffix: &OsStr) -> bool {
    !suffix.as_encoded_bytes().iter().any(|&byte| {
        byte == 0 || std::path::is_separator(char::from(byte)) || (cfg!(windows) && byte == b':')
    })
}

pub(crate) fn output_name(
    stem: Option<&OsStr>,
    suffix: &OsStr,
    format: ExportFormat,
) -> Result<std::ffi::OsString, String> {
    let mut name = stem
        .filter(|stem| !stem.is_empty())
        .ok_or("输出需要主文件名")?
        .to_os_string();
    name.push(suffix);
    name.push(".");
    name.push(format.extension());
    Ok(name)
}

pub(crate) fn photo_parameters(
    path: &Path,
    encoding: InputEncoding,
    raw_wb: RawWhiteBalance,
    effect_seed: u64,
    preset: Option<EditPreset>,
) -> EditParameters {
    let parameters = EditParameters {
        settings: Settings::default(),
        input: if is_raw_path(path) {
            EditInput::Raw(raw_wb)
        } else {
            EditInput::Raster(encoding)
        },
        rotation: Rotation::None,
        crop: None,
        effect_seed,
    };
    preset.map_or(parameters, |preset| preset.apply_to(parameters).0)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum BatchAutoExposure {
    #[default]
    FollowRecipe,
    ForceOn,
    ForceOff,
}

impl BatchAutoExposure {
    fn apply(self, mut parameters: EditParameters) -> EditParameters {
        let auto_exposure = &mut parameters.settings.auto_exposure;
        auto_exposure.enabled = match self {
            Self::FollowRecipe => auto_exposure.enabled,
            Self::ForceOn => true,
            Self::ForceOff => false,
        };
        parameters
    }
}

pub(crate) type BatchFrameOverride = EditParameters;

pub(crate) enum BatchRecipeSource {
    Preset(EditPreset),
    PerFrameWithFallback {
        overrides: HashMap<PathBuf, BatchFrameOverride>,
        fallback: EditPreset,
    },
}

impl BatchRecipeSource {
    pub(crate) fn input<'a>(
        &self,
        path: &'a Path,
        encoding: InputEncoding,
        raw_wb: RawWhiteBalance,
        auto_exposure: BatchAutoExposure,
    ) -> JobInput<'a> {
        let preset = match self {
            Self::Preset(preset) => preset,
            Self::PerFrameWithFallback {
                overrides,
                fallback,
            } => {
                if let Some(&parameters) = overrides.get(path) {
                    return JobInput::Frame(path, auto_exposure.apply(parameters));
                }
                fallback
            }
        };
        let parameters = photo_parameters(path, encoding, raw_wb, 0, Some(*preset));
        JobInput::Photo(path, auto_exposure.apply(parameters))
    }
}

pub(crate) struct BatchJobItem {
    pub source: PathBuf,
    /// Relative path without the output extension. Dots within the stem are preserved.
    pub relative_output_stem: PathBuf,
}

pub(crate) struct BatchOutputConfig {
    pub output_dir: PathBuf,
    pub format: ExportFormat,
    pub color_space: OutputColorSpace,
    pub suffix: String,
    pub overwrite: bool,
    pub default_encoding: InputEncoding,
    pub default_raw_wb: RawWhiteBalance,
    pub auto_exposure: BatchAutoExposure,
    /// Other source photos excluded from this job by the active roll scope.
    pub protected_sources: Vec<PathBuf>,
}

/// Create one handle per batch. Item indices are zero-based.
pub(crate) struct BatchProgress {
    pub total: usize,
    completed: AtomicUsize,
    succeeded: AtomicUsize,
    failed: AtomicUsize,
    skipped: AtomicUsize,
    cancelled: AtomicBool,
    active: Mutex<Option<ActiveBatchItem>>,
}

struct ActiveBatchItem {
    index: usize,
    file_name: String,
    height: u32,
    export: Arc<ExportProgress>,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct BatchProgressSnapshot {
    pub total: usize,
    pub completed: usize,
    pub succeeded: usize,
    pub failed: usize,
    pub skipped: usize,
    /// Whether cancellation was requested.
    pub cancelled: bool,
    pub active: Option<ActiveBatchItemSnapshot>,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ActiveBatchItemSnapshot {
    pub index: usize,
    pub file_name: String,
    /// Output height, or zero while opening the photo.
    pub height: u32,
    pub progress_per_mille: u16,
}

impl BatchProgress {
    pub fn new(total: usize) -> Self {
        Self {
            total,
            completed: AtomicUsize::new(0),
            succeeded: AtomicUsize::new(0),
            failed: AtomicUsize::new(0),
            skipped: AtomicUsize::new(0),
            cancelled: AtomicBool::new(false),
            active: Mutex::new(None),
        }
    }

    pub fn cancel(&self) {
        // Registering an active item and cancelling it share this lock.
        let active = self.active.lock().unwrap();
        if let Some(item) = active.as_ref() {
            item.export.cancel();
        }
        self.cancelled.store(true, Ordering::Relaxed);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }

    pub fn snapshot(&self) -> BatchProgressSnapshot {
        let active = self.active.lock().unwrap();
        BatchProgressSnapshot {
            total: self.total,
            completed: self.completed.load(Ordering::Relaxed),
            succeeded: self.succeeded.load(Ordering::Relaxed),
            failed: self.failed.load(Ordering::Relaxed),
            skipped: self.skipped.load(Ordering::Relaxed),
            cancelled: self.is_cancelled(),
            active: active.as_ref().map(|item| ActiveBatchItemSnapshot {
                index: item.index,
                file_name: item.file_name.clone(),
                height: item.height,
                progress_per_mille: if item.height == 0 {
                    0
                } else {
                    item.export.progress_per_mille(item.height)
                },
            }),
        }
    }

    fn start(&self, index: usize, source: &Path) -> Option<Arc<ExportProgress>> {
        let mut active = self.active.lock().unwrap();
        if self.is_cancelled() {
            return None;
        }
        let export = Arc::new(ExportProgress::default());
        *active = Some(ActiveBatchItem {
            index,
            file_name: source
                .file_name()
                .unwrap_or(source.as_os_str())
                .to_string_lossy()
                .into_owned(),
            height: 0,
            export: Arc::clone(&export),
        });
        Some(export)
    }

    fn set_height(&self, height: u32) {
        if let Some(active) = self.active.lock().unwrap().as_mut() {
            active.height = height;
        }
    }

    fn finish(&self, result: Result<ItemOutput, String>) -> Option<Result<ItemOutput, String>> {
        let mut active = self.active.lock().unwrap();
        let item = active.take().expect("an item was registered");
        let counter = match &result {
            Ok(ItemOutput::Succeeded(_)) => &self.succeeded,
            Ok(ItemOutput::Skipped(_)) => &self.skipped,
            Err(_) if item.export.is_cancelled() => return None,
            Err(_) => &self.failed,
        };
        counter.fetch_add(1, Ordering::Relaxed);
        self.completed.fetch_add(1, Ordering::Relaxed);
        Some(result)
    }
}

#[derive(Debug)]
pub(crate) struct BatchFailure {
    pub source: PathBuf,
    pub error: String,
}

#[derive(Debug, Default)]
pub(crate) struct BatchReport {
    pub succeeded: usize,
    pub skipped: usize,
    pub failed: Vec<BatchFailure>,
    /// Whether cancellation stopped the batch before all items finished.
    pub cancelled: bool,
}

pub(crate) enum BatchEvent<'a> {
    #[cfg(test)]
    Exporting { index: usize, source: &'a Path },
    Finished {
        index: usize,
        source: &'a Path,
        outcome: BatchOutcome<'a>,
        elapsed: Duration,
    },
}

pub(crate) enum BatchOutcome<'a> {
    Succeeded(&'a Path),
    Skipped(&'a Path),
    Failed(&'a str),
}

type EventCallback<'a> = &'a mut dyn FnMut(BatchEvent<'_>);

pub(crate) fn run_batch(
    items: &[BatchJobItem],
    recipe: &BatchRecipeSource,
    config: &BatchOutputConfig,
    progress: &BatchProgress,
    on_event: Option<EventCallback<'_>>,
) -> Result<BatchReport, String> {
    if progress.total != items.len() {
        return Err("批处理进度的项目总数与输入不符".into());
    }
    let suffix = OsStr::new(&config.suffix);
    if !valid_suffix(suffix) {
        return Err("输出后缀不能包含路径分隔符或空字节".into());
    }
    let jobs = items.iter().map(|item| {
        let job = (|| {
            let stem = &item.relative_output_stem;
            if !stem
                .components()
                .all(|part| matches!(part, Component::Normal(_)))
            {
                return Err("输出需要相对于输出目录的路径".into());
            }
            let name = output_name(stem.file_name(), suffix, config.format)?;
            let output = config.output_dir.join(stem.with_file_name(name));
            let input = recipe.input(
                &item.source,
                config.default_encoding,
                config.default_raw_wb,
                config.auto_exposure,
            );
            Ok((output, input))
        })();
        (item.source.as_path(), job)
    });
    Ok(run_jobs(
        jobs,
        ProtectedSources::new(
            items
                .iter()
                .map(|item| item.source.as_path())
                .chain(config.protected_sources.iter().map(PathBuf::as_path)),
        ),
        ExportOptions {
            format: config.format,
            color_space: config.color_space,
            existing_output: if config.overwrite {
                ExistingOutput::Replace
            } else {
                ExistingOutput::Skip
            },
        },
        progress,
        on_event,
    ))
}

pub(crate) enum JobInput<'a> {
    Photo(&'a Path, EditParameters),
    Frame(&'a Path, EditParameters),
    Record(&'a EditRecord),
}

impl JobInput<'_> {
    fn open(self) -> Result<(Photo, EditParameters), String> {
        match self {
            Self::Photo(path, parameters) => {
                let (encoding, raw_wb) = match parameters.input {
                    EditInput::Raster(encoding) => (encoding, RawWhiteBalance::default()),
                    EditInput::Raw(balance) => (InputEncoding::default(), balance),
                };
                Ok((open_photo(path, encoding, raw_wb)?, parameters))
            }
            Self::Frame(path, parameters) => open_record_source(path, parameters)
                .map_err(|error| format!("无法读取照片 · {error}")),
            Self::Record(record) => {
                open_record_source(&record.source, record.parameters).map_err(|error| {
                    format!(
                        "无法读取编辑记录原片「{}」 · {error}",
                        record.source.display()
                    )
                })
            }
        }
    }

    pub(crate) fn open_for_contact_sheet(
        self,
        max_side: u32,
    ) -> Result<(Photo, EditParameters), String> {
        match self {
            Self::Photo(path, parameters) | Self::Frame(path, parameters)
                if parameters.crop.is_none() =>
            {
                crate::edit::open_record_thumbnail_source(path, parameters, max_side)
                    .map_err(|error| format!("无法读取照片 · {error}"))
            }
            _ => self.open(),
        }
    }
}

pub(crate) fn engine_for_frame(
    cache: &mut Option<(Settings, u64, Engine)>,
    parameters: EditParameters,
    auto_exposure_ev: f64,
) -> Result<&Engine, String> {
    let auto_ev_bits = (auto_exposure_ev + 0.0).to_bits();
    if cache
        .as_ref()
        .is_none_or(|(settings, cached_auto_ev, engine)| {
            *settings != parameters.settings
                || *cached_auto_ev != auto_ev_bits
                || engine.effect_seed() != parameters.effect_seed
        })
    {
        *cache = Some((
            parameters.settings,
            auto_ev_bits,
            Engine::new_with_exposure(
                parameters.settings,
                parameters.effect_seed,
                auto_exposure_ev,
            )?,
        ));
    }
    Ok(&cache.as_ref().expect("批处理引擎已创建").2)
}

pub(crate) struct ExportOptions {
    pub(crate) format: ExportFormat,
    pub(crate) color_space: OutputColorSpace,
    pub(crate) existing_output: ExistingOutput,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExistingOutput {
    Error,
    Skip,
    Replace,
}

enum ItemOutput {
    Succeeded(PathBuf),
    Skipped(PathBuf),
}

struct BatchExecutor {
    options: ExportOptions,
    protected: ProtectedSources,
    claimed: OutputClaims,
    engine: Option<(Settings, u64, Engine)>,
}

pub(crate) fn run_jobs<'a>(
    jobs: impl Iterator<Item = (&'a Path, Result<(PathBuf, JobInput<'a>), String>)>,
    protected: ProtectedSources,
    options: ExportOptions,
    progress: &BatchProgress,
    mut on_event: Option<EventCallback<'_>>,
) -> BatchReport {
    let mut executor = BatchExecutor {
        options,
        protected,
        claimed: OutputClaims::default(),
        engine: None,
    };
    let mut report = BatchReport::default();
    for (index, (source, job)) in jobs.enumerate() {
        let Some(export) = progress.start(index, source) else {
            report.cancelled = true;
            break;
        };
        let start = Instant::now();
        let result = job.and_then(|(output, input)| {
            executor.export_item(output, input, &export, |height| {
                progress.set_height(height);
                #[cfg(test)]
                if let Some(callback) = &mut on_event {
                    callback(BatchEvent::Exporting { index, source });
                }
            })
        });
        let Some(result) = progress.finish(result) else {
            report.cancelled = true;
            break;
        };
        let outcome = match result {
            Ok(ItemOutput::Succeeded(ref output)) => {
                report.succeeded += 1;
                BatchOutcome::Succeeded(output)
            }
            Ok(ItemOutput::Skipped(ref output)) => {
                report.skipped += 1;
                BatchOutcome::Skipped(output)
            }
            Err(error) => {
                report.failed.push(BatchFailure {
                    source: source.to_owned(),
                    error,
                });
                BatchOutcome::Failed(&report.failed.last().unwrap().error)
            }
        };
        if let Some(callback) = &mut on_event {
            callback(BatchEvent::Finished {
                index,
                source,
                outcome,
                elapsed: start.elapsed(),
            });
        }
    }
    report
}

impl BatchExecutor {
    fn export_item(
        &mut self,
        output: PathBuf,
        input: JobInput<'_>,
        progress: &ExportProgress,
        exporting: impl FnOnce(u32),
    ) -> Result<ItemOutput, String> {
        let directory = ensure_output_directory(parent_dir(&output))?;
        let destination = directory.join(output.file_name().ok_or("输出需要文件名")?);
        self.claimed.claim(&destination)?;
        if self.options.existing_output == ExistingOutput::Skip {
            match destination.symlink_metadata() {
                Ok(_) => {
                    self.claimed.written.insert(&destination);
                    return Ok(ItemOutput::Skipped(output));
                }
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(format!("无法检查输出路径 · {error}")),
            }
        }

        self.protected.check(&destination)?;

        let (photo, parameters) = input.open()?;
        if progress.is_cancelled() {
            return Err("导出已取消".into());
        }
        let height = parameters.crop.map_or_else(
            || photo.rotated_dimensions(parameters.rotation).1,
            |crop| crop.height,
        );
        exporting(height);
        let auto_exposure_ev = if parameters.settings.auto_exposure.enabled {
            photo.measure_auto_exposure(
                parameters.rotation,
                parameters.crop,
                parameters.settings.auto_exposure.method,
            )?
        } else {
            0.0
        };
        let engine = engine_for_frame(&mut self.engine, parameters, auto_exposure_ev)?;
        let result = photo.export_checked(
            &destination,
            engine,
            self.options.format,
            self.options.color_space,
            parameters.rotation,
            parameters.crop,
            self.options.existing_output == ExistingOutput::Replace,
            progress,
            || self.protected.check(&destination),
        );
        let outcome = match result {
            Ok(()) => ItemOutput::Succeeded(output),
            Err(ExportError::DestinationExists(_))
                if self.options.existing_output == ExistingOutput::Skip =>
            {
                ItemOutput::Skipped(output)
            }
            Err(error) => {
                return Err(format!(
                    "无法导出「{}」 · {}",
                    output.display(),
                    String::from(error),
                ));
            }
        };
        self.claimed.written.insert(&destination);
        Ok(outcome)
    }
}

#[cfg(test)]
mod tests;
