use crate::{
    edit::{
        EditInput, EditParameters, EditPreset, EditRecord, edit_record_stem, is_edit_record_path,
        is_preset_path, open_record_source,
    },
    engine::{AutoExposureSettings, Engine, OutputColorSpace, Settings},
    photo::{
        ExportFormat, ExportProgress, InputEncoding, MeteringMethod, Photo, RawWhiteBalance,
        Rotation, is_raw_path,
    },
};
use std::{
    collections::HashSet,
    ffi::{OsStr, OsString},
    fs, io,
    path::{Path, PathBuf},
    process::ExitCode,
    time::Instant,
};

const USAGE: &str = "用法：
  spektrafilm-desktop [--] [原片或编辑记录]
  spektrafilm-desktop batch [选项] <输入>...
  spektrafilm-desktop --help | --version
";
const BATCH_HELP: &str = "用法：spektrafilm-desktop batch [选项] <输入>...

输入可为照片、单图编辑记录或目录。
  -p, --preset <文件>         应用暗房预设
  -o, --output-dir <目录>     指定输出目录（默认与输入同目录）
  -f, --format <格式>         tiff-16（默认）、tiff-32f、exr、jpeg
  -c, --color-space <色域>    srgb（默认）、display-p3、adobe-rgb、rec2020、prophoto-rgb
      --input-encoding <编码>  srgb（默认）、linear-srgb、linear-prophoto
      --raw-wb <白平衡>       camera、daylight、tungsten 或 KELVIN[:TINT]
      --auto-exposure <测光>  center-weighted（默认）、average、median、partial、matrix、
                              multi-zone、highlight-weighted 或 off
      --seed <种子>           十进制或 0x 十六进制（默认 0）
      --suffix <后缀>         指定 -o 时默认为空，否则为 -暗房
  -r, --recursive             递归扫描目录
      --overwrite             覆盖已存在的非原片目标
  -j, --jobs <线程数>         指定每张照片的 Rayon 线程数
  -h, --help                  显示批处理帮助
  --                          其后的参数均为输入路径
";

#[derive(Debug)]
pub(crate) enum Invocation {
    Gui(Option<PathBuf>),
    Cli(Command),
}

#[derive(Debug)]
pub(crate) enum Command {
    Help,
    Version,
    BatchHelp,
    Batch(BatchOptions),
}

#[derive(Debug, Default)]
pub(crate) struct BatchOptions {
    inputs: Vec<PathBuf>,
    preset: Option<PathBuf>,
    output_dir: Option<PathBuf>,
    format: ExportFormat,
    color_space: OutputColorSpace,
    input_encoding: Option<InputEncoding>,
    raw_wb: Option<RawWhiteBalance>,
    auto_exposure: Option<AutoExposureSettings>,
    seed: Option<u64>,
    suffix: Option<OsString>,
    recursive: bool,
    overwrite: bool,
    jobs: Option<usize>,
}

pub(crate) fn parse(args: impl IntoIterator<Item = OsString>) -> Result<Invocation, String> {
    let mut args = args.into_iter();
    let Some(first) = args.next() else {
        return Ok(Invocation::Gui(None));
    };
    if first == "batch" {
        return parse_batch(args).map(Invocation::Cli);
    }
    if first == "--" {
        return match (args.next(), args.next()) {
            (Some(path), None) => Ok(Invocation::Gui(Some(path.into()))),
            _ => Err("「--」后需要一个照片或编辑记录路径".into()),
        };
    }
    if args.next().is_some() {
        return Err("批量处理多个输入请使用 batch 子命令".into());
    }
    match first.to_str() {
        Some("-h" | "--help" | "help") => Ok(Invocation::Cli(Command::Help)),
        Some("-V" | "--version") => Ok(Invocation::Cli(Command::Version)),
        _ if first.as_encoded_bytes().starts_with(b"-") => {
            Err(format!("未知选项「{}」", first.to_string_lossy()))
        }
        _ => Ok(Invocation::Gui(Some(first.into()))),
    }
}

fn parse_batch(mut args: impl Iterator<Item = OsString>) -> Result<Command, String> {
    let mut options = BatchOptions::default();
    while let Some(arg) = args.next() {
        if arg == "--" {
            options.inputs.extend(args.map(PathBuf::from));
            break;
        }
        if !arg.as_encoded_bytes().starts_with(b"-") || arg == "-" {
            options.inputs.push(arg.into());
            continue;
        }

        let bytes = arg.as_encoded_bytes();
        let (flag, inline) = match bytes.iter().position(|&byte| byte == b'=') {
            // SAFETY: Both slices come from this OsStr and split at the ASCII '='.
            Some(index) => unsafe {
                (
                    OsStr::from_encoded_bytes_unchecked(&bytes[..index]),
                    Some(OsStr::from_encoded_bytes_unchecked(&bytes[index + 1..])),
                )
            },
            None => (arg.as_os_str(), None),
        };
        let mut value = || {
            inline
                .map(OsStr::to_os_string)
                .or_else(|| {
                    args.next().filter(|arg| {
                        arg == "-"
                            || (arg != "--"
                                && (flag == "--suffix"
                                    || !arg.as_encoded_bytes().starts_with(b"-")))
                    })
                })
                .ok_or_else(|| format!("选项「{}」需要一个值", flag.to_string_lossy()))
        };
        match flag.to_str() {
            Some("-h" | "--help") if inline.is_none() => return Ok(Command::BatchHelp),
            Some("-r" | "--recursive") if inline.is_none() => options.recursive = true,
            Some("--overwrite") if inline.is_none() => options.overwrite = true,
            Some("-p" | "--preset") => options.preset = Some(parse_path(value()?, flag)?),
            Some("-o" | "--output-dir") => options.output_dir = Some(parse_path(value()?, flag)?),
            Some("-f" | "--format") => {
                options.format = parse_value(value()?, flag, |value| match value {
                    "tiff16" => Some(ExportFormat::Tiff16),
                    "tiff32f" => Some(ExportFormat::Tiff32F),
                    "jpg" => Some(ExportFormat::Jpeg),
                    _ => ExportFormat::ALL
                        .into_iter()
                        .find(|format| format.id() == value),
                })?;
            }
            Some("-c" | "--color-space") => {
                options.color_space = parse_value(value()?, flag, |value| {
                    OutputColorSpace::ALL
                        .into_iter()
                        .find(|space| space.id() == value)
                })?;
            }
            Some("--input-encoding") => {
                options.input_encoding = Some(parse_value(value()?, flag, |value| match value {
                    "srgb" => Some(InputEncoding::Srgb),
                    "linear-srgb" => Some(InputEncoding::LinearSrgb),
                    "linear-prophoto" => Some(InputEncoding::LinearProPhoto),
                    _ => None,
                })?);
            }
            Some("--raw-wb") => options.raw_wb = Some(parse_value(value()?, flag, parse_raw_wb)?),
            Some("--auto-exposure") => {
                options.auto_exposure = Some(parse_value(value()?, flag, |value| {
                    if value == "off" {
                        return Some(AutoExposureSettings::off());
                    }
                    let method = if value == "multizone" {
                        Some(MeteringMethod::MultiZone)
                    } else {
                        MeteringMethod::ALL
                            .into_iter()
                            .find(|method| method.id() == value)
                    }?;
                    Some(AutoExposureSettings {
                        enabled: true,
                        method,
                    })
                })?);
            }
            Some("--seed") => {
                options.seed = Some(parse_value(value()?, flag, |value| {
                    if let Some(hex) = value.strip_prefix("0x") {
                        u64::from_str_radix(hex, 16).ok()
                    } else {
                        value.parse().ok()
                    }
                })?);
            }
            Some("--suffix") => {
                let suffix = value()?;
                if suffix.as_encoded_bytes().iter().any(|&byte| {
                    byte == 0
                        || std::path::is_separator(char::from(byte))
                        || (cfg!(windows) && byte == b':')
                }) {
                    return Err("选项「--suffix」不能包含路径分隔符或空字节".into());
                }
                options.suffix = Some(suffix);
            }
            Some("-j" | "--jobs") => {
                options.jobs = Some(parse_value(value()?, flag, |value| {
                    value.parse::<usize>().ok().filter(|&jobs| jobs > 0)
                })?);
            }
            _ if inline.is_some()
                && matches!(
                    flag.to_str(),
                    Some("-h" | "--help" | "-r" | "--recursive" | "--overwrite")
                ) =>
            {
                return Err(format!("选项「{}」不接受值", flag.to_string_lossy()));
            }
            _ => return Err(format!("未知批处理选项「{}」", flag.to_string_lossy())),
        }
    }

    options.validate()?;
    Ok(Command::Batch(options))
}

fn parse_value<T>(
    value: OsString,
    flag: &OsStr,
    parse: impl FnOnce(&str) -> Option<T>,
) -> Result<T, String> {
    value
        .to_str()
        .and_then(|value| parse(&value.to_ascii_lowercase()))
        .ok_or_else(|| {
            format!(
                "选项「{}」的值无效：「{}」",
                flag.to_string_lossy(),
                value.to_string_lossy()
            )
        })
}

fn parse_path(value: OsString, flag: &OsStr) -> Result<PathBuf, String> {
    if value.is_empty() {
        return Err(format!("选项「{}」需要非空路径", flag.to_string_lossy()));
    }
    Ok(value.into())
}

fn parse_raw_wb(value: &str) -> Option<RawWhiteBalance> {
    let balance = match value {
        "camera" => RawWhiteBalance::Camera,
        "daylight" => RawWhiteBalance::Daylight,
        "tungsten" => RawWhiteBalance::Tungsten,
        _ => {
            let (kelvin, tint) = value.split_once(':').unwrap_or((value, "0"));
            let (kelvin, tint) = (kelvin.parse().ok()?, tint.parse().ok()?);
            if !(2500..=10000).contains(&kelvin) || !(-100..=100).contains(&tint) {
                return None;
            }
            RawWhiteBalance::Custom { kelvin, tint }
        }
    };
    Some(balance)
}

impl BatchOptions {
    fn validate(&self) -> Result<(), String> {
        if self.inputs.is_empty() {
            return Err("批处理需要至少一个输入".into());
        }
        if let Some(path) = self.inputs.iter().find(|path| is_preset_path(path)) {
            return Err(format!(
                "「{}」是预设，请用 -p / --preset <文件> 加载",
                path.display()
            ));
        }
        if (self.preset.is_some()
            || self.input_encoding.is_some()
            || self.raw_wb.is_some()
            || self.auto_exposure.is_some()
            || self.seed.is_some())
            && self.inputs.iter().any(|path| is_edit_record_path(path))
        {
            return Err(".spektrafilm.json 编辑记录已包含完整的单图配方，不能与 --preset、--input-encoding、--raw-wb、--auto-exposure 或 --seed 同时使用".into());
        }
        Ok(())
    }
}

pub(crate) fn usage_error(error: String) -> ExitCode {
    eprintln!("错误：{error}\n{USAGE}批处理选项见 spektrafilm-desktop batch --help");
    ExitCode::from(2)
}

pub(crate) fn run(command: Command) -> ExitCode {
    match command {
        Command::Help => println!("{USAGE}批处理选项见 spektrafilm-desktop batch --help"),
        Command::Version => println!("{} {}", env!("CARGO_PKG_NAME"), env!("CARGO_PKG_VERSION")),
        Command::BatchHelp => print!("{BATCH_HELP}"),
        Command::Batch(options) => {
            return match options.run() {
                Ok(true) => ExitCode::SUCCESS,
                Ok(false) => ExitCode::from(1),
                Err(error) => usage_error(error),
            };
        }
    }
    ExitCode::SUCCESS
}

enum InputRecipe {
    Photo,
    Record(Box<EditRecord>),
}

struct BatchItem {
    path: PathBuf,
    relative_dir: PathBuf,
    recipe: Result<InputRecipe, String>,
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

    fn sources(&self) -> impl Iterator<Item = &Path> {
        let record_source = match &self.recipe {
            Ok(InputRecipe::Record(record)) => Some(record.source.as_path()),
            _ => None,
        };
        std::iter::once(self.path.as_path()).chain(record_source)
    }
}

fn discover_inputs(options: &BatchOptions) -> Vec<BatchItem> {
    let excluded_dir = options
        .output_dir
        .as_ref()
        .and_then(|path| path.canonicalize().ok());
    let mut items = Vec::new();
    for path in &options.inputs {
        match path.metadata() {
            Ok(metadata) if metadata.is_dir() => {
                let scan = DirectoryScan {
                    recursive: options.recursive,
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

fn is_photo_path(path: &Path) -> bool {
    is_raw_path(path)
        || path.extension().is_some_and(|extension| {
            [b"jpg".as_slice(), b"jpeg", b"png", b"tif", b"tiff", b"exr"]
                .into_iter()
                .any(|supported| extension.as_encoded_bytes().eq_ignore_ascii_case(supported))
        })
}

struct DirectoryScan<'a> {
    recursive: bool,
    excluded_dir: Option<&'a Path>,
}

impl DirectoryScan<'_> {
    fn walk(&self, dir: &Path, relative_dir: &Path, items: &mut Vec<BatchItem>) {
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
struct FileIdentities {
    #[cfg(unix)]
    files: HashSet<(u64, u64)>,
    #[cfg(windows)]
    files: Vec<PathBuf>,
}

impl FileIdentities {
    fn insert(&mut self, path: &Path) {
        if let Ok(metadata) = path.metadata()
            && metadata.is_file()
        {
            #[cfg(unix)]
            self.files.insert(crate::edit::file_identity(&metadata));
            #[cfg(windows)]
            self.files.push(path.to_owned());
        }
    }

    fn contains(&self, path: &Path) -> Result<bool, String> {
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
struct ProtectedSources {
    entries: HashSet<PathBuf>,
    identities: FileIdentities,
}

impl ProtectedSources {
    fn new<'a>(sources: impl Iterator<Item = &'a Path>) -> Self {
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

    fn check(&self, destination: &Path) -> Result<(), String> {
        if self.entries.contains(destination) || self.identities.contains(destination)? {
            return Err("输出不能覆盖本批输入、原片或指向它们的文件".into());
        }
        Ok(())
    }
}

#[derive(Default)]
struct OutputClaims {
    paths: HashSet<PathBuf>,
    written: FileIdentities,
}

impl OutputClaims {
    fn claim(&mut self, destination: &Path) -> Result<(), String> {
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

impl BatchOptions {
    fn run(&self) -> Result<bool, String> {
        let preset = self
            .preset
            .as_deref()
            .map(|path| {
                EditPreset::read(path)
                    .map_err(|error| format!("无法加载预设「{}」 · {error}", path.display()))
            })
            .transpose()?;
        let items = discover_inputs(self);
        if items.is_empty() {
            return Err("未找到支持的照片或显式指定的编辑记录".into());
        }
        if let Some(jobs) = self.jobs {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(jobs)
                .build()
                .map_err(|error| format!("无法创建批处理线程池 · {error}"))?;
            Ok(pool.install(|| self.process(items, preset)))
        } else {
            Ok(self.process(items, preset))
        }
    }

    fn process(&self, items: Vec<BatchItem>, preset: Option<EditPreset>) -> bool {
        let protected = ProtectedSources::new(items.iter().flat_map(BatchItem::sources));
        let mut claimed = OutputClaims::default();
        let mut engine = None;
        let total = items.len();
        let mut succeeded = 0;
        for (index, item) in items.iter().enumerate() {
            let start = Instant::now();
            let input = item.path.display();
            let number = index + 1;
            match self.export_item(item, preset, &protected, &mut claimed, &mut engine) {
                Ok(output) => {
                    succeeded += 1;
                    println!(
                        "[{number}/{total}] OK {input} -> {} ({} ms)",
                        output.display(),
                        start.elapsed().as_millis()
                    );
                }
                Err(error) => eprintln!("[{number}/{total}] ERR {input}: {error}"),
            }
        }
        let failed = total - succeeded;
        let summary = format!("批处理完成：共 {total} 项，成功 {succeeded} 项，失败 {failed} 项");
        if failed == 0 {
            println!("{summary}");
        } else {
            eprintln!("{summary}");
        }
        failed == 0
    }

    fn output_path(&self, item: &BatchItem) -> Result<PathBuf, String> {
        let stem = if is_edit_record_path(&item.path) {
            edit_record_stem(&item.path)
        } else {
            item.path.file_stem()
        };
        let mut name = stem
            .filter(|stem| !stem.is_empty())
            .ok_or("输出需要主文件名")?
            .to_os_string();
        if let Some(suffix) = &self.suffix {
            name.push(suffix);
        } else if self.output_dir.is_none() {
            name.push("-暗房");
        }
        name.push(".");
        name.push(self.format.extension());

        Ok(match &self.output_dir {
            Some(root) if item.relative_dir.as_os_str().is_empty() => root.join(name),
            Some(root) => root.join(&item.relative_dir).join(name),
            None => item.path.with_file_name(name),
        })
    }

    fn export_item(
        &self,
        item: &BatchItem,
        preset: Option<EditPreset>,
        protected: &ProtectedSources,
        claimed: &mut OutputClaims,
        cached_engine: &mut Option<(Settings, u64, Engine)>,
    ) -> Result<PathBuf, String> {
        let recipe = item.recipe.as_ref().map_err(Clone::clone)?;
        let output = self.output_path(item)?;
        let directory = parent_dir(&output);
        fs::create_dir_all(directory).map_err(|error| format!("无法创建输出目录 · {error}"))?;
        let destination = directory
            .canonicalize()
            .map_err(|error| format!("无法定位输出目录 · {error}"))?
            .join(output.file_name().ok_or("输出需要文件名")?);
        claimed.claim(&destination)?;
        protected.check(&destination)?;

        let (photo, mut parameters) = match recipe {
            InputRecipe::Photo => self.open_photo(&item.path, preset)?,
            InputRecipe::Record(record) => open_record_source(&record.source, record.parameters)
                .map_err(|error| {
                    format!(
                        "无法读取编辑记录原片「{}」 · {error}",
                        record.source.display()
                    )
                })?,
        };
        if let Some(auto_exposure) = self.auto_exposure {
            parameters.settings.auto_exposure = auto_exposure;
        }
        let auto_exposure_ev = if parameters.settings.auto_exposure.enabled {
            photo.measure_auto_exposure(
                parameters.rotation,
                parameters.crop,
                parameters.settings.auto_exposure.method,
            )?
        } else {
            0.0
        };
        let auto_ev_bits = (auto_exposure_ev + 0.0).to_bits();

        if cached_engine
            .as_ref()
            .is_none_or(|(settings, cached_auto_ev, engine)| {
                *settings != parameters.settings
                    || *cached_auto_ev != auto_ev_bits
                    || engine.effect_seed() != parameters.effect_seed
            })
        {
            *cached_engine = Some((
                parameters.settings,
                auto_ev_bits,
                Engine::new_with_exposure(
                    parameters.settings,
                    parameters.effect_seed,
                    auto_exposure_ev,
                )?,
            ));
        }
        let (_, _, engine) = cached_engine.as_ref().expect("批处理引擎已创建");
        photo
            .export_checked(
                &destination,
                engine,
                self.format,
                self.color_space,
                parameters.rotation,
                parameters.crop,
                self.overwrite,
                &ExportProgress::default(),
                || protected.check(&destination),
            )
            .map_err(|error| format!("无法导出「{}」 · {error}", output.display()))?;
        claimed.written.insert(&destination);
        Ok(output)
    }

    fn open_photo(
        &self,
        path: &Path,
        preset: Option<EditPreset>,
    ) -> Result<(Photo, EditParameters), String> {
        let encoding = self.input_encoding.unwrap_or_default();
        let input = if is_raw_path(path) {
            EditInput::Raw(RawWhiteBalance::default())
        } else {
            EditInput::Raster(encoding)
        };
        let mut parameters = EditParameters {
            settings: Settings::default(),
            input,
            rotation: Rotation::None,
            crop: None,
            effect_seed: self.seed.unwrap_or_default(),
        };
        if let Some(preset) = preset {
            parameters = preset.apply_to(parameters).0;
        }
        if let (EditInput::Raw(_), Some(balance)) = (parameters.input, self.raw_wb) {
            parameters.input = EditInput::Raw(balance);
        }
        let photo = match parameters.input {
            EditInput::Raster(encoding) => Photo::open(path, encoding),
            EditInput::Raw(balance) => Photo::open_with_raw(path, encoding, balance),
        }
        .map_err(|error| format!("无法读取照片 · {error}"))?;
        Ok((photo, parameters))
    }
}

#[cfg(test)]
mod tests;
