use crate::{
    batch::{
        BatchEvent, BatchItem, BatchOutcome, BatchProgress, ExistingOutput, ExportOptions,
        InputRecipe, JobInput, discover_inputs, output_name, photo_parameters, protection_error,
        run_jobs, valid_suffix,
    },
    edit::{EditInput, EditPreset, edit_record_stem, is_edit_record_path, is_preset_path},
    engine::{AutoExposureSettings, OutputColorSpace},
    photo::{ExportFormat, InputEncoding, MeteringMethod, RawWhiteBalance},
    storage::ProtectedSources,
};
use std::{
    ffi::{OsStr, OsString},
    path::PathBuf,
    process::ExitCode,
};

#[cfg(test)]
use crate::{
    edit::{EditParameters, EditRecord},
    engine::{Engine, Settings},
    photo::{ExportProgress, Photo, Rotation},
};
#[cfg(test)]
use std::{fs, path::Path};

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
                if !valid_suffix(&suffix) {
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
        let items = discover_inputs(&self.inputs, self.recursive, self.output_dir.as_deref());
        if items.is_empty() {
            return Err("未找到支持的照片或显式指定的编辑记录".into());
        }
        if let Some(jobs) = self.jobs {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(jobs)
                .build()
                .map_err(|error| format!("无法创建批处理线程池 · {error}"))?;
            pool.install(|| self.process(items, preset))
        } else {
            self.process(items, preset)
        }
    }

    fn process(&self, items: Vec<BatchItem>, preset: Option<EditPreset>) -> Result<bool, String> {
        let protected = ProtectedSources::new(items.iter().flat_map(BatchItem::sources))
            .map_err(protection_error)?;
        let total = items.len();
        let mut on_event = |event: BatchEvent<'_>| match event {
            BatchEvent::Finished {
                index,
                source,
                outcome,
                elapsed,
            } => {
                let number = index + 1;
                let input = source.display();
                match outcome {
                    BatchOutcome::Succeeded(output) => println!(
                        "[{number}/{total}] OK {input} -> {} ({} ms)",
                        output.display(),
                        elapsed.as_millis()
                    ),
                    BatchOutcome::Failed(error) => {
                        eprintln!("[{number}/{total}] ERR {input}: {error}")
                    }
                    BatchOutcome::Skipped(output) => {
                        unreachable!(
                            "CLI treats existing output {} as an error",
                            output.display()
                        )
                    }
                }
            }
            #[cfg(test)]
            BatchEvent::Exporting { .. } => {}
        };
        let report = run_jobs(
            items
                .iter()
                .map(|item| (item.path.as_path(), self.prepare_job(item, preset))),
            protected,
            ExportOptions {
                format: self.format,
                color_space: self.color_space,
                existing_output: if self.overwrite {
                    ExistingOutput::Replace
                } else {
                    ExistingOutput::Error
                },
            },
            &BatchProgress::new(total),
            Some(&mut on_event),
        );
        let succeeded = report.succeeded;
        let failed = report.failed.len();
        let summary = format!("批处理完成：共 {total} 项，成功 {succeeded} 项，失败 {failed} 项");
        if failed == 0 {
            println!("{summary}");
        } else {
            eprintln!("{summary}");
        }
        Ok(failed == 0)
    }

    fn prepare_job<'a>(
        &self,
        item: &'a BatchItem,
        preset: Option<EditPreset>,
    ) -> Result<(PathBuf, JobInput<'a>), String> {
        let recipe = item.recipe.as_ref().map_err(Clone::clone)?;
        let stem = if is_edit_record_path(&item.path) {
            edit_record_stem(&item.path)
        } else {
            item.path.file_stem()
        };
        let suffix = self.suffix.as_deref().unwrap_or_else(|| {
            OsStr::new(if self.output_dir.is_none() {
                "-暗房"
            } else {
                ""
            })
        });
        let name = output_name(stem, suffix, self.format)?;
        let output = match &self.output_dir {
            Some(root) if item.relative_dir.as_os_str().is_empty() => root.join(name),
            Some(root) => root.join(&item.relative_dir).join(name),
            None => item.path.with_file_name(name),
        };

        let input = match recipe {
            InputRecipe::Photo => {
                let mut parameters = photo_parameters(
                    &item.path,
                    self.input_encoding.unwrap_or_default(),
                    RawWhiteBalance::default(),
                    self.seed.unwrap_or_default(),
                    preset,
                );
                if let (EditInput::Raw(_), Some(balance)) = (parameters.input, self.raw_wb) {
                    parameters.input = EditInput::Raw(balance);
                }
                if let Some(auto_exposure) = self.auto_exposure {
                    parameters.settings.auto_exposure = auto_exposure;
                }
                JobInput::Photo(&item.path, parameters)
            }
            InputRecipe::Record(record) => JobInput::Record(record),
        };
        Ok((output, input))
    }
}

#[cfg(test)]
mod tests;
