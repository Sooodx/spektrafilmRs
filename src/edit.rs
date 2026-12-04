//! Versioned recipes for reapplying darkroom adjustments to a source photo.

use crate::{
    engine::{
        AutoExposureSettings, DiffusionFilterFamily, DiffusionFilterSettings, FILM_INFOS,
        OutputPath, PAPER_INFOS, PreflashSettings, PrintCurveMorphSettings, ScannerSettings,
        Settings, SpatialSettings,
    },
    photo::{
        CropRect, InputEncoding, MeteringMethod, Photo, RawWhiteBalance, Rotation, is_raw_path,
    },
};
use serde::{Deserialize, Serialize};
use std::{
    ffi::OsStr,
    fs::{self, File},
    io::{self, Read, Write},
    path::{self, Path, PathBuf},
};
use tempfile::NamedTempFile;

mod history;
mod preset;
#[cfg(test)]
mod tests;

pub(crate) use history::EditHistory;
pub(crate) use preset::{EditPreset, PRESET_SUFFIX, is_preset_path};

const SUFFIX: &[u8] = b".spektrafilm.json";
const KIND: &str = "spektrafilm.edit";
const VERSION: u64 = 1;
const MAX_RECORD_BYTES: u64 = 64 * 1024;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum EditInput {
    Raster(InputEncoding),
    Raw(RawWhiteBalance),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct EditParameters {
    pub(crate) settings: Settings,
    pub(crate) input: EditInput,
    pub(crate) rotation: Rotation,
    pub(crate) crop: Option<CropRect>,
    pub(crate) effect_seed: u64,
}

#[derive(Clone)]
pub(crate) struct EditRecord {
    pub(crate) source: PathBuf,
    pub(crate) parameters: EditParameters,
}

pub(crate) fn is_edit_record_path(path: &Path) -> bool {
    has_suffix(path, SUFFIX)
}

pub(crate) fn edit_record_stem(path: &Path) -> Option<&OsStr> {
    if !is_edit_record_path(path) {
        return None;
    }
    let name = file_name(path)?.as_encoded_bytes();
    // SAFETY: The prefix comes from this OsStr and ends before the ASCII dot.
    Some(unsafe { OsStr::from_encoded_bytes_unchecked(&name[..name.len() - SUFFIX.len()]) })
        .filter(|stem| !stem.is_empty())
}

fn has_suffix(path: &Path, suffix: &[u8]) -> bool {
    file_name(path).is_some_and(|name| {
        let bytes = name.as_encoded_bytes();
        bytes.len() >= suffix.len()
            && bytes[bytes.len() - suffix.len()..].eq_ignore_ascii_case(suffix)
    })
}

impl EditRecord {
    pub(crate) fn read(path: &Path) -> Result<Self, String> {
        let path = path::absolute(path).map_err(|err| format!("无法定位编辑记录 · {err}"))?;
        let bytes = read_json_object(&path, "编辑记录")?;

        // Inspect the version before attempting to decode that version's fields.
        let header: RecordHeader = serde_json::from_slice(&bytes).map_err(record_read_error)?;
        if header.kind != KIND {
            return Err("该文件不是 spektrafilm 编辑记录".into());
        }
        if header.version != VERSION {
            return Err(format!("不支持编辑记录版本 {}", header.version));
        }
        let stored: StoredRecord = serde_json::from_slice(&bytes).map_err(record_read_error)?;
        let source = stored.source.into_path()?;
        let directory = path.parent().ok_or("无法定位编辑记录的所在目录")?;
        let parameters = EditParameters {
            settings: stored.settings.into_settings("编辑记录")?,
            input: stored.input.into(),
            rotation: Rotation::from_degrees(stored.rotation_degrees)
                .ok_or("编辑记录的旋转角度无效（仅支持 0、90、180、270）")?,
            crop: stored.crop.map(Into::into),
            effect_seed: stored.effect_seed,
        };
        parameters.validate()?;
        Ok(Self {
            source: directory.join(source),
            parameters,
        })
    }

    /// Commit to the specified path. Replacement applies to the directory entry at that path.
    pub(crate) fn write(&self, path: &Path, replace_existing: bool) -> Result<(), String> {
        self.parameters.validate()?;
        let source = absolute_source(&self.source, "编辑记录")?;
        let (directory, name) = write_target(path, "编辑记录")?;
        let target = directory.join(name);
        let stored_source = match source
            .parent()
            .and_then(|parent| parent.canonicalize().ok())
        {
            Some(source_directory) if source_directory == directory => {
                Path::new(source.file_name().ok_or("原片路径需要文件名")?)
            }
            _ => &source,
        };
        let stored = StoredRecord {
            kind: KIND.into(),
            version: VERSION,
            source: StoredPath::from_path(stored_source)?,
            settings: StoredSettings::from_settings(self.parameters.settings, "编辑记录")?,
            input: self.parameters.input.into(),
            rotation_degrees: self.parameters.rotation.degrees(),
            crop: self.parameters.crop.map(Into::into),
            effect_seed: self.parameters.effect_seed,
        };
        write_json(
            &target,
            &stored,
            Some(&source),
            replace_existing,
            "编辑记录",
        )
    }
}

pub(crate) fn open_record_source(
    path: &Path,
    parameters: EditParameters,
) -> Result<(Photo, EditParameters), String> {
    open_record_source_at_size(path, parameters, None)
}

pub(crate) fn open_record_thumbnail_source(
    path: &Path,
    parameters: EditParameters,
    max_side: u32,
) -> Result<(Photo, EditParameters), String> {
    open_record_source_at_size(path, parameters, Some(max_side))
}

fn open_record_source_at_size(
    path: &Path,
    mut parameters: EditParameters,
    max_side: Option<u32>,
) -> Result<(Photo, EditParameters), String> {
    if !path
        .metadata()
        .map_err(|error| error.to_string())?
        .is_file()
    {
        return Err("编辑记录的原片必须是普通文件".into());
    }
    let (encoding, balance) = match parameters.input {
        EditInput::Raster(encoding)
            if !is_raw_path(path) && !is_edit_record_path(path) && !is_preset_path(path) =>
        {
            (encoding, RawWhiteBalance::default())
        }
        EditInput::Raw(balance) if is_raw_path(path) => (InputEncoding::default(), balance),
        EditInput::Raster(_) => {
            return Err("此编辑记录需要普通照片（PNG、JPEG、TIFF 或 EXR）".into());
        }
        EditInput::Raw(_) => {
            return Err("此编辑记录需要 RAW 原片（DNG、CR2 或 RW2）".into());
        }
    };
    let photo = match max_side.filter(|_| parameters.crop.is_none()) {
        Some(max_side) => Photo::open_for_thumbnail_render(path, encoding, balance, max_side),
        None => Photo::open_with_raw(path, encoding, balance),
    }?;
    if let Some(crop) = parameters.crop {
        let (width, height) = photo.rotated_dimensions(parameters.rotation);
        parameters.crop = crop.validate_for(width, height)?;
    }
    Ok((photo, parameters))
}

fn read_json_object(path: &Path, label: &str) -> Result<Vec<u8>, String> {
    let read_error = |err| format!("无法读取{label} · {err}");
    let metadata = fs::metadata(path).map_err(read_error)?;
    if !metadata.is_file() {
        return Err(format!("{label}必须是普通文件"));
    }
    if metadata.len() > MAX_RECORD_BYTES {
        return Err(format!("{label}超过 64 KiB"));
    }
    let mut bytes = Vec::new();
    File::open(path)
        .map_err(read_error)?
        .take(MAX_RECORD_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(read_error)?;
    if bytes.len() as u64 > MAX_RECORD_BYTES {
        return Err(format!("{label}超过 64 KiB"));
    }
    if !matches!(
        bytes.iter().find(|byte| !byte.is_ascii_whitespace()),
        Some(b'{')
    ) {
        return Err(format!("{label}必须是 JSON 对象"));
    }
    Ok(bytes)
}

fn write_target<'a>(path: &'a Path, label: &str) -> Result<(PathBuf, &'a OsStr), String> {
    let name = file_name(path).ok_or_else(|| format!("{label}需要文件名"))?;
    let path = path::absolute(path).map_err(|err| format!("无法保存{label} · {err}"))?;
    let directory = path
        .parent()
        .ok_or_else(|| format!("无法定位{label}的所在目录"))?;
    // Resolve the parent once so the temporary and final paths share the same directory.
    let directory = directory
        .canonicalize()
        .map_err(|err| format!("无法保存{label} · {err}"))?;
    Ok((directory, name))
}

fn write_json(
    target: &Path,
    stored: &impl Serialize,
    protected_source: Option<&Path>,
    replace_existing: bool,
    label: &str,
) -> Result<(), String> {
    let write_error = |err| format!("无法保存{label} · {err}");
    let bytes =
        serde_json::to_vec_pretty(stored).map_err(|err| format!("无法保存{label} · {err}"))?;
    if bytes.len() as u64 >= MAX_RECORD_BYTES {
        return Err(format!("{label}超过 64 KiB"));
    }

    let directory = target
        .parent()
        .ok_or_else(|| format!("无法定位{label}的所在目录"))?;
    let mut temporary = NamedTempFile::new_in(directory).map_err(write_error)?;
    temporary.write_all(&bytes).map_err(write_error)?;
    temporary.write_all(b"\n").map_err(write_error)?;
    temporary.as_file().sync_all().map_err(write_error)?;
    if let Some(source) = protected_source {
        protect_source(source, target, label)?;
    }
    if replace_existing {
        temporary.persist(target)
    } else {
        temporary.persist_noclobber(target)
    }
    .map_err(|err| {
        if !replace_existing && err.error.kind() == io::ErrorKind::AlreadyExists {
            format!("{label}目标已存在")
        } else {
            write_error(err.error)
        }
    })?;
    Ok(())
}

fn record_read_error(err: impl std::fmt::Display) -> String {
    format!("无法读取编辑记录 · {err}")
}

fn protect_source(source: &Path, target: &Path, label: &str) -> Result<(), String> {
    let resolved_source_entry = source.parent().and_then(|parent| {
        let name = source.file_name()?;
        Some(parent.canonicalize().ok()?.join(name))
    });
    if source == target
        || resolved_source_entry.as_deref() == Some(target)
        || same_file(source, target).map_err(|err| format!("无法保存{label} · {err}"))?
    {
        return Err(format!("{label}不能覆盖原片或指向原片的文件"));
    }
    Ok(())
}

pub(crate) fn same_file(source: &Path, target: &Path) -> io::Result<bool> {
    let metadata = |path: &Path| match fs::metadata(path) {
        Ok(metadata) => Ok(Some(metadata)),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(err),
    };
    let (Some(source_metadata), Some(target_metadata)) = (metadata(source)?, metadata(target)?)
    else {
        return Ok(false);
    };
    #[cfg(unix)]
    {
        Ok(file_identity(&source_metadata) == file_identity(&target_metadata))
    }
    #[cfg(windows)]
    {
        if source_metadata.is_file() && target_metadata.is_file() {
            same_file::is_same_file(source, target)
        } else {
            Ok(source.canonicalize()? == target.canonicalize()?)
        }
    }
}

#[cfg(unix)]
pub(crate) fn file_identity(metadata: &fs::Metadata) -> (u64, u64) {
    use std::os::unix::fs::MetadataExt;
    (metadata.dev(), metadata.ino())
}

fn absolute_source(source: &Path, label: &str) -> Result<PathBuf, String> {
    validate_source_path(source, label)?;
    path::absolute(source).map_err(|err| format!("无法定位原片 · {err}"))
}

fn validate_source_path(path: &Path, label: &str) -> Result<(), String> {
    let has_partial_root = !path.is_absolute()
        && matches!(
            path.components().next(),
            Some(path::Component::Prefix(_) | path::Component::RootDir)
        );
    if has_partial_root
        || file_name(path).is_none()
        || path.as_os_str().as_encoded_bytes().contains(&0)
    {
        return Err(format!("{label}的原片路径无效"));
    }
    Ok(())
}

fn file_name(path: &Path) -> Option<&OsStr> {
    let name = path.file_name()?;
    // Path::file_name ignores trailing separators and `.` components.
    path.as_os_str()
        .as_encoded_bytes()
        .ends_with(name.as_encoded_bytes())
        .then_some(name)
}

impl EditParameters {
    fn validate(self) -> Result<(), String> {
        if let Some(crop) = self.crop {
            crop.validate_shape()?;
        }
        let raw_white_balance = match self.input {
            EditInput::Raw(balance) => Some(balance),
            EditInput::Raster(_) => None,
        };
        validate_adjustments(self.settings, raw_white_balance, "编辑记录")
    }
}

fn validate_adjustments(
    settings: Settings,
    raw_white_balance: Option<RawWhiteBalance>,
    label: &str,
) -> Result<(), String> {
    for (name, value, limit) in [
        ("相机曝光", settings.camera_ev, 8.0),
        ("放大曝光", settings.print_ev, 8.0),
        ("黄色滤色", settings.yellow, 40.0),
        ("品红滤色", settings.magenta, 40.0),
    ] {
        if !(-limit..=limit).contains(&value) {
            return Err(format!("{label}的{name}必须在 ±{limit} 范围内"));
        }
    }
    if let Some(RawWhiteBalance::Custom { kelvin, tint }) = raw_white_balance
        && (!(2500..=10000).contains(&kelvin) || !(-100..=100).contains(&tint))
    {
        return Err(format!(
            "{label}的自定义白平衡需要 2500–10000 K 和 ±100 色调"
        ));
    }
    settings
        .validate_print_effects()
        .map_err(|error| format!("{label}的{error}"))?;
    settings
        .spatial
        .validate()
        .map_err(|error| format!("{label}的{error}"))?;
    settings
        .scanner
        .validate(true)
        .map_err(|error| format!("{label}的{error}"))?;
    Ok(())
}

#[derive(Deserialize)]
struct RecordHeader {
    kind: String,
    version: u64,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct StoredRecord {
    kind: String,
    version: u64,
    source: StoredPath,
    settings: StoredSettings,
    input: StoredInput,
    #[serde(default, skip_serializing_if = "is_zero_rotation")]
    rotation_degrees: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    crop: Option<StoredCrop>,
    #[serde(default, skip_serializing_if = "is_zero_seed")]
    effect_seed: u64,
}

fn is_zero_rotation(degrees: &u16) -> bool {
    *degrees == 0
}

fn is_zero_seed(seed: &u64) -> bool {
    *seed == 0
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct StoredCrop {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

impl From<CropRect> for StoredCrop {
    fn from(
        CropRect {
            x,
            y,
            width,
            height,
        }: CropRect,
    ) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }
}

impl From<StoredCrop> for CropRect {
    fn from(
        StoredCrop {
            x,
            y,
            width,
            height,
        }: StoredCrop,
    ) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }
}

#[derive(Deserialize, Serialize)]
#[serde(untagged, deny_unknown_fields)]
enum StoredPath {
    Text(String),
    Unix { unix_bytes: Vec<u8> },
}

impl StoredPath {
    fn from_path(path: &Path) -> Result<Self, String> {
        if let Some(text) = path.to_str() {
            return Ok(Self::Text(text.into()));
        }
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            Ok(Self::Unix {
                unix_bytes: path.as_os_str().as_bytes().into(),
            })
        }
        #[cfg(not(unix))]
        Err("无法保存包含非 Unicode 字符的原片路径".into())
    }

    fn into_path(self) -> Result<PathBuf, String> {
        let path = match self {
            Self::Text(text) => PathBuf::from(text),
            #[cfg(unix)]
            Self::Unix { unix_bytes } => {
                use std::{ffi::OsString, os::unix::ffi::OsStringExt};
                PathBuf::from(OsString::from_vec(unix_bytes))
            }
            #[cfg(not(unix))]
            Self::Unix { .. } => return Err("当前系统无法读取 Unix 原片路径".into()),
        };
        validate_source_path(&path, "编辑记录")?;
        Ok(path)
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct StoredSettings {
    film: String,
    paper: String,
    #[serde(default, skip_serializing_if = "StoredOutputPath::is_print")]
    output_path: StoredOutputPath,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    auto_exposure: Option<StoredAutoExposureSettings>,
    camera_ev: f64,
    print_ev: f64,
    print_exposure_compensation: bool,
    yellow_cc: f64,
    magenta_cc: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    preflash: Option<StoredPreflashSettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    print_curve_morph: Option<StoredPrintCurveMorphSettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    spatial: Option<StoredSpatialSettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    scanner: Option<StoredScannerSettings>,
}

#[derive(Clone, Copy, Default, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
enum StoredMeteringMethod {
    #[default]
    CenterWeighted,
    Average,
    Median,
    Partial,
    Matrix,
    MultiZone,
    HighlightWeighted,
}

impl From<MeteringMethod> for StoredMeteringMethod {
    fn from(method: MeteringMethod) -> Self {
        match method {
            MeteringMethod::CenterWeighted => Self::CenterWeighted,
            MeteringMethod::Average => Self::Average,
            MeteringMethod::Median => Self::Median,
            MeteringMethod::Partial => Self::Partial,
            MeteringMethod::Matrix => Self::Matrix,
            MeteringMethod::MultiZone => Self::MultiZone,
            MeteringMethod::HighlightWeighted => Self::HighlightWeighted,
        }
    }
}

impl From<StoredMeteringMethod> for MeteringMethod {
    fn from(method: StoredMeteringMethod) -> Self {
        match method {
            StoredMeteringMethod::CenterWeighted => Self::CenterWeighted,
            StoredMeteringMethod::Average => Self::Average,
            StoredMeteringMethod::Median => Self::Median,
            StoredMeteringMethod::Partial => Self::Partial,
            StoredMeteringMethod::Matrix => Self::Matrix,
            StoredMeteringMethod::MultiZone => Self::MultiZone,
            StoredMeteringMethod::HighlightWeighted => Self::HighlightWeighted,
        }
    }
}

#[derive(Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
struct StoredAutoExposureSettings {
    enabled: bool,
    method: StoredMeteringMethod,
}

impl From<AutoExposureSettings> for StoredAutoExposureSettings {
    fn from(settings: AutoExposureSettings) -> Self {
        Self {
            enabled: settings.enabled,
            method: settings.method.into(),
        }
    }
}

impl From<StoredAutoExposureSettings> for AutoExposureSettings {
    fn from(settings: StoredAutoExposureSettings) -> Self {
        Self {
            enabled: settings.enabled,
            method: settings.method.into(),
        }
    }
}

#[derive(Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
struct StoredScannerSettings {
    white_correction: bool,
    black_correction: bool,
    white_level: f64,
    black_level: f64,
    unsharp_enabled: bool,
    unsharp_sigma: f64,
    unsharp_amount: f64,
}

impl Default for StoredScannerSettings {
    fn default() -> Self {
        ScannerSettings::default().into()
    }
}

impl From<ScannerSettings> for StoredScannerSettings {
    fn from(settings: ScannerSettings) -> Self {
        let ScannerSettings {
            white_correction,
            black_correction,
            white_level,
            black_level,
            unsharp_enabled,
            unsharp_sigma,
            unsharp_amount,
        } = settings;
        Self {
            white_correction,
            black_correction,
            white_level,
            black_level,
            unsharp_enabled,
            unsharp_sigma,
            unsharp_amount,
        }
    }
}

impl From<StoredScannerSettings> for ScannerSettings {
    fn from(settings: StoredScannerSettings) -> Self {
        let StoredScannerSettings {
            white_correction,
            black_correction,
            white_level,
            black_level,
            unsharp_enabled,
            unsharp_sigma,
            unsharp_amount,
        } = settings;
        Self {
            white_correction,
            black_correction,
            white_level,
            black_level,
            unsharp_enabled,
            unsharp_sigma,
            unsharp_amount,
        }
    }
}

#[derive(Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
struct StoredPreflashSettings {
    exposure: f64,
    yellow: f64,
    magenta: f64,
}

impl Default for StoredPreflashSettings {
    fn default() -> Self {
        PreflashSettings::default().into()
    }
}

impl From<PreflashSettings> for StoredPreflashSettings {
    fn from(settings: PreflashSettings) -> Self {
        Self {
            exposure: settings.exposure,
            yellow: settings.yellow,
            magenta: settings.magenta,
        }
    }
}

impl From<StoredPreflashSettings> for PreflashSettings {
    fn from(settings: StoredPreflashSettings) -> Self {
        Self {
            exposure: settings.exposure,
            yellow: settings.yellow,
            magenta: settings.magenta,
        }
    }
}

#[derive(Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
struct StoredPrintCurveMorphSettings {
    gamma_factor: f64,
    gamma_factor_fast: f64,
    gamma_factor_slow: f64,
    gamma_factor_red: f64,
    gamma_factor_green: f64,
    gamma_factor_blue: f64,
    developer_exhaustion: f64,
}

impl Default for StoredPrintCurveMorphSettings {
    fn default() -> Self {
        PrintCurveMorphSettings::default().into()
    }
}

impl From<PrintCurveMorphSettings> for StoredPrintCurveMorphSettings {
    fn from(settings: PrintCurveMorphSettings) -> Self {
        Self {
            gamma_factor: settings.gamma_factor,
            gamma_factor_fast: settings.gamma_factor_fast,
            gamma_factor_slow: settings.gamma_factor_slow,
            gamma_factor_red: settings.gamma_factor_red,
            gamma_factor_green: settings.gamma_factor_green,
            gamma_factor_blue: settings.gamma_factor_blue,
            developer_exhaustion: settings.developer_exhaustion,
        }
    }
}

impl From<StoredPrintCurveMorphSettings> for PrintCurveMorphSettings {
    fn from(settings: StoredPrintCurveMorphSettings) -> Self {
        Self {
            gamma_factor: settings.gamma_factor,
            gamma_factor_fast: settings.gamma_factor_fast,
            gamma_factor_slow: settings.gamma_factor_slow,
            gamma_factor_red: settings.gamma_factor_red,
            gamma_factor_green: settings.gamma_factor_green,
            gamma_factor_blue: settings.gamma_factor_blue,
            developer_exhaustion: settings.developer_exhaustion,
        }
    }
}

#[derive(Clone, Copy, Default, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
enum StoredDiffusionFilterFamily {
    Glimmerglass,
    #[default]
    BlackProMist,
    ProMist,
    #[serde(rename = "cinebloom")]
    CineBloom,
}

impl From<DiffusionFilterFamily> for StoredDiffusionFilterFamily {
    fn from(family: DiffusionFilterFamily) -> Self {
        match family {
            DiffusionFilterFamily::Glimmerglass => Self::Glimmerglass,
            DiffusionFilterFamily::BlackProMist => Self::BlackProMist,
            DiffusionFilterFamily::ProMist => Self::ProMist,
            DiffusionFilterFamily::CineBloom => Self::CineBloom,
        }
    }
}

impl From<StoredDiffusionFilterFamily> for DiffusionFilterFamily {
    fn from(family: StoredDiffusionFilterFamily) -> Self {
        match family {
            StoredDiffusionFilterFamily::Glimmerglass => Self::Glimmerglass,
            StoredDiffusionFilterFamily::BlackProMist => Self::BlackProMist,
            StoredDiffusionFilterFamily::ProMist => Self::ProMist,
            StoredDiffusionFilterFamily::CineBloom => Self::CineBloom,
        }
    }
}

#[derive(Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
struct StoredDiffusionFilterSettings {
    enabled: bool,
    family: StoredDiffusionFilterFamily,
    strength: f64,
    spatial_scale: f64,
    halo_warmth: f64,
}

impl Default for StoredDiffusionFilterSettings {
    fn default() -> Self {
        DiffusionFilterSettings::default().into()
    }
}

impl From<DiffusionFilterSettings> for StoredDiffusionFilterSettings {
    fn from(settings: DiffusionFilterSettings) -> Self {
        Self {
            enabled: settings.enabled,
            family: settings.family.into(),
            strength: settings.strength,
            spatial_scale: settings.spatial_scale,
            halo_warmth: settings.halo_warmth,
        }
    }
}

impl From<StoredDiffusionFilterSettings> for DiffusionFilterSettings {
    fn from(settings: StoredDiffusionFilterSettings) -> Self {
        Self {
            enabled: settings.enabled,
            family: settings.family.into(),
            strength: settings.strength,
            spatial_scale: settings.spatial_scale,
            halo_warmth: settings.halo_warmth,
        }
    }
}

#[derive(Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
struct StoredSpatialSettings {
    bypass: bool,
    film_format_mm: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    camera_diffusion: Option<StoredDiffusionFilterSettings>,
    halation_enabled: bool,
    halation_amount: f64,
    halation_scale: f64,
    scatter_enabled: bool,
    scatter_amount: f64,
    scatter_scale: f64,
    grain_enabled: bool,
    grain_sublayers: bool,
    grain_size: f64,
    grain_blur: f64,
    dir_diffusion_enabled: bool,
    dir_diffusion_scale: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    enlarger_diffusion: Option<StoredDiffusionFilterSettings>,
    print_glare_enabled: bool,
    print_glare_percent: f64,
    print_glare_roughness: f64,
}

impl Default for StoredSpatialSettings {
    fn default() -> Self {
        SpatialSettings::default().into()
    }
}

impl From<SpatialSettings> for StoredSpatialSettings {
    fn from(spatial: SpatialSettings) -> Self {
        Self {
            bypass: spatial.bypass,
            film_format_mm: spatial.film_format_mm,
            camera_diffusion: (!spatial.camera_diffusion.is_default())
                .then(|| spatial.camera_diffusion.into()),
            halation_enabled: spatial.halation_enabled,
            halation_amount: spatial.halation_amount,
            halation_scale: spatial.halation_scale,
            scatter_enabled: spatial.scatter_enabled,
            scatter_amount: spatial.scatter_amount,
            scatter_scale: spatial.scatter_scale,
            grain_enabled: spatial.grain_enabled,
            grain_sublayers: spatial.grain_sublayers,
            grain_size: spatial.grain_size,
            grain_blur: spatial.grain_blur,
            dir_diffusion_enabled: spatial.dir_diffusion_enabled,
            dir_diffusion_scale: spatial.dir_diffusion_scale,
            enlarger_diffusion: (!spatial.enlarger_diffusion.is_default())
                .then(|| spatial.enlarger_diffusion.into()),
            print_glare_enabled: spatial.print_glare_enabled,
            print_glare_percent: spatial.print_glare_percent,
            print_glare_roughness: spatial.print_glare_roughness,
        }
    }
}

impl From<StoredSpatialSettings> for SpatialSettings {
    fn from(spatial: StoredSpatialSettings) -> Self {
        Self {
            bypass: spatial.bypass,
            film_format_mm: spatial.film_format_mm,
            camera_diffusion: spatial.camera_diffusion.map(Into::into).unwrap_or_default(),
            halation_enabled: spatial.halation_enabled,
            halation_amount: spatial.halation_amount,
            halation_scale: spatial.halation_scale,
            scatter_enabled: spatial.scatter_enabled,
            scatter_amount: spatial.scatter_amount,
            scatter_scale: spatial.scatter_scale,
            grain_enabled: spatial.grain_enabled,
            grain_sublayers: spatial.grain_sublayers,
            grain_size: spatial.grain_size,
            grain_blur: spatial.grain_blur,
            dir_diffusion_enabled: spatial.dir_diffusion_enabled,
            dir_diffusion_scale: spatial.dir_diffusion_scale,
            enlarger_diffusion: spatial
                .enlarger_diffusion
                .map(Into::into)
                .unwrap_or_default(),
            print_glare_enabled: spatial.print_glare_enabled,
            print_glare_percent: spatial.print_glare_percent,
            print_glare_roughness: spatial.print_glare_roughness,
        }
    }
}

#[derive(Default, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
enum StoredOutputPath {
    #[default]
    Print,
    DirectScan,
}

impl StoredOutputPath {
    fn is_print(&self) -> bool {
        matches!(self, Self::Print)
    }
}

impl StoredSettings {
    fn from_settings(settings: Settings, label: &str) -> Result<Self, String> {
        let (film, paper) = material_ids(settings, label)?;
        Ok(Self {
            film: film.into(),
            paper: paper.into(),
            output_path: match settings.output_path {
                OutputPath::Print => StoredOutputPath::Print,
                OutputPath::DirectScan => StoredOutputPath::DirectScan,
            },
            auto_exposure: (settings.auto_exposure != AutoExposureSettings::off())
                .then(|| settings.auto_exposure.into()),
            camera_ev: settings.camera_ev,
            print_ev: settings.print_ev,
            print_exposure_compensation: settings.print_exposure_compensation,
            yellow_cc: settings.yellow,
            magenta_cc: settings.magenta,
            preflash: (!settings.preflash.is_default()).then(|| settings.preflash.into()),
            print_curve_morph: (!settings.print_curve_morph.is_default())
                .then(|| settings.print_curve_morph.into()),
            spatial: (!settings.spatial.is_default()).then(|| settings.spatial.into()),
            scanner: (!settings.scanner.is_default()).then(|| settings.scanner.into()),
        })
    }

    fn into_settings(self, label: &str) -> Result<Settings, String> {
        Ok(Settings {
            film: FILM_INFOS
                .iter()
                .position(|film| film.id == self.film)
                .ok_or_else(|| format!("{label}的胶片不存在 · {}", self.film))?,
            paper: PAPER_INFOS
                .iter()
                .position(|paper| paper.id == self.paper)
                .ok_or_else(|| format!("{label}的印相材料不存在 · {}", self.paper))?,
            output_path: match self.output_path {
                StoredOutputPath::Print => OutputPath::Print,
                StoredOutputPath::DirectScan => OutputPath::DirectScan,
            },
            // v1 files saved before auto-exposure existed had no pre-filming gain.
            auto_exposure: self
                .auto_exposure
                .map(Into::into)
                .unwrap_or_else(AutoExposureSettings::off),
            camera_ev: self.camera_ev,
            print_ev: self.print_ev,
            print_exposure_compensation: self.print_exposure_compensation,
            yellow: self.yellow_cc,
            magenta: self.magenta_cc,
            preflash: self.preflash.map(Into::into).unwrap_or_default(),
            print_curve_morph: self.print_curve_morph.map(Into::into).unwrap_or_default(),
            spatial: self.spatial.map(Into::into).unwrap_or_default(),
            scanner: self.scanner.map(Into::into).unwrap_or_default(),
        })
    }
}

fn material_ids(settings: Settings, label: &str) -> Result<(&'static str, &'static str), String> {
    let film = FILM_INFOS
        .get(settings.film)
        .ok_or_else(|| format!("{label}的胶片编号无效 · {}", settings.film))?;
    let paper = PAPER_INFOS
        .get(settings.paper)
        .ok_or_else(|| format!("{label}的印相材料编号无效 · {}", settings.paper))?;
    Ok((film.id, paper.id))
}

#[derive(Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
enum StoredInput {
    Raster { encoding: StoredEncoding },
    Raw { white_balance: StoredWhiteBalance },
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
enum StoredEncoding {
    Srgb,
    LinearSrgb,
    LinearProPhoto,
}

#[derive(Deserialize, Serialize)]
#[serde(tag = "mode", rename_all = "kebab-case", deny_unknown_fields)]
enum StoredWhiteBalance {
    // Empty struct variants enforce deny_unknown_fields for the payload-free modes.
    Camera {},
    Daylight {},
    Tungsten {},
    Custom { kelvin: u16, tint: i16 },
}

impl From<EditInput> for StoredInput {
    fn from(input: EditInput) -> Self {
        match input {
            EditInput::Raster(encoding) => Self::Raster {
                encoding: match encoding {
                    InputEncoding::Srgb => StoredEncoding::Srgb,
                    InputEncoding::LinearSrgb => StoredEncoding::LinearSrgb,
                    InputEncoding::LinearProPhoto => StoredEncoding::LinearProPhoto,
                },
            },
            EditInput::Raw(white_balance) => Self::Raw {
                white_balance: white_balance.into(),
            },
        }
    }
}

impl From<StoredInput> for EditInput {
    fn from(input: StoredInput) -> Self {
        match input {
            StoredInput::Raster { encoding } => Self::Raster(match encoding {
                StoredEncoding::Srgb => InputEncoding::Srgb,
                StoredEncoding::LinearSrgb => InputEncoding::LinearSrgb,
                StoredEncoding::LinearProPhoto => InputEncoding::LinearProPhoto,
            }),
            StoredInput::Raw { white_balance } => Self::Raw(white_balance.into()),
        }
    }
}

impl From<RawWhiteBalance> for StoredWhiteBalance {
    fn from(white_balance: RawWhiteBalance) -> Self {
        match white_balance {
            RawWhiteBalance::Camera => Self::Camera {},
            RawWhiteBalance::Daylight => Self::Daylight {},
            RawWhiteBalance::Tungsten => Self::Tungsten {},
            RawWhiteBalance::Custom { kelvin, tint } => Self::Custom { kelvin, tint },
        }
    }
}

impl From<StoredWhiteBalance> for RawWhiteBalance {
    fn from(white_balance: StoredWhiteBalance) -> Self {
        match white_balance {
            StoredWhiteBalance::Camera {} => Self::Camera,
            StoredWhiteBalance::Daylight {} => Self::Daylight,
            StoredWhiteBalance::Tungsten {} => Self::Tungsten,
            StoredWhiteBalance::Custom { kelvin, tint } => Self::Custom { kelvin, tint },
        }
    }
}
