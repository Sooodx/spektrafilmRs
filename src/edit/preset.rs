use super::{
    EditInput, EditParameters, RecordHeader, StoredSettings, StoredWhiteBalance, absolute_source,
    has_suffix, material_ids, read_json_object, validate_adjustments, write_json, write_target,
};
use crate::{
    engine::{OutputPath, Settings},
    photo::RawWhiteBalance,
};
use serde::{Deserialize, Serialize};
use std::path::Path;

pub(crate) const PRESET_SUFFIX: &str = ".spektrafilm-preset.json";
const KIND: &str = "spektrafilm.preset";
const VERSION: u64 = 1;
const LABEL: &str = "预设";

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct EditPreset {
    pub(crate) settings: Settings,
    pub(crate) raw_white_balance: Option<RawWhiteBalance>,
}

pub(crate) fn is_preset_path(path: &Path) -> bool {
    has_suffix(path, PRESET_SUFFIX.as_bytes())
}

impl EditPreset {
    pub(crate) fn from_parameters(parameters: EditParameters) -> Self {
        Self {
            settings: parameters.settings,
            raw_white_balance: match parameters.input {
                EditInput::Raw(balance) => Some(balance),
                EditInput::Raster(_) => None,
            },
        }
    }

    pub(crate) fn apply_to(self, current: EditParameters) -> (EditParameters, bool) {
        let (input, ignored_raw_wb) = match current.input {
            EditInput::Raw(existing) => (
                EditInput::Raw(self.raw_white_balance.unwrap_or(existing)),
                false,
            ),
            EditInput::Raster(_) => (current.input, self.raw_white_balance.is_some()),
        };
        (
            EditParameters {
                settings: self.settings,
                input,
                rotation: current.rotation,
                crop: current.crop,
                effect_seed: current.effect_seed,
            },
            ignored_raw_wb,
        )
    }

    pub(crate) fn default_file_name(&self) -> Result<String, String> {
        let (film, paper) = material_ids(self.settings, LABEL)?;
        let output = match self.settings.output_path {
            OutputPath::Print => paper,
            OutputPath::DirectScan => "direct-scan",
        };
        Ok(format!("{film}-{output}{PRESET_SUFFIX}"))
    }

    pub(crate) fn read(path: &Path) -> Result<Self, String> {
        let bytes = read_json_object(path, LABEL)?;
        let read_error = |err| format!("无法读取预设 · {err}");
        let header: RecordHeader = serde_json::from_slice(&bytes).map_err(read_error)?;
        if header.kind != KIND {
            return Err("该文件不是 spektrafilm 预设".into());
        }
        if header.version != VERSION {
            return Err(format!("不支持预设版本 {}", header.version));
        }
        let stored: StoredPreset = serde_json::from_slice(&bytes).map_err(read_error)?;
        let preset = Self {
            settings: stored.settings.into_settings(LABEL)?,
            raw_white_balance: stored.raw_white_balance.map(Into::into),
        };
        preset.validate()?;
        Ok(preset)
    }

    pub(crate) fn write(
        &self,
        path: &Path,
        protected_source: Option<&Path>,
        replace_existing: bool,
    ) -> Result<(), String> {
        self.validate()?;
        let stored = StoredPreset {
            kind: KIND.into(),
            version: VERSION,
            settings: StoredSettings::from_settings(self.settings, LABEL)?,
            raw_white_balance: self.raw_white_balance.map(Into::into),
        };
        let source = protected_source
            .map(|source| absolute_source(source, LABEL))
            .transpose()?;
        let (directory, name) = write_target(path, LABEL)?;
        write_json(
            &directory.join(name),
            &stored,
            source.as_deref(),
            replace_existing,
            LABEL,
        )
    }

    fn validate(&self) -> Result<(), String> {
        validate_adjustments(self.settings, self.raw_white_balance, LABEL)
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct StoredPreset {
    kind: String,
    version: u64,
    settings: StoredSettings,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    raw_white_balance: Option<StoredWhiteBalance>,
}
