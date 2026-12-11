use crate::{
    edit::{EditInput, EditParameters, EditRecord, open_record_source},
    photo::{InputEncoding, Photo, RawWhiteBalance, is_raw_path},
};
use image::RgbaImage;
use std::{
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

pub(super) const PREVIEW_MAX_SIDE: u32 = 800;

#[derive(Clone)]
pub(super) enum LoadInput {
    File(InputEncoding),
    WhiteBalance(RawWhiteBalance),
    InputEncoding(InputEncoding),
    EditRecord,
    RollFrame {
        encoding: InputEncoding,
        has_sidecar: bool,
        saved: Option<Box<EditParameters>>,
    },
    RelocatedSource(Box<EditParameters>),
}

impl LoadInput {
    pub(super) fn is_photo_edit(&self) -> bool {
        matches!(self, Self::WhiteBalance(_) | Self::InputEncoding(_))
    }
}

#[derive(Clone)]
pub(super) struct LoadRequest {
    pub(super) revision: u64,
    pub(super) path: PathBuf,
    pub(super) input: LoadInput,
    pub(super) ready_at: Instant,
}

impl LoadRequest {
    pub(super) fn selectable_encoding(&self) -> Option<InputEncoding> {
        match &self.input {
            LoadInput::File(encoding) if !is_raw_path(&self.path) => Some(*encoding),
            LoadInput::InputEncoding(encoding) => Some(*encoding),
            _ => None,
        }
    }

    pub(super) fn decode(self) -> Result<LoadOutcome, String> {
        let path = std::path::absolute(&self.path).unwrap_or(self.path);
        let (photo, path, input, parameters) = match self.input {
            LoadInput::File(encoding) => {
                let (photo, input) = open_file(&path, encoding)?;
                (photo, path, input, None)
            }
            LoadInput::WhiteBalance(balance) => {
                let photo = Photo::open_with_raw(&path, InputEncoding::default(), balance)
                    .map_err(|error| {
                        format!(
                            "无法更新白平衡「{}」：{error}",
                            white_balance_label(balance)
                        )
                    })?;
                (photo, path, EditInput::Raw(balance), None)
            }
            LoadInput::InputEncoding(encoding) => {
                let photo = Photo::open(&path, encoding).map_err(|error| {
                    format!("无法更新输入色彩「{}」：{error}", encoding.label())
                })?;
                (photo, path, EditInput::Raster(encoding), None)
            }
            LoadInput::EditRecord => {
                let record = EditRecord::read(&path).map_err(|error| {
                    format!("无法读取编辑记录「{}」：{error}", file_name(&path))
                })?;
                let (photo, parameters) =
                    match open_record_source(&record.source, record.parameters) {
                        Ok(decoded) => decoded,
                        Err(_) if matches!(record.source.try_exists(), Ok(false)) => {
                            return Ok(LoadOutcome::MissingSource(record));
                        }
                        Err(error) => {
                            return Err(format!(
                                "无法读取编辑记录原片「{}」：{error}",
                                file_name(&record.source)
                            ));
                        }
                    };
                (photo, record.source, parameters.input, Some(parameters))
            }
            LoadInput::RollFrame {
                encoding,
                has_sidecar,
                saved,
            } => {
                let restored = if let Some(saved) = saved {
                    Some(open_record_source(&path, *saved).map_err(|error| {
                        format!("无法恢复「{}」的暗房调整：{error}", file_name(&path))
                    })?)
                } else {
                    has_sidecar
                        .then(|| matching_sidecar(&path))
                        .flatten()
                        .and_then(|parameters| open_record_source(&path, parameters).ok())
                };
                let (photo, input, parameters) = if let Some((photo, parameters)) = restored {
                    (photo, parameters.input, Some(parameters))
                } else {
                    let (photo, input) = open_file(&path, encoding)?;
                    (photo, input, None)
                };
                (photo, path, input, parameters)
            }
            LoadInput::RelocatedSource(parameters) => {
                let (photo, parameters) =
                    open_record_source(&path, *parameters).map_err(|error| {
                        format!("无法重新定位原片「{}」：{error}", file_name(&path))
                    })?;
                (photo, path, parameters.input, Some(parameters))
            }
        };
        let original_srgb = Arc::new(photo.preview(PREVIEW_MAX_SIDE, None));
        let loaded = LoadedPhoto {
            revision: self.revision,
            path,
            input,
            photo: Arc::new(photo),
            original_srgb,
        };
        Ok(LoadOutcome::Photo(loaded, parameters))
    }
}

pub(super) struct LoadedPhoto {
    pub(super) revision: u64,
    pub(super) path: PathBuf,
    pub(super) photo: Arc<Photo>,
    pub(super) original_srgb: Arc<RgbaImage>,
    pub(super) input: EditInput,
}

pub(super) enum LoadOutcome {
    Photo(LoadedPhoto, Option<EditParameters>),
    MissingSource(EditRecord),
}

fn open_file(path: &Path, encoding: InputEncoding) -> Result<(Photo, EditInput), String> {
    let photo = Photo::open(path, encoding)
        .map_err(|error| format!("无法读取「{}」：{error}", file_name(path)))?;
    let input = if photo.raw_metadata().is_some() {
        EditInput::Raw(RawWhiteBalance::default())
    } else {
        EditInput::Raster(encoding)
    };
    Ok((photo, input))
}

pub(super) fn matching_sidecar(path: &Path) -> Option<EditParameters> {
    let record = EditRecord::read(&path.with_extension("spektrafilm.json")).ok()?;
    paths_match(path, &record.source).then_some(record.parameters)
}

pub(super) fn paths_match(a: &Path, b: &Path) -> bool {
    a == b
        || a.canonicalize()
            .is_ok_and(|a| b.canonicalize().is_ok_and(|b| a == b))
}

pub(super) fn file_name(path: &Path) -> String {
    path.file_name()
        .unwrap_or(path.as_os_str())
        .to_string_lossy()
        .into_owned()
}

pub(super) fn white_balance_label(balance: RawWhiteBalance) -> String {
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
    use crate::{
        engine::Settings,
        photo::{InputColor, Rotation},
    };

    fn raster_parameters() -> EditParameters {
        EditParameters {
            settings: Settings {
                print_ev: 0.75,
                ..Settings::default()
            },
            input: EditInput::Raster(InputEncoding::LinearSrgb),
            rotation: Rotation::None,
            crop: None,
            effect_seed: 0,
        }
    }

    #[test]
    fn roll_load_ignores_wrong_or_unreadable_sidecars_and_prefers_in_session_edits() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("photo.png");
        let different_path = directory.path().join("different.png");
        let sidecar = path.with_extension("spektrafilm.json");
        image::RgbImage::new(5, 4).save(&path).unwrap();
        image::RgbImage::new(10, 8).save(&different_path).unwrap();
        let parameters = raster_parameters();
        let load = |saved: Option<EditParameters>| {
            LoadRequest {
                revision: 1,
                path: path.clone(),
                input: LoadInput::RollFrame {
                    encoding: InputEncoding::Srgb,
                    has_sidecar: true,
                    saved: saved.map(Box::new),
                },
                ready_at: Instant::now(),
            }
            .decode()
            .unwrap()
        };

        EditRecord {
            source: different_path,
            parameters,
        }
        .write(&sidecar, false)
        .unwrap();
        for unreadable in [false, true] {
            if unreadable {
                std::fs::write(&sidecar, b"invalid JSON").unwrap();
            }
            let LoadOutcome::Photo(loaded, None) = load(None) else {
                panic!("unusable sidecars should fall back to the original");
            };
            assert_eq!(loaded.path, path);
            assert_eq!(loaded.photo.width(), 5);
            assert_eq!(loaded.input, EditInput::Raster(InputEncoding::Srgb));
        }

        EditRecord {
            source: path.clone(),
            parameters,
        }
        .write(&sidecar, true)
        .unwrap();
        assert!(
            matches!(load(None), LoadOutcome::Photo(_, Some(applied)) if applied == parameters)
        );
        let saved = EditParameters {
            effect_seed: 42,
            ..parameters
        };
        assert!(
            matches!(load(Some(saved)), LoadOutcome::Photo(_, Some(applied)) if applied == saved)
        );
    }

    #[test]
    fn relocation_validates_crop_against_rotated_photo_dimensions() {
        use crate::photo::CropRect;

        let directory = tempfile::tempdir().unwrap();
        let source = directory.path().join("source.png");
        image::RgbImage::new(8, 6).save(&source).unwrap();

        let full_rotated = CropRect::full(6, 8);
        let valid_rotated = CropRect {
            x: 1,
            y: 2,
            width: 5,
            height: 6,
        };
        let invalid_rotated = CropRect {
            x: 0,
            y: 0,
            width: 8,
            height: 6,
        };
        for (crop, expected) in [
            (full_rotated, Ok(None)),
            (valid_rotated, Ok(Some(valid_rotated))),
            (invalid_rotated, Err(())),
        ] {
            let parameters = EditParameters {
                rotation: Rotation::Cw90,
                crop: Some(crop),
                ..raster_parameters()
            };
            let result = open_record_source(&source, parameters);
            match (result, expected) {
                (Ok((_, validated)), Ok(expected_crop)) => {
                    assert_eq!(validated.rotation, Rotation::Cw90);
                    assert_eq!(validated.crop, expected_crop);
                }
                (Err(error), Err(())) => {
                    assert!(error.contains("裁切区域超出原图范围"), "{error}");
                }
                _ => panic!("unexpected rotated validation result for crop {crop:?}"),
            }
        }
    }

    #[test]
    fn record_open_and_relocation_validate_crop_against_the_decoded_photo() {
        use crate::photo::CropRect;

        let directory = tempfile::tempdir().unwrap();
        let source = directory.path().join("source.png");
        let path = directory.path().join("crop.spektrafilm.json");
        image::RgbImage::new(8, 6).save(&source).unwrap();
        let full = CropRect::full(8, 6);
        let cropped = CropRect {
            x: 2,
            y: 2,
            width: 6,
            height: 4,
        };
        let invalid = CropRect { x: 3, ..cropped };
        for (crop, expected) in [
            (full, Ok(None)),
            (cropped, Ok(Some(cropped))),
            (invalid, Err(())),
        ] {
            let parameters = EditParameters {
                crop: Some(crop),
                ..raster_parameters()
            };
            EditRecord {
                source: source.clone(),
                parameters,
            }
            .write(&path, true)
            .unwrap();
            for (input, path) in [
                (LoadInput::EditRecord, path.clone()),
                (
                    LoadInput::RelocatedSource(Box::new(parameters)),
                    source.clone(),
                ),
            ] {
                let result = LoadRequest {
                    revision: 1,
                    path,
                    input,
                    ready_at: Instant::now(),
                }
                .decode();
                match (result, expected) {
                    (Ok(LoadOutcome::Photo(_, Some(parameters))), Ok(crop)) => {
                        assert_eq!(parameters.crop, crop)
                    }
                    (Err(error), Err(())) => {
                        assert!(error.contains("裁切区域超出原图范围"), "{error}")
                    }
                    _ => panic!("unexpected record load outcome for crop {crop:?}"),
                }
            }
        }
    }

    #[test]
    fn record_load_reports_missing_source_and_relocation_keeps_the_recipe() {
        let directory = tempfile::tempdir().unwrap();
        let record_path = directory.path().join("photo.spektrafilm.json");
        let source = directory.path().join("photo.png");
        let parameters = raster_parameters();
        image::RgbImage::new(2, 3).save(&source).unwrap();
        EditRecord {
            source: source.clone(),
            parameters,
        }
        .write(&record_path, false)
        .unwrap();
        let moved = directory.path().join("moved.png");
        std::fs::rename(&source, &moved).unwrap();

        let decode = |path, input| {
            LoadRequest {
                revision: 1,
                path,
                input,
                ready_at: Instant::now(),
            }
            .decode()
        };
        let request = decode(record_path, LoadInput::EditRecord);
        let LoadOutcome::MissingSource(record) = request.unwrap() else {
            panic!("expected relocation for the missing source");
        };
        assert_eq!(record.source, source);

        let wrong_type = directory.path().join("moved.RW2");
        std::fs::copy(&moved, &wrong_type).unwrap();
        let relocate = |path| {
            decode(
                path,
                LoadInput::RelocatedSource(Box::new(record.parameters)),
            )
        };
        assert!(matches!(relocate(wrong_type), Err(error) if error.contains("需要普通照片")));
        let LoadOutcome::Photo(loaded, Some(parameters)) = relocate(moved.clone()).unwrap() else {
            panic!("expected the relocated photo and recipe");
        };
        assert_eq!(loaded.path, moved);
        assert!(matches!(
            loaded.photo.input_color,
            InputColor::Assumed(InputEncoding::LinearSrgb)
        ));
        assert_eq!(parameters.settings.print_ev, 0.75);
    }

    #[test]
    fn a_preset_path_cannot_be_used_as_a_record_source() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("photo.SPEKTRAFILM-PRESET.JSON");
        // Even an image with this suffix is rejected before raster decoding.
        image::RgbImage::new(2, 3)
            .save_with_format(&path, image::ImageFormat::Png)
            .unwrap();
        assert!(matches!(
            open_record_source(&path, raster_parameters()),
            Err(error) if error.contains("需要普通照片")
        ));
    }

    #[test]
    fn selecting_input_encoding_decodes_the_same_file_as_a_photo_edit() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("photo.png");
        image::RgbImage::new(2, 3).save(&path).unwrap();
        let selected = InputEncoding::LinearProPhoto;
        let request = LoadRequest {
            revision: 1,
            path: path.clone(),
            input: LoadInput::InputEncoding(selected),
            ready_at: Instant::now(),
        };
        let LoadOutcome::Photo(loaded, None) = request.decode().unwrap() else {
            panic!("expected the newly interpreted photo");
        };
        assert_eq!(loaded.path, path);
        assert_eq!(loaded.input, EditInput::Raster(selected));
        assert!(
            matches!(loaded.photo.input_color, InputColor::Assumed(encoding) if encoding == selected)
        );
    }
}
