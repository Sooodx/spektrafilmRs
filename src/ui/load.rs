use super::{PREVIEW_MAX_SIDE, file_name, render_image, white_balance_label};
use crate::{
    edit::{EditInput, EditParameters, EditRecord, is_edit_record_path, open_record_source},
    photo::{InputEncoding, Photo, RawWhiteBalance, is_raw_path},
};
use gpui::RenderImage;
use image::RgbaImage;
use std::{
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

const WHITE_BALANCE_DELAY: Duration = Duration::from_millis(100);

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
        let original_srgb = photo.preview(PREVIEW_MAX_SIDE, None);
        let original = render_image(original_srgb.clone(), None);
        let loaded = LoadedPhoto {
            revision: self.revision,
            path,
            input,
            photo: Arc::new(photo),
            original_srgb,
            original,
        };
        Ok(LoadOutcome::Photo(loaded, parameters))
    }
}

pub(super) struct LoadedPhoto {
    pub(super) revision: u64,
    pub(super) path: PathBuf,
    pub(super) photo: Arc<Photo>,
    pub(super) original_srgb: RgbaImage,
    pub(super) original: Arc<RenderImage>,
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
    super::filmstrip::paths_match(path, &record.source).then_some(record.parameters)
}

#[derive(Default)]
pub(super) struct LoadQueue {
    revision: u64,
    open_revision: u64,
    pending: Option<LoadRequest>,
}

impl LoadQueue {
    pub(super) fn pending(&self) -> Option<&LoadRequest> {
        self.pending.as_ref()
    }

    #[cfg(test)]
    pub(super) fn revision(&self) -> u64 {
        self.revision
    }

    pub(super) fn open_revision(&self) -> u64 {
        self.open_revision
    }

    pub(super) fn open(&mut self, path: PathBuf, encoding: InputEncoding, now: Instant) {
        let input = if is_edit_record_path(&path) {
            LoadInput::EditRecord
        } else {
            LoadInput::File(encoding)
        };
        self.replace(path, input, now);
    }

    pub(super) fn cancel(&mut self) {
        self.revision += 1;
        self.open_revision = self.revision;
        self.pending = None;
    }

    pub(super) fn open_roll_frame(
        &mut self,
        path: PathBuf,
        encoding: InputEncoding,
        has_sidecar: bool,
        saved: Option<EditParameters>,
        ready_at: Instant,
    ) {
        let input = LoadInput::RollFrame {
            encoding,
            has_sidecar,
            saved: saved.map(Box::new),
        };
        self.replace(path, input, ready_at);
    }

    pub(super) fn relocate(&mut self, path: PathBuf, parameters: EditParameters, now: Instant) {
        self.replace(path, LoadInput::RelocatedSource(Box::new(parameters)), now);
    }

    pub(super) fn accepts_photo_edit(&self) -> bool {
        self.pending()
            .is_none_or(|request| request.input.is_photo_edit())
    }

    pub(super) fn white_balance(&self, applied: RawWhiteBalance) -> RawWhiteBalance {
        match self.pending().map(|request| &request.input) {
            Some(LoadInput::WhiteBalance(balance)) => *balance,
            _ => applied,
        }
    }

    pub(super) fn select_white_balance(
        &mut self,
        path: &Path,
        applied: RawWhiteBalance,
        balance: RawWhiteBalance,
        now: Instant,
    ) -> bool {
        if !self.accepts_photo_edit() || self.white_balance(applied) == balance {
            return false;
        }
        if balance == applied {
            self.pending = None;
        } else {
            self.replace(
                path.to_owned(),
                LoadInput::WhiteBalance(balance),
                now + WHITE_BALANCE_DELAY,
            );
        }
        true
    }

    pub(super) fn input_encoding(&self, applied: InputEncoding) -> InputEncoding {
        match self.pending().map(|request| &request.input) {
            Some(LoadInput::InputEncoding(encoding)) => *encoding,
            _ => applied,
        }
    }

    pub(super) fn select_input_encoding(
        &mut self,
        path: &Path,
        applied: InputEncoding,
        encoding: InputEncoding,
        now: Instant,
    ) -> bool {
        if !self.accepts_photo_edit() || self.input_encoding(applied) == encoding {
            return false;
        }
        if encoding == applied {
            self.pending = None;
        } else {
            self.replace(path.to_owned(), LoadInput::InputEncoding(encoding), now);
        }
        true
    }

    pub(super) fn finish(&mut self, revision: u64) -> Option<LoadRequest> {
        if self
            .pending()
            .is_some_and(|request| request.revision == revision)
        {
            self.pending.take()
        } else {
            None
        }
    }

    fn replace(&mut self, path: PathBuf, input: LoadInput, ready_at: Instant) {
        self.revision += 1;
        if !input.is_photo_edit() {
            self.open_revision = self.revision;
        }
        self.pending = Some(LoadRequest {
            revision: self.revision,
            path,
            input,
            ready_at,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        engine::Settings,
        photo::{InputColor, Rotation},
    };
    use RawWhiteBalance::{Camera, Custom, Daylight, Tungsten};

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
    fn debounced_roll_switches_discard_old_targets_and_keep_latest_parameters() {
        let mut loads = LoadQueue::default();
        let now = Instant::now();
        let debounce = Duration::from_millis(120);
        let after_second_click = now + Duration::from_millis(40);
        loads.open_roll_frame(
            "first.png".into(),
            InputEncoding::Srgb,
            false,
            None,
            now + debounce,
        );
        let previous = loads.revision();
        let saved = raster_parameters();
        loads.open_roll_frame(
            "second.png".into(),
            InputEncoding::LinearSrgb,
            true,
            Some(saved),
            after_second_click + debounce,
        );
        assert!(loads.finish(previous).is_none());
        let request = loads.pending().unwrap();
        assert_eq!(request.path, Path::new("second.png"));
        assert_eq!(request.ready_at, after_second_click + debounce);
        assert!(
            matches!(request.input, LoadInput::RollFrame { saved: Some(ref parameters), .. } if **parameters == saved)
        );

        let obsolete = loads.revision();
        loads.cancel();
        assert!(loads.finish(obsolete).is_none());
        assert!(loads.revision() > obsolete);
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
    fn newer_open_discards_record_and_relocation_revisions() {
        let mut loads = LoadQueue::default();
        let now = Instant::now();
        loads.open("edits.SPEKTRAFILM.JSON".into(), InputEncoding::Srgb, now);
        let record = loads.pending().unwrap();
        assert!(matches!(record.input, LoadInput::EditRecord));
        assert!(record.selectable_encoding().is_none());
        let record_revision = record.revision;

        loads.relocate("moved.png".into(), raster_parameters(), now);
        assert!(loads.finish(record_revision).is_none());
        assert!(!loads.accepts_photo_edit());
        let relocation_revision = loads.revision();

        loads.open("another.tif".into(), InputEncoding::Srgb, now);
        assert!(loads.finish(relocation_revision).is_none());
        assert_eq!(loads.pending().unwrap().path, Path::new("another.tif"));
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

        let mut loads = LoadQueue::default();
        let now = Instant::now();
        loads.open(record_path, InputEncoding::Srgb, now);
        let request = loads.finish(loads.revision()).unwrap();
        let LoadOutcome::MissingSource(record) = request.decode().unwrap() else {
            panic!("expected relocation for the missing source");
        };
        assert_eq!(record.source, source);

        let wrong_type = directory.path().join("moved.RW2");
        std::fs::copy(&moved, &wrong_type).unwrap();
        loads.relocate(wrong_type, record.parameters, now);
        let request = loads.finish(loads.revision()).unwrap();
        assert!(matches!(request.decode(), Err(error) if error.contains("需要普通照片")));

        loads.relocate(moved.clone(), record.parameters, now);
        let request = loads.finish(loads.revision()).unwrap();
        let LoadOutcome::Photo(loaded, Some(parameters)) = request.decode().unwrap() else {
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
    fn open_revision_detects_photo_open_attempts_after_they_finish() {
        let mut loads = LoadQueue::default();
        let now = Instant::now();
        let source = Path::new("photo.dng");
        loads.open(source.into(), InputEncoding::Srgb, now);
        let previous_open = loads.open_revision();
        assert!(loads.finish(previous_open).is_some());

        assert!(loads.select_white_balance(source, Camera, Daylight, now));
        assert!(loads.finish(loads.revision()).is_some());
        assert_eq!(loads.open_revision(), previous_open);

        loads.relocate("missing.png".into(), raster_parameters(), now);
        assert!(loads.finish(loads.revision()).is_some());
        assert!(loads.accepts_photo_edit());
        assert_ne!(loads.open_revision(), previous_open);
    }

    #[test]
    fn rapid_white_balance_edits_replace_the_request_and_extend_the_delay() {
        let mut loads = LoadQueue::default();
        let path = Path::new("photo.dng");
        let now = Instant::now();
        assert!(loads.select_white_balance(path, Camera, Daylight, now));
        let old = loads.pending().unwrap().clone();
        let next = now + Duration::from_millis(30);
        let custom = Custom {
            kelvin: 4200,
            tint: -12,
        };
        assert!(loads.select_white_balance(path, Camera, custom, next));
        assert_eq!(
            loads.pending().unwrap().ready_at,
            next + WHITE_BALANCE_DELAY
        );
        assert!(loads.finish(old.revision).is_none());
        assert_eq!(loads.white_balance(Camera), custom);

        let revision = loads.pending().unwrap().revision;
        assert!(matches!(
            loads.finish(revision).map(|request| request.input),
            Some(LoadInput::WhiteBalance(balance)) if balance == custom
        ));
    }

    #[test]
    fn failed_white_balance_returns_to_the_last_successful_selection() {
        let mut loads = LoadQueue::default();
        let path = Path::new("photo.dng");
        let now = Instant::now();
        let applied = Custom {
            kelvin: 4200,
            tint: -12,
        };
        assert!(loads.select_white_balance(path, applied, Daylight, now));
        assert_eq!(loads.white_balance(applied), Daylight);

        let revision = loads.pending().unwrap().revision;
        assert!(loads.finish(revision).is_some());
        assert_eq!(loads.white_balance(applied), applied);
        assert!(loads.select_white_balance(path, applied, Daylight, now));
    }

    #[test]
    fn returning_to_the_applied_balance_discards_an_in_flight_decode() {
        let mut loads = LoadQueue::default();
        let path = Path::new("photo.dng");
        let now = Instant::now();
        assert!(loads.select_white_balance(path, Camera, Tungsten, now));
        let obsolete = loads.pending().unwrap().revision;
        assert!(loads.select_white_balance(path, Camera, Camera, now));
        assert!(loads.pending().is_none());
        assert!(loads.select_white_balance(path, Camera, Daylight, now));
        assert!(loads.finish(obsolete).is_none());
        assert_eq!(loads.white_balance(Camera), Daylight);
    }

    #[test]
    fn opening_a_file_supersedes_white_balance_edits_on_the_displayed_photo() {
        let mut loads = LoadQueue::default();
        let path = Path::new("photo.dng");
        let now = Instant::now();
        assert!(loads.select_white_balance(path, Camera, Daylight, now));
        let obsolete = loads.pending().unwrap().revision;

        loads.open("next.tif".into(), InputEncoding::Srgb, now);
        assert_eq!(loads.pending().unwrap().ready_at, now);
        assert!(!loads.select_white_balance(path, Camera, Tungsten, now));
        assert!(loads.finish(obsolete).is_none());
        assert_eq!(loads.pending().unwrap().path, Path::new("next.tif"));
        assert_eq!(loads.white_balance(Camera), Camera);
    }

    #[test]
    fn selecting_input_encoding_decodes_the_same_file_as_a_photo_edit() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("photo.png");
        image::RgbImage::new(2, 3).save(&path).unwrap();
        let applied = InputEncoding::Srgb;
        let selected = InputEncoding::LinearProPhoto;
        let mut loads = LoadQueue::default();
        let now = Instant::now();

        assert!(!loads.select_input_encoding(&path, applied, applied, now));
        assert!(loads.select_input_encoding(&path, applied, selected, now));
        assert!(!loads.select_input_encoding(&path, applied, selected, now));
        assert!(loads.accepts_photo_edit());
        assert_eq!(loads.input_encoding(applied), selected);

        let request = loads.finish(loads.revision()).unwrap();
        assert_eq!(request.selectable_encoding(), Some(selected));
        assert_eq!(request.ready_at, now);
        assert!(
            matches!(request.input, LoadInput::InputEncoding(encoding) if encoding == selected)
        );
        let LoadOutcome::Photo(loaded, None) = request.decode().unwrap() else {
            panic!("expected the newly interpreted photo");
        };
        assert_eq!(loaded.path, path);
        assert_eq!(loaded.input, EditInput::Raster(selected));
        assert!(
            matches!(loaded.photo.input_color, InputColor::Assumed(encoding) if encoding == selected)
        );
    }

    #[test]
    fn returning_to_the_applied_encoding_discards_an_in_flight_decode() {
        let mut loads = LoadQueue::default();
        let path = Path::new("photo.png");
        let applied = InputEncoding::Srgb;
        let now = Instant::now();
        assert!(loads.select_input_encoding(path, applied, InputEncoding::LinearSrgb, now));
        let obsolete = loads.revision();

        assert!(loads.select_input_encoding(path, applied, applied, now));
        assert!(loads.pending().is_none());
        assert_eq!(loads.input_encoding(applied), applied);
        assert!(loads.select_input_encoding(path, applied, InputEncoding::LinearProPhoto, now));
        assert!(loads.finish(obsolete).is_none());
        assert_eq!(loads.input_encoding(applied), InputEncoding::LinearProPhoto);
    }

    #[test]
    fn opening_a_file_supersedes_pending_input_encoding() {
        let mut loads = LoadQueue::default();
        let path = Path::new("photo.png");
        let applied = InputEncoding::Srgb;
        let now = Instant::now();
        assert!(loads.select_input_encoding(path, applied, InputEncoding::LinearSrgb, now));
        let obsolete = loads.revision();

        loads.open("next.tif".into(), InputEncoding::LinearProPhoto, now);
        assert!(!loads.accepts_photo_edit());
        assert!(!loads.select_input_encoding(path, applied, InputEncoding::LinearProPhoto, now));
        assert!(loads.finish(obsolete).is_none());
        assert_eq!(loads.input_encoding(applied), applied);
        let request = loads.pending().unwrap();
        assert_eq!(request.path, Path::new("next.tif"));
        assert_eq!(
            request.selectable_encoding(),
            Some(InputEncoding::LinearProPhoto)
        );
    }
}
