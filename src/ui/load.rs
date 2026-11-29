use super::{PREVIEW_MAX_SIDE, file_name, render_image, white_balance_label};
use crate::{
    edit::{EditInput, EditParameters, EditRecord, is_edit_record_path},
    photo::{InputEncoding, Photo, RawWhiteBalance, is_raw_path},
};
use gpui::RenderImage;
use std::{
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

const WHITE_BALANCE_DELAY: Duration = Duration::from_millis(100);

#[derive(Clone, Copy)]
pub(super) enum LoadInput {
    File(InputEncoding),
    WhiteBalance(RawWhiteBalance),
    EditRecord,
    RelocatedSource(EditParameters),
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
        match self.input {
            LoadInput::File(encoding) if !is_raw_path(&self.path) => Some(encoding),
            _ => None,
        }
    }

    pub(super) fn decode(self) -> Result<LoadOutcome, String> {
        let path = std::path::absolute(&self.path).unwrap_or(self.path);
        let (photo, path, balance, parameters) = match self.input {
            LoadInput::File(encoding) => {
                let photo = Photo::open(&path, encoding)
                    .map_err(|error| format!("无法读取「{}」：{error}", file_name(&path)))?;
                (photo, path, RawWhiteBalance::default(), None)
            }
            LoadInput::WhiteBalance(balance) => {
                let photo = Photo::open_with_raw(&path, InputEncoding::default(), balance)
                    .map_err(|error| {
                        format!(
                            "无法更新白平衡「{}」：{error}",
                            white_balance_label(balance)
                        )
                    })?;
                (photo, path, balance, None)
            }
            LoadInput::EditRecord => {
                let record = EditRecord::read(&path).map_err(|error| {
                    format!("无法读取编辑记录「{}」：{error}", file_name(&path))
                })?;
                let (photo, balance) = match open_record_source(&record.source, record.parameters) {
                    Ok(result) => result,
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
                (photo, record.source, balance, Some(record.parameters))
            }
            LoadInput::RelocatedSource(parameters) => {
                let (photo, balance) = open_record_source(&path, parameters).map_err(|error| {
                    format!("无法重新定位原片「{}」：{error}", file_name(&path))
                })?;
                (photo, path, balance, Some(parameters))
            }
        };
        let original = render_image(photo.preview(PREVIEW_MAX_SIDE, None));
        let loaded = LoadedPhoto {
            revision: self.revision,
            path,
            raw_white_balance: photo.raw_metadata().map(|_| balance),
            photo: Arc::new(photo),
            original,
        };
        Ok(LoadOutcome::Photo(loaded, parameters))
    }
}

pub(super) struct LoadedPhoto {
    pub(super) revision: u64,
    pub(super) path: PathBuf,
    pub(super) photo: Arc<Photo>,
    pub(super) original: Arc<RenderImage>,
    pub(super) raw_white_balance: Option<RawWhiteBalance>,
}

pub(super) enum LoadOutcome {
    Photo(LoadedPhoto, Option<EditParameters>),
    MissingSource(EditRecord),
}

fn open_record_source(
    path: &Path,
    parameters: EditParameters,
) -> Result<(Photo, RawWhiteBalance), String> {
    if !path
        .metadata()
        .map_err(|error| error.to_string())?
        .is_file()
    {
        return Err("编辑记录的原片必须是普通文件".into());
    }
    match parameters.input {
        EditInput::Raster(encoding) if !is_raw_path(path) && !is_edit_record_path(path) => {
            Ok((Photo::open(path, encoding)?, RawWhiteBalance::default()))
        }
        EditInput::Raw(balance) if is_raw_path(path) => Ok((
            Photo::open_with_raw(path, InputEncoding::default(), balance)?,
            balance,
        )),
        EditInput::Raster(_) => Err("此编辑记录需要普通照片（PNG、JPEG 或 TIFF）".into()),
        EditInput::Raw(_) => Err("此编辑记录需要 RAW 原片（DNG、CR2 或 RW2）".into()),
    }
}

#[derive(Default)]
pub(super) struct LoadQueue {
    revision: u64,
    pending: Option<LoadRequest>,
}

impl LoadQueue {
    pub(super) fn pending(&self) -> Option<&LoadRequest> {
        self.pending.as_ref()
    }

    pub(super) fn revision(&self) -> u64 {
        self.revision
    }

    pub(super) fn open(&mut self, path: PathBuf, encoding: InputEncoding, now: Instant) {
        let input = if is_edit_record_path(&path) {
            LoadInput::EditRecord
        } else {
            LoadInput::File(encoding)
        };
        self.replace(path, input, now);
    }

    pub(super) fn relocate(&mut self, path: PathBuf, parameters: EditParameters, now: Instant) {
        self.replace(path, LoadInput::RelocatedSource(parameters), now);
    }

    pub(super) fn accepts_white_balance(&self) -> bool {
        self.pending()
            .is_none_or(|request| matches!(request.input, LoadInput::WhiteBalance(_)))
    }

    pub(super) fn white_balance(&self, applied: RawWhiteBalance) -> RawWhiteBalance {
        match self.pending().map(|request| request.input) {
            Some(LoadInput::WhiteBalance(balance)) => balance,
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
        if !self.accepts_white_balance() || self.white_balance(applied) == balance {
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
    use crate::{engine::Settings, photo::InputColor};
    use RawWhiteBalance::{Camera, Custom, Daylight, Tungsten};

    fn raster_parameters() -> EditParameters {
        EditParameters {
            settings: Settings {
                print_ev: 0.75,
                ..Settings::default()
            },
            input: EditInput::Raster(InputEncoding::LinearSrgb),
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
        assert!(!loads.accepts_white_balance());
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
}
