use crate::batch::is_photo_path;
use serde::{Deserialize, Serialize};
use std::{
    cmp::Ordering,
    collections::HashSet,
    fs::{self, File},
    io::{self, Read, Write},
    path::{Component, Path, PathBuf},
};
use tempfile::NamedTempFile;

pub(crate) const ROLL_META_FILE_NAME: &str = ".spektrafilm-roll.json";
const KIND: &str = "spektrafilm.roll";
const VERSION: u32 = 1;
const MAX_ROLL_META_BYTES: u64 = 256 * 1024;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum RollFilter {
    #[default]
    All,
    Starred,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum RollSort {
    #[default]
    NameAsc,
    NameDesc,
}

#[derive(Clone, Debug)]
pub(crate) struct RollFrame {
    pub path: PathBuf,
    pub file_name: String,
    pub starred: bool,
    pub has_sidecar: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct Roll {
    pub root: PathBuf,
    pub frames: Vec<RollFrame>,
    pub sort: RollSort,
    pub filter: RollFilter,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct RollMetadata {
    kind: String,
    version: u32,
    starred: Vec<String>,
}

impl RollMetadata {
    fn read(path: &Path) -> Result<HashSet<String>, String> {
        let read_error = |error| format!("无法读取胶卷标记 · {error}");
        match path.symlink_metadata() {
            Ok(metadata) if metadata.is_file() => {
                if metadata.len() > MAX_ROLL_META_BYTES {
                    return Err("胶卷标记超过 256 KiB".into());
                }
            }
            Ok(_) => return Err("胶卷标记必须是普通文件".into()),
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(HashSet::new()),
            Err(error) => return Err(read_error(error)),
        }
        let mut bytes = Vec::new();
        File::open(path)
            .map_err(read_error)?
            .take(MAX_ROLL_META_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(read_error)?;
        if bytes.len() as u64 > MAX_ROLL_META_BYTES {
            return Err("胶卷标记超过 256 KiB".into());
        }
        if bytes.iter().find(|byte| !byte.is_ascii_whitespace()) != Some(&b'{') {
            return Err("胶卷标记必须是 JSON 对象".into());
        }
        let metadata: Self = serde_json::from_slice(&bytes)
            .map_err(|error| format!("无法解析胶卷标记 · {error}"))?;
        if metadata.kind != KIND {
            return Err("该文件不是 spektrafilm 胶卷标记".into());
        }
        if metadata.version != VERSION {
            return Err(format!("不支持胶卷标记版本 {}", metadata.version));
        }
        if metadata.starred.iter().any(|name| !valid_file_name(name)) {
            return Err("胶卷标记只能包含单个文件名".into());
        }
        Ok(metadata.starred.into_iter().collect())
    }
}

fn valid_file_name(name: &str) -> bool {
    let mut parts = Path::new(name).components();
    !name.contains(['/', '\\', '\0'])
        && matches!(parts.next(), Some(Component::Normal(_)))
        && parts.next().is_none()
}

impl Roll {
    /// Open photos even when the metadata is unreadable. Use open_with_warning to report it.
    pub(crate) fn open(dir: &Path) -> Result<Self, String> {
        Self::open_with_warning(dir).map(|(roll, _)| roll)
    }

    pub(crate) fn open_with_warning(dir: &Path) -> Result<(Self, Option<String>), String> {
        let scan_error = |error| format!("无法扫描胶卷「{}」 · {error}", dir.display());
        let root = dir.canonicalize().map_err(scan_error)?;
        let entries = fs::read_dir(&root).map_err(scan_error)?;
        let (starred, warning) = match RollMetadata::read(&root.join(ROLL_META_FILE_NAME)) {
            Ok(starred) => (starred, None),
            Err(error) => (HashSet::new(), Some(error)),
        };
        let mut frames = Vec::new();
        for entry in entries {
            let entry = entry.map_err(scan_error)?;
            let name = entry.file_name();
            let path = entry.path();
            if name.as_encoded_bytes().starts_with(b".") || !is_photo_path(&path) {
                continue;
            }
            let file_type = entry.file_type().map_err(scan_error)?;
            let is_file = file_type.is_file()
                || file_type.is_symlink() && path.metadata().is_ok_and(|target| target.is_file());
            if !is_file {
                continue;
            }
            // Replace only the photo's extension (e.g. IMG.001.DNG → IMG.001.spektrafilm.json).
            let has_sidecar = path.with_extension("spektrafilm.json").is_file();
            frames.push(RollFrame {
                path,
                file_name: name.to_string_lossy().into_owned(),
                starred: name.to_str().is_some_and(|name| starred.contains(name)),
                has_sidecar,
            });
        }
        let mut roll = Self {
            root,
            frames,
            sort: RollSort::default(),
            filter: RollFilter::default(),
        };
        roll.set_sort(RollSort::NameAsc);
        Ok((roll, warning))
    }

    /// Return the new star state, or false if the frame index is out of bounds.
    pub(crate) fn toggle_star(&mut self, index: usize) -> bool {
        let Some(frame) = self.frames.get(index) else {
            return false;
        };
        let starred = !frame.starred;
        self.set_star(index, starred);
        starred
    }

    pub(crate) fn set_star(&mut self, index: usize, starred: bool) {
        if let Some(frame) = self.frames.get_mut(index) {
            frame.starred = starred;
        }
    }

    /// Persist stars for frames currently in the roll, dropping stale names.
    pub(crate) fn save_metadata(&self) -> Result<(), String> {
        let target = self.root.join(ROLL_META_FILE_NAME);
        let write_error = |error| format!("无法保存胶卷标记 · {error}");
        let mut starred = Vec::new();
        for frame in self.frames.iter().filter(|frame| frame.starred) {
            let name = frame
                .path
                .file_name()
                .and_then(|name| name.to_str())
                .filter(|name| valid_file_name(name))
                .ok_or_else(|| format!("无法保存胶卷标记中的文件名「{}」", frame.file_name))?;
            starred.push(name.to_owned());
        }
        if starred.is_empty() {
            if let Err(error) = fs::remove_file(target)
                && error.kind() != io::ErrorKind::NotFound
            {
                return Err(write_error(error));
            }
            return Ok(());
        }
        starred.sort_unstable();
        let metadata = RollMetadata {
            kind: KIND.into(),
            version: VERSION,
            starred,
        };
        let mut bytes =
            serde_json::to_vec(&metadata).map_err(|error| format!("无法生成胶卷标记 · {error}"))?;
        bytes.push(b'\n');
        if bytes.len() as u64 > MAX_ROLL_META_BYTES {
            return Err("胶卷标记超过 256 KiB".into());
        }

        let mut temporary = NamedTempFile::new_in(&self.root).map_err(write_error)?;
        temporary.write_all(&bytes).map_err(write_error)?;
        temporary.as_file().sync_all().map_err(write_error)?;
        // Atomic replacement of the directory entry also replaces a metadata symlink itself.
        temporary
            .persist(target)
            .map_err(|error| write_error(error.error))?;
        Ok(())
    }

    fn is_visible(&self, frame: &RollFrame) -> bool {
        self.filter == RollFilter::All || frame.starred
    }

    pub(crate) fn visible_indices(&self) -> Vec<usize> {
        self.frames
            .iter()
            .enumerate()
            .filter_map(|(index, frame)| self.is_visible(frame).then_some(index))
            .collect()
    }

    pub(crate) fn starred_count(&self) -> usize {
        self.frames.iter().filter(|frame| frame.starred).count()
    }

    pub(crate) fn next_visible(&self, current: usize) -> Option<usize> {
        let next = current.checked_add(1)?;
        let offset = self
            .frames
            .get(next..)?
            .iter()
            .position(|frame| self.is_visible(frame))?;
        Some(next + offset)
    }

    pub(crate) fn prev_visible(&self, current: usize) -> Option<usize> {
        self.frames
            .get(..current)?
            .iter()
            .rposition(|frame| self.is_visible(frame))
    }

    pub(crate) fn set_sort(&mut self, sort: RollSort) {
        self.sort = sort;
        self.frames.sort_by(|a, b| {
            let order = natural_cmp(
                a.path.file_name().unwrap_or_default().as_encoded_bytes(),
                b.path.file_name().unwrap_or_default().as_encoded_bytes(),
            );
            match sort {
                RollSort::NameAsc => order,
                RollSort::NameDesc => order.reverse(),
            }
        });
    }
}

fn significant_digits(digits: &[u8]) -> &[u8] {
    let start = digits
        .iter()
        .position(|&byte| byte != b'0')
        .unwrap_or(digits.len());
    &digits[start..]
}

fn natural_cmp(a: &[u8], b: &[u8]) -> Ordering {
    fn compare(mut a: &[u8], mut b: &[u8]) -> Ordering {
        while let (Some(&x), Some(&y)) = (a.first(), b.first()) {
            let order = if x.is_ascii_digit() && y.is_ascii_digit() {
                let digits =
                    |name: &[u8]| name.iter().take_while(|byte| byte.is_ascii_digit()).count();
                let (a_digits, rest_a) = a.split_at(digits(a));
                let (b_digits, rest_b) = b.split_at(digits(b));
                a = rest_a;
                b = rest_b;
                // Compare by significant length before bytes so arbitrarily long runs work.
                let a_digits = significant_digits(a_digits);
                let b_digits = significant_digits(b_digits);
                a_digits
                    .len()
                    .cmp(&b_digits.len())
                    .then_with(|| a_digits.cmp(b_digits))
            } else {
                a = &a[1..];
                b = &b[1..];
                x.to_ascii_lowercase().cmp(&y.to_ascii_lowercase())
            };
            if order != Ordering::Equal {
                return order;
            }
        }
        a.len().cmp(&b.len())
    }
    compare(a, b).then_with(|| a.cmp(b))
}

#[cfg(test)]
mod tests;
