//! Local storage. Resolve the parent once and replace only the final directory entry.
use serde::Serialize;
use std::{
    collections::HashSet,
    ffi::OsStr,
    fs::{self, File},
    io::{self, Read, Write},
    path::{self, Path, PathBuf},
};
use tempfile::NamedTempFile;

#[cfg(test)]
mod tests;

#[derive(Clone, Debug)]
pub(crate) struct WriteTarget(PathBuf);

#[derive(Debug)]
pub(crate) enum TargetError {
    FileName,
    Parent,
    Io(io::Error),
}

impl TargetError {
    pub(crate) fn message(self, label: &str) -> String {
        match self {
            Self::FileName => format!("{label}需要文件名"),
            Self::Parent => format!("无法定位{label}的所在目录"),
            Self::Io(error) => format!("无法保存{label} · {error}"),
        }
    }
}

pub(crate) fn file_name(path: &Path) -> Option<&OsStr> {
    let name = path.file_name()?;
    // Path::file_name ignores trailing separators and '.' components.
    path.as_os_str()
        .as_encoded_bytes()
        .ends_with(name.as_encoded_bytes())
        .then_some(name)
}

impl WriteTarget {
    pub(crate) fn resolve(path: &Path) -> Result<Self, TargetError> {
        let name = file_name(path).ok_or(TargetError::FileName)?;
        let absolute = path::absolute(path).map_err(TargetError::Io)?;
        let directory = absolute
            .parent()
            .ok_or(TargetError::Parent)?
            .canonicalize()
            .map_err(TargetError::Io)?;
        Self::in_directory(&directory, name)
    }

    /// The caller has already canonicalized this directory.
    pub(crate) fn in_directory(directory: &Path, name: &OsStr) -> Result<Self, TargetError> {
        if file_name(Path::new(name)) != Some(name) || name.as_encoded_bytes().contains(&0) {
            return Err(TargetError::FileName);
        }
        Ok(Self(directory.join(name)))
    }

    pub(crate) fn path(&self) -> &Path {
        &self.0
    }
    pub(crate) fn directory(&self) -> &Path {
        self.0.parent().unwrap()
    }
    pub(crate) fn file_name(&self) -> &OsStr {
        self.0.file_name().unwrap()
    }
}

pub(crate) fn ensure_output_directory(directory: &Path) -> Result<PathBuf, String> {
    fs::create_dir_all(directory).map_err(|error| format!("无法创建输出目录 · {error}"))?;
    directory
        .canonicalize()
        .map_err(|error| format!("无法定位输出目录 · {error}"))
}

fn optional<T>(result: io::Result<T>) -> io::Result<Option<T>> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error),
    }
}

fn source_entry(source: &Path) -> io::Result<Option<PathBuf>> {
    let absolute = path::absolute(source)?;
    let (Some(parent), Some(name)) = (absolute.parent(), absolute.file_name()) else {
        return Ok(None);
    };
    Ok(optional(parent.canonicalize())?.map(|directory| directory.join(name)))
}

#[derive(Debug)]
pub(crate) enum ProtectionError {
    Conflict,
    Io(io::Error),
}

impl From<io::Error> for ProtectionError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

pub(crate) fn protect_source(source: &Path, target: &WriteTarget) -> Result<(), ProtectionError> {
    if source == target.path()
        || source_entry(source)?.as_deref() == Some(target.path())
        || same_file(source, target.path())?
    {
        return Err(ProtectionError::Conflict);
    }
    Ok(())
}

fn same_file(source: &Path, target: &Path) -> io::Result<bool> {
    let (Some(source_metadata), Some(target_metadata)) =
        (optional(source.metadata())?, optional(target.metadata())?)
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
fn file_identity(metadata: &fs::Metadata) -> (u64, u64) {
    use std::os::unix::fs::MetadataExt;
    (metadata.dev(), metadata.ino())
}

#[derive(Default)]
struct FileIdentities {
    #[cfg(unix)]
    files: HashSet<(u64, u64)>,
    #[cfg(windows)]
    files: Vec<PathBuf>,
}

impl FileIdentities {
    fn insert(&mut self, path: &Path) -> io::Result<()> {
        if let Some(metadata) = optional(path.metadata())?
            && metadata.is_file()
        {
            #[cfg(unix)]
            self.files.insert(file_identity(&metadata));
            #[cfg(windows)]
            self.files.push(path.to_owned());
        }
        Ok(())
    }

    fn contains(&self, path: &Path) -> io::Result<bool> {
        let Some(metadata) = optional(path.metadata())? else {
            return Ok(false);
        };
        #[cfg(unix)]
        return Ok(self.files.contains(&file_identity(&metadata)));
        #[cfg(windows)]
        {
            if metadata.is_file() {
                for source in &self.files {
                    if same_file(source, path)? {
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
    pub(crate) fn new<'a>(
        sources: impl IntoIterator<Item = &'a Path>,
    ) -> Result<Self, ProtectionError> {
        let mut protected = Self::default();
        for source in sources {
            protected.entries.insert(path::absolute(source)?);
            if let Some(entry) = source_entry(source)? {
                protected.entries.insert(entry);
            }
            protected.identities.insert(source)?;
        }
        Ok(protected)
    }

    pub(crate) fn check(&self, target: &WriteTarget) -> Result<(), ProtectionError> {
        if self.entries.contains(target.path()) || self.identities.contains(target.path())? {
            return Err(ProtectionError::Conflict);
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
    pub(crate) fn claim(&mut self, target: &WriteTarget) -> Result<(), ProtectionError> {
        // Keep the reservation even if this check or a later export fails.
        if !self.paths.insert(target.path().to_owned()) {
            return Err(ProtectionError::Conflict);
        }
        self.check_existing_identity(target)
    }

    pub(crate) fn remember_existing(
        &mut self,
        target: &WriteTarget,
    ) -> Result<(), ProtectionError> {
        Ok(self.written.insert(target.path())?)
    }

    pub(crate) fn check_existing_identity(
        &self,
        target: &WriteTarget,
    ) -> Result<(), ProtectionError> {
        if self.written.contains(target.path())? {
            return Err(ProtectionError::Conflict);
        }
        Ok(())
    }
}

pub(crate) enum Durability {
    Standard,
    Sync,
}
pub(crate) struct CommitOptions {
    pub(crate) replace_existing: bool,
    pub(crate) durability: Durability,
}

#[derive(Debug)]
pub(crate) enum CommitIo {
    File(io::Error),
    Persist { message: String, error: io::Error },
}

impl std::fmt::Display for CommitIo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::File(error) => error.fmt(f),
            Self::Persist { message, .. } => f.write_str(message),
        }
    }
}

impl CommitIo {
    fn into_inner(self) -> io::Error {
        match self {
            Self::File(error) | Self::Persist { error, .. } => error,
        }
    }
}

#[derive(Debug)]
pub(crate) enum CommitError<E> {
    DestinationExists(String),
    Io(CommitIo),
    Callback(E),
}

pub(crate) fn commit_file<E>(
    target: &WriteTarget,
    options: CommitOptions,
    write: impl FnOnce(&mut File, &Path) -> Result<(), E>,
    before_commit: impl FnOnce() -> Result<(), E>,
) -> Result<(), CommitError<E>> {
    let mut temp = NamedTempFile::new_in(target.directory())
        .map_err(|e| CommitError::Io(CommitIo::File(e)))?;
    write(temp.as_file_mut(), target.directory()).map_err(CommitError::Callback)?;
    if matches!(options.durability, Durability::Sync) {
        temp.as_file()
            .sync_all()
            .map_err(|e| CommitError::Io(CommitIo::File(e)))?;
    }
    before_commit().map_err(CommitError::Callback)?;
    if options.replace_existing {
        temp.persist(target.path())
    } else {
        temp.persist_noclobber(target.path())
    }
    .map_err(|error| {
        if !options.replace_existing && error.error.kind() == io::ErrorKind::AlreadyExists {
            CommitError::DestinationExists(error.to_string())
        } else {
            CommitError::Io(CommitIo::Persist {
                message: error.to_string(),
                error: error.error,
            })
        }
    })?;
    Ok(())
}

#[derive(Clone, Copy)]
pub(crate) enum SymlinkPolicy {
    Follow,
    Reject,
}
#[derive(Clone, Copy)]
pub(crate) struct ReadOptions {
    pub(crate) max_bytes: u64,
    pub(crate) symlinks: SymlinkPolicy,
}
#[derive(Debug)]
pub(crate) enum ReadError {
    NotFound(io::Error),
    Io(io::Error),
    NotFile,
    TooLarge,
    NotObject,
}

pub(crate) fn read_json_object(path: &Path, options: ReadOptions) -> Result<Vec<u8>, ReadError> {
    let metadata = match options.symlinks {
        SymlinkPolicy::Follow => path.metadata(),
        SymlinkPolicy::Reject => path.symlink_metadata(),
    }
    .map_err(|error| {
        if error.kind() == io::ErrorKind::NotFound {
            ReadError::NotFound(error)
        } else {
            ReadError::Io(error)
        }
    })?;
    if !metadata.is_file() {
        return Err(ReadError::NotFile);
    }
    if metadata.len() > options.max_bytes {
        return Err(ReadError::TooLarge);
    }
    read_checked_object(path, options.max_bytes)
}

// After the initial metadata check, even NotFound is a read failure.
fn read_checked_object(path: &Path, max_bytes: u64) -> Result<Vec<u8>, ReadError> {
    let mut bytes = Vec::new();
    File::open(path)
        .map_err(ReadError::Io)?
        .take(max_bytes.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(ReadError::Io)?;
    if bytes.len() as u64 > max_bytes {
        return Err(ReadError::TooLarge);
    }
    if bytes.iter().find(|byte| !byte.is_ascii_whitespace()) != Some(&b'{') {
        return Err(ReadError::NotObject);
    }
    Ok(bytes)
}

#[derive(Clone, Copy)]
pub(crate) enum JsonFormatting {
    Pretty,
    Compact,
}
#[derive(Clone, Copy)]
pub(crate) struct WriteOptions {
    pub(crate) max_bytes: u64,
    pub(crate) formatting: JsonFormatting,
    pub(crate) replace_existing: bool,
}

#[derive(Debug)]
pub(crate) enum WriteError {
    Serialize(serde_json::Error),
    TooLarge,
    DestinationExists,
    Io(io::Error),
    Protection(ProtectionError),
}

pub(crate) fn write_json_object(
    target: &WriteTarget,
    value: &impl Serialize,
    options: WriteOptions,
    before_commit: impl FnOnce() -> Result<(), ProtectionError>,
) -> Result<(), WriteError> {
    let mut bytes = match options.formatting {
        JsonFormatting::Pretty => serde_json::to_vec_pretty(value),
        JsonFormatting::Compact => serde_json::to_vec(value),
    }
    .map_err(WriteError::Serialize)?;
    bytes.push(b'\n');
    if bytes.len() as u64 > options.max_bytes {
        return Err(WriteError::TooLarge);
    }
    commit_file(
        target,
        CommitOptions {
            replace_existing: options.replace_existing,
            durability: Durability::Sync,
        },
        |file, _| file.write_all(&bytes).map_err(WriteError::Io),
        || before_commit().map_err(WriteError::Protection),
    )
    .map_err(|error| match error {
        CommitError::DestinationExists(_) => WriteError::DestinationExists,
        CommitError::Io(error) => WriteError::Io(error.into_inner()),
        CommitError::Callback(error) => error,
    })
}
