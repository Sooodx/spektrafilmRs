use super::{
    CANCELLED,
    exif::{ExportExif, PhotoExif},
    openexr, output_profile,
};
use crate::engine::{OutputColorSpace, render::ProgressUpdate};
use crate::storage::{CommitError, CommitOptions, Durability, WriteTarget, commit_file};
use image::{
    GenericImageView, ImageBuffer, ImageEncoder, ImageFormat, Rgb, Rgb32FImage, RgbImage,
    codecs::jpeg::JpegEncoder,
};
use rayon::prelude::*;
use std::{
    fs::File,
    io::{self, BufWriter, Seek, SeekFrom, Write},
    path::Path,
    sync::atomic::{AtomicBool, AtomicU8, AtomicU16, AtomicU32, Ordering},
};
use tiff::{
    encoder::{
        TiffEncoder, TiffValue,
        colortype::{ColorType, RGB16, RGB32Float},
    },
    tags::Tag,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ExportFormat {
    #[default]
    Tiff16,
    Tiff32F,
    Exr,
    Jpeg,
}

impl ExportFormat {
    #[allow(dead_code)] // Shared with export format selection.
    pub const ALL: [Self; 4] = [Self::Tiff16, Self::Tiff32F, Self::Exr, Self::Jpeg];

    #[allow(dead_code)] // Stable ID for export format selection.
    pub const fn id(self) -> &'static str {
        match self {
            Self::Tiff16 => "tiff-16",
            Self::Tiff32F => "tiff-32f",
            Self::Exr => "exr",
            Self::Jpeg => "jpeg",
        }
    }

    #[allow(dead_code)] // Shared with export format selection.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Tiff16 => "TIFF 16位",
            Self::Tiff32F => "TIFF 32位",
            Self::Exr => "EXR 32位",
            Self::Jpeg => "JPEG",
        }
    }

    pub const fn is_linear(self) -> bool {
        matches!(self, Self::Tiff32F | Self::Exr)
    }

    pub const fn extension(self) -> &'static str {
        match self {
            Self::Tiff16 | Self::Tiff32F => "tiff",
            Self::Exr => "exr",
            Self::Jpeg => "jpg",
        }
    }

    pub fn accepts(self, path: &Path) -> bool {
        matches!(
            (self, ImageFormat::from_path(path).ok()),
            (Self::Tiff16 | Self::Tiff32F, Some(ImageFormat::Tiff))
                | (Self::Exr, Some(ImageFormat::OpenExr))
                | (Self::Jpeg, Some(ImageFormat::Jpeg))
        )
    }

    pub const fn extension_error(self) -> &'static str {
        match self {
            Self::Tiff16 | Self::Tiff32F => "TIFF 导出需要 .tif 或 .tiff 扩展名",
            Self::Exr => "EXR 导出需要 .exr 扩展名",
            Self::Jpeg => "JPEG 导出需要 .jpg 或 .jpeg 扩展名",
        }
    }
}

const EXPORT_WRITE_BUFFER_BYTES: usize = 256 * 1024;

const EXPORT_WRITING: u8 = 0;
const EXPORT_CANCELLED: u8 = 1;
const EXPORT_COMMITTING: u8 = 2;

#[derive(Default)]
pub struct ExportProgress {
    phase: AtomicU8,
    cancelled: AtomicBool,
    rows: AtomicU32,
    render_per_mille: AtomicU16,
}

impl ExportProgress {
    pub fn rows(&self) -> u32 {
        self.rows.load(Ordering::Acquire)
    }

    pub fn progress_per_mille(&self, height: u32) -> u16 {
        let rows = self.rows();
        if let Some(render) = self.render_per_mille.load(Ordering::Relaxed).checked_sub(1) {
            return render;
        }
        // Already-encoded RGB16 writes do not run the pipeline and report only rows.
        if rows >= height {
            1000
        } else if rows == 0 {
            0
        } else {
            ((999 * u64::from(rows) / u64::from(height)) as u16).max(1)
        }
    }

    pub(super) fn report_render(&self, update: ProgressUpdate) {
        // Publish render progress first so reaching height can't trigger the row fallback.
        self.render_per_mille
            .fetch_max(update.per_mille + 1, Ordering::Relaxed);
        self.rows
            .fetch_max(update.rows_completed, Ordering::Release);
    }

    pub fn can_cancel(&self) -> bool {
        self.phase.load(Ordering::Relaxed) == EXPORT_WRITING
    }

    pub fn is_cancelled(&self) -> bool {
        self.phase.load(Ordering::Relaxed) == EXPORT_CANCELLED
    }

    pub fn cancel(&self) {
        if self
            .phase
            .compare_exchange(
                EXPORT_WRITING,
                EXPORT_CANCELLED,
                Ordering::Relaxed,
                Ordering::Relaxed,
            )
            .is_ok()
        {
            self.cancelled.store(true, Ordering::Relaxed);
        }
    }

    pub(super) fn cancel_flag(&self) -> &AtomicBool {
        &self.cancelled
    }

    pub(super) fn check_cancelled(&self) -> Result<(), String> {
        if self.is_cancelled() {
            return Err(CANCELLED.into());
        }
        Ok(())
    }

    fn begin_commit(&self) -> Result<(), String> {
        // Cancellation and replacement race for the same state transition.
        self.phase
            .compare_exchange(
                EXPORT_WRITING,
                EXPORT_COMMITTING,
                Ordering::Relaxed,
                Ordering::Relaxed,
            )
            .map(|_| ())
            .map_err(|_| CANCELLED.into())
    }
}

pub(super) struct CancellableWriter<'a, W: Write> {
    inner: BufWriter<W>,
    progress: &'a ExportProgress,
}

impl<'a, W: Write> CancellableWriter<'a, W> {
    pub(super) fn encode(
        writer: W,
        progress: &'a ExportProgress,
        encode: impl FnOnce(&mut Self) -> Result<(), String>,
    ) -> Result<(), String> {
        let mut writer = Self {
            inner: BufWriter::with_capacity(EXPORT_WRITE_BUFFER_BYTES, writer),
            progress,
        };
        let result = encode(&mut writer).and_then(|()| writer.flush().map_err(|e| e.to_string()));
        // Dropping a BufWriter would try to write any pending bytes after cancellation.
        let _ = writer.inner.into_parts();
        progress.check_cancelled()?;
        result
    }

    fn check_cancelled(&self) -> io::Result<()> {
        if self.progress.is_cancelled() {
            return Err(io::Error::other(CANCELLED));
        }
        Ok(())
    }
}

impl<W: Write> Write for CancellableWriter<'_, W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.check_cancelled()?;
        let buffered = self.inner.buffer().len();
        if buffered != 0 && bytes.len() > self.inner.capacity() - buffered {
            // BufWriter can flush old bytes and write new bytes in one call.
            self.inner.flush()?;
            self.check_cancelled()?;
        }
        self.inner.write(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.check_cancelled()?;
        self.inner.flush()
    }
}

impl<W: Write + Seek> Seek for CancellableWriter<'_, W> {
    fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
        self.check_cancelled()?;
        self.inner.seek(position)
    }
}

pub(crate) enum ExportError {
    DestinationExists(String),
    Other(String),
}

impl From<String> for ExportError {
    fn from(error: String) -> Self {
        Self::Other(error)
    }
}

impl From<ExportError> for String {
    fn from(error: ExportError) -> Self {
        match error {
            ExportError::DestinationExists(message) | ExportError::Other(message) => message,
        }
    }
}

// Keep a previously checked entry pinned, including when its parent was a symlink.
pub(crate) enum ExportDestination<'a> {
    Path(&'a Path),
    Resolved(&'a WriteTarget),
}

impl<'a> From<&'a Path> for ExportDestination<'a> {
    fn from(path: &'a Path) -> Self {
        Self::Path(path)
    }
}

impl<'a> From<&'a std::path::PathBuf> for ExportDestination<'a> {
    fn from(path: &'a std::path::PathBuf) -> Self {
        Self::Path(path)
    }
}

impl<'a> From<&'a WriteTarget> for ExportDestination<'a> {
    fn from(target: &'a WriteTarget) -> Self {
        Self::Resolved(target)
    }
}

impl<'a> ExportDestination<'a> {
    pub(super) fn resolve(
        self,
        format: ExportFormat,
    ) -> Result<std::borrow::Cow<'a, WriteTarget>, ExportError> {
        use std::borrow::Cow;
        let path = match self {
            Self::Path(path) => path,
            Self::Resolved(target) => Path::new(target.file_name()),
        };
        if !format.accepts(path) {
            return Err(ExportError::Other(format.extension_error().into()));
        }
        match self {
            Self::Resolved(target) => Ok(Cow::Borrowed(target)),
            Self::Path(path) => WriteTarget::resolve(path)
                .map(Cow::Owned)
                .map_err(|error| ExportError::Other(error.message("输出"))),
        }
    }
}

pub(super) fn persist_export(
    target: &WriteTarget,
    replace_existing: bool,
    progress: &ExportProgress,
    before_commit: impl FnOnce() -> Result<(), String>,
    encode: impl FnOnce(&mut File, &Path) -> Result<(), String>,
) -> Result<(), ExportError> {
    progress.check_cancelled()?;
    commit_file(
        target,
        CommitOptions {
            replace_existing,
            durability: Durability::Standard,
        },
        encode,
        || {
            progress.begin_commit()?;
            before_commit()
        },
    )
    .map_err(|error| match error {
        CommitError::DestinationExists(message) => ExportError::DestinationExists(message),
        CommitError::Io(error) => ExportError::Other(error.to_string()),
        CommitError::Callback(error) => ExportError::Other(error),
    })
}

type Rgb16Image = ImageBuffer<Rgb<u16>, Vec<u16>>;

/// Quantize as the JPEG encoder reads its blocks to avoid a second page-size buffer.
struct JpegRgb16<'a> {
    rgb: &'a Rgb16Image,
    progress: &'a ExportProgress,
}

impl GenericImageView for JpegRgb16<'_> {
    type Pixel = Rgb<u8>;

    fn dimensions(&self) -> (u32, u32) {
        self.rgb.dimensions()
    }

    fn get_pixel(&self, x: u32, y: u32) -> Self::Pixel {
        if x == 0 {
            self.progress.rows.fetch_max(y, Ordering::Relaxed);
        }
        Rgb(self.rgb[(x, y)]
            .0
            .map(|sample| ((u32::from(sample) + 128) / 257) as u8))
    }
}

pub(crate) fn export_encoded_rgb16<'a>(
    destination: impl Into<ExportDestination<'a>>,
    rgb: &Rgb16Image,
    format: ExportFormat,
    color_space: OutputColorSpace,
    replace_existing: bool,
    progress: &ExportProgress,
    before_commit: impl FnOnce() -> Result<(), String>,
) -> Result<(), ExportError> {
    let output = match format {
        ExportFormat::Jpeg => ImageOutput::JpegRgb16(rgb),
        ExportFormat::Tiff16 => ImageOutput::TiffPage(rgb),
        _ => {
            return Err("已编码的 16 位图像仅支持 JPEG 或 TIFF 16 位导出"
                .to_owned()
                .into());
        }
    };
    let target = destination.into().resolve(format)?;
    validate_dimensions(format, rgb.width(), rgb.height())?;
    persist_export(
        &target,
        replace_existing,
        progress,
        before_commit,
        |file, _| {
            CancellableWriter::encode(file, progress, |writer| {
                writer.write_image(output, color_space)
            })
        },
    )
}

pub(super) fn validate_dimensions(
    format: ExportFormat,
    width: u32,
    height: u32,
) -> Result<(), String> {
    if width == 0 || height == 0 {
        return Err("图像宽高必须大于 0".into());
    }
    if format == ExportFormat::Jpeg && width.max(height) > u32::from(u16::MAX) {
        return Err("JPEG 的宽和高不能超过 65535 像素".into());
    }
    Ok(())
}

fn validate_float_export(rgb: &Rgb32FImage) -> Result<(), String> {
    if rgb.as_raw().par_iter().any(|value| !value.is_finite()) {
        Err("导出包含非有限的颜色值".into())
    } else {
        Ok(())
    }
}

/// Borrow the rendered pixels; only composed pages report rows during encoding.
pub(super) enum ImageOutput<'a> {
    Jpeg(&'a RgbImage, &'a PhotoExif),
    JpegRgb16(&'a Rgb16Image),
    Tiff16(&'a Rgb16Image, &'a PhotoExif),
    TiffPage(&'a Rgb16Image),
    Tiff32F(&'a Rgb32FImage, &'a PhotoExif),
    Exr(&'a Rgb32FImage),
}

impl<W: Write + Seek> CancellableWriter<'_, W> {
    pub(super) fn write_image(
        &mut self,
        output: ImageOutput<'_>,
        space: OutputColorSpace,
    ) -> Result<(), String> {
        let profile = |format: ExportFormat| {
            output_profile(space, format.is_linear())
                .encode()
                .map_err(|e| e.to_string())
        };
        let srgb = space == OutputColorSpace::Srgb;
        let progress = self.progress;
        match output {
            ImageOutput::Jpeg(rgb, source) => {
                let exif = ExportExif::new(source, rgb.width(), rgb.height(), srgb);
                write_jpeg(self, rgb, profile(ExportFormat::Jpeg)?, Some(&exif))
            }
            ImageOutput::JpegRgb16(rgb) => {
                write_jpeg(
                    self,
                    &JpegRgb16 { rgb, progress },
                    profile(ExportFormat::Jpeg)?,
                    None,
                )?;
                progress.rows.store(rgb.height(), Ordering::Relaxed);
                Ok(())
            }
            ImageOutput::Tiff16(rgb, source) => {
                let exif = ExportExif::new(source, rgb.width(), rgb.height(), srgb);
                write_tiff::<RGB16>(
                    self,
                    rgb.dimensions(),
                    rgb.as_raw(),
                    &profile(ExportFormat::Tiff16)?,
                    Some(&exif),
                    None,
                )
                .map_err(|e| e.to_string())
            }
            ImageOutput::TiffPage(rgb) => write_tiff::<RGB16>(
                self,
                rgb.dimensions(),
                rgb.as_raw(),
                &profile(ExportFormat::Tiff16)?,
                None,
                Some(progress),
            )
            .map_err(|e| e.to_string()),
            ImageOutput::Tiff32F(rgb, source) => {
                validate_float_export(rgb)?;
                let exif = ExportExif::new(source, rgb.width(), rgb.height(), false);
                write_tiff::<RGB32Float>(
                    self,
                    rgb.dimensions(),
                    rgb.as_raw(),
                    &profile(ExportFormat::Tiff32F)?,
                    Some(&exif),
                    None,
                )
                .map_err(|e| e.to_string())
            }
            ImageOutput::Exr(rgb) => {
                validate_float_export(rgb)?;
                openexr::encode(self, rgb, space)
            }
        }
    }
}

fn write_jpeg<I: GenericImageView<Pixel = Rgb<u8>>>(
    writer: impl Write,
    rgb: &I,
    icc: Vec<u8>,
    exif: Option<&ExportExif<'_>>,
) -> Result<(), String> {
    let mut encoder = JpegEncoder::new_with_quality(writer, 95);
    encoder.set_icc_profile(icc).map_err(|e| e.to_string())?;
    if let Some(exif) = exif {
        encoder
            .set_exif_metadata(exif.jpeg_metadata()?)
            .map_err(|e| e.to_string())?;
    }
    encoder.encode_image(rgb).map_err(|e| e.to_string())
}

fn write_tiff<C: ColorType>(
    writer: impl Write + Seek,
    (width, height): (u32, u32),
    pixels: &[C::Inner],
    icc: &[u8],
    exif: Option<&ExportExif<'_>>,
    page_progress: Option<&ExportProgress>,
) -> tiff::TiffResult<()>
where
    [C::Inner]: TiffValue,
{
    let mut encoder = TiffEncoder::new(writer)?;
    let metadata = exif
        .map(|exif| {
            exif.write_sub_ifd(&mut encoder)
                .map(|offset| (exif, offset))
        })
        .transpose()?;
    let mut image = encoder.new_image::<C>(width, height)?;
    if let Some((exif, offset)) = metadata {
        exif.write_ifd0(image.encoder(), offset)?;
    }
    image.encoder().write_tag(Tag::IccProfile, icc)?;
    // Classic TIFF stores up to four bytes inline; only external values need padding.
    if icc.len() > 4 && !icc.len().is_multiple_of(2) {
        image.encoder().write_data(0u8)?;
    }
    let Some(progress) = page_progress else {
        return image.write_data(pixels);
    };
    let row_samples = width as usize * 3;
    let mut offset = 0;
    while image.next_strip_sample_count() != 0 {
        let end = offset + image.next_strip_sample_count() as usize;
        image.write_strip(&pixels[offset..end])?;
        offset = end;
        progress
            .rows
            .store((offset / row_samples) as u32, Ordering::Relaxed);
    }
    image.finish()?;
    progress.rows.store(height, Ordering::Relaxed);
    Ok(())
}

#[cfg(test)]
mod tests;
