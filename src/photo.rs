pub use crate::engine::CropRect;
pub use crate::engine::MeteringMethod;
pub use crate::engine::render::PreviewRegion;
use crate::engine::render::{
    Export, ExportResources, ExportTarget, GridInfo, PixelGrid, Preview, PreviewCache, RenderError,
};
use crate::engine::{Engine, OutputColorSpace, SpatialOrigin, check_cancelled};
use image::{
    DynamicImage, ImageBuffer, ImageDecoder, ImageFormat, ImageReader, Rgb, Rgb32FImage, RgbaImage,
    metadata::Orientation,
};
use moxcms::{ColorProfile, DataColorSpace, Layout, ProfileText, ToneReprCurve, TransformOptions};
use rayon::prelude::*;
use std::{
    io::{Cursor, Seek, Write},
    path::Path,
    sync::atomic::AtomicBool,
};

mod display;
mod encode;
mod exif;
#[allow(unused_imports)] // Used by the canvas UI.
pub use display::DisplayProfile;
use encode::{CancellableWriter, ImageOutput, persist_export, validate_dimensions};
pub(crate) use encode::{ExportDestination, ExportError, export_encoded_rgb16};
pub use encode::{ExportFormat, ExportProgress};
use exif::PhotoExif;
mod meter;
mod openexr;
pub use meter::measure_auto_exposure_ev;
mod raw;
pub(crate) mod thumb;
pub(crate) use raw::{RawMetadata, RawWhiteBalance, is_raw_path};
#[cfg(test)]
mod raw_tests;

/// Interpretation of untagged RGB files. An embedded profile takes precedence.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum InputEncoding {
    #[default]
    Srgb,
    LinearSrgb,
    LinearProPhoto,
}

impl InputEncoding {
    pub fn label(self) -> &'static str {
        match self {
            Self::Srgb => "标准 sRGB",
            Self::LinearSrgb => "线性 sRGB",
            Self::LinearProPhoto => "线性 ProPhoto RGB",
        }
    }
}

pub enum InputColor {
    Assumed(InputEncoding),
    Embedded { name: Option<String>, linear: bool },
    RawAces,
}

impl InputColor {
    pub fn label(&self) -> String {
        match self {
            Self::Assumed(encoding) => encoding.label().into(),
            Self::RawAces => "RAW · 线性 ACES2065-1".into(),
            Self::Embedded { name, linear } => {
                let curve = if *linear { "线性" } else { "配置曲线" };
                match name {
                    Some(name) if name.starts_with("OpenEXR · ") => format!("{name} · {curve}"),
                    Some(name) => format!("{name} · ICC {curve}"),
                    None => format!("RGB ICC · {curve}"),
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Rotation {
    #[default]
    None,
    Cw90,
    R180,
    Cw270,
}

impl Rotation {
    pub const fn rotate_cw(self) -> Self {
        match self {
            Self::None => Self::Cw90,
            Self::Cw90 => Self::R180,
            Self::R180 => Self::Cw270,
            Self::Cw270 => Self::None,
        }
    }

    pub const fn rotate_ccw(self) -> Self {
        match self {
            Self::None => Self::Cw270,
            Self::Cw90 => Self::None,
            Self::R180 => Self::Cw90,
            Self::Cw270 => Self::R180,
        }
    }

    pub const fn degrees(self) -> u16 {
        match self {
            Self::None => 0,
            Self::Cw90 => 90,
            Self::R180 => 180,
            Self::Cw270 => 270,
        }
    }

    pub const fn from_degrees(degrees: u16) -> Option<Self> {
        match degrees {
            0 => Some(Self::None),
            90 => Some(Self::Cw90),
            180 => Some(Self::R180),
            270 => Some(Self::Cw270),
            _ => None,
        }
    }

    pub const fn swaps_axes(self) -> bool {
        matches!(self, Self::Cw90 | Self::Cw270)
    }

    pub const fn dimensions(self, width: u32, height: u32) -> (u32, u32) {
        if self.swaps_axes() {
            (height, width)
        } else {
            (width, height)
        }
    }

    /// Maps `(x, y)` in the rotated frame back to `(src_x, src_y)` in the unrotated source.
    pub const fn source_pixel(self, x: u32, y: u32, src_width: u32, src_height: u32) -> (u32, u32) {
        match self {
            Self::None => (x, y),
            Self::Cw90 => (y, src_height - 1 - x),
            Self::R180 => (src_width - 1 - x, src_height - 1 - y),
            Self::Cw270 => (src_width - 1 - y, x),
        }
    }
}
pub struct Photo {
    linear: Rgb32FImage,
    preview_cache: PreviewCache,
    raw_metadata: Option<RawMetadata>,
    exif: PhotoExif,
    pub input_color: InputColor,
    pub bits_per_channel: u8,
}

const CANCELLED: &str = "导出已取消";

fn decode_srgb(v: f32) -> f32 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

const NON_FINITE_INPUT: &str = "照片包含非有限的颜色值";
const TRANSPARENT_INPUT: &str = "照片包含透明像素，请先合成到背景";

fn set_rgb_curve(profile: &mut ColorProfile, curve: ToneReprCurve) {
    profile.red_trc = Some(curve.clone());
    profile.green_trc = Some(curve.clone());
    profile.blue_trc = Some(curve);
}

fn linearize_profile(profile: &mut ColorProfile) {
    // An empty curve is ICC's identity and preserves extended-range RGB.
    set_rgb_curve(profile, ToneReprCurve::Lut(vec![]));
    profile.cicp = None;
}

pub(crate) fn output_profile(color_space: OutputColorSpace, linear: bool) -> ColorProfile {
    let mut profile = match color_space {
        OutputColorSpace::Srgb => ColorProfile::new_srgb(),
        OutputColorSpace::DisplayP3 => {
            let mut profile = ColorProfile::new_display_p3();
            // moxcms 0.8.1 tags Display P3 with DCI-P3 primaries.
            profile.cicp = None;
            profile
        }
        OutputColorSpace::AdobeRgb => ColorProfile::new_adobe_rgb(),
        OutputColorSpace::Rec2020 => ColorProfile::new_bt2020(),
        OutputColorSpace::ProPhotoRgb => ColorProfile::new_pro_photo_rgb(),
    };
    if linear {
        linearize_profile(&mut profile);
        let name = match color_space {
            OutputColorSpace::AdobeRgb => "Adobe RGB (1998)",
            space => space.label(),
        };
        profile.description = Some(ProfileText::PlainString(format!("{name} (linear)")));
    } else {
        let curve = match color_space {
            // The library defaults to the continuous BT.709 coefficients.
            OutputColorSpace::Rec2020 => {
                vec![1.0 / 0.45, 1.0 / 1.099, 0.099 / 1.099, 1.0 / 4.5, 0.081]
            }
            OutputColorSpace::ProPhotoRgb => vec![1.8, 1.0, 0.0, 1.0 / 16.0, 1.0 / 32.0],
            _ => return profile,
        };
        set_rgb_curve(&mut profile, ToneReprCurve::Parametric(curve));
    }
    profile
}

fn profile_name(description: Option<ProfileText>) -> Option<String> {
    let text = match description? {
        ProfileText::PlainString(text) => text,
        ProfileText::Description(text) => text.ascii_string,
        ProfileText::Localizable(text) => {
            text.into_iter()
                .find(|text| !text.value.trim().is_empty())?
                .value
        }
    };
    let name = text.split_whitespace().collect::<Vec<_>>().join(" ");
    (!name.is_empty()).then_some(name)
}

fn convert_input(
    rgb: &mut Rgb32FImage,
    encoding: InputEncoding,
    icc: Option<&[u8]>,
) -> Result<InputColor, String> {
    if rgb.as_raw().par_iter().any(|value| !value.is_finite()) {
        return Err(NON_FINITE_INPUT.into());
    }
    let color = if let Some(bytes) = icc {
        let profile =
            ColorProfile::new_from_slice(bytes).map_err(|e| format!("无效的 ICC 配置 · {e}"))?;
        if profile.color_space != DataColorSpace::Rgb {
            return Err("目前仅支持 RGB ICC 配置".into());
        }
        let mut target = ColorProfile::new_srgb();
        linearize_profile(&mut target);
        let transform = profile
            .create_transform_f32(
                Layout::Rgb,
                &target,
                Layout::Rgb,
                TransformOptions {
                    prefer_fixed_point: false,
                    allow_extended_range_rgb_xyz: true,
                    ..Default::default()
                },
            )
            .map_err(|e| format!("无法转换 ICC 配置 · {e}"))?;
        rgb.as_flat_samples_mut()
            .samples
            .par_chunks_mut(3 * 8192)
            .try_for_each_init(Vec::new, |converted, chunk| {
                converted.resize(chunk.len(), 0.);
                transform
                    .transform(chunk, converted)
                    .map_err(|e| e.to_string())?;
                chunk.copy_from_slice(converted);
                Ok::<_, String>(())
            })?;
        let linear = [&profile.red_trc, &profile.green_trc, &profile.blue_trc]
            .into_iter()
            .all(|curve| match curve {
                Some(ToneReprCurve::Parametric(values)) => values == &[1.0],
                // A single ICC curveType entry stores gamma in unsigned 8.8 format.
                Some(ToneReprCurve::Lut(values)) => matches!(values.as_slice(), [] | [0x0100]),
                None => false,
            });
        let name = profile_name(profile.description);
        InputColor::Embedded { name, linear }
    } else {
        match encoding {
            InputEncoding::Srgb => rgb
                .as_flat_samples_mut()
                .samples
                .par_iter_mut()
                .for_each(|v| *v = decode_srgb(*v)),
            InputEncoding::LinearSrgb => {}
            InputEncoding::LinearProPhoto => rgb.par_pixels_mut().for_each(|p| {
                // ProPhoto D50 -> sRGB D65, CAT16 as used in the reference input stage.
                let [r, g, b] = p.0;
                p.0 = [
                    2.0793977 * r - 0.7646583 * g - 0.3151007 * b,
                    -0.21767225 * r + 1.2413449 * g - 0.0234825 * b,
                    -0.01069299 * r - 0.1288946 * g + 1.1393745 * b,
                ];
            }),
        }
        InputColor::Assumed(encoding)
    };
    if rgb.as_raw().par_iter().any(|value| !value.is_finite()) {
        return Err(NON_FINITE_INPUT.into());
    }
    Ok(color)
}

impl Photo {
    pub fn open(path: &Path, encoding: InputEncoding) -> Result<Self, String> {
        Self::open_with_raw(path, encoding, RawWhiteBalance::default())
    }

    pub(crate) fn open_with_raw(
        path: &Path,
        encoding: InputEncoding,
        white_balance: RawWhiteBalance,
    ) -> Result<Self, String> {
        if is_raw_path(path) {
            let (linear, metadata, exif) = raw::decode(path, white_balance)?;
            return Ok(Self::from_raw(linear, metadata, exif));
        }
        let reader = ImageReader::open(path)
            .map_err(|e| e.to_string())?
            .with_guessed_format()
            .map_err(|e| e.to_string())?;
        if reader.format() == Some(ImageFormat::OpenExr) {
            let (linear, input_color, bits_per_channel) = openexr::decode(reader.into_inner())?;
            return Ok(Self::from_raster(linear, input_color, bits_per_channel));
        }
        // Read TIFF metadata before image 0.25 narrows the decoder's allocation
        // limit to the pixel buffer size. A small TIFF can have a larger ICC tag.
        let (mut decoder, exif, orientation): (Box<dyn ImageDecoder>, _, _) =
            if reader.format() == Some(ImageFormat::Tiff) {
                let mut file = reader.into_inner();
                let exif = PhotoExif::read(&mut file);
                // The decoder expects the TIFF header at the start of the reader.
                std::io::Seek::rewind(&mut file).map_err(|e| e.to_string())?;
                let mut decoder =
                    image::codecs::tiff::TiffDecoder::new(file).map_err(|e| e.to_string())?;
                let orientation = decoder.orientation().unwrap_or(Orientation::NoTransforms);
                (Box::new(decoder), exif, orientation)
            } else {
                let mut decoder = reader.into_decoder().map_err(|e| e.to_string())?;
                let bytes = decoder.exif_metadata().ok().flatten();
                let orientation = bytes
                    .as_deref()
                    .and_then(Orientation::from_exif_chunk)
                    .unwrap_or(Orientation::NoTransforms);
                let exif = bytes.and_then(|bytes| PhotoExif::read(Cursor::new(bytes)));
                (Box::new(decoder), exif, orientation)
            };
        let (width, height) = decoder.dimensions();
        if width == 0 || height == 0 {
            return Err("照片没有可读取的像素".into());
        }
        let decoded_color = decoder.color_type();
        let bits_per_channel =
            decoded_color.bits_per_pixel() / u16::from(decoded_color.channel_count());
        let icc = decoder.icc_profile().map_err(|e| e.to_string())?;
        let mut limits = image::Limits::default();
        limits
            .reserve(decoder.total_bytes())
            .map_err(|e| e.to_string())?;
        decoder
            .set_limits(image::Limits::default())
            .map_err(|e| e.to_string())?;
        let mut image = DynamicImage::from_decoder(decoder).map_err(|e| e.to_string())?;
        image.apply_orientation(orientation);
        let transparent = match &image {
            DynamicImage::ImageRgba8(image) => image.pixels().any(|p| p[3] != u8::MAX),
            DynamicImage::ImageLumaA8(image) => image.pixels().any(|p| p[1] != u8::MAX),
            DynamicImage::ImageRgba16(image) => image.pixels().any(|p| p[3] != u16::MAX),
            DynamicImage::ImageLumaA16(image) => image.pixels().any(|p| p[1] != u16::MAX),
            DynamicImage::ImageRgba32F(image) => {
                if image.pixels().any(|p| !p[3].is_finite()) {
                    return Err(NON_FINITE_INPUT.into());
                }
                image.pixels().any(|p| p[3] != 1.0)
            }
            _ => false,
        };
        if transparent {
            return Err(TRANSPARENT_INPUT.into());
        }
        let mut linear = image.into_rgb32f();
        let input_color = convert_input(&mut linear, encoding, icc.as_deref())?;
        let mut photo = Self::from_raster(linear, input_color, bits_per_channel as u8);
        photo.exif = exif.unwrap_or_default();
        Ok(photo)
    }

    /// Opens a linear source for a rendered thumbnail. RAW images at this size use
    /// half-resolution pixels, including for any subsequent rotation or crop.
    pub fn open_for_thumbnail_render(
        path: &Path,
        encoding: InputEncoding,
        raw_wb: RawWhiteBalance,
        target_max_side: u32,
    ) -> Result<Self, String> {
        if target_max_side <= 1200 && is_raw_path(path) {
            let (linear, metadata, exif) = raw::decode_raw_half(path, raw_wb)?;
            Ok(Self::from_raw(linear, metadata, exif))
        } else {
            Self::open_with_raw(path, encoding, raw_wb)
        }
    }

    fn from_raw(linear: Rgb32FImage, metadata: RawMetadata, exif: PhotoExif) -> Self {
        let mut photo = Self::from_raster(linear, InputColor::RawAces, 16);
        photo.raw_metadata = Some(metadata);
        photo.exif = exif;
        photo
    }

    fn from_raster(linear: Rgb32FImage, input_color: InputColor, bits_per_channel: u8) -> Self {
        Self {
            linear,
            preview_cache: PreviewCache::default(),
            raw_metadata: None,
            exif: PhotoExif::default(),
            input_color,
            bits_per_channel,
        }
    }

    pub(crate) fn raw_metadata(&self) -> Option<&RawMetadata> {
        self.raw_metadata.as_ref()
    }

    pub fn exif_summary(&self) -> Option<String> {
        self.exif.summary()
    }

    /// Exposure details for a compact caption.
    pub fn exif_capture_summary(&self) -> Option<String> {
        self.exif.capture_summary()
    }

    pub fn width(&self) -> u32 {
        self.linear.width()
    }
    pub fn height(&self) -> u32 {
        self.linear.height()
    }

    pub fn rotated_dimensions(&self, rotation: Rotation) -> (u32, u32) {
        rotation.dimensions(self.width(), self.height())
    }

    pub(crate) fn rotated_full_rect(&self, rotation: Rotation) -> CropRect {
        let (w, h) = self.rotated_dimensions(rotation);
        CropRect::full(w, h)
    }

    fn resolve_crop(
        &self,
        rotation: Rotation,
        crop: Option<CropRect>,
    ) -> Result<Option<CropRect>, String> {
        match crop {
            Some(rect) => {
                let (width, height) = self.rotated_dimensions(rotation);
                rect.validate_for(width, height)
            }
            None => Ok(None),
        }
    }

    /// Measures the current rotated crop in linear sRGB without touching the overview cache.
    pub fn measure_auto_exposure(
        &self,
        rotation: Rotation,
        crop: Option<CropRect>,
        method: MeteringMethod,
    ) -> Result<f64, String> {
        self.measure_auto_exposure_cancellable(rotation, crop, method, &AtomicBool::new(false))
    }

    pub(crate) fn measure_auto_exposure_cancellable(
        &self,
        rotation: Rotation,
        crop: Option<CropRect>,
        method: MeteringMethod,
        cancelled: &AtomicBool,
    ) -> Result<f64, String> {
        const MAX_SIDE: u32 = 256;
        check_cancelled(cancelled).map_err(|()| CANCELLED.to_owned())?;
        let rect = self
            .resolve_crop(rotation, crop)?
            .unwrap_or_else(|| self.rotated_full_rect(rotation));
        let (width, height, samples) = if rect.width.max(rect.height) <= MAX_SIDE {
            let samples = (rect.y..rect.y + rect.height)
                .flat_map(|y| {
                    (rect.x..rect.x + rect.width)
                        .map(move |x| linear_pixel(&self.linear, rotation, x, y).map(f64::from))
                })
                .collect::<Vec<_>>();
            (rect.width, rect.height, samples)
        } else {
            let image = self
                .downsample_uncached(MAX_SIDE, rotation, rect, cancelled)
                .ok_or_else(|| "无法读取测光像素".to_string())?;
            (
                image.width(),
                image.height(),
                image.pixels().map(|pixel| pixel.0.map(f64::from)).collect(),
            )
        };
        check_cancelled(cancelled).map_err(|()| CANCELLED.to_owned())?;
        Ok(measure_auto_exposure_ev(
            &samples,
            width as usize,
            height as usize,
            method,
        ))
    }

    fn downsample_uncached(
        &self,
        max_side: u32,
        rotation: Rotation,
        rect: CropRect,
        cancelled: &AtomicBool,
    ) -> Option<Rgb32FImage> {
        downsample_linear(&self.linear, max_side, rotation, rect, cancelled)
    }

    fn grid(&self, rotation: Rotation, crop: CropRect, engine: Option<&Engine>) -> PhotoGrid<'_> {
        PhotoGrid {
            input: &self.linear,
            rotation,
            crop,
            pixel_um: engine.map_or(1.0, |engine| {
                engine.film_format_mm() * 1000.0 / f64::from(self.width().max(self.height()))
            }),
        }
    }

    fn preview_session<'p, 'e>(
        &'p self,
        rotation: Rotation,
        crop: Option<CropRect>,
        engine: Option<&'e Engine>,
    ) -> Option<Preview<'e, PhotoGrid<'p>>> {
        let rect = self
            .resolve_crop(rotation, crop)
            .ok()?
            .unwrap_or_else(|| self.rotated_full_rect(rotation));
        Preview::bind(engine, self.grid(rotation, rect, engine)).ok()
    }

    pub fn preview(&self, max_side: u32, engine: Option<&Engine>) -> RgbaImage {
        self.preview_cancellable(
            max_side,
            Rotation::None,
            None,
            engine,
            &AtomicBool::new(false),
        )
        .expect("preview without cancellation")
    }

    pub fn preview_cancellable(
        &self,
        max_side: u32,
        rotation: Rotation,
        crop: Option<CropRect>,
        engine: Option<&Engine>,
        cancelled: &AtomicBool,
    ) -> Option<RgbaImage> {
        self.preview_session(rotation, crop, engine)?
            .overview(max_side, Some(&self.preview_cache), cancelled)
            .ok()
    }

    pub(crate) fn render_cell_cancellable(
        &self,
        max_side: u32,
        rotation: Rotation,
        crop: Option<CropRect>,
        engine: &Engine,
        color_space: OutputColorSpace,
        cancelled: &AtomicBool,
    ) -> Option<ImageBuffer<Rgb<u16>, Vec<u16>>> {
        self.preview_session(rotation, crop, Some(engine))?
            .overview_rgb16(max_side, color_space, Some(&self.preview_cache), cancelled)
            .ok()
    }

    pub fn preview_region(
        &self,
        rotation: Rotation,
        crop: Option<CropRect>,
        region: PreviewRegion,
        engine: Option<&Engine>,
        cancelled: &AtomicBool,
    ) -> Option<RgbaImage> {
        self.preview_session(rotation, crop, engine)?
            .region(region, Some(&self.preview_cache), cancelled)
            .ok()
    }

    pub(crate) fn prefers_preview_batch(
        &self,
        rotation: Rotation,
        crop: CropRect,
        stride: u32,
        engine: &Engine,
        tile_side: u32,
    ) -> bool {
        self.preview_session(rotation, Some(crop), Some(engine))
            .is_some_and(|preview| preview.prefers_batch(stride, tile_side))
    }

    pub fn preview_regions_batch(
        &self,
        rotation: Rotation,
        crop: Option<CropRect>,
        regions: &[PreviewRegion],
        engine: Option<&Engine>,
        cancelled: &AtomicBool,
    ) -> Option<Vec<RgbaImage>> {
        check_cancelled(cancelled).ok()?;
        if regions.is_empty() {
            return Some(Vec::new());
        }
        self.preview_session(rotation, crop, engine)?
            .regions(regions, Some(&self.preview_cache), cancelled)
            .ok()
    }

    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn export(
        &self,
        path: &Path,
        engine: &Engine,
        format: ExportFormat,
        color_space: OutputColorSpace,
        rotation: Rotation,
        crop: Option<CropRect>,
        replace_existing: bool,
        progress: &ExportProgress,
    ) -> Result<(), String> {
        self.export_checked(
            path,
            engine,
            format,
            color_space,
            rotation,
            crop,
            replace_existing,
            progress,
            || Ok(()),
        )
        .map_err(String::from)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn export_checked<'a>(
        &self,
        destination: impl Into<ExportDestination<'a>>,
        engine: &Engine,
        format: ExportFormat,
        color_space: OutputColorSpace,
        rotation: Rotation,
        crop: Option<CropRect>,
        replace_existing: bool,
        progress: &ExportProgress,
        before_commit: impl FnOnce() -> Result<(), String>,
    ) -> Result<(), ExportError> {
        let target = destination.into().resolve(format)?;
        let rect = self
            .resolve_crop(rotation, crop)?
            .unwrap_or_else(|| self.rotated_full_rect(rotation));
        validate_dimensions(format, rect.width, rect.height)?;
        persist_export(
            &target,
            replace_existing,
            progress,
            before_commit,
            |writer, directory| {
                self.write_export(
                    writer,
                    directory,
                    engine,
                    format,
                    color_space,
                    rotation,
                    rect,
                    progress,
                )
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn write_export(
        &self,
        writer: impl Write + Seek,
        directory: &Path,
        engine: &Engine,
        format: ExportFormat,
        color_space: OutputColorSpace,
        rotation: Rotation,
        rect: CropRect,
        progress: &ExportProgress,
    ) -> Result<(), String> {
        progress.check_cancelled()?;
        let export = Export::bind(engine, self.grid(rotation, rect, Some(engine)))
            .map_err(photo_render_error)?;
        let resources = ExportResources {
            memory_headroom: None,
            scratch_dir: directory,
        };
        let report = |update| progress.report_render(update);
        let cancelled = progress.cancel_flag();
        CancellableWriter::encode(writer, progress, |writer| match format {
            ExportFormat::Tiff16 => {
                let rgb = export
                    .render(
                        ExportTarget::rgb16(color_space),
                        resources,
                        cancelled,
                        &report,
                    )
                    .map_err(photo_render_error)?;
                writer.write_image(ImageOutput::Tiff16(&rgb, &self.exif), color_space)
            }
            ExportFormat::Tiff32F | ExportFormat::Exr => {
                let rgb = export
                    .render(
                        ExportTarget::linear_rgb32f(color_space),
                        resources,
                        cancelled,
                        &report,
                    )
                    .map_err(photo_render_error)?;
                let output = if format == ExportFormat::Exr {
                    ImageOutput::Exr(&rgb)
                } else {
                    ImageOutput::Tiff32F(&rgb, &self.exif)
                };
                writer.write_image(output, color_space)
            }
            ExportFormat::Jpeg => {
                let rgb = export
                    .render(
                        ExportTarget::rgb8(color_space),
                        resources,
                        cancelled,
                        &report,
                    )
                    .map_err(photo_render_error)?;
                writer.write_image(ImageOutput::Jpeg(&rgb, &self.exif), color_space)
            }
        })
    }
}

struct PhotoGrid<'a> {
    input: &'a Rgb32FImage,
    rotation: Rotation,
    crop: CropRect,
    pixel_um: f64,
}

impl PixelGrid for PhotoGrid<'_> {
    fn info(&self) -> GridInfo {
        GridInfo {
            dims: [self.crop.width, self.crop.height],
            pixel_um: self.pixel_um,
            origin: SpatialOrigin {
                x: self.crop.x,
                y: self.crop.y,
                coord_step: 1,
            },
            view_tag: self.rotation.degrees(),
            resident_input_bytes: self.input.as_raw().capacity() as u64 * size_of::<f32>() as u64,
        }
    }

    #[inline]
    fn sample(&self, x: u32, y: u32) -> [f64; 3] {
        linear_pixel(self.input, self.rotation, self.crop.x + x, self.crop.y + y).map(f64::from)
    }
}

fn photo_render_error(error: RenderError) -> String {
    match error {
        RenderError::Cancelled => CANCELLED.to_owned(),
        RenderError::InvalidInput(message) => message.to_owned(),
        RenderError::MissingEngine => "未设置渲染引擎".into(),
        RenderError::RenderFailed => "渲染失败".into(),
        RenderError::WindowTooLarge => "渲染区域超出内存预算".into(),
        RenderError::OutOfBudget => "渲染可用内存配额不足".into(),
        RenderError::SourceIo(source) => format!("无法读取渲染源：{source}"),
        RenderError::OutputTooLarge => "导出图像尺寸过大".into(),
        RenderError::ScratchIo { directory, source } => format!(
            "无法在「{}」读写扩散临时文件，请检查目录权限和磁盘空间：{source}",
            directory.display()
        ),
    }
}

fn linear_pixel(input: &Rgb32FImage, rotation: Rotation, x: u32, y: u32) -> [f32; 3] {
    input[rotation.source_pixel(x, y, input.width(), input.height())].0
}

fn downsample_linear(
    linear: &Rgb32FImage,
    max_side: u32,
    rotation: Rotation,
    rect: CropRect,
    cancelled: &AtomicBool,
) -> Option<Rgb32FImage> {
    let (width, height) = rect.thumbnail_dimensions(max_side);
    crate::engine::sampling::downsample_linear(
        [width, height],
        [rect.width, rect.height],
        cancelled,
        |x, y| linear_pixel(linear, rotation, rect.x + x, rect.y + y).map(f64::from),
    )
}

#[cfg(test)]
mod tests;
