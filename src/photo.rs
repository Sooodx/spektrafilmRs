use crate::engine::{Engine, GlareField, NegativeKey, SpatialOrigin, encode_srgb};
use image::{
    DynamicImage, ImageBuffer, ImageDecoder, ImageEncoder, ImageFormat, ImageReader, Rgb,
    Rgb32FImage, RgbaImage,
    codecs::{jpeg::JpegEncoder, tiff::TiffEncoder},
};
use moxcms::{ColorProfile, DataColorSpace, Layout, ProfileText, ToneReprCurve, TransformOptions};
use rayon::prelude::*;
use std::{
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering},
    },
};
use tempfile::NamedTempFile;

mod raw;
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
                    Some(name) => format!("{name} · ICC {curve}"),
                    None => format!("RGB ICC · {curve}"),
                }
            }
        }
    }
}

/// A nonempty rectangle in orientation-corrected source pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CropRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl CropRect {
    pub fn full(width: u32, height: u32) -> Self {
        Self {
            x: 0,
            y: 0,
            width,
            height,
        }
    }

    pub fn validate_shape(self) -> Result<(), String> {
        if self.width == 0 || self.height == 0 {
            return Err("裁切区域宽高必须大于 0".into());
        }
        if self.x.checked_add(self.width).is_none() || self.y.checked_add(self.height).is_none() {
            return Err("裁切区域超出原图范围".into());
        }
        Ok(())
    }

    pub fn validate_for(self, image_width: u32, image_height: u32) -> Result<Option<Self>, String> {
        self.validate_shape()?;
        if u64::from(self.x) + u64::from(self.width) > u64::from(image_width)
            || u64::from(self.y) + u64::from(self.height) > u64::from(image_height)
        {
            return Err("裁切区域超出原图范围".into());
        }
        Ok((self != Self::full(image_width, image_height)).then_some(self))
    }

    fn thumbnail_dimensions(self, max_side: u32) -> (u32, u32) {
        let scale = f64::from(max_side) / f64::from(self.width.max(self.height));
        let width = (f64::from(self.width) * scale).round().max(1.) as u32;
        let height = (f64::from(self.height) * scale).round().max(1.) as u32;
        (width, height)
    }
}

struct Thumbnail {
    max_side: u32,
    crop: Option<CropRect>,
    image: Arc<Rgb32FImage>,
}

pub struct Photo {
    linear: Rgb32FImage,
    thumbnail: Mutex<Option<Thumbnail>>,
    preview_negatives: Mutex<PreviewNegativeCache>,
    raw_metadata: Option<RawMetadata>,
    pub input_color: InputColor,
    pub bits_per_channel: u8,
}

// Above the overview size, the per-pixel path avoids allocating a density buffer.
const MAX_CACHED_PREVIEW_PIXELS: u64 = 800 * 800;

#[derive(Clone, Copy, PartialEq, Eq)]
struct PreviewNegativeKey {
    max_side: u32,
    crop: Option<CropRect>,
    negative: NegativeKey,
}

struct PreviewNegative {
    key: PreviewNegativeKey,
    densities: Arc<Vec<[f64; 3]>>,
}

#[derive(Default)]
struct PreviewNegativeCache {
    requested: Option<PreviewNegativeKey>,
    ready: Option<PreviewNegative>,
}

impl PreviewNegativeCache {
    fn lookup(&mut self, key: PreviewNegativeKey) -> Option<Arc<Vec<[f64; 3]>>> {
        self.requested = Some(key);
        self.ready
            .as_ref()
            .filter(|entry| entry.key == key)
            .map(|entry| entry.densities.clone())
    }

    fn publish(
        &mut self,
        key: PreviewNegativeKey,
        densities: &Arc<Vec<[f64; 3]>>,
        cancelled: &AtomicBool,
    ) {
        // An older miss can finish after a newer request. Its buffer is still
        // valid for its own render, but should not displace the newer key.
        if self.requested == Some(key) && !cancelled.load(Ordering::Relaxed) {
            self.ready = Some(PreviewNegative {
                key,
                densities: densities.clone(),
            });
        }
    }
}

/// A rectangle in a sample grid aligned to the active crop. A stride of one reads exact
/// source pixels. Coordinates beyond the grid repeat its outermost sample.
#[derive(Clone, Copy)]
pub struct PreviewRegion {
    pub x: i64,
    pub y: i64,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
}

#[derive(Clone, Copy)]
struct SampleGrid {
    crop: CropRect,
    stride: u32,
}

impl SampleGrid {
    fn dimensions(self) -> (u32, u32) {
        (
            self.crop.width.div_ceil(self.stride),
            self.crop.height.div_ceil(self.stride),
        )
    }

    fn sample(self, input: &Rgb32FImage, x: u32, y: u32) -> [f64; 3] {
        let left = self.crop.x + x * self.stride;
        let top = self.crop.y + y * self.stride;
        if self.stride == 1 {
            return input[(left, top)].0.map(f64::from);
        }
        let right = left
            .saturating_add(self.stride)
            .min(self.crop.x + self.crop.width);
        let bottom = top
            .saturating_add(self.stride)
            .min(self.crop.y + self.crop.height);
        average_linear(input, left, top, right, bottom)
    }

    fn origin(self, x: u32, y: u32) -> SpatialOrigin {
        SpatialOrigin {
            x: self.crop.x + x * self.stride,
            y: self.crop.y + y * self.stride,
            coord_step: self.stride,
        }
    }

    fn print_glare(self, engine: &Engine, interior: CropRect) -> Option<GlareField> {
        let (width, height) = self.dimensions();
        engine.print_glare_field(
            self.origin(0, 0),
            [width, height],
            interior.x..interior.x + interior.width,
            interior.y..interior.y + interior.height,
        )
    }
}

struct SpatialTile {
    rect: CropRect,
    densities: Vec<[f64; 3]>,
    glare: Option<GlareField>,
}

impl SpatialTile {
    fn render(&self, engine: &Engine, x: u32, y: u32) -> [f64; 3] {
        let index =
            (y - self.rect.y) as usize * self.rect.width as usize + (x - self.rect.x) as usize;
        engine.print_negative_with_glare(
            self.densities[index],
            self.glare.as_ref().map(|field| field.amount(x, y)),
        )
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ExportFormat {
    Tiff,
    Jpeg,
}

impl ExportFormat {
    pub fn extension(self) -> &'static str {
        match self {
            Self::Tiff => "tiff",
            Self::Jpeg => "jpg",
        }
    }

    pub fn accepts(self, path: &Path) -> bool {
        matches!(
            (self, ImageFormat::from_path(path).ok()),
            (Self::Tiff, Some(ImageFormat::Tiff)) | (Self::Jpeg, Some(ImageFormat::Jpeg))
        )
    }

    pub fn extension_error(self) -> &'static str {
        match self {
            Self::Tiff => "TIFF 导出需要 .tif 或 .tiff 扩展名",
            Self::Jpeg => "JPEG 导出需要 .jpg 或 .jpeg 扩展名",
        }
    }
}

const EXPORT_WRITING: u8 = 0;
const EXPORT_CANCELLED: u8 = 1;
const EXPORT_COMMITTING: u8 = 2;
const CANCELLED: &str = "已取消导出";

#[derive(Default)]
pub struct ExportProgress {
    phase: AtomicU8,
    rows: AtomicU32,
}

impl ExportProgress {
    pub fn rows(&self) -> u32 {
        self.rows.load(Ordering::Relaxed)
    }

    pub fn can_cancel(&self) -> bool {
        self.phase.load(Ordering::Relaxed) == EXPORT_WRITING
    }

    pub fn is_cancelled(&self) -> bool {
        self.phase.load(Ordering::Relaxed) == EXPORT_CANCELLED
    }

    pub fn cancel(&self) {
        let _ = self.phase.compare_exchange(
            EXPORT_WRITING,
            EXPORT_CANCELLED,
            Ordering::Relaxed,
            Ordering::Relaxed,
        );
    }

    fn check_cancelled(&self) -> Result<(), String> {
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

fn decode_srgb(v: f32) -> f32 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

fn convert_input(
    rgb: &mut Rgb32FImage,
    encoding: InputEncoding,
    icc: Option<&[u8]>,
) -> Result<InputColor, String> {
    let color = if let Some(bytes) = icc {
        let profile =
            ColorProfile::new_from_slice(bytes).map_err(|e| format!("无效的 ICC 配置 · {e}"))?;
        if profile.color_space != DataColorSpace::Rgb {
            return Err("目前仅支持 RGB ICC 配置".into());
        }
        let mut target = ColorProfile::new_srgb();
        // An empty curve is ICC's identity and preserves extended-range RGB.
        let linear = Some(ToneReprCurve::Lut(vec![]));
        target.red_trc = linear.clone();
        target.green_trc = linear.clone();
        target.blue_trc = linear;
        target.cicp = None;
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
        let name = match profile.description {
            Some(ProfileText::PlainString(text)) => Some(text),
            Some(ProfileText::Description(text)) => Some(text.ascii_string),
            Some(ProfileText::Localizable(text)) => text.into_iter().next().map(|text| text.value),
            None => None,
        }
        .map(|text| text.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|text| !text.is_empty());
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
        return Err("照片包含非有限的颜色值".into());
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
            let (linear, metadata) = raw::decode(path, white_balance)?;
            return Ok(Self {
                linear,
                thumbnail: Mutex::new(None),
                preview_negatives: Mutex::default(),
                raw_metadata: Some(metadata),
                input_color: InputColor::RawAces,
                bits_per_channel: 16,
            });
        }
        let reader = ImageReader::open(path)
            .map_err(|e| e.to_string())?
            .with_guessed_format()
            .map_err(|e| e.to_string())?;
        // Read TIFF metadata before image 0.25 narrows the decoder's allocation
        // limit to the pixel buffer size. A small TIFF can have a larger ICC tag.
        let mut decoder: Box<dyn ImageDecoder> = if reader.format() == Some(ImageFormat::Tiff) {
            Box::new(
                image::codecs::tiff::TiffDecoder::new(reader.into_inner())
                    .map_err(|e| e.to_string())?,
            )
        } else {
            Box::new(reader.into_decoder().map_err(|e| e.to_string())?)
        };
        let (width, height) = decoder.dimensions();
        if width == 0 || height == 0 {
            return Err("照片没有可读取的像素".into());
        }
        let decoded_color = decoder.color_type();
        let bits_per_channel =
            decoded_color.bits_per_pixel() / u16::from(decoded_color.channel_count());
        let icc = decoder.icc_profile().map_err(|e| e.to_string())?;
        let orientation = decoder.orientation().map_err(|e| e.to_string())?;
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
            DynamicImage::ImageRgba32F(image) => image.pixels().any(|p| p[3] != 1.0),
            _ => false,
        };
        if transparent {
            return Err("照片包含透明像素，请先合成到背景".into());
        }
        let mut linear = image.into_rgb32f();
        let input_color = convert_input(&mut linear, encoding, icc.as_deref())?;
        Ok(Self {
            linear,
            thumbnail: Mutex::new(None),
            preview_negatives: Mutex::default(),
            raw_metadata: None,
            input_color,
            bits_per_channel: bits_per_channel as u8,
        })
    }

    pub(crate) fn raw_metadata(&self) -> Option<&RawMetadata> {
        self.raw_metadata.as_ref()
    }

    pub fn width(&self) -> u32 {
        self.linear.width()
    }
    pub fn height(&self) -> u32 {
        self.linear.height()
    }

    pub(crate) fn full_rect(&self) -> CropRect {
        CropRect::full(self.width(), self.height())
    }

    fn resolve_crop(&self, crop: Option<CropRect>) -> Result<Option<CropRect>, String> {
        match crop {
            Some(rect) => rect.validate_for(self.width(), self.height()),
            None => Ok(None),
        }
    }

    fn downsample(
        &self,
        max_side: u32,
        crop: Option<CropRect>,
        rect: CropRect,
    ) -> Arc<Rgb32FImage> {
        if let Some(thumbnail) = &*self.thumbnail.lock().unwrap()
            && thumbnail.max_side == max_side
            && thumbnail.crop == crop
        {
            return thumbnail.image.clone();
        }
        let (width, height) = rect.thumbnail_dimensions(max_side);
        let boundary =
            |i, size, target| (u64::from(i) * u64::from(size) / u64::from(target)) as u32;
        let pixels = Rgb32FImage::from_par_fn(width, height, |x, y| {
            let left = rect.x + boundary(x, rect.width, width);
            let right = rect.x + boundary(x + 1, rect.width, width);
            let top = rect.y + boundary(y, rect.height, height);
            let bottom = rect.y + boundary(y + 1, rect.height, height);
            Rgb(average_linear(&self.linear, left, top, right, bottom).map(|value| value as f32))
        });
        let image = Arc::new(pixels);
        *self.thumbnail.lock().unwrap() = Some(Thumbnail {
            max_side,
            crop,
            image: image.clone(),
        });
        image
    }

    fn full_pixel_size_um(&self, engine: &Engine) -> f64 {
        engine.film_format_mm() * 1000.0 / f64::from(self.width().max(self.height()))
    }

    fn spatial_preview_densities(
        &self,
        max_side: u32,
        crop: Option<CropRect>,
        rect: CropRect,
        engine: &Engine,
        cancelled: &AtomicBool,
    ) -> Option<Vec<[f64; 3]>> {
        let longest_side = rect.width.max(rect.height);
        let (width, height, linear) = if longest_side <= max_side {
            let grid = SampleGrid {
                crop: rect,
                stride: 1,
            };
            (
                rect.width,
                rect.height,
                self.sample_grid(grid, CropRect::full(rect.width, rect.height)),
            )
        } else {
            let image = self.downsample(max_side, crop, rect);
            (
                image.width(),
                image.height(),
                image.pixels().map(|pixel| pixel.0.map(f64::from)).collect(),
            )
        };
        if cancelled.load(Ordering::Relaxed) {
            return None;
        }
        let pixel_um = self.full_pixel_size_um(engine)
            * (f64::from(longest_side) / f64::from(width.max(height)));
        let origin = SpatialOrigin {
            x: rect.x,
            y: rect.y,
            coord_step: 1,
        };
        let densities = if origin == SpatialOrigin::default() {
            engine.develop_negative_buffer(&linear, width as usize, height as usize, pixel_um)
        } else {
            engine.develop_negative_buffer_at(
                &linear,
                width as usize,
                height as usize,
                pixel_um,
                origin,
            )
        };
        (!cancelled.load(Ordering::Relaxed)).then_some(densities)
    }

    fn preview_densities(
        &self,
        max_side: u32,
        crop: Option<CropRect>,
        rect: CropRect,
        engine: &Engine,
        cancelled: &AtomicBool,
    ) -> Option<Arc<Vec<[f64; 3]>>> {
        // Photo owns immutable linear pixels for a single input interpretation.
        let cache_side = max_side.min(rect.width.max(rect.height));
        let key = PreviewNegativeKey {
            max_side: cache_side,
            crop,
            negative: engine.negative_key(),
        };
        let cached = {
            let mut cache = self.preview_negatives.lock().unwrap();
            if cancelled.load(Ordering::Relaxed) {
                return None;
            }
            cache.lookup(key)
        };
        if let Some(cached) = cached {
            return Some(cached);
        }

        let densities = if engine.has_active_film_spatial_effects() {
            self.spatial_preview_densities(max_side, crop, rect, engine, cancelled)?
        } else {
            let thumbnail = self.downsample(max_side, crop, rect);
            if cancelled.load(Ordering::Relaxed) {
                return None;
            }
            let mut densities = vec![[0.0; 3]; thumbnail.as_raw().len() / 3];
            const CHUNK_PIXELS: usize = 256;
            densities
                .par_chunks_mut(CHUNK_PIXELS)
                .zip(thumbnail.as_raw().par_chunks(3 * CHUNK_PIXELS))
                .try_for_each(|(output, input)| {
                    if cancelled.load(Ordering::Relaxed) {
                        return Err(());
                    }
                    for (density, rgb) in output.iter_mut().zip(input.chunks_exact(3)) {
                        *density = engine.develop_negative([rgb[0], rgb[1], rgb[2]].map(f64::from));
                    }
                    Ok(())
                })
                .ok()?;
            densities
        };
        let densities = Arc::new(densities);
        // A completed negative can be reused even if a later print is cancelled.
        self.preview_negatives
            .lock()
            .unwrap()
            .publish(key, &densities, cancelled);
        Some(densities)
    }

    pub fn preview(&self, max_side: u32, engine: Option<&Engine>) -> RgbaImage {
        self.preview_cancellable(max_side, None, engine, &AtomicBool::new(false))
            .expect("preview without cancellation")
    }

    pub fn preview_cancellable(
        &self,
        max_side: u32,
        crop: Option<CropRect>,
        engine: Option<&Engine>,
        cancelled: &AtomicBool,
    ) -> Option<RgbaImage> {
        if cancelled.load(Ordering::Relaxed) {
            return None;
        }
        let crop = self.resolve_crop(crop).ok()?;
        let rect = crop.unwrap_or_else(|| self.full_rect());
        let max_side = max_side.max(1);
        let spatial = engine.is_some_and(Engine::has_spatial_effects);
        let longest_side = rect.width.max(rect.height);
        if !spatial && longest_side <= max_side {
            return render_linear_display(rect.width, rect.height, engine, cancelled, |x, y| {
                self.linear[(rect.x + x, rect.y + y)].0.map(f64::from)
            });
        }

        let (width, height) = rect.thumbnail_dimensions(max_side.min(longest_side));
        if let Some(engine) = engine {
            if u64::from(width) * u64::from(height) <= MAX_CACHED_PREVIEW_PIXELS {
                let densities = self.preview_densities(max_side, crop, rect, engine, cancelled)?;
                return render_preview_densities(
                    engine, rect, width, height, &densities, cancelled,
                );
            }
            if spatial {
                let densities =
                    self.spatial_preview_densities(max_side, crop, rect, engine, cancelled)?;
                return render_preview_densities(
                    engine, rect, width, height, &densities, cancelled,
                );
            }
        }
        let thumbnail = self.downsample(max_side, crop, rect);
        render_linear_display(width, height, engine, cancelled, |x, y| {
            thumbnail[(x, y)].0.map(f64::from)
        })
    }

    pub fn preview_region(
        &self,
        crop: Option<CropRect>,
        region: PreviewRegion,
        engine: Option<&Engine>,
        cancelled: &AtomicBool,
    ) -> Option<RgbaImage> {
        let rect = self
            .resolve_crop(crop)
            .ok()?
            .unwrap_or_else(|| self.full_rect());
        if region.stride == 0 || cancelled.load(Ordering::Relaxed) {
            return None;
        }
        if region.width == 0 || region.height == 0 {
            return Some(RgbaImage::new(region.width, region.height));
        }
        let grid = SampleGrid {
            crop: rect,
            stride: region.stride,
        };
        let (width, height) = grid.dimensions();
        let sample_coordinate = |origin: i64, offset, size| {
            origin
                .saturating_add(i64::from(offset))
                .clamp(0, i64::from(size) - 1) as u32
        };
        let sample_x = |x| sample_coordinate(region.x, x, width);
        let sample_y = |y| sample_coordinate(region.y, y, height);
        if let Some(engine) = engine.filter(|engine| engine.has_spatial_effects()) {
            let pixel_um = self.full_pixel_size_um(engine) * f64::from(region.stride);
            let x = sample_x(0);
            let y = sample_y(0);
            let interior = CropRect {
                x,
                y,
                width: sample_x(region.width - 1) - x + 1,
                height: sample_y(region.height - 1) - y + 1,
            };
            let pad = engine.spatial_padding_px(pixel_um);
            let tile = self.develop_spatial_tile(grid, interior, pad, pixel_um, engine);
            return render_display(region.width, region.height, cancelled, |x, y| {
                tile.render(engine, sample_x(x), sample_y(y))
            });
        }
        render_linear_display(region.width, region.height, engine, cancelled, |x, y| {
            grid.sample(&self.linear, sample_x(x), sample_y(y))
        })
    }

    fn sample_grid(&self, grid: SampleGrid, rect: CropRect) -> Vec<[f64; 3]> {
        let mut samples = Vec::with_capacity(rect.width as usize * rect.height as usize);
        for y in rect.y..rect.y + rect.height {
            samples.extend((rect.x..rect.x + rect.width).map(|x| grid.sample(&self.linear, x, y)));
        }
        samples
    }

    fn develop_spatial_tile(
        &self,
        grid: SampleGrid,
        interior: CropRect,
        pad: u32,
        pixel_um: f64,
        engine: &Engine,
    ) -> SpatialTile {
        let (width, height) = grid.dimensions();
        let x = interior.x.saturating_sub(pad);
        let y = interior.y.saturating_sub(pad);
        let right = (interior.x + interior.width).saturating_add(pad).min(width);
        let bottom = (interior.y + interior.height)
            .saturating_add(pad)
            .min(height);
        let rect = CropRect {
            x,
            y,
            width: right - x,
            height: bottom - y,
        };
        let densities = self.sample_grid(grid, rect);
        let densities = engine.develop_negative_tile(
            densities,
            [rect.x, rect.y, rect.width, rect.height],
            [interior.x, interior.y, interior.width, interior.height],
            pixel_um,
            grid.origin(0, 0),
        );
        SpatialTile {
            rect: interior,
            densities,
            glare: grid.print_glare(engine, interior),
        }
    }

    pub fn export(
        &self,
        path: &Path,
        engine: &Engine,
        format: ExportFormat,
        crop: Option<CropRect>,
        replace_existing: bool,
        progress: &ExportProgress,
    ) -> Result<(), String> {
        if !format.accepts(path) {
            return Err(format.extension_error().into());
        }
        let rect = self.resolve_crop(crop)?.unwrap_or_else(|| self.full_rect());
        if format == ExportFormat::Jpeg && rect.width.max(rect.height) > u32::from(u16::MAX) {
            return Err("JPEG 的宽和高不能超过 65535 像素".into());
        }
        progress.check_cancelled()?;
        let directory = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let mut output = NamedTempFile::new_in(directory).map_err(|e| e.to_string())?;
        let profile = ColorProfile::new_srgb()
            .encode()
            .map_err(|e| e.to_string())?;
        match format {
            ExportFormat::Tiff => {
                let rgb =
                    self.render_export(rect, engine, progress, |v| (65535. * v).round() as u16)?;
                let mut encoder = TiffEncoder::new(output.as_file_mut());
                encoder
                    .set_icc_profile(profile)
                    .map_err(|e| e.to_string())?;
                DynamicImage::ImageRgb16(rgb)
                    .write_with_encoder(encoder)
                    .map_err(|e| e.to_string())?;
            }
            ExportFormat::Jpeg => {
                let rgb =
                    self.render_export(rect, engine, progress, |v| (255. * v).round() as u8)?;
                let mut encoder = JpegEncoder::new_with_quality(output.as_file_mut(), 95);
                encoder
                    .set_icc_profile(profile)
                    .map_err(|e| e.to_string())?;
                encoder.encode_image(&rgb).map_err(|e| e.to_string())?;
            }
        }
        progress.begin_commit()?;
        if replace_existing {
            output.persist(path)
        } else {
            output.persist_noclobber(path)
        }
        .map_err(|e| e.to_string())?;
        Ok(())
    }

    fn render_export<T: image::Primitive + Send>(
        &self,
        rect: CropRect,
        engine: &Engine,
        progress: &ExportProgress,
        quantize: impl Fn(f64) -> T + Sync,
    ) -> Result<ImageBuffer<Rgb<T>, Vec<T>>, String>
    where
        Rgb<T>: image::Pixel<Subpixel = T>,
    {
        let mut output = ImageBuffer::new(rect.width, rect.height);
        let row_samples = rect.width as usize * 3;
        let stride = self.width() as usize * 3;
        let start = rect.y as usize * stride + rect.x as usize * 3;
        let source = self.linear.as_raw();
        let output_samples: &mut [T] = output.as_mut();
        if engine.has_spatial_effects() {
            self.render_spatial_export(rect, engine, progress, &quantize, output_samples)?;
            return Ok(output);
        }
        output_samples
            .par_chunks_exact_mut(row_samples)
            .enumerate()
            .try_for_each(|(y, output)| {
                progress.check_cancelled()?;
                let offset = start + y * stride;
                let input = &source[offset..offset + row_samples];
                for (dst, src) in output.chunks_exact_mut(3).zip(input.chunks_exact(3)) {
                    let rgb = [src[0], src[1], src[2]].map(f64::from);
                    let samples = engine.pixel(rgb).map(|v| quantize(v.clamp(0., 1.)));
                    dst.copy_from_slice(&samples);
                }
                progress.rows.fetch_add(1, Ordering::Relaxed);
                Ok::<_, String>(())
            })?;
        progress.check_cancelled()?;
        Ok(output)
    }

    fn render_spatial_export<T: Copy + Send>(
        &self,
        crop: CropRect,
        engine: &Engine,
        progress: &ExportProgress,
        quantize: &(impl Fn(f64) -> T + Sync),
        output: &mut [T],
    ) -> Result<(), String> {
        const TILE_SIDE: u32 = 512;
        const SCRATCH_BUDGET_BYTES: u64 = 128 * 1024 * 1024;

        let grid = SampleGrid { crop, stride: 1 };
        let pixel_um = self.full_pixel_size_um(engine);
        let pad = engine.spatial_padding_px(pixel_um);
        let tile_side = |size: u32| {
            if pad >= size.saturating_sub(TILE_SIDE) {
                // When padding reaches almost across an axis, render that axis
                // in one pass to avoid nearly identical padded buffers.
                size
            } else {
                TILE_SIDE
            }
        };
        let tile_width = tile_side(crop.width);
        let tile_height = tile_side(crop.height);
        let row_samples = crop.width as usize * 3;
        let tile_row_samples = tile_width as usize * 3;

        // Split output rows into disjoint tile slices so each Rayon task can
        // write directly into the encoder's image buffer.
        let mut tiles = Vec::new();
        let mut tiles_left_in_band = Vec::new();
        for (band, rows) in output
            .chunks_mut(row_samples * tile_height as usize)
            .enumerate()
        {
            let y = band as u32 * tile_height;
            let height = tile_height.min(crop.height - y);
            let first_tile = tiles.len();
            for x in (0..crop.width).step_by(tile_width as usize) {
                let interior = CropRect {
                    x,
                    y,
                    width: tile_width.min(crop.width - x),
                    height,
                };
                tiles.push((interior, Vec::with_capacity(height as usize)));
            }
            tiles_left_in_band.push(AtomicU32::new((tiles.len() - first_tile) as u32));
            for row in rows.chunks_exact_mut(row_samples) {
                for ((_, tile_rows), fragment) in tiles[first_tile..]
                    .iter_mut()
                    .zip(row.chunks_mut(tile_row_samples))
                {
                    tile_rows.push(fragment);
                }
            }
        }

        // Developed pixels, DIR silver densities, and filter scratch. Limit
        // concurrent tiles according to their padded footprint.
        let padded_side = |tile: u32, size| tile.saturating_add(pad.saturating_mul(2)).min(size);
        let padded_pixels = u64::from(padded_side(tile_width, crop.width))
            * u64::from(padded_side(tile_height, crop.height));
        let tile_bytes = padded_pixels.saturating_mul(engine.spatial_tile_bytes_per_pixel());
        let workers = (SCRATCH_BUDGET_BYTES / tile_bytes).max(1) as usize;
        for batch in tiles.chunks_mut(workers) {
            batch.par_iter_mut().try_for_each(|(interior, rows)| {
                progress.check_cancelled()?;
                let tile = self.develop_spatial_tile(grid, *interior, pad, pixel_um, engine);
                for (y, row) in (interior.y..interior.y + interior.height).zip(rows) {
                    progress.check_cancelled()?;
                    for (x, dst) in
                        (interior.x..interior.x + interior.width).zip(row.chunks_exact_mut(3))
                    {
                        let samples = tile.render(engine, x, y);
                        dst.copy_from_slice(&samples.map(|value| quantize(value.clamp(0., 1.))));
                    }
                }
                let band = interior.y as usize / tile_height as usize;
                if tiles_left_in_band[band].fetch_sub(1, Ordering::Relaxed) == 1 {
                    progress.rows.fetch_add(interior.height, Ordering::Relaxed);
                }
                Ok::<_, String>(())
            })?;
        }
        progress.check_cancelled()
    }
}

fn render_preview_densities(
    engine: &Engine,
    crop: CropRect,
    width: u32,
    height: u32,
    densities: &[[f64; 3]],
    cancelled: &AtomicBool,
) -> Option<RgbaImage> {
    if cancelled.load(Ordering::Relaxed) {
        return None;
    }
    let glare = engine.print_glare_field(
        SpatialOrigin {
            x: crop.x,
            y: crop.y,
            coord_step: 1,
        },
        [width, height],
        0..width,
        0..height,
    );
    render_display(width, height, cancelled, |x, y| {
        engine.print_negative_with_glare(
            densities[y as usize * width as usize + x as usize],
            glare.as_ref().map(|field| field.amount(x, y)),
        )
    })
}

fn average_linear(input: &Rgb32FImage, left: u32, top: u32, right: u32, bottom: u32) -> [f64; 3] {
    let mut sum = [0.0; 3];
    for y in top..bottom {
        for x in left..right {
            let [r, g, b] = input[(x, y)].0;
            sum[0] += f64::from(r);
            sum[1] += f64::from(g);
            sum[2] += f64::from(b);
        }
    }
    let count = f64::from(right - left) * f64::from(bottom - top);
    sum.map(|value| value / count)
}

fn render_linear_display(
    width: u32,
    height: u32,
    engine: Option<&Engine>,
    cancelled: &AtomicBool,
    sample: impl Fn(u32, u32) -> [f64; 3] + Sync,
) -> Option<RgbaImage> {
    render_display(width, height, cancelled, |x, y| {
        let rgb = sample(x, y);
        match engine {
            Some(engine) => engine.pixel(rgb),
            None => rgb.map(encode_srgb),
        }
    })
}

fn render_display(
    width: u32,
    height: u32,
    cancelled: &AtomicBool,
    encoded_pixel: impl Fn(u32, u32) -> [f64; 3] + Sync,
) -> Option<RgbaImage> {
    let check = || (!cancelled.load(Ordering::Relaxed)).then_some(()).ok_or(());
    check().ok()?;
    let mut output = RgbaImage::new(width, height);
    let samples: &mut [u8] = output.as_mut();
    samples
        .par_chunks_exact_mut(width as usize * 4)
        .enumerate()
        .try_for_each(|(y, row)| -> Result<(), ()> {
            check()?;
            for (x, pixel) in row.chunks_exact_mut(4).enumerate() {
                let encoded = encoded_pixel(x as u32, y as u32);
                let [r, g, b] = encoded.map(|value| (255. * value.clamp(0., 1.)).round() as u8);
                pixel.copy_from_slice(&[r, g, b, 255]);
            }
            Ok(())
        })
        .ok()?;
    check().ok()?;
    Some(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{OutputPath, Settings, SpatialSettings};
    use image::{ExtendedColorType, codecs::png::PngEncoder};

    fn preview_photo() -> Photo {
        Photo {
            linear: Rgb32FImage::from_fn(43, 31, |x, y| {
                Rgb([
                    x as f32 / 27.0,
                    y as f32 / 24.0 - 0.15,
                    ((x + y) % 7) as f32 / 7.0,
                ])
            }),
            thumbnail: Mutex::new(None),
            preview_negatives: Mutex::default(),
            raw_metadata: None,
            input_color: InputColor::Assumed(InputEncoding::LinearSrgb),
            bits_per_channel: 16,
        }
    }

    fn check_preview(photo: &Photo, max_side: u32, engine: &Engine) -> RgbaImage {
        let rendered = photo.preview(max_side, Some(engine));
        let (width, height) = photo.full_rect().thumbnail_dimensions(max_side);
        let input = photo.downsample(max_side, None, photo.full_rect());
        let cancel = AtomicBool::new(false);
        let expected = render_linear_display(width, height, Some(engine), &cancel, |x, y| {
            input[(x, y)].0.map(f64::from)
        })
        .unwrap();
        assert_eq!(rendered, expected);
        rendered
    }

    fn cached_negatives(photo: &Photo) -> Arc<Vec<[f64; 3]>> {
        photo
            .preview_negatives
            .lock()
            .unwrap()
            .ready
            .as_ref()
            .unwrap()
            .densities
            .clone()
    }

    #[test]
    fn whole_preview_reuses_exact_densities_for_each_print_adjustment() {
        let photo = preview_photo();
        let base = Settings {
            camera_ev: 0.875,
            ..Settings::default()
        };
        let engine = Engine::new(base).unwrap();
        let max_side = 23;
        let original = check_preview(&photo, max_side, &engine);
        let densities = cached_negatives(&photo);
        let input = photo.downsample(max_side, None, photo.full_rect());
        assert_eq!(densities.len(), input.pixels().len());
        for (&density, rgb) in densities.iter().zip(input.pixels()) {
            let expected = engine.develop_negative(rgb.0.map(f64::from));
            assert_eq!(density.map(f64::to_bits), expected.map(f64::to_bits));
        }

        for settings in [
            Settings { paper: 1, ..base },
            Settings {
                print_ev: 0.75,
                ..base
            },
            Settings {
                yellow: 11.,
                ..base
            },
            Settings {
                magenta: -13.,
                ..base
            },
            Settings {
                print_exposure_compensation: false,
                ..base
            },
        ] {
            let edited = Engine::new(settings).unwrap();
            assert_ne!(check_preview(&photo, max_side, &edited), original);
            assert!(Arc::ptr_eq(&densities, &cached_negatives(&photo)));
        }
    }

    #[test]
    fn whole_preview_reuses_film_density_across_output_paths() {
        let photo = preview_photo();
        let print_settings = Settings {
            film: 4,
            paper: 2,
            camera_ev: 0.875,
            print_ev: -0.5,
            yellow: 8.0,
            magenta: -12.0,
            ..Settings::default()
        };
        let print = Engine::new(print_settings).unwrap();
        let scan = Engine::new(Settings {
            output_path: OutputPath::DirectScan,
            ..print_settings
        })
        .unwrap();
        let max_side = 23;
        let printed = check_preview(&photo, max_side, &print);
        let densities = cached_negatives(&photo);

        assert_ne!(check_preview(&photo, max_side, &scan), printed);
        assert!(Arc::ptr_eq(&densities, &cached_negatives(&photo)));
        assert_eq!(check_preview(&photo, max_side, &print), printed);
        assert!(Arc::ptr_eq(&densities, &cached_negatives(&photo)));
    }

    #[test]
    fn whole_preview_rebuilds_for_film_camera_exposure_and_size() {
        let photo = preview_photo();
        let mut settings = Settings::default();
        let mut previous = None;
        for (max_side, film, camera_ev) in [(23, 0, 0.), (23, 1, 0.), (23, 1, 1.), (17, 1, 1.)] {
            settings.film = film;
            settings.camera_ev = camera_ev;
            let rendered = check_preview(&photo, max_side, &Engine::new(settings).unwrap());
            let densities = cached_negatives(&photo);
            assert_eq!(densities.len(), rendered.pixels().len());
            if let Some(old) = previous.replace(densities.clone()) {
                assert!(!Arc::ptr_eq(&densities, &old));
            }
        }
    }

    #[test]
    fn whole_preview_cache_is_local_to_each_decoded_input() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("input.png");
        let other_path = dir.path().join("other.png");
        image::RgbImage::from_pixel(9, 5, Rgb([128, 217, 31]))
            .save(&path)
            .unwrap();
        image::RgbImage::from_pixel(9, 5, Rgb([31, 166, 194]))
            .save(&other_path)
            .unwrap();
        let engine = Engine::new(Settings::default()).unwrap();
        let srgb = Photo::open(&path, InputEncoding::Srgb).unwrap();
        let srgb_preview = check_preview(&srgb, 6, &engine);
        for photo in [
            Photo::open(&path, InputEncoding::LinearSrgb).unwrap(),
            Photo::open(&other_path, InputEncoding::Srgb).unwrap(),
        ] {
            assert!(photo.preview_negatives.lock().unwrap().ready.is_none());
            assert_ne!(check_preview(&photo, 6, &engine), srgb_preview);
        }
    }

    #[test]
    fn whole_preview_rejects_stale_or_cancelled_cache_writes_and_retries_same_key() {
        let photo = preview_photo();
        let original = Engine::new(Settings::default()).unwrap();
        let edited = Engine::new(Settings {
            camera_ev: 1.0,
            ..Settings::default()
        })
        .unwrap();
        let max_side = 23;
        let ready = check_preview(&photo, max_side, &original);
        let original_densities = cached_negatives(&photo);
        let original_key = PreviewNegativeKey {
            max_side,
            crop: None,
            negative: original.negative_key(),
        };
        let edited_key = PreviewNegativeKey {
            max_side,
            crop: None,
            negative: edited.negative_key(),
        };
        let cancelled = AtomicBool::new(false);
        {
            let mut cache = photo.preview_negatives.lock().unwrap();
            assert!(cache.lookup(edited_key).is_none());
            assert!(cache.lookup(original_key).is_some());
            cache.publish(edited_key, &original_densities, &cancelled);
            assert!(cache.lookup(edited_key).is_none());
            cancelled.store(true, Ordering::Relaxed);
            cache.publish(edited_key, &original_densities, &cancelled);
            assert!(cache.lookup(edited_key).is_none());
        }
        for engine in [&original, &edited] {
            assert!(
                photo
                    .preview_cancellable(max_side, None, Some(engine), &cancelled)
                    .is_none()
            );
        }
        assert!(Arc::ptr_eq(&cached_negatives(&photo), &original_densities));
        assert_eq!(check_preview(&photo, max_side, &original), ready);
        assert_ne!(check_preview(&photo, max_side, &edited), ready);
        assert!(!Arc::ptr_eq(&cached_negatives(&photo), &original_densities));
    }

    #[test]
    fn native_region_matches_full_render_including_source_edges() {
        let photo = Photo {
            linear: Rgb32FImage::from_fn(19, 13, |x, y| {
                Rgb([x as f32 / 19.0, y as f32 / 13.0, ((x + y) % 7) as f32 / 7.0])
            }),
            thumbnail: Mutex::new(None),
            preview_negatives: Mutex::default(),
            raw_metadata: None,
            input_color: InputColor::Assumed(InputEncoding::LinearSrgb),
            bits_per_channel: 16,
        };
        let engine = Engine::new(Settings {
            print_ev: 0.75,
            ..Settings::default()
        })
        .unwrap();
        let rendered = photo
            .render_export(
                photo.full_rect(),
                &engine,
                &ExportProgress::default(),
                |v| (v * 255.0).round() as u8,
            )
            .unwrap();
        let original = photo.preview(19, None);
        let whole_print = photo.preview(19, Some(&engine));
        assert!(photo.preview_negatives.lock().unwrap().ready.is_none());
        let cancelled = AtomicBool::new(false);
        for (x, y) in [(-1, -1), (7, 4), (13, 8)] {
            let region = PreviewRegion {
                x,
                y,
                width: 8,
                height: 7,
                stride: 1,
            };
            let source_tile = photo
                .preview_region(None, region, None, &cancelled)
                .unwrap();
            let print_tile = photo
                .preview_region(None, region, Some(&engine), &cancelled)
                .unwrap();
            for (dx, dy, pixel) in source_tile.enumerate_pixels() {
                let sx = (x + i64::from(dx)).clamp(0, 18) as u32;
                let sy = (y + i64::from(dy)).clamp(0, 12) as u32;
                assert_eq!(*pixel, original[(sx, sy)]);
                assert_eq!(print_tile[(dx, dy)], whole_print[(sx, sy)]);
                assert_eq!(&print_tile[(dx, dy)].0[..3], &rendered[(sx, sy)].0);
            }
        }
        assert!(photo.preview_negatives.lock().unwrap().ready.is_none());
        cancelled.store(true, Ordering::Relaxed);
        let region = PreviewRegion {
            x: 0,
            y: 0,
            width: 8,
            height: 7,
            stride: 1,
        };
        assert!(
            photo
                .preview_region(None, region, Some(&engine), &cancelled)
                .is_none()
        );
        assert!(
            photo
                .preview_cancellable(19, None, Some(&engine), &cancelled)
                .is_none()
        );
    }

    #[test]
    fn subnative_region_averages_linear_pixels_and_repeats_partial_edges() {
        let photo = Photo {
            linear: Rgb32FImage::from_fn(5, 3, |x, y| Rgb([(x + y) as f32 / 8.0; 3])),
            thumbnail: Mutex::new(None),
            preview_negatives: Mutex::default(),
            raw_metadata: None,
            input_color: InputColor::Assumed(InputEncoding::LinearSrgb),
            bits_per_channel: 16,
        };
        let tile = photo
            .preview_region(
                None,
                PreviewRegion {
                    x: 1,
                    y: 0,
                    width: 3,
                    height: 3,
                    stride: 2,
                },
                None,
                &AtomicBool::new(false),
            )
            .unwrap();
        let encoded = |value| (encode_srgb(value) * 255.0).round() as u8;
        assert_eq!(tile[(0, 0)][0], encoded(3.0 / 8.0));
        assert_eq!(tile[(1, 1)][0], encoded(6.0 / 8.0));
        assert_eq!(tile[(1, 1)], tile[(2, 2)]);
    }

    #[test]
    fn crop_validation_checks_dimensions_origin_and_overflow() {
        let full = CropRect::full(12, 8);
        assert_eq!(full.validate_for(12, 8), Ok(None));
        let crop = CropRect {
            x: 2,
            y: 3,
            width: 10,
            height: 5,
        };
        assert_eq!(crop.validate_for(12, 8), Ok(Some(crop)));
        for bad in [
            CropRect { width: 0, ..crop },
            CropRect { height: 0, ..crop },
        ] {
            assert_eq!(
                bad.validate_for(12, 8),
                Err("裁切区域宽高必须大于 0".into())
            );
        }
        for bad in [
            CropRect { x: 3, ..crop },
            CropRect { y: 4, ..crop },
            CropRect {
                x: u32::MAX,
                ..crop
            },
            CropRect {
                y: u32::MAX,
                ..crop
            },
        ] {
            assert_eq!(bad.validate_for(12, 8), Err("裁切区域超出原图范围".into()));
        }
        assert_eq!(
            CropRect::full(u32::MAX, u32::MAX).validate_for(u32::MAX, u32::MAX),
            Ok(None)
        );
    }

    #[test]
    fn cropped_native_tile_and_export_use_the_same_pixels() {
        let photo = preview_photo();
        let crop = CropRect {
            x: 6,
            y: 4,
            width: 11,
            height: 7,
        };
        let engine = Engine::new(Settings::default()).unwrap();
        let cancelled = AtomicBool::new(false);
        let region = PreviewRegion {
            x: 0,
            y: 0,
            width: crop.width,
            height: crop.height,
            stride: 1,
        };
        let tile = photo
            .preview_region(Some(crop), region, Some(&engine), &cancelled)
            .unwrap();
        let overview = photo
            .preview_cancellable(100, Some(crop), Some(&engine), &cancelled)
            .unwrap();
        assert_eq!(tile, overview);
        let directory = tempfile::tempdir().unwrap();
        for format in [ExportFormat::Tiff, ExportFormat::Jpeg] {
            let path = directory
                .path()
                .join("print")
                .with_extension(format.extension());
            let progress = ExportProgress::default();
            photo
                .export(&path, &engine, format, Some(crop), false, &progress)
                .unwrap();
            let saved = image::open(path).unwrap();
            assert_eq!((saved.width(), saved.height()), (crop.width, crop.height));
            assert_eq!(progress.rows(), crop.height);
            if format == ExportFormat::Tiff {
                let rgb = saved.into_rgb16();
                for (x, y, pixel) in rgb.enumerate_pixels() {
                    let original = photo.linear[(crop.x + x, crop.y + y)].0.map(f64::from);
                    let print = engine.pixel(original).map(|v| v.clamp(0.0, 1.0));
                    assert_eq!(pixel.0, print.map(|v| (65535.0 * v).round() as u16));
                    assert_eq!(
                        &tile[(x, y)].0[..3],
                        &pixel.0.map(|v| ((u32::from(v) + 128) / 257) as u8)
                    );
                }
            }
        }
    }

    fn spatial_hdr_photo(source_width: u32) -> (Photo, CropRect) {
        let mut photo = preview_photo();
        let crop = CropRect {
            x: 11,
            y: 3,
            width: 1040,
            height: 25,
        };
        photo.linear = Rgb32FImage::from_fn(source_width, 35, |x, y| {
            if !(crop.x..crop.x + crop.width).contains(&x)
                || !(crop.y..crop.y + crop.height).contains(&y)
            {
                return Rgb([50.0, 0.0, 20.0]);
            }
            let seam = if y % 11 < 5 { 256 } else { 512 };
            if x - crop.x < seam + y % 5 - 2 {
                Rgb([4.0, 3.0, 2.0])
            } else {
                Rgb([0.02, 0.027, 0.013])
            }
        });
        (photo, crop)
    }

    fn check_spatial_hdr_tiles(photo: &Photo, crop: CropRect, engine: &Engine, case: &str) {
        let grid = SampleGrid { crop, stride: 1 };
        let grid_rect = CropRect::full(crop.width, crop.height);
        let source = photo.sample_grid(grid, grid_rect);
        let cancelled = AtomicBool::new(false);
        let directory = tempfile::tempdir().unwrap();
        let pixel_um = photo.full_pixel_size_um(engine);
        let pad = engine.spatial_padding_px(pixel_um);
        assert!(pad < crop.width - 512, "{pad}");
        assert_eq!(pad > 0, engine.has_active_film_spatial_effects());
        let densities = engine.develop_negative_buffer_at(
            &source,
            crop.width as usize,
            crop.height as usize,
            pixel_um,
            SpatialOrigin {
                x: crop.x,
                y: crop.y,
                coord_step: 1,
            },
        );
        let mut unquantized = vec![0.0; source.len() * 3];
        let progress = ExportProgress::default();
        photo
            .render_spatial_export(crop, engine, &progress, &|value| value, &mut unquantized)
            .unwrap();
        assert_eq!(progress.rows(), crop.height);
        let glare = grid.print_glare(engine, grid_rect);
        let full_frame_error = densities
            .iter()
            .enumerate()
            .flat_map(|(p, &density)| {
                let x = p as u32 % crop.width;
                let y = p as u32 / crop.width;
                engine.print_negative_with_glare(
                    density,
                    glare.as_ref().map(|field| field.amount(x, y)),
                )
            })
            .zip(unquantized)
            .map(|(full, tiled)| (full.clamp(0.0, 1.0) - tiled).abs())
            .fold(0.0_f64, f64::max);
        assert!(full_frame_error <= 1e-6, "{full_frame_error:e}");
        if pad == 0 {
            assert_eq!(full_frame_error, 0.0);
        }

        let path = directory.path().join("edge.tif");
        let progress = ExportProgress::default();
        photo
            .export(
                &path,
                engine,
                ExportFormat::Tiff,
                Some(crop),
                true,
                &progress,
            )
            .unwrap();
        assert_eq!(progress.rows(), crop.height);
        let tiff = image::open(path).unwrap().into_rgb16();
        let overview = photo
            .preview_cancellable(crop.width, Some(crop), Some(engine), &cancelled)
            .unwrap();
        let mut compared = 0;
        let mut max_8bit_error = 0;
        for x in (0..crop.width).step_by(256) {
            let width = 256.min(crop.width - x);
            let region = PreviewRegion {
                x: i64::from(x) - 1,
                y: -1,
                width: width + 2,
                height: crop.height + 2,
                stride: 1,
            };
            let tile = photo
                .preview_region(Some(crop), region, Some(engine), &cancelled)
                .unwrap();
            for (tx, ty, pixel) in tile.enumerate_pixels() {
                let px = (x + tx).saturating_sub(1).min(crop.width - 1);
                let py = ty.saturating_sub(1).min(crop.height - 1);
                let exported = tiff[(px, py)].0.map(|v| ((u32::from(v) + 128) / 257) as u8);
                assert_eq!(pixel, overview.get_pixel(px, py));
                for (tile, output) in pixel.0.into_iter().zip(exported) {
                    max_8bit_error = max_8bit_error.max(tile.abs_diff(output));
                    compared += 1;
                }
            }
        }
        assert_eq!(max_8bit_error, 0);
        println!(
            "{case}, {pixel_um:.6} µm/px, padding {pad} px, {compared} RGB samples: TIFF 8-bit max error {max_8bit_error}, untiled max error {full_frame_error:.16e}"
        );
    }

    #[test]
    fn batch_three_hdr_tiles_match_cropped_full_frame_and_tiff_export() {
        let (photo, crop) = spatial_hdr_photo(1080);
        for (dir_diffusion_enabled, print_glare_enabled, other_effects, case) in [
            (true, false, false, "DIR diffusion"),
            (false, true, false, "Print glare"),
            (true, true, true, "All five spatial effects"),
        ] {
            let engine = Engine::new_with_seed(
                Settings {
                    film: 10,
                    camera_ev: 0.4,
                    spatial: SpatialSettings {
                        film_format_mm: 20.0,
                        halation_enabled: other_effects,
                        halation_amount: 4.0,
                        halation_scale: 1.3,
                        scatter_enabled: other_effects,
                        scatter_amount: 0.8,
                        scatter_scale: 3.0,
                        grain_enabled: other_effects,
                        grain_sublayers: true,
                        dir_diffusion_enabled,
                        print_glare_enabled,
                        print_glare_percent: 0.15,
                        ..SpatialSettings::default()
                    },
                    ..Settings::default()
                },
                0x1234_5678_9abc_def0,
            )
            .unwrap();
            check_spatial_hdr_tiles(&photo, crop, &engine, case);
        }
    }

    #[test]
    fn spatial_hdr_tiles_match_cropped_full_frame_and_tiff_export() {
        let (photo, crop) = spatial_hdr_photo(1080);
        for (film_format_mm, halation_scale) in [(120.0, 2.0), (20.0, 1.3)] {
            let engine = Engine::new(Settings {
                film: 10,
                camera_ev: 0.4,
                spatial: SpatialSettings {
                    film_format_mm,
                    halation_enabled: true,
                    halation_amount: 4.0,
                    halation_scale,
                    scatter_enabled: true,
                    scatter_amount: 0.8,
                    scatter_scale: 3.0,
                    ..SpatialSettings::default()
                },
                ..Settings::default()
            })
            .unwrap();
            check_spatial_hdr_tiles(&photo, crop, &engine, "HDR filming effects");
        }
    }

    #[test]
    fn grain_hdr_tiles_match_cropped_full_frame_and_tiff_export() {
        for (source_width, film_format_mm, grain_sublayers, filming, case) in [
            (1080, 35.0, false, false, "Single-layer grain"),
            (20_000, 8.0, true, false, "Dye clouds and micro-structure"),
            (1080, 20.0, true, true, "Dye clouds, halation and scatter"),
        ] {
            let (photo, crop) = spatial_hdr_photo(source_width);
            let engine = Engine::new_with_seed(
                Settings {
                    film: 10,
                    camera_ev: 0.4,
                    spatial: SpatialSettings {
                        film_format_mm,
                        halation_enabled: filming,
                        halation_amount: 4.0,
                        halation_scale: 1.3,
                        scatter_enabled: filming,
                        scatter_amount: 0.8,
                        scatter_scale: 3.0,
                        grain_enabled: true,
                        grain_sublayers,
                        ..SpatialSettings::default()
                    },
                    ..Settings::default()
                },
                0x1234_5678_9abc_def0,
            )
            .unwrap();
            check_spatial_hdr_tiles(&photo, crop, &engine, case);
        }
    }

    #[test]
    fn spatial_export_is_bit_exact_across_runs_and_thread_counts() {
        let (photo, crop) = spatial_hdr_photo(1080);
        let spatial = SpatialSettings {
            grain_enabled: true,
            halation_enabled: true,
            scatter_enabled: true,
            dir_diffusion_enabled: true,
            print_glare_enabled: true,
            ..SpatialSettings::default()
        };
        let settings = Settings {
            spatial,
            ..Settings::default()
        };
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let four = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let render = |pool: &rayon::ThreadPool, engine: &Engine| {
            pool.install(|| {
                photo
                    .render_export(crop, engine, &ExportProgress::default(), f64::to_bits)
                    .unwrap()
            })
        };
        let engine = Engine::new_with_seed(settings, 41).unwrap();
        let reference = render(&one, &engine);
        assert_eq!(reference, render(&one, &engine));
        assert_eq!(reference, render(&four, &engine));
        assert_ne!(
            reference,
            render(&four, &Engine::new_with_seed(settings, 42).unwrap())
        );

        let settings = Settings {
            spatial: SpatialSettings {
                grain_enabled: false,
                print_glare_enabled: false,
                ..spatial
            },
            ..settings
        };
        let baseline = Engine::new(settings).unwrap();
        let inactive = Engine::new_with_seed(settings, u64::MAX).unwrap();
        assert!(baseline.negative_key() == inactive.negative_key());
        assert_eq!(render(&one, &baseline), render(&four, &inactive));
        println!(
            "All five effects determinism: {} unquantized RGB components per render",
            reference.len()
        );
    }

    #[test]
    fn spatial_overview_and_strided_region_use_their_physical_pixel_scales() {
        let photo = preview_photo();
        let crop = CropRect {
            x: 3,
            y: 8,
            width: 29,
            height: 21,
        };
        let engine = Engine::new(Settings {
            film: 10,
            spatial: SpatialSettings {
                film_format_mm: 8.0,
                halation_enabled: true,
                halation_amount: 5.0,
                halation_scale: 3.0,
                scatter_enabled: true,
                scatter_scale: 3.0,
                grain_enabled: true,
                ..SpatialSettings::default()
            },
            ..Settings::default()
        })
        .unwrap();
        let cancelled = AtomicBool::new(false);
        let full_um = 8000.0 / 43.0;
        let original_thumbnail = photo.downsample(19, Some(crop), crop);
        let (width, height) = original_thumbnail.dimensions();
        let linear: Vec<_> = original_thumbnail
            .pixels()
            .map(|pixel| pixel.0.map(f64::from))
            .collect();
        let origin = SpatialOrigin {
            x: crop.x,
            y: crop.y,
            coord_step: 1,
        };
        let expected = engine.develop_negative_buffer_at(
            &linear,
            width as usize,
            height as usize,
            full_um * (29.0 / 19.0),
            origin,
        );
        photo
            .preview_cancellable(19, Some(crop), Some(&engine), &cancelled)
            .unwrap();
        assert_eq!(cached_negatives(&photo).as_ref(), &expected);

        let grid = SampleGrid { crop, stride: 2 };
        let (width, height) = grid.dimensions();
        let source = photo.sample_grid(grid, CropRect::full(width, height));
        let densities = engine.develop_negative_buffer_at(
            &source,
            width as usize,
            height as usize,
            full_um * 2.0,
            SpatialOrigin {
                coord_step: grid.stride,
                ..origin
            },
        );
        let region = PreviewRegion {
            x: -1,
            y: 3,
            width: width + 2,
            height,
            stride: 2,
        };
        let expected = render_display(region.width, region.height, &cancelled, |x, y| {
            let x = x.saturating_sub(1).min(width - 1);
            let y = (y + 3).min(height - 1);
            engine.print_negative(densities[(y * width + x) as usize])
        })
        .unwrap();
        assert_eq!(
            photo
                .preview_region(Some(crop), region, Some(&engine), &cancelled)
                .unwrap(),
            expected
        );
    }

    #[test]
    fn spatial_preview_cache_reuses_print_edits_and_rebuilds_film_edits() {
        let photo = preview_photo();
        let spatial = SpatialSettings {
            halation_enabled: true,
            scatter_enabled: true,
            grain_enabled: true,
            ..SpatialSettings::default()
        };
        let base = Settings {
            spatial,
            ..Settings::default()
        };
        let seed = 12;
        let original = Engine::new_with_seed(base, seed).unwrap();
        for max_side in [23, 43] {
            photo.preview(max_side, Some(&original));
            let densities = cached_negatives(&photo);
            for settings in [
                Settings {
                    print_ev: 0.75,
                    ..base
                },
                Settings { paper: 1, ..base },
                Settings {
                    yellow: -12.5,
                    ..base
                },
            ] {
                photo.preview(
                    max_side,
                    Some(&Engine::new_with_seed(settings, seed).unwrap()),
                );
                assert!(Arc::ptr_eq(&densities, &cached_negatives(&photo)));
            }
            for spatial in [
                SpatialSettings {
                    halation_amount: 1.7,
                    ..spatial
                },
                SpatialSettings {
                    halation_scale: 0.8,
                    ..spatial
                },
                SpatialSettings {
                    scatter_amount: 0.5,
                    ..spatial
                },
                SpatialSettings {
                    scatter_scale: 1.8,
                    ..spatial
                },
                SpatialSettings {
                    film_format_mm: 56.0,
                    ..spatial
                },
                SpatialSettings {
                    grain_sublayers: false,
                    ..spatial
                },
                SpatialSettings {
                    grain_size: 1.5,
                    ..spatial
                },
                SpatialSettings {
                    grain_blur: 1.1,
                    ..spatial
                },
                SpatialSettings {
                    grain_enabled: false,
                    ..spatial
                },
                SpatialSettings {
                    bypass: true,
                    ..spatial
                },
            ] {
                let edited = Engine::new_with_seed(Settings { spatial, ..base }, seed).unwrap();
                photo.preview(max_side, Some(&edited));
                if edited.has_spatial_effects() || max_side == 23 {
                    assert!(!Arc::ptr_eq(&densities, &cached_negatives(&photo)));
                } else {
                    // An inactive native-size render goes through the uncached pixel path.
                    assert!(edited.negative_key() != original.negative_key());
                }
            }
            photo.preview(max_side, Some(&original));
            let previous = cached_negatives(&photo);
            let reseeded = Engine::new_with_seed(base, seed + 1).unwrap();
            photo.preview(max_side, Some(&reseeded));
            let current = cached_negatives(&photo);
            assert!(!Arc::ptr_eq(&previous, &current));
            assert_ne!(*previous, *current);
        }

        let halation_only = Engine::new(Settings {
            spatial: SpatialSettings {
                scatter_enabled: false,
                ..spatial
            },
            ..base
        })
        .unwrap();
        let zero_scatter = Engine::new(Settings {
            spatial: SpatialSettings {
                scatter_amount: 0.0,
                scatter_scale: 2.0,
                ..spatial
            },
            ..base
        })
        .unwrap();
        photo.preview(23, Some(&halation_only));
        let densities = cached_negatives(&photo);
        photo.preview(23, Some(&zero_scatter));
        assert!(Arc::ptr_eq(&densities, &cached_negatives(&photo)));
    }

    #[test]
    fn glare_and_print_stage_edits_reuse_cached_dir_diffused_negatives() {
        let photo = preview_photo();
        let spatial = SpatialSettings {
            halation_enabled: true,
            dir_diffusion_enabled: true,
            grain_enabled: true,
            ..SpatialSettings::default()
        };
        let settings = Settings {
            spatial,
            ..Settings::default()
        };
        let glare = SpatialSettings {
            print_glare_enabled: true,
            ..spatial
        };
        let render = |max_side, settings| {
            let engine = Engine::new_with_seed(settings, 417).unwrap();
            photo.preview(max_side, Some(&engine))
        };
        for max_side in [23, 43] {
            let original = render(max_side, settings);
            let negative = cached_negatives(&photo);
            for edit in [
                Settings {
                    spatial: glare,
                    ..settings
                },
                Settings {
                    spatial: SpatialSettings {
                        print_glare_percent: 0.8,
                        ..glare
                    },
                    ..settings
                },
                Settings {
                    spatial: SpatialSettings {
                        print_glare_roughness: 1.6,
                        ..glare
                    },
                    ..settings
                },
                Settings {
                    spatial: glare,
                    print_ev: 1.0,
                    ..settings
                },
                Settings {
                    spatial: glare,
                    yellow: -15.0,
                    ..settings
                },
                Settings {
                    spatial: glare,
                    paper: 2,
                    ..settings
                },
            ] {
                let edited = render(max_side, edit);
                if edit.spatial.print_glare_percent == 0.8 {
                    assert_ne!(original, edited);
                }
                assert!(Arc::ptr_eq(&negative, &cached_negatives(&photo)));
            }
            for edit in [
                SpatialSettings {
                    dir_diffusion_enabled: false,
                    ..glare
                },
                SpatialSettings {
                    dir_diffusion_scale: 1.6,
                    ..glare
                },
            ] {
                render(
                    max_side,
                    Settings {
                        spatial: glare,
                        ..settings
                    },
                );
                let previous = cached_negatives(&photo);
                render(
                    max_side,
                    Settings {
                        spatial: edit,
                        ..settings
                    },
                );
                let updated = cached_negatives(&photo);
                assert!(!Arc::ptr_eq(&previous, &updated));
                assert_ne!(*previous, *updated);
            }
        }
    }

    #[test]
    fn direct_scan_ignores_glare_in_preview_regions_and_export() {
        let photo = preview_photo();
        let crop = CropRect {
            x: 3,
            y: 4,
            width: 32,
            height: 24,
        };
        let region = PreviewRegion {
            x: -1,
            y: 0,
            width: 20,
            height: 13,
            stride: 2,
        };
        let cancelled = AtomicBool::new(false);
        let settings = Settings {
            output_path: OutputPath::DirectScan,
            ..Settings::default()
        };
        let spatial = SpatialSettings {
            print_glare_enabled: true,
            print_glare_percent: 1.0,
            ..SpatialSettings::default()
        };
        let off = Engine::new(settings).unwrap();
        let on = Engine::new(Settings {
            spatial,
            ..settings
        })
        .unwrap();
        assert!(spatial.has_active_effects());
        assert!(!on.has_active_print_glare());
        assert!(!on.has_spatial_effects());
        assert_eq!(on.spatial_padding_px(10.0), 0);
        for max_side in [23, 43] {
            let render = |engine| {
                photo
                    .preview_cancellable(max_side, Some(crop), Some(engine), &cancelled)
                    .unwrap()
            };
            assert_eq!(render(&off), render(&on));
        }
        let tile = |engine| {
            photo
                .preview_region(Some(crop), region, Some(engine), &cancelled)
                .unwrap()
        };
        assert_eq!(tile(&off), tile(&on));
        let export = |engine| {
            photo
                .render_export(crop, engine, &ExportProgress::default(), f64::to_bits)
                .unwrap()
        };
        assert_eq!(export(&off), export(&on));
    }

    #[test]
    fn bypass_and_inactive_spatial_settings_keep_baseline_pixels() {
        let photo = preview_photo();
        let crop = CropRect {
            x: 2,
            y: 3,
            width: 30,
            height: 15,
        };
        let region = PreviewRegion {
            x: -1,
            y: 2,
            width: 31,
            height: 18,
            stride: 1,
        };
        let cancelled = AtomicBool::new(false);
        let baseline = Engine::new(Settings::default()).unwrap();
        let baseline_tile = photo
            .preview_region(Some(crop), region, Some(&baseline), &cancelled)
            .unwrap();
        let baseline_export = photo
            .render_export(crop, &baseline, &ExportProgress::default(), |v| {
                (65535.0 * v).round() as u16
            })
            .unwrap();
        for spatial in [
            SpatialSettings::default(),
            SpatialSettings {
                film_format_mm: 120.0,
                halation_amount: 5.0,
                scatter_scale: 3.0,
                grain_size: 3.5,
                grain_blur: 1.5,
                grain_sublayers: false,
                ..SpatialSettings::default()
            },
            SpatialSettings {
                bypass: true,
                halation_enabled: true,
                scatter_enabled: true,
                grain_enabled: true,
                dir_diffusion_enabled: true,
                print_glare_enabled: true,
                ..SpatialSettings::default()
            },
        ] {
            let engine = Engine::new_with_seed(
                Settings {
                    spatial,
                    ..Settings::default()
                },
                0xfedc_ba98_7654_3210,
            )
            .unwrap();
            assert!(!engine.has_spatial_effects());
            assert_eq!(engine.spatial_padding_px(10.0), 0);
            assert!(engine.negative_key() == baseline.negative_key());
            for max_side in [23, 40] {
                let expected = photo
                    .preview_cancellable(max_side, Some(crop), Some(&baseline), &cancelled)
                    .unwrap();
                assert_eq!(
                    photo
                        .preview_cancellable(max_side, Some(crop), Some(&engine), &cancelled)
                        .unwrap(),
                    expected
                );
            }
            assert_eq!(
                photo
                    .preview_region(Some(crop), region, Some(&engine), &cancelled)
                    .unwrap(),
                baseline_tile
            );
            assert_eq!(
                photo
                    .render_export(crop, &engine, &ExportProgress::default(), |v| (65535.0 * v)
                        .round()
                        as u16)
                    .unwrap(),
                baseline_export,
            );
        }
    }

    #[test]
    fn cropped_overview_and_strided_tile_do_not_sample_outside_the_crop() {
        let mut photo = preview_photo();
        let crop = CropRect {
            x: 3,
            y: 7,
            width: 7,
            height: 5,
        };
        let inside = Rgb([0.04, 0.18, 0.32]);
        photo.linear = Rgb32FImage::from_fn(13, 14, |x, y| {
            if (crop.x..crop.x + crop.width).contains(&x)
                && (crop.y..crop.y + crop.height).contains(&y)
            {
                inside
            } else {
                Rgb([4.0, 3.0, 2.0])
            }
        });
        let expected = inside
            .0
            .map(|v| (255.0 * encode_srgb(f64::from(v))).round() as u8);
        let cancelled = AtomicBool::new(false);
        for side in [3, 7] {
            let overview = photo
                .preview_cancellable(side, Some(crop), None, &cancelled)
                .unwrap();
            assert_eq!(
                overview.dimensions(),
                if side == 3 { (3, 2) } else { (7, 5) }
            );
            assert!(overview.pixels().all(|p| p.0[..3] == expected));
        }
        let tile = photo
            .preview_region(
                Some(crop),
                PreviewRegion {
                    x: -2,
                    y: -2,
                    width: 8,
                    height: 6,
                    stride: 3,
                },
                None,
                &cancelled,
            )
            .unwrap();
        assert!(tile.pixels().all(|p| p.0[..3] == expected));
        let tile = photo
            .preview_region(
                Some(crop),
                PreviewRegion {
                    x: i64::MAX,
                    y: i64::MAX,
                    width: 2,
                    height: 2,
                    stride: 4,
                },
                None,
                &cancelled,
            )
            .unwrap();
        assert!(tile.pixels().all(|p| p.0[..3] == expected));
    }

    #[test]
    fn cropped_density_cache_distinguishes_offsets_and_the_full_frame() {
        let photo = preview_photo();
        let engine = Engine::new(Settings::default()).unwrap();
        let cancelled = AtomicBool::new(false);
        let first = Some(CropRect {
            x: 1,
            y: 1,
            width: 15,
            height: 11,
        });
        let second = first.map(|rect| CropRect { x: 18, ..rect });
        let render = |crop| {
            photo
                .preview_cancellable(9, crop, Some(&engine), &cancelled)
                .unwrap()
        };
        let first_render = render(first);
        let first_densities = cached_negatives(&photo);
        assert_eq!(render(first), first_render);
        assert!(Arc::ptr_eq(&first_densities, &cached_negatives(&photo)));

        let second_render = render(second);
        assert_ne!(second_render, first_render);
        assert!(!Arc::ptr_eq(&first_densities, &cached_negatives(&photo)));
        let full = render(None);
        assert_ne!(full, second_render);
        assert_eq!(render(first), first_render);
        assert_eq!(render(second), second_render);
        assert_eq!(render(Some(photo.full_rect())), full);
    }

    #[test]
    fn jpeg_size_limit_uses_crop_dimensions() {
        let mut photo = preview_photo();
        photo.linear = Rgb32FImage::from_pixel(65536, 1, Rgb([0.12, 0.26, 0.40]));
        let engine = Engine::new(Settings::default()).unwrap();
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("wide.jpg");
        assert_eq!(
            photo.export(
                &path,
                &engine,
                ExportFormat::Jpeg,
                None,
                false,
                &ExportProgress::default()
            ),
            Err("JPEG 的宽和高不能超过 65535 像素".into()),
        );
        let crop = CropRect {
            x: 65530,
            y: 0,
            width: 6,
            height: 1,
        };
        let progress = ExportProgress::default();
        photo
            .export(
                &path,
                &engine,
                ExportFormat::Jpeg,
                Some(crop),
                false,
                &progress,
            )
            .unwrap();
        let saved = image::open(path).unwrap();
        assert_eq!((saved.width(), saved.height()), (6, 1));
        assert_eq!(progress.rows(), 1);
    }

    #[test]
    fn untagged_input_keeps_extended_linear_values_and_decodes_srgb_once() {
        let mut gray = Rgb32FImage::from_pixel(2, 2, Rgb([0.5; 3]));
        convert_input(&mut gray, InputEncoding::Srgb, None).unwrap();
        assert!((gray[(1, 1)][0] - 0.21404114).abs() < 1e-6);
        let mut wide = Rgb32FImage::from_pixel(1, 1, Rgb([1.0, 0.0, 0.0]));
        convert_input(&mut wide, InputEncoding::LinearProPhoto, None).unwrap();
        assert!(wide[(0, 0)][0] > 2.0 && wide[(0, 0)][1] < 0.);
    }

    #[test]
    fn tagged_srgb_takes_precedence_over_manual_assumption() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tagged.png");
        let icc = ColorProfile::new_srgb().encode().unwrap();
        let mut encoder = PngEncoder::new(std::fs::File::create(&path).unwrap());
        encoder.set_icc_profile(icc).unwrap();
        let samples = [128, 217, 31];
        encoder
            .write_image(&samples, 1, 1, ExtendedColorType::Rgb8)
            .unwrap();
        let photo = Photo::open(&path, InputEncoding::LinearProPhoto).unwrap();
        assert_eq!(photo.bits_per_channel, 8);
        assert!(matches!(
            photo.input_color,
            InputColor::Embedded { linear: false, .. }
        ));
        for (value, encoded) in photo.linear[(0, 0)].0.into_iter().zip(samples) {
            let expected = decode_srgb(f32::from(encoded) / 255.);
            assert!((value - expected).abs() < 1.5e-4, "{value} != {expected}");
        }
        assert_eq!(photo.preview(1, None)[(0, 0)].0, [128, 217, 31, 255]);
    }

    #[test]
    fn labels_gamma_one_icc_curves_as_linear_only_for_all_three_channels() {
        for (blue_gamma, expected) in [(0x0100, "ICC 线性"), (0x0200, "ICC 配置曲线")] {
            let mut profile = ColorProfile::new_pro_photo_rgb();
            profile.cicp = None;
            profile.red_trc = Some(ToneReprCurve::Lut(vec![0x0100]));
            profile.green_trc = profile.red_trc.clone();
            profile.blue_trc = Some(ToneReprCurve::Lut(vec![blue_gamma]));
            let icc = profile.encode().unwrap();
            let mut rgb = Rgb32FImage::from_pixel(1, 1, Rgb([0.5; 3]));
            let color = convert_input(&mut rgb, InputEncoding::Srgb, Some(&icc)).unwrap();
            assert!(color.label().ends_with(expected), "{}", color.label());
        }
    }

    #[test]
    fn tagged_linear_prophoto_preserves_out_of_gamut_values() {
        let mut profile = ColorProfile::new_pro_photo_rgb();
        let curve = Some(ToneReprCurve::Parametric(vec![1.]));
        profile.red_trc = curve.clone();
        profile.green_trc = curve.clone();
        profile.blue_trc = curve;
        profile.cicp = None;
        let icc = profile.encode().unwrap();
        let mut rgb = Rgb32FImage::from_pixel(1, 1, Rgb([1., 0., 0.]));
        let color = convert_input(&mut rgb, InputEncoding::Srgb, Some(&icc)).unwrap();
        assert!(matches!(color, InputColor::Embedded { linear: true, .. }));
        assert!(
            rgb[(0, 0)][0] > 1. && rgb[(0, 0)][1] < 0.,
            "{:?}",
            rgb[(0, 0)]
        );
    }

    #[test]
    fn rejects_bad_icc_unsupported_icc_and_corrupt_input() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bad.tif");
        let gray_icc = ColorProfile::new_gray_with_gamma(2.2).encode().unwrap();
        for (icc, message) in [
            (vec![0; 128], "无效的 ICC 配置"),
            (gray_icc, "目前仅支持 RGB ICC 配置"),
        ] {
            let mut encoder = TiffEncoder::new(std::fs::File::create(&path).unwrap());
            encoder.set_icc_profile(icc).unwrap();
            encoder
                .write_image(&[255; 3], 1, 1, ExtendedColorType::Rgb8)
                .unwrap();
            let error = Photo::open(&path, InputEncoding::Srgb)
                .err()
                .expect("bad ICC accepted");
            assert!(error.contains(message), "{error}");
        }
        std::fs::write(&path, b"corrupt TIFF").unwrap();
        assert!(Photo::open(&path, InputEncoding::Srgb).is_err());
    }

    #[test]
    fn encoded_and_linear_tiffs_agree_to_quantization() {
        let dir = tempfile::tempdir().unwrap();
        let mut linearized = Vec::new();
        let ramp = [0.0, 0.001, 0.02, 0.18, 0.53, 1.0];
        for encoding in [InputEncoding::LinearSrgb, InputEncoding::Srgb] {
            let path = dir.path().join("ramp.tif");
            let samples: Vec<u16> = ramp
                .into_iter()
                .map(|value| {
                    let value = if encoding == InputEncoding::Srgb {
                        encode_srgb(value)
                    } else {
                        value
                    };
                    (65535. * value).round() as u16
                })
                .collect();
            let image = DynamicImage::ImageLuma16(
                ImageBuffer::from_raw(ramp.len() as u32, 1, samples).unwrap(),
            );
            image.save(&path).unwrap();
            let photo = Photo::open(&path, encoding).unwrap();
            assert_eq!(photo.bits_per_channel, 16);
            linearized.push(photo.linear);
        }
        for (linear, encoded) in linearized[0].pixels().zip(linearized[1].pixels()) {
            assert!(
                (linear[0] - encoded[0]).abs() <= 2.5e-5,
                "{linear:?} != {encoded:?}"
            );
        }
    }

    #[test]
    fn full_resolution_export_agrees_with_preview_and_can_be_reopened() {
        let photo = Photo {
            linear: ImageBuffer::from_pixel(4, 2, Rgb([0.18, 0.32, 0.12])),
            thumbnail: Mutex::new(None),
            preview_negatives: Mutex::default(),
            raw_metadata: None,
            input_color: InputColor::Assumed(InputEncoding::LinearSrgb),
            bits_per_channel: 16,
        };
        let engine = Engine::new(Settings::default()).unwrap();
        let preview = photo.preview(2, Some(&engine));
        assert_eq!(preview.dimensions(), (2, 1));
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("print.tif");
        let progress = ExportProgress::default();
        photo
            .export(&path, &engine, ExportFormat::Tiff, None, true, &progress)
            .unwrap();
        assert_eq!(progress.rows(), 2);
        assert_eq!(image::open(&path).unwrap().color(), image::ColorType::Rgb16);
        let reopened = Photo::open(&path, InputEncoding::LinearSrgb).unwrap();
        assert!(matches!(reopened.input_color, InputColor::Embedded { .. }));
        assert_eq!((reopened.width(), reopened.height()), (4, 2));
        let output = reopened.preview(4, None);
        for i in 0..3 {
            assert!(
                output[(3, 1)][i].abs_diff(preview[(1, 0)][i]) <= 1,
                "output {:?}, preview {:?}, decoded {:?}, stored {:?}",
                output[(3, 1)],
                preview[(1, 0)],
                reopened.linear[(0, 0)],
                image::open(&path).unwrap().into_rgb16()[(0, 0)]
            );
        }

        let jpeg = dir.path().join("print.JPEG");
        photo
            .export(
                &jpeg,
                &engine,
                ExportFormat::Jpeg,
                None,
                true,
                &ExportProgress::default(),
            )
            .unwrap();
        let reopened = Photo::open(&jpeg, InputEncoding::LinearSrgb).unwrap();
        assert_eq!(
            (
                reopened.width(),
                reopened.height(),
                reopened.bits_per_channel
            ),
            (4, 2, 8)
        );
        assert!(matches!(reopened.input_color, InputColor::Embedded { .. }));
        let output = reopened.preview(4, None);
        for channel in 0..3 {
            assert!(output[(3, 1)][channel].abs_diff(preview[(1, 0)][channel]) <= 3);
        }

        let target = dir.path().join("existing.tif");
        let existing = b"keep existing file";
        std::fs::write(&target, existing).unwrap();
        assert!(
            photo
                .export(
                    &target,
                    &engine,
                    ExportFormat::Jpeg,
                    None,
                    true,
                    &ExportProgress::default()
                )
                .is_err()
        );
        let cancelled = ExportProgress::default();
        cancelled.cancel();
        assert_eq!(
            photo.export(&target, &engine, ExportFormat::Tiff, None, true, &cancelled),
            Err(CANCELLED.into())
        );
        assert!(
            photo
                .export(
                    &target,
                    &engine,
                    ExportFormat::Tiff,
                    None,
                    false,
                    &ExportProgress::default()
                )
                .is_err()
        );
        assert_eq!(std::fs::read(&target).unwrap(), existing);
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 3);
    }
}
