use crate::engine::{
    Engine, GlareField, MAX_CACHED_SAMPLE_BLOCKS, MAX_MATERIALIZED_ENLARGER_PIXELS, NegativeKey,
    OLS_TILE_HEIGHT, OLS_TILE_SIDE, OutputColorSpace, OutputTransform, SAMPLE_BLOCK_SIDE,
    SpatialOrigin, apply_unsharp_mask_cancellable, check_cancelled, crop_channels, encode_scan,
    encode_srgb,
};
use image::{
    DynamicImage, GenericImageView, ImageBuffer, ImageDecoder, ImageEncoder, ImageFormat,
    ImageReader, Pixel, Rgb, Rgb32FImage, Rgba, RgbaImage, codecs::jpeg::JpegEncoder,
    metadata::Orientation,
};
use moxcms::{ColorProfile, DataColorSpace, Layout, ProfileText, ToneReprCurve, TransformOptions};
use rayon::prelude::*;
use std::{
    cmp::Reverse,
    fs::File,
    io::{self, BufWriter, Cursor, Read, Seek, SeekFrom, Write},
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering},
    },
};
use tempfile::NamedTempFile;
use tiff::{
    encoder::{
        TiffEncoder,
        colortype::{RGB16, RGB32Float},
    },
    tags::Tag,
};

mod display;
mod exif;
#[allow(unused_imports)] // Used by the canvas UI.
pub use display::DisplayProfile;
use exif::{ExportExif, PhotoExif};
mod meter;
mod openexr;
pub use meter::{MeteringMethod, measure_auto_exposure_ev};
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

/// A nonempty rectangle in the rotated frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CropRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl CropRect {
    /// Rotate this rectangle 90 degrees clockwise inside a `(frame_width, frame_height)` frame.
    pub const fn rotate_cw(self, frame_width: u32, frame_height: u32) -> Self {
        let _ = frame_width;
        Self {
            x: frame_height - (self.y + self.height),
            y: self.x,
            width: self.height,
            height: self.width,
        }
    }

    /// Rotate this rectangle 90 degrees counter-clockwise inside a `(frame_width, frame_height)` frame.
    pub const fn rotate_ccw(self, frame_width: u32, frame_height: u32) -> Self {
        let _ = frame_height;
        Self {
            x: self.y,
            y: frame_width - (self.x + self.width),
            width: self.height,
            height: self.width,
        }
    }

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

    pub(crate) fn padded(self, pad: u32, (width, height): (u32, u32)) -> Self {
        let x = self.x.saturating_sub(pad);
        let y = self.y.saturating_sub(pad);
        let right = (self.x + self.width).saturating_add(pad).min(width);
        let bottom = (self.y + self.height).saturating_add(pad).min(height);
        Self {
            x,
            y,
            width: right - x,
            height: bottom - y,
        }
    }

    fn union(self, other: Self) -> Self {
        let x = self.x.min(other.x);
        let y = self.y.min(other.y);
        let right = (self.x + self.width).max(other.x + other.width);
        let bottom = (self.y + self.height).max(other.y + other.height);
        Self {
            x,
            y,
            width: right - x,
            height: bottom - y,
        }
    }

    pub(crate) fn pixels(self) -> u64 {
        u64::from(self.width) * u64::from(self.height)
    }

    fn pixel_index(self, x: u32, y: u32) -> usize {
        (y - self.y) as usize * self.width as usize + (x - self.x) as usize
    }
}

struct Thumbnail {
    max_side: u32,
    rotation: Rotation,
    crop: Option<CropRect>,
    image: Arc<Rgb32FImage>,
}

pub struct Photo {
    linear: Rgb32FImage,
    thumbnail: Mutex<Option<Thumbnail>>,
    preview_negatives: Mutex<NegativeCache<PreviewNegativeKey>>,
    detail_negatives: Mutex<NegativeCache<DetailNegativeKey>>,
    raw_metadata: Option<RawMetadata>,
    exif: PhotoExif,
    pub input_color: InputColor,
    pub bits_per_channel: u8,
}

// Above the overview size, the per-pixel path avoids allocating a density buffer.
const MAX_CACHED_PREVIEW_PIXELS: u64 = 800 * 800;
const MAX_CACHED_DETAIL_PIXELS: u64 = 2_048 * 1_536;
const MAX_BATCH_MATERIALIZED_PIXELS: u64 = 12_000_000;

#[derive(Clone, Copy, PartialEq, Eq)]
struct PreviewNegativeKey {
    max_side: u32,
    rotation: Rotation,
    crop: Option<CropRect>,
    negative: NegativeKey,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct DetailNegativeKey {
    grid: SampleGrid,
    enlarger_rect: CropRect,
    negative: NegativeKey,
}

struct CachedNegative<K> {
    key: K,
    densities: Arc<Vec<[f64; 3]>>,
}

struct NegativeCache<K> {
    requested: Option<K>,
    ready: Option<CachedNegative<K>>,
}

impl<K> Default for NegativeCache<K> {
    fn default() -> Self {
        Self {
            requested: None,
            ready: None,
        }
    }
}

impl<K: Copy + Eq> NegativeCache<K> {
    fn lookup(&mut self, key: K) -> Option<Arc<Vec<[f64; 3]>>> {
        self.requested = Some(key);
        self.ready
            .as_ref()
            .filter(|entry| entry.key == key)
            .map(|entry| entry.densities.clone())
    }

    fn publish(&mut self, key: K, densities: &Arc<Vec<[f64; 3]>>, cancelled: &AtomicBool) {
        // An older miss can finish after a newer request. Its buffer is still
        // valid for its own render, but should not displace the newer key.
        if self.requested == Some(key) && !cancelled.load(Ordering::Relaxed) {
            self.ready = Some(CachedNegative {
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

impl PreviewRegion {
    fn interior(self, dims: (u32, u32)) -> Option<CropRect> {
        if self.width == 0 || self.height == 0 {
            return None;
        }
        let (x, y) = self.coordinate(0, 0, dims);
        let (right, bottom) = self.coordinate(self.width - 1, self.height - 1, dims);
        Some(CropRect {
            x,
            y,
            width: right - x + 1,
            height: bottom - y + 1,
        })
    }

    fn coordinate(self, x: u32, y: u32, (width, height): (u32, u32)) -> (u32, u32) {
        let coordinate = |origin: i64, offset: u32, size: u32| {
            origin
                .saturating_add(i64::from(offset))
                .clamp(0, i64::from(size) - 1) as u32
        };
        (coordinate(self.x, x, width), coordinate(self.y, y, height))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct SampleGrid {
    rotation: Rotation,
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
            return linear_pixel(input, self.rotation, left, top).map(f64::from);
        }
        let right = left
            .saturating_add(self.stride)
            .min(self.crop.x + self.crop.width);
        let bottom = top
            .saturating_add(self.stride)
            .min(self.crop.y + self.crop.height);
        average_linear(input, self.rotation, left, top, right, bottom)
    }

    fn origin(self, x: u32, y: u32) -> SpatialOrigin {
        SpatialOrigin {
            x: self.crop.x + x * self.stride,
            y: self.crop.y + y * self.stride,
            coord_step: self.stride,
        }
    }

    fn print_glare(
        self,
        engine: &Engine,
        interior: CropRect,
        cancelled: &AtomicBool,
    ) -> Option<Option<GlareField>> {
        let (width, height) = self.dimensions();
        engine.print_glare_field_cancellable(
            self.origin(0, 0),
            [width, height],
            interior.x..interior.x + interior.width,
            interior.y..interior.y + interior.height,
            cancelled,
        )
    }
}

#[derive(Clone, Copy)]
struct SpatialTilePlan {
    grid: SampleGrid,
    pixel_um: f64,
    camera_pad: u32,
    post_camera_neg_pad: u32,
    enlarger_pad: u32,
    scan_pad: u32,
    unsharp: Option<(f64, f64)>,
}

impl SpatialTilePlan {
    fn new(grid: SampleGrid, full_pixel_um: f64, engine: &Engine) -> Self {
        let stride = f64::from(grid.stride);
        let pixel_um = full_pixel_um * stride;
        let (width, height) = grid.dimensions();
        let dims = [width, height];
        let unsharp = engine
            .unsharp_mask()
            .map(|(sigma, amount)| (sigma / stride, amount));
        Self {
            grid,
            pixel_um,
            camera_pad: engine.camera_diffusion_padding_px(pixel_um, dims),
            post_camera_neg_pad: engine.post_camera_spatial_padding_px(pixel_um),
            enlarger_pad: engine.enlarger_diffusion_padding_px(pixel_um, dims),
            scan_pad: unsharp.map_or(0, |(sigma, _)| engine.unsharp_padding_px(sigma)),
            unsharp,
        }
    }

    fn neg_pad(self) -> u32 {
        self.camera_pad.saturating_add(self.post_camera_neg_pad)
    }

    fn local_pad(self) -> u32 {
        self.post_camera_neg_pad.saturating_add(self.scan_pad)
    }

    fn total_pad(self) -> u32 {
        self.neg_pad()
            .saturating_add(self.enlarger_pad)
            .saturating_add(self.scan_pad)
    }

    fn export_tile_scratch(
        self,
        engine: &Engine,
        [tile_width, tile_height]: [u32; 2],
        separate_optical_stages: bool,
    ) -> (u64, u64) {
        let (width, height) = self.grid.dimensions();
        let mut peak = (0, 0);
        // The clipped halos of edge tiles can select a different FFT path.
        for y in (0..height).step_by(tile_height as usize) {
            for x in (0..width).step_by(tile_width as usize) {
                let rect = CropRect {
                    x,
                    y,
                    width: tile_width.min(width - x),
                    height: tile_height.min(height - y),
                };
                let (prepare, render) = engine.spatial_tile_scratch_bytes(
                    rect,
                    [width, height],
                    self.pixel_um,
                    separate_optical_stages,
                );
                peak = (peak.0.max(prepare), peak.1.max(render));
            }
        }
        peak
    }

    fn optical_export_tile_dims(self, engine: &Engine, separate_optical_stages: bool) -> [u32; 2] {
        let (width, height) = self.grid.dimensions();
        let preferred = [width.min(OLS_TILE_SIDE), height.min(OLS_TILE_HEIGHT)];
        let footprint = |dims| {
            let (prepare, render) = self.export_tile_scratch(engine, dims, separate_optical_stages);
            prepare.max(render)
        };
        let preferred_bytes = footprint(preferred);
        if preferred_bytes <= TILE_SCRATCH_BUDGET_BYTES {
            return preferred;
        }

        // Preserve sample-block alignment for scratch-file reads and writes.
        let mut best = preferred;
        let key = |bytes: u64, [w, h]: [u32; 2]| {
            let over_budget = bytes > TILE_SCRATCH_BUDGET_BYTES;
            (
                over_budget,
                if over_budget { bytes } else { 0 },
                Reverse(u64::from(w) * u64::from(h)),
            )
        };
        let mut best_key = key(preferred_bytes, preferred);
        for h in 1..=OLS_TILE_HEIGHT / SAMPLE_BLOCK_SIDE {
            for w in 1..=OLS_TILE_SIDE / SAMPLE_BLOCK_SIDE {
                let dims = [
                    width.min(w * SAMPLE_BLOCK_SIDE),
                    height.min(h * SAMPLE_BLOCK_SIDE),
                ];
                let bytes = footprint(dims);
                // A single padded tile can exceed the worker budget for very
                // wide recursive halos. Minimize its working set in that case.
                let candidate_key = key(bytes, dims);
                if candidate_key < best_key {
                    best = dims;
                    best_key = candidate_key;
                }
            }
        }
        best
    }
}

enum SpatialTileStage {
    Negative(Arc<Vec<[f64; 3]>>),
    PrintRaw(Vec<[f64; 3]>),
}

struct SpatialTile {
    rect: CropRect,
    stage: SpatialTileStage,
    glare: Option<GlareField>,
}

enum ExportTile {
    Unsharpened(SpatialTile),
    Sharpened(Vec<[f64; 3]>),
}

impl SpatialTile {
    fn render(&self, engine: &Engine, x: u32, y: u32) -> [f64; 3] {
        let index = self.rect.pixel_index(x, y);
        let glare = self.glare.as_ref().map(|field| field.amount(x, y));
        match &self.stage {
            SpatialTileStage::Negative(densities) => {
                engine.print_negative_with_glare(densities[index], glare)
            }
            SpatialTileStage::PrintRaw(print_raw) => {
                encode_scan(engine.linear_output_from_print_raw(print_raw[index], glare))
            }
        }
    }

    fn export_pixel(
        &self,
        engine: &Engine,
        transform: &OutputTransform,
        x: u32,
        y: u32,
    ) -> [f64; 3] {
        let index = self.rect.pixel_index(x, y);
        let glare = self.glare.as_ref().map(|field| field.amount(x, y));
        match &self.stage {
            SpatialTileStage::Negative(densities) => {
                engine.print_negative_with_output(densities[index], glare, transform)
            }
            SpatialTileStage::PrintRaw(print_raw) => transform.encode_rgb(
                engine.linear_output_from_print_raw_in(print_raw[index], glare, transform),
            ),
        }
    }

    fn sharpen(
        self,
        interior: CropRect,
        (sigma, amount): (f64, f64),
        engine: &Engine,
        output: Option<&OutputTransform>,
        cancelled: &AtomicBool,
    ) -> Option<Vec<[f64; 3]>> {
        let Self { rect, stage, glare } = self;
        let mut pixels = match stage {
            SpatialTileStage::Negative(pixels) => {
                check_cancelled(cancelled).ok()?;
                let mut pixels = Arc::unwrap_or_clone(pixels);
                pixels
                    .par_chunks_exact_mut(rect.width as usize)
                    .enumerate()
                    .try_for_each(|(row, pixels)| {
                        check_cancelled(cancelled)?;
                        let y = rect.y + row as u32;
                        for (pixel, x) in pixels.iter_mut().zip(rect.x..rect.x + rect.width) {
                            let glare = glare.as_ref().map(|field| field.amount(x, y));
                            *pixel = match output {
                                Some(transform) => {
                                    engine.linear_output_in(*pixel, glare, transform)
                                }
                                None => engine.linear_output(*pixel, glare),
                            };
                        }
                        Ok::<_, ()>(())
                    })
                    .ok()?;
                pixels
            }
            SpatialTileStage::PrintRaw(mut pixels) => {
                pixels
                    .par_chunks_exact_mut(rect.width as usize)
                    .enumerate()
                    .try_for_each(|(row, pixels)| {
                        check_cancelled(cancelled)?;
                        let y = rect.y + row as u32;
                        for (pixel, x) in pixels.iter_mut().zip(rect.x..rect.x + rect.width) {
                            let glare = glare.as_ref().map(|field| field.amount(x, y));
                            *pixel = match output {
                                Some(transform) => {
                                    engine.linear_output_from_print_raw_in(*pixel, glare, transform)
                                }
                                None => engine.linear_output_from_print_raw(*pixel, glare),
                            };
                        }
                        Ok::<_, ()>(())
                    })
                    .ok()?;
                pixels
            }
        };
        drop(glare);
        apply_unsharp_mask_cancellable(
            &mut pixels,
            rect.width as usize,
            rect.height as usize,
            sigma,
            amount,
            cancelled,
        )?;
        crop_channels(
            pixels,
            rect.width as usize,
            (interior.x - rect.x) as usize,
            (interior.y - rect.y) as usize,
            interior.width as usize,
            interior.height as usize,
            cancelled,
        )
    }
}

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

const TILE_SCRATCH_BUDGET_BYTES: u64 = 256 * 1024 * 1024;
const FULL_FRAME_SCRATCH_BUDGET_BYTES: u64 = 2 * 1024 * 1024 * 1024;

fn full_frame_scratch_budget(available: u64, live_image_bytes: u64) -> u64 {
    // Leave half the currently available memory for the system and concurrent jobs,
    // and reserve the image buffers, including output pages that may be untouched.
    (available / 2)
        .saturating_sub(live_image_bytes)
        .min(FULL_FRAME_SCRATCH_BUDGET_BYTES)
}

fn available_export_memory() -> u64 {
    let mut system = sysinfo::System::new();
    system.refresh_memory_specifics(sysinfo::MemoryRefreshKind::new().with_ram());
    let available = system.available_memory();
    #[cfg(target_os = "linux")]
    let available = linux_cgroup_available_memory(available).unwrap_or(0);
    available
}

#[cfg(target_os = "linux")]
fn linux_cgroup_available_memory(available: u64) -> Option<u64> {
    let groups = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    cgroup_available_memory_from(
        available,
        &groups,
        Path::new("/sys/fs/cgroup"),
        Path::new("/sys/fs/cgroup/memory"),
    )
}

#[cfg(any(target_os = "linux", test))]
fn cgroup_available_memory_from(
    mut available: u64,
    proc_cgroup: &str,
    v2_root: &Path,
    v1_memory_root: &Path,
) -> Option<u64> {
    // A host's MemAvailable can exceed the process's cgroup limit. Check its
    // group and ancestors for v2 and for the memory controller on v1.
    for line in proc_cgroup.lines() {
        let mut fields = line.splitn(3, ':');
        fields.next()?;
        let controllers = fields.next()?;
        let path = Path::new(fields.next()?);
        let (root, limit_name, used_name, reclaimable_key) = if controllers.is_empty() {
            (v2_root, "memory.max", "memory.current", "inactive_file")
        } else if controllers.split(',').any(|name| name == "memory") {
            (
                v1_memory_root,
                "memory.limit_in_bytes",
                "memory.usage_in_bytes",
                "total_inactive_file",
            )
        } else {
            continue;
        };
        let group = root.join(path.strip_prefix("/").ok()?);
        for dir in group.ancestors().take_while(|dir| dir.starts_with(root)) {
            let limit = match std::fs::read_to_string(dir.join(limit_name)) {
                Ok(limit) if limit.trim() == "max" => continue,
                Ok(limit) => limit.trim().parse::<u64>().ok()?,
                Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
                Err(_) => return None,
            };
            let used = std::fs::read_to_string(dir.join(used_name))
                .ok()?
                .trim()
                .parse::<u64>()
                .ok()?;
            if limit.saturating_sub(used) < available {
                let reclaimable = read_cgroup_stat_value(&dir.join("memory.stat"), reclaimable_key);
                let working_set = used.saturating_sub(reclaimable);
                available = available.min(limit.saturating_sub(working_set));
            }
        }
    }
    Some(available)
}

#[cfg(any(target_os = "linux", test))]
fn read_cgroup_stat_value(path: &Path, key: &str) -> u64 {
    let Ok(stat) = std::fs::read_to_string(path) else {
        return 0;
    };
    for line in stat.lines() {
        let mut parts = line.split_whitespace();
        if parts.next() == Some(key) {
            return parts
                .next()
                .and_then(|value| value.parse::<u64>().ok())
                .unwrap_or(0);
        }
    }
    0
}

const EXPORT_WRITING: u8 = 0;
const EXPORT_CANCELLED: u8 = 1;
const EXPORT_COMMITTING: u8 = 2;
const CANCELLED: &str = "导出已取消";

#[derive(Default)]
pub struct ExportProgress {
    phase: AtomicU8,
    cancelled: AtomicBool,
    rows: AtomicU32,
    work_done: AtomicU64,
    work_total: AtomicU64,
}

impl ExportProgress {
    pub fn rows(&self) -> u32 {
        self.rows.load(Ordering::Relaxed)
    }

    pub fn progress_per_mille(&self, height: u32) -> u16 {
        let rows = self.rows();
        if rows >= height {
            return 1000;
        }
        let total = self.work_total.load(Ordering::Relaxed);
        let done = self.work_done.load(Ordering::Relaxed);
        let (done, total) = if total == 0 {
            (u64::from(rows), u64::from(height))
        } else {
            (done.min(total), total)
        };
        if done == 0 {
            return 0;
        }
        ((999 * u128::from(done) / u128::from(total)) as u16).max(1)
    }

    fn set_work_total(&self, total: u64) {
        debug_assert!(total > 0);
        let previous = self.work_total.swap(total, Ordering::Relaxed);
        debug_assert_eq!(previous, 0);
    }

    fn add_work(&self, delta: u64) {
        let previous = self.work_done.fetch_add(delta, Ordering::Relaxed);
        debug_assert!(previous + delta <= self.work_total.load(Ordering::Relaxed));
    }

    fn check_work_complete(&self) -> Result<(), String> {
        self.check_cancelled()?;
        debug_assert_eq!(
            self.work_done.load(Ordering::Relaxed),
            self.work_total.load(Ordering::Relaxed)
        );
        Ok(())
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

struct CancellableWriter<'a, W: Write> {
    inner: BufWriter<W>,
    progress: &'a ExportProgress,
}

impl<'a, W: Write> CancellableWriter<'a, W> {
    fn encode(
        writer: W,
        progress: &'a ExportProgress,
        encode: impl FnOnce(&mut Self) -> Result<(), String>,
    ) -> Result<(), String> {
        let mut writer = Self {
            inner: BufWriter::new(writer),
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

fn persist_export(
    path: &Path,
    replace_existing: bool,
    progress: &ExportProgress,
    before_commit: impl FnOnce() -> Result<(), String>,
    encode: impl FnOnce(&mut File, &Path) -> Result<(), String>,
) -> Result<(), ExportError> {
    progress.check_cancelled()?;
    let directory = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut output = NamedTempFile::new_in(directory).map_err(|e| e.to_string())?;
    encode(output.as_file_mut(), directory)?;
    progress.begin_commit()?;
    before_commit()?;
    if replace_existing {
        output.persist(path)
    } else {
        output.persist_noclobber(path)
    }
    .map_err(|error| {
        let message = error.to_string();
        if !replace_existing && error.error.kind() == io::ErrorKind::AlreadyExists {
            ExportError::DestinationExists(message)
        } else {
            ExportError::Other(message)
        }
    })?;
    Ok(())
}

/// Quantize as the JPEG encoder reads its blocks to avoid a second page-size buffer.
struct JpegRgb16<'a> {
    rgb: &'a ImageBuffer<Rgb<u16>, Vec<u16>>,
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

pub(crate) fn export_encoded_rgb16(
    path: &Path,
    rgb: &ImageBuffer<Rgb<u16>, Vec<u16>>,
    format: ExportFormat,
    color_space: OutputColorSpace,
    replace_existing: bool,
    progress: &ExportProgress,
    before_commit: impl FnOnce() -> Result<(), String>,
) -> Result<(), ExportError> {
    if !matches!(format, ExportFormat::Jpeg | ExportFormat::Tiff16) {
        return Err("已编码的 16 位图像仅支持 JPEG 或 TIFF 16 位导出"
            .to_owned()
            .into());
    }
    if !format.accepts(path) {
        return Err(format.extension_error().to_owned().into());
    }
    let (width, height) = rgb.dimensions();
    if width == 0 || height == 0 {
        return Err("图像宽高必须大于 0".to_owned().into());
    }
    if format == ExportFormat::Jpeg && width.max(height) > u32::from(u16::MAX) {
        return Err("JPEG 的宽和高不能超过 65535 像素".to_owned().into());
    }
    persist_export(
        path,
        replace_existing,
        progress,
        before_commit,
        |file, _| {
            let profile = output_profile(color_space, false)
                .encode()
                .map_err(|error| error.to_string())?;
            CancellableWriter::encode(file, progress, |writer| {
                if format == ExportFormat::Jpeg {
                    let mut encoder = JpegEncoder::new_with_quality(writer, 95);
                    encoder
                        .set_icc_profile(profile)
                        .map_err(|error| error.to_string())?;
                    encoder
                        .encode_image(&JpegRgb16 { rgb, progress })
                        .map_err(|error| error.to_string())?;
                } else {
                    let row_samples = width as usize * 3;
                    let write_tiff = || -> tiff::TiffResult<()> {
                        let mut encoder = TiffEncoder::new(writer)?;
                        let mut image = encoder.new_image::<RGB16>(width, height)?;
                        image
                            .encoder()
                            .write_tag(Tag::IccProfile, profile.as_slice())?;
                        if profile.len() > 4 && !profile.len().is_multiple_of(2) {
                            image.encoder().write_data(0u8)?;
                        }
                        let mut offset = 0;
                        while image.next_strip_sample_count() != 0 {
                            let end = offset + image.next_strip_sample_count() as usize;
                            image.write_strip(&rgb.as_raw()[offset..end])?;
                            offset = end;
                            progress
                                .rows
                                .store((offset / row_samples) as u32, Ordering::Relaxed);
                        }
                        image.finish()
                    };
                    write_tiff().map_err(|error| error.to_string())?;
                }
                progress.rows.store(height, Ordering::Relaxed);
                Ok(())
            })
        },
    )
}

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

struct SampleBlockEntry {
    bx: u32,
    by: u32,
    stride: u32,
    samples: Arc<Vec<[f64; 3]>>,
}

#[derive(Default)]
struct BlockSampleCache {
    // Most recently used entry last.
    entries: Vec<SampleBlockEntry>,
}

struct BlockWindow {
    bx0: u32,
    by0: u32,
    bx_span: usize,
    blocks: Vec<(u32, Arc<Vec<[f64; 3]>>)>,
}

impl BlockWindow {
    #[inline]
    fn sample(&self, sx: u32, sy: u32) -> [f64; 3] {
        let bx = (sx / SAMPLE_BLOCK_SIDE - self.bx0) as usize;
        let by = (sy / SAMPLE_BLOCK_SIDE - self.by0) as usize;
        let lx = (sx % SAMPLE_BLOCK_SIDE) as usize;
        let ly = (sy % SAMPLE_BLOCK_SIDE) as usize;
        let (stride, ref data) = self.blocks[by * self.bx_span + bx];
        data[ly * stride as usize + lx]
    }
}

impl BlockSampleCache {
    fn get_promote(&mut self, bx: u32, by: u32) -> Option<(u32, Arc<Vec<[f64; 3]>>)> {
        let pos = self
            .entries
            .iter()
            .position(|entry| entry.bx == bx && entry.by == by)?;
        let entry = self.entries.remove(pos);
        let out = (entry.stride, Arc::clone(&entry.samples));
        self.entries.push(entry);
        Some(out)
    }

    fn contains(&self, bx: u32, by: u32) -> bool {
        self.entries
            .iter()
            .any(|entry| entry.bx == bx && entry.by == by)
    }

    fn prepare_window(
        &mut self,
        [wx, wy, ww, wh]: [u32; 4],
        cancelled: &AtomicBool,
        mut fill_missing: impl FnMut(u32, u32, u32, &AtomicBool, &mut Self) -> Option<()>,
    ) -> Option<BlockWindow> {
        check_cancelled(cancelled).ok()?;
        let bx0 = wx / SAMPLE_BLOCK_SIDE;
        let bx1 = (wx + ww - 1) / SAMPLE_BLOCK_SIDE;
        let by0 = wy / SAMPLE_BLOCK_SIDE;
        let by1 = (wy + wh - 1) / SAMPLE_BLOCK_SIDE;
        let bx_span = (bx1 - bx0 + 1) as usize;
        let by_span = (by1 - by0 + 1) as usize;
        let window_blocks = bx_span * by_span;
        let mut blocks = Vec::with_capacity(window_blocks);

        // Make room for the entire window before allocating any misses.
        // Keep all existing blocks that overlap it and then the most recent
        // blocks outside it, so peak live samples obey the cache budget.
        let outside = |entry: &SampleBlockEntry| {
            !(bx0..=bx1).contains(&entry.bx) || !(by0..=by1).contains(&entry.by)
        };
        let mut excess = self
            .entries
            .iter()
            .filter(|entry| outside(entry))
            .count()
            .saturating_sub(MAX_CACHED_SAMPLE_BLOCKS.saturating_sub(window_blocks));
        if excess > 0 {
            self.entries.retain(|entry| {
                if excess > 0 && outside(entry) {
                    excess -= 1;
                    false
                } else {
                    true
                }
            });
        }

        for by in by0..=by1 {
            for bx in bx0..=bx1 {
                if let Some(found) = self.get_promote(bx, by) {
                    blocks.push(found);
                } else {
                    fill_missing(bx, by, bx1, cancelled, self)?;
                    let found = self
                        .get_promote(bx, by)
                        .expect("fill_missing must insert requested block");
                    blocks.push(found);
                }
            }
        }
        if self.entries.len() > MAX_CACHED_SAMPLE_BLOCKS {
            let drop_count = self.entries.len() - MAX_CACHED_SAMPLE_BLOCKS;
            self.entries.drain(0..drop_count);
        }
        Some(BlockWindow {
            bx0,
            by0,
            bx_span,
            blocks,
        })
    }
}

#[derive(Default)]
struct TileSampleCaches {
    cam_raw: BlockSampleCache,
    print_raw: BlockSampleCache,
}

/// A file-backed linear print exposure grid for two large optical filters.
/// Develop the camera stage once per tile, then let the enlarger read bounded
/// sample windows without repeating the camera FFT on cache misses.
struct PrintExposureScratch<'a> {
    file: Mutex<File>,
    directory: &'a Path,
    dims: (u32, u32),
}

impl PrintExposureScratch<'_> {
    fn block_offset(dims: (u32, u32), bx: u32, by: u32) -> u64 {
        let cols = u64::from(dims.0.div_ceil(SAMPLE_BLOCK_SIDE));
        let index = u64::from(by) * cols + u64::from(bx);
        index * u64::from(SAMPLE_BLOCK_SIDE).pow(2) * size_of::<[f64; 3]>() as u64
    }

    fn write_tile(
        &mut self,
        rect: CropRect,
        raw: &[[f64; 3]],
        progress: &ExportProgress,
    ) -> Result<(), String> {
        debug_assert_eq!(rect.x % SAMPLE_BLOCK_SIDE, 0);
        debug_assert_eq!(rect.y % SAMPLE_BLOCK_SIDE, 0);
        debug_assert!(
            rect.width.is_multiple_of(SAMPLE_BLOCK_SIDE) || rect.x + rect.width == self.dims.0
        );
        debug_assert!(
            rect.height.is_multiple_of(SAMPLE_BLOCK_SIDE) || rect.y + rect.height == self.dims.1
        );
        let file = self.file.get_mut().unwrap();
        let mut bytes = Vec::with_capacity(
            rect.width.min(SAMPLE_BLOCK_SIDE) as usize
                * rect.height.min(SAMPLE_BLOCK_SIDE) as usize
                * size_of::<[f64; 3]>(),
        );
        for y in (0..rect.height).step_by(SAMPLE_BLOCK_SIDE as usize) {
            let bh = (rect.height - y).min(SAMPLE_BLOCK_SIDE) as usize;
            for x in (0..rect.width).step_by(SAMPLE_BLOCK_SIDE as usize) {
                let bw = (rect.width - x).min(SAMPLE_BLOCK_SIDE) as usize;
                bytes.clear();
                for dy in 0..bh {
                    progress.check_cancelled()?;
                    let start = (y as usize + dy) * rect.width as usize + x as usize;
                    for sample in raw[start..start + bw].as_flattened() {
                        bytes.extend_from_slice(&sample.to_ne_bytes());
                    }
                }
                let bx = (rect.x + x) / SAMPLE_BLOCK_SIDE;
                let by = (rect.y + y) / SAMPLE_BLOCK_SIDE;
                file.seek(SeekFrom::Start(Self::block_offset(self.dims, bx, by)))
                    .and_then(|_| file.write_all(&bytes))
                    .map_err(|error| Self::io_error(self.directory, error))?;
            }
        }
        Ok(())
    }

    fn read_block(&self, bx: u32, by: u32) -> io::Result<SampleBlockEntry> {
        let bw = (self.dims.0 - bx * SAMPLE_BLOCK_SIDE).min(SAMPLE_BLOCK_SIDE);
        let bh = (self.dims.1 - by * SAMPLE_BLOCK_SIDE).min(SAMPLE_BLOCK_SIDE);
        let count = bw as usize * bh as usize;
        let mut bytes = vec![0; count * size_of::<[f64; 3]>()];
        // Hold the file lock for the seek and read only. This section never
        // enters the Rayon pool.
        {
            let mut file = self.file.lock().unwrap();
            file.seek(SeekFrom::Start(Self::block_offset(self.dims, bx, by)))?;
            file.read_exact(&mut bytes)?;
        }
        let samples = bytes
            .as_chunks::<24>()
            .0
            .iter()
            .map(|pixel| {
                let channels = pixel.as_chunks::<8>().0;
                [channels[0], channels[1], channels[2]].map(f64::from_ne_bytes)
            })
            .collect();
        Ok(SampleBlockEntry {
            bx,
            by,
            stride: bw,
            samples: Arc::new(samples),
        })
    }

    fn io_error(directory: &Path, error: io::Error) -> String {
        format!(
            "无法在「{}」读写扩散临时文件，请检查目录权限和磁盘空间：{error}",
            directory.display()
        )
    }

    fn diffuse_tile(
        &self,
        plan: SpatialTilePlan,
        interior: CropRect,
        engine: &Engine,
        progress: &ExportProgress,
        cache: &mut BlockSampleCache,
    ) -> Result<SpatialTile, String> {
        let mut io_error = None;
        let cancelled = &progress.cancelled;
        let print_raw = engine
            .diffuse_enlarger_windowed_with_progress_cancellable(
                [interior.x, interior.y, interior.width, interior.height],
                [self.dims.0, self.dims.1],
                plan.pixel_um,
                cancelled,
                |win, cancelled| {
                    cache.prepare_window(win, cancelled, |bx, by, _, _, cache| {
                        match self.read_block(bx, by) {
                            Ok(block) => {
                                cache.entries.push(block);
                                Some(())
                            }
                            Err(error) => {
                                io_error = Some(error);
                                None
                            }
                        }
                    })
                },
                |win, sx, sy| win.sample(sx, sy),
                &mut || progress.add_work(1),
            )
            .ok_or_else(|| {
                io_error.map_or_else(
                    || CANCELLED.to_owned(),
                    |error| Self::io_error(self.directory, error),
                )
            })?;
        let glare = plan
            .grid
            .print_glare(engine, interior, cancelled)
            .ok_or_else(|| CANCELLED.to_owned())?;
        progress.add_work(1);
        Ok(SpatialTile {
            rect: interior,
            stage: SpatialTileStage::PrintRaw(print_raw),
            glare,
        })
    }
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
            thumbnail: Mutex::new(None),
            preview_negatives: Mutex::default(),
            detail_negatives: Mutex::default(),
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

    fn downsample(
        &self,
        max_side: u32,
        rotation: Rotation,
        crop: Option<CropRect>,
        rect: CropRect,
        cancelled: &AtomicBool,
    ) -> Option<Arc<Rgb32FImage>> {
        check_cancelled(cancelled).ok()?;
        if let Some(thumbnail) = &*self.thumbnail.lock().unwrap()
            && thumbnail.max_side == max_side
            && thumbnail.rotation == rotation
            && thumbnail.crop == crop
        {
            return Some(thumbnail.image.clone());
        }
        let image = Arc::new(self.downsample_uncached(max_side, rotation, rect, cancelled)?);
        *self.thumbnail.lock().unwrap() = Some(Thumbnail {
            max_side,
            rotation,
            crop,
            image: image.clone(),
        });
        Some(image)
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

    fn full_pixel_size_um(&self, engine: &Engine) -> f64 {
        engine.film_format_mm() * 1000.0 / f64::from(self.width().max(self.height()))
    }

    fn spatial_preview_densities(
        &self,
        max_side: u32,
        rotation: Rotation,
        crop: Option<CropRect>,
        rect: CropRect,
        engine: &Engine,
        cancelled: &AtomicBool,
    ) -> Option<Vec<[f64; 3]>> {
        let longest_side = rect.width.max(rect.height);
        let (width, height, mut linear) = if longest_side <= max_side {
            let grid = SampleGrid {
                rotation,
                crop: rect,
                stride: 1,
            };
            (
                rect.width,
                rect.height,
                self.sample_grid(grid, CropRect::full(rect.width, rect.height), cancelled)?,
            )
        } else {
            let image = self.downsample(max_side, rotation, crop, rect, cancelled)?;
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
        engine.develop_negative_in_place_cancellable(
            &mut linear,
            width as usize,
            height as usize,
            pixel_um,
            origin,
            cancelled,
        )?;
        Some(linear)
    }

    fn preview_densities(
        &self,
        max_side: u32,
        rotation: Rotation,
        crop: Option<CropRect>,
        rect: CropRect,
        engine: &Engine,
        cancelled: &AtomicBool,
    ) -> Option<Arc<Vec<[f64; 3]>>> {
        // Photo owns immutable linear pixels for a single input interpretation.
        let cache_side = max_side.min(rect.width.max(rect.height));
        let key = PreviewNegativeKey {
            max_side: cache_side,
            rotation,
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
            self.spatial_preview_densities(max_side, rotation, crop, rect, engine, cancelled)?
        } else {
            let thumbnail = self.downsample(cache_side, rotation, crop, rect, cancelled)?;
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
                    for (density, rgb) in output.iter_mut().zip(input.as_chunks::<3>().0) {
                        *density = engine.develop_negative(rgb.map(f64::from));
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
        self.render_preview(
            max_side,
            rotation,
            crop,
            engine.map(|engine| (engine, None)),
            cancelled,
            display_pixel,
        )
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
        let transform = engine.output_transform(color_space, true);
        self.render_preview(
            max_side,
            rotation,
            crop,
            Some((engine, Some(&transform))),
            cancelled,
            |rgb| Rgb(rgb.map(|v| (65535.0 * v.clamp(0.0, 1.0)).round() as u16)),
        )
    }

    fn render_preview<P: Pixel<Subpixel: Send>>(
        &self,
        max_side: u32,
        rotation: Rotation,
        crop: Option<CropRect>,
        output: Option<(&Engine, Option<&OutputTransform>)>,
        cancelled: &AtomicBool,
        quantize: impl Fn([f64; 3]) -> P + Sync,
    ) -> Option<ImageBuffer<P, Vec<P::Subpixel>>> {
        if cancelled.load(Ordering::Relaxed) {
            return None;
        }
        let crop = self.resolve_crop(rotation, crop).ok()?;
        let rect = crop.unwrap_or_else(|| self.rotated_full_rect(rotation));
        let max_side = max_side.max(1);
        let spatial = output.is_some_and(|(engine, _)| engine.has_spatial_effects());
        let longest_side = rect.width.max(rect.height);
        let unsharp = output.is_some_and(|(engine, _)| engine.unsharp_mask().is_some());
        let develop = |rgb| match output {
            Some((engine, Some(transform))) => {
                engine.print_negative_with_output(engine.develop_negative(rgb), None, transform)
            }
            Some((engine, None)) => engine.pixel(rgb),
            None => rgb.map(encode_srgb),
        };
        if !spatial && !unsharp && longest_side <= max_side {
            return render_pixels(rect.width, rect.height, cancelled, |x, y| {
                let rgb = linear_pixel(&self.linear, rotation, rect.x + x, rect.y + y);
                quantize(develop(rgb.map(f64::from)))
            });
        }

        let (width, height) = rect.thumbnail_dimensions(max_side.min(longest_side));
        if let Some((engine, transform)) = output {
            let preview_pixel_um = self.full_pixel_size_um(engine)
                * (f64::from(longest_side) / f64::from(width.max(height)));
            let densities = if u64::from(width) * u64::from(height) <= MAX_CACHED_PREVIEW_PIXELS {
                Some(self.preview_densities(max_side, rotation, crop, rect, engine, cancelled)?)
            } else if spatial || unsharp {
                Some(Arc::new(self.spatial_preview_densities(
                    max_side, rotation, crop, rect, engine, cancelled,
                )?))
            } else {
                None
            };
            if let Some(densities) = densities {
                return render_preview_densities(
                    (engine, transform),
                    rect,
                    (width, height),
                    preview_pixel_um,
                    densities,
                    cancelled,
                    quantize,
                );
            }
        }
        let thumbnail = self.downsample(max_side, rotation, crop, rect, cancelled)?;
        render_pixels(width, height, cancelled, |x, y| {
            quantize(develop(thumbnail[(x, y)].0.map(f64::from)))
        })
    }

    pub fn preview_region(
        &self,
        rotation: Rotation,
        crop: Option<CropRect>,
        region: PreviewRegion,
        engine: Option<&Engine>,
        cancelled: &AtomicBool,
    ) -> Option<RgbaImage> {
        let grid = self.preview_grid(rotation, crop, region.stride, cancelled)?;
        let dims = grid.dimensions();
        let Some(interior) = region.interior(dims) else {
            return Some(RgbaImage::new(region.width, region.height));
        };
        if let Some(engine) =
            engine.filter(|e| e.has_spatial_effects() || e.unsharp_mask().is_some())
        {
            let plan = SpatialTilePlan::new(grid, self.full_pixel_size_um(engine), engine);
            return self.render_spatial_preview(plan, interior, region, engine, cancelled);
        }
        render_linear_display(region.width, region.height, engine, cancelled, |x, y| {
            let (x, y) = region.coordinate(x, y, dims);
            grid.sample(&self.linear, x, y)
        })
    }

    fn preview_grid(
        &self,
        rotation: Rotation,
        crop: Option<CropRect>,
        stride: u32,
        cancelled: &AtomicBool,
    ) -> Option<SampleGrid> {
        check_cancelled(cancelled).ok()?;
        if stride == 0 {
            return None;
        }
        let crop = self
            .resolve_crop(rotation, crop)
            .ok()?
            .unwrap_or_else(|| self.rotated_full_rect(rotation));
        Some(SampleGrid {
            rotation,
            crop,
            stride,
        })
    }

    pub(crate) fn preview_region_padding(
        &self,
        rotation: Rotation,
        crop: CropRect,
        stride: u32,
        engine: &Engine,
    ) -> u32 {
        let grid = SampleGrid {
            rotation,
            crop,
            stride,
        };
        SpatialTilePlan::new(grid, self.full_pixel_size_um(engine), engine).total_pad()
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
        let spatial = engine.filter(|e| e.has_spatial_effects() || e.unsharp_mask().is_some());
        let Some(engine) = spatial
            .filter(|_| regions.len() > 1 && regions.iter().all(|r| r.stride == regions[0].stride))
        else {
            return regions
                .iter()
                .map(|&r| self.preview_region(rotation, crop, r, engine, cancelled))
                .collect();
        };
        let grid = self.preview_grid(rotation, crop, regions[0].stride, cancelled)?;
        let plan = SpatialTilePlan::new(grid, self.full_pixel_size_um(engine), engine);
        let dims = grid.dimensions();
        let mut images = vec![None; regions.len()];
        let mut interiors = Vec::with_capacity(regions.len());
        for (i, &region) in regions.iter().enumerate() {
            if let Some(interior) = region.interior(dims) {
                interiors.push((i, interior));
            } else {
                images[i] = Some(RgbaImage::new(region.width, region.height));
            }
        }

        let pad = plan.total_pad();
        let local_pad = plan.local_pad();
        let padded_pixels = |rect: CropRect| rect.padded(pad, dims).pixels();
        let materialized_pixels = |rect: CropRect| rect.padded(local_pad, dims).pixels();
        if let Some(union) = interiors
            .iter()
            .map(|&(_, rect)| rect)
            .reduce(CropRect::union)
            && materialized_pixels(union) > MAX_BATCH_MATERIALIZED_PIXELS
        {
            // Keep adjacent rows together when the viewport exceeds the batch limit.
            interiors.sort_by_key(|&(_, rect)| (rect.y, rect.x));
        }
        let mut remaining = interiors.as_slice();
        while let Some(&(_, first)) = remaining.first() {
            let mut union = first;
            let mut individual_pixels = u128::from(padded_pixels(first));
            let mut count = 1;
            for &(_, rect) in &remaining[1..] {
                let candidate = union.union(rect);
                if materialized_pixels(candidate) > MAX_BATCH_MATERIALIZED_PIXELS {
                    break;
                }
                union = candidate;
                individual_pixels += u128::from(padded_pixels(rect));
                count += 1;
            }
            let (group, rest) = remaining.split_at(count);
            remaining = rest;
            if count > 1 && u128::from(padded_pixels(union)) * 4 <= individual_pixels * 3 {
                let union_region = PreviewRegion {
                    x: i64::from(union.x),
                    y: i64::from(union.y),
                    width: union.width,
                    height: union.height,
                    stride: grid.stride,
                };
                let rendered =
                    self.render_spatial_preview(plan, union, union_region, engine, cancelled)?;
                for &(i, _) in group {
                    let region = regions[i];
                    images[i] = Some(render_rgba(
                        region.width,
                        region.height,
                        cancelled,
                        |x, y| {
                            let (x, y) = region.coordinate(x, y, dims);
                            rendered[(x - union.x, y - union.y)].0
                        },
                    )?);
                }
            } else {
                for &(i, rect) in group {
                    images[i] = Some(
                        self.render_spatial_preview(plan, rect, regions[i], engine, cancelled)?,
                    );
                }
            }
        }
        images.into_iter().collect()
    }

    fn render_spatial_preview(
        &self,
        plan: SpatialTilePlan,
        interior: CropRect,
        region: PreviewRegion,
        engine: &Engine,
        cancelled: &AtomicBool,
    ) -> Option<RgbaImage> {
        let dims = plan.grid.dimensions();
        let tile = self.develop_spatial_tile(
            plan,
            interior.padded(plan.scan_pad, dims),
            engine,
            cancelled,
            true,
        )?;
        if let Some(mask) = plan.unsharp {
            let pixels = tile.sharpen(interior, mask, engine, None, cancelled)?;
            return render_display(region.width, region.height, cancelled, |x, y| {
                let (x, y) = region.coordinate(x, y, dims);
                encode_scan(pixels[interior.pixel_index(x, y)])
            });
        }
        render_display(region.width, region.height, cancelled, |x, y| {
            let (x, y) = region.coordinate(x, y, dims);
            tile.render(engine, x, y)
        })
    }

    fn sample_grid(
        &self,
        grid: SampleGrid,
        rect: CropRect,
        cancelled: &AtomicBool,
    ) -> Option<Vec<[f64; 3]>> {
        check_cancelled(cancelled).ok()?;
        let mut samples = vec![[0.0; 3]; rect.width as usize * rect.height as usize];
        samples
            .par_chunks_exact_mut(rect.width as usize)
            .zip((rect.y..rect.y + rect.height).into_par_iter())
            .try_for_each(|(row, y)| {
                check_cancelled(cancelled)?;
                for (pixel, x) in row.iter_mut().zip(rect.x..rect.x + rect.width) {
                    *pixel = grid.sample(&self.linear, x, y);
                }
                Ok::<_, ()>(())
            })
            .ok()?;
        Some(samples)
    }

    #[cfg(test)]
    fn develop_tile_negative(
        &self,
        plan: SpatialTilePlan,
        enlarger_rect: CropRect,
        engine: &Engine,
        cancelled: &AtomicBool,
        cache_negative: bool,
    ) -> Option<Arc<Vec<[f64; 3]>>> {
        let mut cam_cache = BlockSampleCache::default();
        self.develop_tile_negative_with_caches(
            plan,
            enlarger_rect,
            engine,
            cancelled,
            cache_negative,
            &mut cam_cache,
            &mut || {},
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn develop_tile_negative_with_caches(
        &self,
        plan: SpatialTilePlan,
        enlarger_rect: CropRect,
        engine: &Engine,
        cancelled: &AtomicBool,
        cache_negative: bool,
        cam_cache: &mut BlockSampleCache,
        on_step: &mut dyn FnMut(),
    ) -> Option<Arc<Vec<[f64; 3]>>> {
        let grid = plan.grid;
        let (width, height) = grid.dimensions();
        let key =
            (cache_negative && enlarger_rect.pixels() <= MAX_CACHED_DETAIL_PIXELS).then(|| {
                DetailNegativeKey {
                    grid,
                    enlarger_rect,
                    negative: engine.negative_key(),
                }
            });
        if let Some(key) = key {
            let mut cache = self.detail_negatives.lock().unwrap();
            check_cancelled(cancelled).ok()?;
            if let Some(densities) = cache.lookup(key) {
                return Some(densities);
            }
        }
        let densities = if plan.camera_pad > 0 {
            let post_cam_rect = enlarger_rect.padded(plan.post_camera_neg_pad, (width, height));
            let post_cam_arr = [
                post_cam_rect.x,
                post_cam_rect.y,
                post_cam_rect.width,
                post_cam_rect.height,
            ];
            let raw = engine.diffuse_camera_windowed_with_progress_cancellable(
                post_cam_arr,
                [width, height],
                plan.pixel_um,
                cancelled,
                |win, cancelled| {
                    cam_cache.prepare_window(win, cancelled, |bx, by, _, cancelled, cache| {
                        let x0 = bx * SAMPLE_BLOCK_SIDE;
                        let y0 = by * SAMPLE_BLOCK_SIDE;
                        let bw = (width - x0).min(SAMPLE_BLOCK_SIDE);
                        let bh = (height - y0).min(SAMPLE_BLOCK_SIDE);
                        let mut samples = vec![[0.0; 3]; bw as usize * bh as usize];
                        samples
                            .par_chunks_exact_mut(bw as usize)
                            .enumerate()
                            .try_for_each(|(dy, row)| {
                                check_cancelled(cancelled)?;
                                let gy = y0 + dy as u32;
                                for (dx, dst) in row.iter_mut().enumerate() {
                                    *dst = engine.film_raw_exposure(grid.sample(
                                        &self.linear,
                                        x0 + dx as u32,
                                        gy,
                                    ));
                                }
                                Ok::<_, ()>(())
                            })
                            .ok()?;
                        cache.entries.push(SampleBlockEntry {
                            bx,
                            by,
                            stride: bw,
                            samples: Arc::new(samples),
                        });
                        Some(())
                    })
                },
                |win, sx, sy| win.sample(sx, sy),
                on_step,
            )?;
            Arc::new(engine.develop_post_camera_tile_with_progress_cancellable(
                raw,
                post_cam_arr,
                [
                    enlarger_rect.x,
                    enlarger_rect.y,
                    enlarger_rect.width,
                    enlarger_rect.height,
                ],
                plan.pixel_um,
                grid.origin(0, 0),
                cancelled,
                on_step,
            )?)
        } else {
            let neg_rect = enlarger_rect.padded(plan.post_camera_neg_pad, (width, height));
            let densities = self.sample_grid(grid, neg_rect, cancelled)?;
            let out = Arc::new(engine.develop_negative_tile_cancellable(
                densities,
                [neg_rect.x, neg_rect.y, neg_rect.width, neg_rect.height],
                [
                    enlarger_rect.x,
                    enlarger_rect.y,
                    enlarger_rect.width,
                    enlarger_rect.height,
                ],
                [width, height],
                plan.pixel_um,
                grid.origin(0, 0),
                cancelled,
            )?);
            on_step();
            out
        };
        if let Some(key) = key {
            self.detail_negatives
                .lock()
                .unwrap()
                .publish(key, &densities, cancelled);
        }
        Some(densities)
    }

    fn develop_spatial_tile(
        &self,
        plan: SpatialTilePlan,
        interior: CropRect,
        engine: &Engine,
        cancelled: &AtomicBool,
        cache_negative: bool,
    ) -> Option<SpatialTile> {
        let mut caches = TileSampleCaches::default();
        self.develop_spatial_tile_with_caches(
            plan,
            interior,
            engine,
            cancelled,
            cache_negative,
            &mut caches,
            &mut || {},
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn develop_spatial_tile_with_caches(
        &self,
        plan: SpatialTilePlan,
        interior: CropRect,
        engine: &Engine,
        cancelled: &AtomicBool,
        cache_negative: bool,
        caches: &mut TileSampleCaches,
        on_step: &mut dyn FnMut(),
    ) -> Option<SpatialTile> {
        let grid = plan.grid;
        let dims = grid.dimensions();
        let (width, height) = dims;
        let stage = if engine.has_active_enlarger_diffusion() {
            let enlarger_rect = interior.padded(plan.enlarger_pad, dims);
            let print_raw = if enlarger_rect.pixels() <= MAX_MATERIALIZED_ENLARGER_PIXELS {
                // A previous streamed tile may have left print exposures cached.
                caches.print_raw.entries.clear();
                let densities = self.develop_tile_negative_with_caches(
                    plan,
                    enlarger_rect,
                    engine,
                    cancelled,
                    cache_negative,
                    &mut caches.cam_raw,
                    on_step,
                )?;
                let out = engine.expose_and_diffuse_print_owned_cancellable(
                    densities,
                    [
                        enlarger_rect.x,
                        enlarger_rect.y,
                        enlarger_rect.width,
                        enlarger_rect.height,
                    ],
                    [interior.x, interior.y, interior.width, interior.height],
                    [dims.0, dims.1],
                    plan.pixel_um,
                    cancelled,
                )?;
                on_step();
                out
            } else {
                let cam_cache = &mut caches.cam_raw;
                let print_cache = &mut caches.print_raw;
                let total_cols = width.div_ceil(SAMPLE_BLOCK_SIDE);
                engine.diffuse_enlarger_windowed_with_progress_cancellable(
                    [interior.x, interior.y, interior.width, interior.height],
                    [dims.0, dims.1],
                    plan.pixel_um,
                    cancelled,
                    |win, cancelled| {
                        print_cache.prepare_window(
                            win,
                            cancelled,
                            |bx, by, bx1, cancelled, cache| {
                                let y0 = by * SAMPLE_BLOCK_SIDE;
                                let bh = (height - y0).min(SAMPLE_BLOCK_SIDE);
                                if !engine.has_active_film_spatial_effects() {
                                    let x0 = bx * SAMPLE_BLOCK_SIDE;
                                    let bw = (width - x0).min(SAMPLE_BLOCK_SIDE);
                                    let mut samples = vec![[0.0; 3]; bw as usize * bh as usize];
                                    samples
                                        .par_chunks_exact_mut(bw as usize)
                                        .enumerate()
                                        .try_for_each(|(dy, row)| {
                                            check_cancelled(cancelled)?;
                                            let gy = y0 + dy as u32;
                                            for (dx, dst) in row.iter_mut().enumerate() {
                                                let density = engine.develop_negative(grid.sample(
                                                    &self.linear,
                                                    x0 + dx as u32,
                                                    gy,
                                                ));
                                                *dst =
                                                    engine.print_linear_exposure(density).expect(
                                                        "enlarger diffusion requires Print stage",
                                                    );
                                            }
                                            Ok::<_, ()>(())
                                        })
                                        .ok()?;
                                    cache.entries.push(SampleBlockEntry {
                                        bx,
                                        by,
                                        stride: bw,
                                        samples: Arc::new(samples),
                                    });
                                    return Some(());
                                }

                                // Group up to 3 missing horizontal blocks into one negative pass when
                                // camera OLS isn't active, amortizing halation/DIR halos across blocks.
                                let max_span = if plan.camera_pad > 0 { 1 } else { 3 };
                                let mut bx_end = bx + 1;
                                while bx_end < total_cols
                                    && bx_end <= bx1
                                    && bx_end - bx < max_span
                                    && !cache.contains(bx_end, by)
                                {
                                    bx_end += 1;
                                }
                                let x0 = bx * SAMPLE_BLOCK_SIDE;
                                let x1 = (bx_end * SAMPLE_BLOCK_SIDE).min(width);
                                let strip_w = x1 - x0;
                                let strip_rect = CropRect {
                                    x: x0,
                                    y: y0,
                                    width: strip_w,
                                    height: bh,
                                };
                                let densities = self.develop_tile_negative_with_caches(
                                    plan,
                                    strip_rect,
                                    engine,
                                    cancelled,
                                    false,
                                    cam_cache,
                                    &mut || {},
                                )?;
                                let mut strip_raw = Arc::unwrap_or_clone(densities);
                                engine.map_print_linear_exposure_in_place(
                                    &mut strip_raw,
                                    cancelled,
                                )?;

                                if bx_end - bx == 1 {
                                    cache.entries.push(SampleBlockEntry {
                                        bx,
                                        by,
                                        stride: strip_w,
                                        samples: Arc::new(strip_raw),
                                    });
                                } else {
                                    for cur_bx in bx..bx_end {
                                        let sub_x0 = (cur_bx - bx) * SAMPLE_BLOCK_SIDE;
                                        let sub_w = (x1 - cur_bx * SAMPLE_BLOCK_SIDE)
                                            .min(SAMPLE_BLOCK_SIDE);
                                        let mut block_vec =
                                            Vec::with_capacity(sub_w as usize * bh as usize);
                                        for row in 0..bh as usize {
                                            let start = row * strip_w as usize + sub_x0 as usize;
                                            block_vec.extend_from_slice(
                                                &strip_raw[start..start + sub_w as usize],
                                            );
                                        }
                                        cache.entries.push(SampleBlockEntry {
                                            bx: cur_bx,
                                            by,
                                            stride: sub_w,
                                            samples: Arc::new(block_vec),
                                        });
                                    }
                                }
                                Some(())
                            },
                        )
                    },
                    |win, sx, sy| win.sample(sx, sy),
                    on_step,
                )?
            };
            SpatialTileStage::PrintRaw(print_raw)
        } else {
            let densities = self.develop_tile_negative_with_caches(
                plan,
                interior,
                engine,
                cancelled,
                cache_negative,
                &mut caches.cam_raw,
                on_step,
            )?;
            SpatialTileStage::Negative(densities)
        };
        let glare = grid.print_glare(engine, interior, cancelled)?;
        on_step();
        Some(SpatialTile {
            rect: interior,
            stage,
            glare,
        })
    }

    #[allow(clippy::too_many_arguments)]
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
    pub(crate) fn export_checked(
        &self,
        path: &Path,
        engine: &Engine,
        format: ExportFormat,
        color_space: OutputColorSpace,
        rotation: Rotation,
        crop: Option<CropRect>,
        replace_existing: bool,
        progress: &ExportProgress,
        before_commit: impl FnOnce() -> Result<(), String>,
    ) -> Result<(), ExportError> {
        if !format.accepts(path) {
            return Err(ExportError::Other(format.extension_error().into()));
        }
        let rect = self
            .resolve_crop(rotation, crop)?
            .unwrap_or_else(|| self.rotated_full_rect(rotation));
        if format == ExportFormat::Jpeg && rect.width.max(rect.height) > u32::from(u16::MAX) {
            return Err(ExportError::Other(
                "JPEG 的宽和高不能超过 65535 像素".into(),
            ));
        }
        persist_export(
            path,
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
        let transform = engine.output_transform(color_space, !format.is_linear());
        let profile = || {
            output_profile(color_space, format.is_linear())
                .encode()
                .map_err(|e| e.to_string())
        };
        let exif = ExportExif::new(
            &self.exif,
            rect.width,
            rect.height,
            color_space == OutputColorSpace::Srgb && !format.is_linear(),
        );
        CancellableWriter::encode(writer, progress, |writer| match format {
            ExportFormat::Tiff16 => {
                let rgb = self.render_export(
                    rotation,
                    rect,
                    engine,
                    &transform,
                    progress,
                    directory,
                    |v| (65535. * v.clamp(0., 1.)).round() as u16,
                )?;
                exif.write_tiff::<RGB16>(writer, &profile()?, rgb.as_raw())
                    .map_err(|e| e.to_string())
            }
            ExportFormat::Tiff32F => {
                let rgb = self.render_export(
                    rotation,
                    rect,
                    engine,
                    &transform,
                    progress,
                    directory,
                    |v| v as f32,
                )?;
                validate_float_export(&rgb)?;
                exif.write_tiff::<RGB32Float>(writer, &profile()?, rgb.as_raw())
                    .map_err(|e| e.to_string())
            }
            ExportFormat::Exr => {
                let rgb = self.render_export(
                    rotation,
                    rect,
                    engine,
                    &transform,
                    progress,
                    directory,
                    |v| v as f32,
                )?;
                validate_float_export(&rgb)?;
                openexr::encode(writer, &rgb, color_space)
            }
            ExportFormat::Jpeg => {
                let rgb = self.render_export(
                    rotation,
                    rect,
                    engine,
                    &transform,
                    progress,
                    directory,
                    |v| (255. * v.clamp(0., 1.)).round() as u8,
                )?;
                let mut encoder = JpegEncoder::new_with_quality(writer, 95);
                encoder
                    .set_icc_profile(profile()?)
                    .map_err(|e| e.to_string())?;
                encoder
                    .set_exif_metadata(exif.jpeg_metadata()?)
                    .map_err(|e| e.to_string())?;
                encoder.encode_image(&rgb).map_err(|e| e.to_string())
            }
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn render_export<T: image::Primitive + Send>(
        &self,
        rotation: Rotation,
        rect: CropRect,
        engine: &Engine,
        transform: &OutputTransform,
        progress: &ExportProgress,
        directory: &Path,
        quantize: impl Fn(f64) -> T + Sync,
    ) -> Result<ImageBuffer<Rgb<T>, Vec<T>>, String>
    where
        Rgb<T>: image::Pixel<Subpixel = T>,
    {
        let mut output = ImageBuffer::new(rect.width, rect.height);
        let row_samples = rect.width as usize * 3;
        let grid = SampleGrid {
            rotation,
            crop: rect,
            stride: 1,
        };
        let output_samples: &mut [T] = output.as_mut();
        if engine.has_spatial_effects() || engine.unsharp_mask().is_some() {
            self.render_spatial_export(
                grid,
                engine,
                transform,
                progress,
                directory,
                &quantize,
                output_samples,
            )?;
            return Ok(output);
        }
        output_samples
            .par_chunks_exact_mut(row_samples)
            .enumerate()
            .try_for_each(|(y, output)| {
                progress.check_cancelled()?;
                for (dst, x) in output.as_chunks_mut::<3>().0.iter_mut().zip(0..rect.width) {
                    let rgb = grid.sample(&self.linear, x, y as u32);
                    let density = engine.develop_negative(rgb);
                    let samples = engine.print_negative_with_output(density, None, transform);
                    *dst = samples.map(&quantize);
                }
                progress.rows.fetch_add(1, Ordering::Relaxed);
                Ok::<_, String>(())
            })?;
        progress.check_cancelled()?;
        Ok(output)
    }

    #[allow(clippy::too_many_arguments)]
    fn render_full_frame_diffusion_export<T: Copy + Send>(
        &self,
        plan: SpatialTilePlan,
        [camera_steps, enlarger_steps]: [u64; 2],
        engine: &Engine,
        transform: &OutputTransform,
        progress: &ExportProgress,
        quantize: &(impl Fn(f64) -> T + Sync),
        output: &mut [T],
    ) -> Result<(), String> {
        const ROWS_PER_CHUNK: u32 = 64;

        let grid = plan.grid;
        let (width, height) = grid.dimensions();
        let rect = CropRect::full(width, height);
        let frame = [0, 0, width, height];
        let dims = [width, height];
        let film_spatial = engine.has_active_film_spatial_effects();
        let row_groups = u64::from(height.div_ceil(ROWS_PER_CHUNK));
        progress.set_work_total(
            2 * row_groups
                + camera_steps
                + enlarger_steps
                + 3 * u64::from(film_spatial)
                + u64::from(enlarger_steps > 0)
                + u64::from(plan.unsharp.is_some())
                + 1, // glare
        );
        let cancelled = &progress.cancelled;
        let mut on_step = || progress.add_work(1);
        let cancelled_error = || CANCELLED.to_owned();

        let mut raw = vec![[0.0; 3]; rect.pixels() as usize];
        raw.par_chunks_mut(width as usize * ROWS_PER_CHUNK as usize)
            .enumerate()
            .try_for_each(|(group, pixels)| {
                let y0 = group as u32 * ROWS_PER_CHUNK;
                for (dy, row) in pixels.chunks_exact_mut(width as usize).enumerate() {
                    check_cancelled(cancelled)?;
                    for (x, dst) in row.iter_mut().enumerate() {
                        let rgb = grid.sample(&self.linear, x as u32, y0 + dy as u32);
                        *dst = if film_spatial {
                            engine.film_raw_exposure(rgb)
                        } else {
                            engine.develop_negative(rgb)
                        };
                    }
                }
                progress.add_work(1);
                Ok::<_, ()>(())
            })
            .map_err(|()| cancelled_error())?;

        if camera_steps > 0 {
            engine
                .apply_full_frame_camera_diffusion(
                    &mut raw,
                    dims,
                    plan.pixel_um,
                    cancelled,
                    &mut on_step,
                )
                .ok_or_else(cancelled_error)?;
        }
        if film_spatial {
            raw = engine
                .develop_post_camera_tile_with_progress_cancellable(
                    raw,
                    frame,
                    frame,
                    plan.pixel_um,
                    grid.origin(0, 0),
                    cancelled,
                    &mut on_step,
                )
                .ok_or_else(cancelled_error)?;
        }
        let stage = if enlarger_steps > 0 {
            engine
                .apply_full_frame_enlarger_diffusion(
                    &mut raw,
                    dims,
                    plan.pixel_um,
                    cancelled,
                    &mut on_step,
                )
                .ok_or_else(cancelled_error)?;
            SpatialTileStage::PrintRaw(raw)
        } else {
            SpatialTileStage::Negative(Arc::new(raw))
        };
        let glare = grid
            .print_glare(engine, rect, cancelled)
            .ok_or_else(cancelled_error)?;
        on_step();
        let tile = SpatialTile { rect, stage, glare };
        let mut rows: Vec<_> = output.chunks_exact_mut(width as usize * 3).collect();
        Self::encode_spatial_export_tile(
            plan, rect, tile, engine, transform, progress, quantize, &mut rows,
        )?;
        progress.check_work_complete()?;
        progress.rows.store(height, Ordering::Relaxed);
        Ok(())
    }

    fn prepare_print_exposure_scratch<'a>(
        &self,
        directory: &'a Path,
        plan: SpatialTilePlan,
        rects: impl Iterator<Item = CropRect>,
        engine: &Engine,
        progress: &ExportProgress,
    ) -> Result<PrintExposureScratch<'a>, String> {
        let file = tempfile::tempfile_in(directory)
            .map_err(|error| PrintExposureScratch::io_error(directory, error))?;
        let mut scratch = PrintExposureScratch {
            file: Mutex::new(file),
            directory,
            dims: plan.grid.dimensions(),
        };
        let mut cache = BlockSampleCache::default();
        for rect in rects {
            let mut densities = Arc::unwrap_or_clone(
                self.develop_tile_negative_with_caches(
                    plan,
                    rect,
                    engine,
                    &progress.cancelled,
                    false,
                    &mut cache,
                    &mut || progress.add_work(1),
                )
                .ok_or_else(|| CANCELLED.to_owned())?,
            );
            engine
                .map_print_linear_exposure_in_place(&mut densities, &progress.cancelled)
                .ok_or_else(|| CANCELLED.to_owned())?;
            scratch.write_tile(rect, &densities, progress)?;
            progress.add_work(1);
        }
        Ok(scratch)
    }

    #[allow(clippy::too_many_arguments)]
    fn render_spatial_export<T: Copy + Send>(
        &self,
        grid: SampleGrid,
        engine: &Engine,
        transform: &OutputTransform,
        progress: &ExportProgress,
        directory: &Path,
        quantize: &(impl Fn(f64) -> T + Sync),
        output: &mut [T],
    ) -> Result<(), String> {
        let crop = grid.crop;
        let dims = grid.dimensions();
        let full_dims = [crop.width, crop.height];
        let plan = SpatialTilePlan::new(grid, self.full_pixel_size_um(engine), engine);
        let total_pad = plan.total_pad();
        let local_pad = plan.local_pad();
        let diffusion_pad = plan.camera_pad.max(plan.enlarger_pad);
        let single_pass_fits = engine.fits_single_pass_spatial_export(
            full_dims,
            plan.pixel_um,
            TILE_SCRATCH_BUDGET_BYTES,
        );
        if !single_pass_fits && diffusion_pad > 0 {
            let live_image_bytes = std::mem::size_of_val(self.linear.as_raw().as_slice()) as u64
                + std::mem::size_of_val(output) as u64;
            let budget = full_frame_scratch_budget(available_export_memory(), live_image_bytes);
            if let Some(diffusion_steps) =
                engine.full_frame_diffusion_export_steps(full_dims, plan.pixel_um, budget)
            {
                return self.render_full_frame_diffusion_export(
                    plan,
                    diffusion_steps,
                    engine,
                    transform,
                    progress,
                    quantize,
                    output,
                );
            }
        }
        let separate_optical_stages =
            !single_pass_fits && plan.camera_pad > 0 && plan.enlarger_pad > 0;
        let [tile_width, tile_height] = if diffusion_pad > 0 && !single_pass_fits {
            plan.optical_export_tile_dims(engine, separate_optical_stages)
        } else if !single_pass_fits && local_pad >= 256 && crop.width <= 8192 {
            // Wide IIR halos (halation/scatter/DIR) without optical diffusion avoid
            // horizontal halo duplication by rendering full-width horizontal bands.
            [crop.width, crop.height.min(1024)]
        } else {
            let base = (total_pad.saturating_mul(2)).clamp(512, 2048);
            let tile_side = |size: u32| {
                if size <= base
                    || local_pad >= size.saturating_sub(base)
                    || (single_pass_fits && diffusion_pad.saturating_mul(3) >= size)
                {
                    size
                } else {
                    base
                }
            };
            [tile_side(crop.width), tile_side(crop.height)]
        };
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
            progress.check_cancelled()?;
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

        // Compute fine-grained work total so UI progress ticks smoothly within tiles.
        let neg_steps = |rect: CropRect| -> u64 {
            if plan.camera_pad > 0 {
                let post_cam = rect.padded(plan.post_camera_neg_pad, dims);
                engine.camera_diffusion_progress_steps(
                    [post_cam.width, post_cam.height],
                    full_dims,
                    plan.pixel_um,
                ) + 3
            } else {
                1
            }
        };
        let total_work: u64 = tiles
            .iter()
            .map(|(interior, _)| {
                let scan_rect = interior.padded(plan.scan_pad, dims);
                let stage_steps = if separate_optical_stages {
                    neg_steps(*interior)
                        + 1 // linear print exposure and scratch write
                        + engine.enlarger_diffusion_progress_steps(
                            [scan_rect.width, scan_rect.height], full_dims, plan.pixel_um,
                        )
                } else if engine.has_active_enlarger_diffusion() {
                    let enlarger_rect = scan_rect.padded(plan.enlarger_pad, dims);
                    if enlarger_rect.pixels() <= MAX_MATERIALIZED_ENLARGER_PIXELS {
                        neg_steps(enlarger_rect) + 1
                    } else {
                        engine.enlarger_diffusion_progress_steps(
                            [scan_rect.width, scan_rect.height],
                            full_dims,
                            plan.pixel_um,
                        )
                    }
                } else {
                    neg_steps(scan_rect)
                };
                stage_steps
                    + 1 // glare
                    + u64::from(plan.unsharp.is_some())
                    + u64::from(interior.height.div_ceil(64))
            })
            .sum();
        progress.set_work_total(total_work.max(1));

        let print_scratch = separate_optical_stages
            .then(|| {
                self.prepare_print_exposure_scratch(
                    directory,
                    plan,
                    tiles.iter().map(|(rect, _)| *rect),
                    engine,
                    progress,
                )
            })
            .transpose()?;

        // Developed pixels, DIR silver densities, and filter scratch. Limit
        // concurrent tiles according to their actual materialized + FFT footprint.
        let (_, tile_bytes) =
            plan.export_tile_scratch(engine, [tile_width, tile_height], separate_optical_stages);
        let workers = (TILE_SCRATCH_BUDGET_BYTES / tile_bytes).max(1) as usize;
        let run_one_tile = |(interior, rows): &mut (CropRect, Vec<&mut [T]>),
                            caches: &mut TileSampleCaches|
         -> Result<(), String> {
            progress.check_cancelled()?;
            let scan_rect = interior.padded(plan.scan_pad, dims);
            let tile = if let Some(scratch) = &print_scratch {
                scratch.diffuse_tile(plan, scan_rect, engine, progress, &mut caches.print_raw)?
            } else {
                self.develop_spatial_tile_with_caches(
                    plan,
                    scan_rect,
                    engine,
                    &progress.cancelled,
                    false,
                    caches,
                    &mut || progress.add_work(1),
                )
                .ok_or_else(|| CANCELLED.to_owned())?
            };
            Self::encode_spatial_export_tile(
                plan, *interior, tile, engine, transform, progress, quantize, rows,
            )?;
            let band = interior.y as usize / tile_height as usize;
            if tiles_left_in_band[band].fetch_sub(1, Ordering::Relaxed) == 1 {
                progress.rows.fetch_add(interior.height, Ordering::Relaxed);
            }
            Ok(())
        };

        if workers == 1 {
            // Reuse sample blocks across adjacent tiles when the memory budget
            // calls for one tile at a time.
            let mut shared_caches = TileSampleCaches::default();
            for tile in &mut tiles {
                run_one_tile(tile, &mut shared_caches)?;
            }
        } else {
            for batch in tiles.chunks_mut(workers) {
                batch
                    .par_iter_mut()
                    .try_for_each(|tile| run_one_tile(tile, &mut TileSampleCaches::default()))?;
            }
        }
        progress.check_work_complete()
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_spatial_export_tile<T: Copy + Send>(
        plan: SpatialTilePlan,
        interior: CropRect,
        tile: SpatialTile,
        engine: &Engine,
        transform: &OutputTransform,
        progress: &ExportProgress,
        quantize: &(impl Fn(f64) -> T + Sync),
        rows: &mut [&mut [T]],
    ) -> Result<(), String> {
        let tile = if let Some(mask) = plan.unsharp {
            let pixels = tile
                .sharpen(interior, mask, engine, Some(transform), &progress.cancelled)
                .ok_or_else(|| CANCELLED.to_owned())?;
            progress.add_work(1);
            ExportTile::Sharpened(pixels)
        } else {
            ExportTile::Unsharpened(tile)
        };
        rows.par_chunks_mut(64)
            .enumerate()
            .try_for_each(|(chunk_idx, row_group)| {
                progress.check_cancelled()?;
                let y0 = interior.y + (chunk_idx * 64) as u32;
                for (dy, row) in row_group.iter_mut().enumerate() {
                    let y = y0 + dy as u32;
                    for (x, dst) in (interior.x..interior.x + interior.width)
                        .zip(row.as_chunks_mut::<3>().0.iter_mut())
                    {
                        let samples = match &tile {
                            ExportTile::Sharpened(pixels) => {
                                transform.encode_rgb(pixels[interior.pixel_index(x, y)])
                            }
                            ExportTile::Unsharpened(tile) => {
                                tile.export_pixel(engine, transform, x, y)
                            }
                        };
                        *dst = samples.map(quantize);
                    }
                }
                progress.add_work(1);
                Ok::<_, String>(())
            })?;
        Ok(())
    }
}

fn validate_float_export(rgb: &Rgb32FImage) -> Result<(), String> {
    if rgb.as_raw().par_iter().any(|value| !value.is_finite()) {
        Err("导出包含非有限的颜色值".into())
    } else {
        Ok(())
    }
}

fn render_preview_densities<P: Pixel<Subpixel: Send>>(
    (engine, transform): (&Engine, Option<&OutputTransform>),
    crop: CropRect,
    (width, height): (u32, u32),
    pixel_um: f64,
    densities: Arc<Vec<[f64; 3]>>,
    cancelled: &AtomicBool,
    quantize: impl Fn([f64; 3]) -> P + Sync,
) -> Option<ImageBuffer<P, Vec<P::Subpixel>>> {
    if cancelled.load(Ordering::Relaxed) {
        return None;
    }
    let glare = engine.print_glare_field_cancellable(
        SpatialOrigin {
            x: crop.x,
            y: crop.y,
            coord_step: 1,
        },
        [width, height],
        0..width,
        0..height,
        cancelled,
    )?;
    let stage = if engine.has_active_enlarger_diffusion() {
        SpatialTileStage::PrintRaw(engine.expose_and_diffuse_print_cancellable(
            &densities,
            [0, 0, width, height],
            [0, 0, width, height],
            [width, height],
            pixel_um,
            cancelled,
        )?)
    } else {
        SpatialTileStage::Negative(densities)
    };
    let rect = CropRect::full(width, height);
    let tile = SpatialTile { rect, stage, glare };
    if let Some((sigma, amount)) = engine.unsharp_mask() {
        let scale = f64::from(width.max(height)) / f64::from(crop.width.max(crop.height));
        let pixels = tile.sharpen(rect, (sigma * scale, amount), engine, transform, cancelled)?;
        return render_pixels(width, height, cancelled, |x, y| {
            let pixel = pixels[rect.pixel_index(x, y)];
            quantize(match transform {
                Some(transform) => transform.encode_rgb(pixel),
                None => encode_scan(pixel),
            })
        });
    }
    render_pixels(width, height, cancelled, |x, y| {
        quantize(match transform {
            Some(transform) => tile.export_pixel(engine, transform, x, y),
            None => tile.render(engine, x, y),
        })
    })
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
    let boundary = |i, size, target| (u64::from(i) * u64::from(size) / u64::from(target)) as u32;
    let mut pixels = Rgb32FImage::new(width, height);
    let samples: &mut [f32] = pixels.as_mut();
    samples
        .par_chunks_exact_mut(width as usize * 3)
        .enumerate()
        .try_for_each(|(y, row)| {
            check_cancelled(cancelled)?;
            let y = y as u32;
            let top = rect.y + boundary(y, rect.height, height);
            let bottom = rect.y + boundary(y + 1, rect.height, height);
            for (x, pixel) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                let x = x as u32;
                let left = rect.x + boundary(x, rect.width, width);
                let right = rect.x + boundary(x + 1, rect.width, width);
                let sample = average_linear(linear, rotation, left, top, right, bottom);
                *pixel = sample.map(|value| value as f32);
            }
            Ok::<_, ()>(())
        })
        .ok()?;
    check_cancelled(cancelled).ok()?;
    Some(pixels)
}

fn average_linear(
    input: &Rgb32FImage,
    rotation: Rotation,
    left: u32,
    top: u32,
    right: u32,
    bottom: u32,
) -> [f64; 3] {
    let mut sum = [0.0; 3];
    for y in top..bottom {
        for x in left..right {
            let [r, g, b] = linear_pixel(input, rotation, x, y);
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
    render_pixels(width, height, cancelled, |x, y| {
        display_pixel(encoded_pixel(x, y))
    })
}

fn display_pixel(rgb: [f64; 3]) -> Rgba<u8> {
    let [r, g, b] = rgb.map(|v| (255.0 * v.clamp(0.0, 1.0)).round() as u8);
    Rgba([r, g, b, 255])
}

fn render_rgba(
    width: u32,
    height: u32,
    cancelled: &AtomicBool,
    pixel_at: impl Fn(u32, u32) -> [u8; 4] + Sync,
) -> Option<RgbaImage> {
    render_pixels(width, height, cancelled, |x, y| Rgba(pixel_at(x, y)))
}

fn render_pixels<P: Pixel<Subpixel: Send>>(
    width: u32,
    height: u32,
    cancelled: &AtomicBool,
    pixel_at: impl Fn(u32, u32) -> P + Sync,
) -> Option<ImageBuffer<P, Vec<P::Subpixel>>> {
    check_cancelled(cancelled).ok()?;
    let mut output = ImageBuffer::new(width, height);
    let samples: &mut [P::Subpixel] = output.as_mut();
    let channels = usize::from(P::CHANNEL_COUNT);
    samples
        .par_chunks_exact_mut(width as usize * channels)
        .enumerate()
        .try_for_each(|(y, row)| {
            check_cancelled(cancelled)?;
            for (x, pixel) in row.chunks_exact_mut(channels).enumerate() {
                pixel.copy_from_slice(pixel_at(x as u32, y as u32).channels());
            }
            Ok::<_, ()>(())
        })
        .ok()?;
    check_cancelled(cancelled).ok()?;
    Some(output)
}

#[cfg(test)]
mod tests;
