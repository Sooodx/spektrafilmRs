//! Spatial Render Pipeline: immutable stride-one input views, typed previews and exports.
//! Render requests own layout, spatial scheduling, and output transforms, but not file encoding.

use super::{
    Channels, CropRect, Engine, OutputColorSpace, OutputTransform, SpatialOrigin, check_cancelled,
    diffusion::{
        self, CoarseInput, DiffusionBudget, DiffusionCache, DiffusionError, DiffusionMode,
        DiffusionPlan, DiffusionSource, DiffusionSpec, DiffusionSupport, FarFieldContext,
        InPlaceDiffusionPlan, InternalBlockCache, MAX_CACHED_SAMPLE_BLOCKS, NearSourceScratch,
        OLS_TILE_HEIGHT, OLS_TILE_SIDE, PrecisionPolicy, SAMPLE_BLOCK_SIDE, WindowDiffusionPlan,
    },
    encode_scan, encode_srgb,
    spatial::{self, GlareField, apply_unsharp_mask_cancellable},
};
use image::{ImageBuffer, Pixel, Rgb, Rgb32FImage, Rgba, RgbaImage};
use rayon::prelude::*;
use std::{
    io,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

mod cache;
mod export;
mod memory;
mod overview;
mod plan;
mod preview;
mod progress;
mod scratch;
mod stages;
#[cfg(test)]
mod tests;
mod tile;

use cache::DetailNegativeKey;
pub(crate) use cache::PreviewCache;
pub(crate) use export::Export;
#[cfg(test)]
pub(crate) use memory::cgroup_available_memory_from;
use plan::SpatialTilePlan;
pub(crate) use preview::Preview;
pub use preview::PreviewRegion;
pub(crate) use progress::ProgressUpdate;
use scratch::TileSampleCaches;
use stages::crop_channels;
use tile::{SpatialTile, SpatialTileStage};

type Raster<P> = ImageBuffer<P, Vec<<P as Pixel>::Subpixel>>;

#[derive(Debug)]
pub(crate) enum RenderError {
    Cancelled,
    InvalidInput(&'static str),
    MissingEngine,
    RenderFailed,
    WindowTooLarge,
    OutOfBudget,
    SourceIo(io::Error),
    OutputTooLarge,
    ScratchIo {
        directory: PathBuf,
        source: io::Error,
    },
}

impl From<DiffusionError> for RenderError {
    fn from(error: DiffusionError) -> Self {
        match error {
            DiffusionError::Cancelled => Self::Cancelled,
            DiffusionError::WindowTooLarge => Self::WindowTooLarge,
            DiffusionError::OutOfBudget => Self::OutOfBudget,
            DiffusionError::SourceIo(error) => Self::SourceIo(error),
            DiffusionError::InvalidPlan
            | DiffusionError::F32Range
            | DiffusionError::RenderFailed => Self::RenderFailed,
        }
    }
}

impl From<()> for RenderError {
    fn from((): ()) -> Self {
        Self::Cancelled
    }
}

#[derive(Clone, Copy)]
pub(crate) struct GridInfo {
    /// Native dimensions of the rotated, cropped view.
    pub dims: [u32; 2],
    /// Native physical pixel spacing, derived from the uncropped source.
    pub pixel_um: f64,
    /// Absolute coordinates used for grain and glare; `coord_step` must be one.
    pub origin: SpatialOrigin,
    /// Distinguishes layouts (such as rotations) with the same dimensions and origin.
    pub view_tag: u16,
    /// The entire live source allocation, not just the view's pixels.
    pub resident_input_bytes: u64,
}

/// An immutable, possibly rotated/cropped view. Samples are linear RGB, including
/// extended-range values. The pipeline requests only in-bounds, stride-one pixels.
pub(crate) trait PixelGrid: Sync {
    fn info(&self) -> GridInfo;
    fn sample(&self, x: u32, y: u32) -> [f64; 3];
}

struct Input<G> {
    grid: G,
    info: GridInfo,
}

impl<G: PixelGrid> Input<G> {
    fn bind(grid: G) -> Result<Self, RenderError> {
        let info = grid.info();
        let [width, height] = info.dims;
        if width == 0 || height == 0 {
            return Err(RenderError::InvalidInput("图像宽高必须大于 0"));
        }
        if info.origin.coord_step != 1
            || info.origin.x.checked_add(width - 1).is_none()
            || info.origin.y.checked_add(height - 1).is_none()
        {
            return Err(RenderError::InvalidInput("采样网格原点或步长无效"));
        }
        if !info.pixel_um.is_finite() || info.pixel_um <= 0.0 {
            return Err(RenderError::InvalidInput("像素物理尺寸无效"));
        }
        Ok(Self { grid, info })
    }

    fn sampling(&self, stride: u32) -> SampleGrid {
        SampleGrid {
            native_dims: self.info.dims,
            origin: self.info.origin,
            stride,
        }
    }
}

/// The bound view is shared by one-shot render requests. Frame rendering
/// requires an engine; preview requests can also render the original.
struct SpatialRender<G, E> {
    input: Input<G>,
    engine: E,
}

impl<G: PixelGrid, E> SpatialRender<G, E> {
    fn bind(engine: E, grid: G) -> Result<Self, RenderError> {
        Ok(Self {
            input: Input::bind(grid)?,
            engine,
        })
    }

    fn render<R: RenderRequest<E>>(
        &self,
        request: R,
        context: RenderContext<'_>,
    ) -> Result<R::Output, RenderError> {
        check_cancelled(context.cancelled)?;
        request.run(self, context)
    }
}

struct RenderContext<'a> {
    cancelled: &'a AtomicBool,
    /// `None` probes when needed; `Some(bytes)`, including zero, is authoritative.
    memory_headroom: Option<u64>,
}

impl RenderContext<'_> {
    fn observed_headroom(&self) -> Option<u64> {
        memory::resolve_headroom(self.memory_headroom, memory::probe_headroom)
    }
}

struct Frame<'a, Q> {
    target: ExportTarget<Q>,
    scratch_dir: &'a Path,
    report: &'a (dyn Fn(ProgressUpdate) + Sync),
}

struct Overview<'a, Q> {
    max_side: u32,
    cache: Option<&'a PreviewCache>,
    color_space: Option<OutputColorSpace>,
    map: Q,
}

struct ViewportRegions<'a> {
    requests: &'a [PreviewRegion],
    cache: Option<&'a PreviewCache>,
}

trait RenderRequest<E> {
    type Output;

    fn run<G: PixelGrid>(
        self,
        pipeline: &SpatialRender<G, E>,
        context: RenderContext<'_>,
    ) -> Result<Self::Output, RenderError>;
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct SampleGrid {
    native_dims: [u32; 2],
    origin: SpatialOrigin,
    stride: u32,
}

impl SampleGrid {
    fn dimensions(self) -> (u32, u32) {
        (
            self.native_dims[0].div_ceil(self.stride),
            self.native_dims[1].div_ceil(self.stride),
        )
    }

    #[inline]
    fn sample<G: PixelGrid>(self, input: &Input<G>, x: u32, y: u32) -> Channels {
        if self.stride == 1 {
            return input.grid.sample(x, y);
        }
        let left = x * self.stride;
        let top = y * self.stride;
        let right = left.saturating_add(self.stride).min(self.native_dims[0]);
        let bottom = top.saturating_add(self.stride).min(self.native_dims[1]);
        super::sampling::average(left..right, top..bottom, |x, y| input.grid.sample(x, y))
    }

    fn origin(self) -> SpatialOrigin {
        SpatialOrigin {
            coord_step: self.stride,
            ..self.origin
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
            self.origin(),
            [width, height],
            interior.x..interior.x + interior.width,
            interior.y..interior.y + interior.height,
            cancelled,
        )
    }
}

fn output_bytes<P: Pixel>(width: u32, height: u32) -> Result<usize, RenderError> {
    (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(usize::from(P::CHANNEL_COUNT)))
        .and_then(|n| n.checked_mul(size_of::<P::Subpixel>()))
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or(RenderError::OutputTooLarge)
}

fn render_pixels<P: Pixel<Subpixel: Send>>(
    width: u32,
    height: u32,
    cancelled: &AtomicBool,
    pixel_at: impl Fn(u32, u32) -> P + Sync,
) -> Option<Raster<P>> {
    check_cancelled(cancelled).ok()?;
    let mut output = ImageBuffer::new(width, height);
    if width != 0 && height != 0 {
        let channels = usize::from(P::CHANNEL_COUNT);
        let samples: &mut [P::Subpixel] = output.as_mut();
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
    }
    check_cancelled(cancelled).ok()?;
    Some(output)
}

fn display_pixel(rgb: Channels) -> Rgba<u8> {
    let [r, g, b] = Rgb8.map(rgb).0;
    Rgba([r, g, b, 255])
}

#[derive(Clone, Copy)]
pub(crate) enum Transfer {
    Encoded,
    Linear,
}

/// A pure conversion of target-space samples to the final storage pixel.
pub(crate) trait PixelMap: Sync {
    type Pixel: Pixel<Subpixel: Send> + Send;
    fn map(&self, rgb: Channels) -> Self::Pixel;
}

pub(crate) struct Rgb8;
pub(crate) struct Rgb16;
pub(crate) struct Rgb32f;
struct DisplayRgba;

impl PixelMap for DisplayRgba {
    type Pixel = Rgba<u8>;
    fn map(&self, rgb: Channels) -> Self::Pixel {
        display_pixel(rgb)
    }
}

impl PixelMap for Rgb8 {
    type Pixel = Rgb<u8>;
    fn map(&self, rgb: Channels) -> Self::Pixel {
        Rgb(rgb.map(|v| (255.0 * v.clamp(0.0, 1.0)).round() as u8))
    }
}

impl PixelMap for Rgb16 {
    type Pixel = Rgb<u16>;
    fn map(&self, rgb: Channels) -> Self::Pixel {
        Rgb(rgb.map(|v| (65535.0 * v.clamp(0.0, 1.0)).round() as u16))
    }
}

impl PixelMap for Rgb32f {
    type Pixel = Rgb<f32>;
    fn map(&self, rgb: Channels) -> Self::Pixel {
        Rgb(rgb.map(|v| v as f32))
    }
}

pub(crate) struct ExportTarget<Q> {
    space: OutputColorSpace,
    transfer: Transfer,
    map: Q,
}

impl<Q: PixelMap> ExportTarget<Q> {
    pub(crate) fn new(space: OutputColorSpace, transfer: Transfer, map: Q) -> Self {
        Self {
            space,
            transfer,
            map,
        }
    }
}

impl ExportTarget<Rgb8> {
    pub(crate) fn rgb8(space: OutputColorSpace) -> Self {
        Self::new(space, Transfer::Encoded, Rgb8)
    }
}

impl ExportTarget<Rgb16> {
    pub(crate) fn rgb16(space: OutputColorSpace) -> Self {
        Self::new(space, Transfer::Encoded, Rgb16)
    }
}

impl ExportTarget<Rgb32f> {
    pub(crate) fn linear_rgb32f(space: OutputColorSpace) -> Self {
        Self::new(space, Transfer::Linear, Rgb32f)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct ExportResources<'a> {
    /// `None` probes host/cgroup headroom when considering a full-frame pass.
    /// `Some(0)` is known zero headroom; the bounded export fallback remains available.
    pub memory_headroom: Option<u64>,
    pub scratch_dir: &'a Path,
}
