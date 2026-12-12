//! Layout and export of color-managed darkroom proof sheets.

#[cfg(test)]
mod tests;
mod text;

use crate::{
    batch::{
        BatchAutoExposure, BatchRecipeSource, claim_error, engine_for_frame, protection_error,
    },
    engine::{Engine, OutputColorSpace, Settings},
    photo::{
        ExportFormat, ExportProgress, InputEncoding, RawWhiteBalance, export_encoded_rgb16,
        output_profile,
    },
    storage::{self, OutputClaims, ProtectedSources, WriteTarget, ensure_output_directory},
};
use image::{GenericImage, ImageBuffer, Rgb};
use moxcms::{Layout, TransformOptions};
use std::{
    io,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};
use text::{TextLine, TextRenderer, draw_star, line_height};

pub(crate) const MAX_SINGLE_SHEET_HEIGHT: u32 = 16_384;
const MAX_JPEG_SIDE: u32 = u16::MAX as u32;
type SheetImage = ImageBuffer<Rgb<u16>, Vec<u16>>;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ContactSheetTheme {
    #[default]
    DarkroomBlack,
    ProofLight,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ContactSheetPagination {
    #[default]
    Paged,
    SingleTall,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ContactSheetWidth {
    #[default]
    Standard4000,
    Print6000,
}

impl ContactSheetWidth {
    pub const fn pixels(self) -> u32 {
        match self {
            Self::Standard4000 => 4000,
            Self::Print6000 => 6000,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ContactSheetFormat {
    #[default]
    Jpeg,
    Tiff16,
}

impl ContactSheetFormat {
    pub const fn export_format(self) -> ExportFormat {
        match self {
            Self::Jpeg => ExportFormat::Jpeg,
            Self::Tiff16 => ExportFormat::Tiff16,
        }
    }

    pub const fn extension(self) -> &'static str {
        self.export_format().extension()
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ContactSheetFrame {
    pub source: PathBuf,
    pub frame_number: usize,
    pub label: String,
    pub starred: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct ContactSheetConfig {
    pub title: String,
    pub recipe_summary: String,
    pub columns: u32,
    pub theme: ContactSheetTheme,
    pub pagination: ContactSheetPagination,
    pub width_px: u32,
    pub show_header: bool,
    pub show_captions: bool,
    pub show_exif: bool,
    pub show_stars: bool,
    pub format: ContactSheetFormat,
    pub color_space: OutputColorSpace,
    pub default_encoding: InputEncoding,
    pub default_raw_wb: RawWhiteBalance,
    pub auto_exposure: BatchAutoExposure,
    pub replace_existing: bool,
    /// Other source photos excluded by the active roll scope.
    pub protected_sources: Vec<PathBuf>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ContactSheetLayoutPlan {
    pub pages: usize,
    pub frames_per_page: usize,
    pub sheet_width: u32,
    pub first_page_height: u32,
    pub page_heights: Vec<u32>,
    pub cell_width: u32,
    pub cell_height: u32,
    pub cell_image_max_side: u32,
    pub margin: u32,
    pub grid_x: u32,
    pub column_gap: u32,
    pub row_gap: u32,
    pub border_width: u32,
    /// Starts below the top margin and includes the rule and its lower clearance.
    pub header_height: u32,
    pub caption_height: u32,
    pub caption_gap: u32,
    pub title_size: u32,
    pub caption_size: u32,
    pub detail_size: u32,
}

pub(crate) fn plan_layout(
    frame_count: usize,
    config: &ContactSheetConfig,
) -> Result<ContactSheetLayoutPlan, String> {
    if frame_count == 0 {
        return Err("没有可生成接触表的照片".into());
    }
    let columns = config.columns;
    if !(1..=8).contains(&columns) {
        return Err("接触表列数必须在 1 到 8 之间".into());
    }
    let sheet_width = config.width_px;
    if config.format == ContactSheetFormat::Jpeg && sheet_width > MAX_JPEG_SIDE {
        return Err("JPEG 的宽和高不能超过 65535 像素".into());
    }
    let margin = (sheet_width / 44).max(4);
    let column_gap = (sheet_width / 90).max(3);
    let row_gap = (sheet_width / 64).max(4);
    let border_width = (sheet_width / 2000).max(1);
    let grid_space = sheet_width.saturating_sub(2 * margin + (columns - 1) * column_gap);
    let cell_width = grid_space / columns;
    let cell_image_max_side = cell_width.saturating_sub(2 * border_width);
    let caption_gap = (sheet_width / 350).max(2);
    let title_size = (sheet_width / 60).max(12);
    let caption_size = (sheet_width / 100).max(9);
    let detail_size = (sheet_width / 124).max(8);
    if cell_image_max_side
        < (line_height(caption_size) + line_height(detail_size)).max(caption_size + 2 * caption_gap)
    {
        return Err("接触表宽度过小，无法容纳指定列数".into());
    }
    let grid_x = margin + (grid_space % columns) / 2;
    let header_height = if config.show_header {
        line_height(title_size)
            + line_height(detail_size)
            + 2 * caption_gap
            + row_gap
            + border_width
    } else {
        0
    };
    let caption_height = u32::from(config.show_captions)
        * (caption_gap + line_height(caption_size))
        + u32::from(config.show_exif) * (caption_gap + line_height(detail_size));
    let cell_height = cell_width + caption_height;
    let columns = columns as usize;
    let frames_per_page = match config.pagination {
        ContactSheetPagination::Paged => columns * (columns + 1).min(6),
        ContactSheetPagination::SingleTall => frame_count,
    };
    let pages = frame_count.div_ceil(frames_per_page);
    let height_for = |count: usize| {
        let rows = count.div_ceil(columns) as u64;
        let height = (2 * u64::from(margin) + u64::from(header_height))
            .saturating_add(rows.saturating_mul(u64::from(cell_height) + u64::from(row_gap)))
            .saturating_sub(u64::from(row_gap));
        if config.pagination == ContactSheetPagination::SingleTall
            && height > u64::from(MAX_SINGLE_SHEET_HEIGHT)
        {
            return Err(format!(
                "单张长图不能超过 {MAX_SINGLE_SHEET_HEIGHT} 像素高，请切换到分页模式"
            ));
        }
        if config.format == ContactSheetFormat::Jpeg && height > u64::from(MAX_JPEG_SIDE) {
            return Err("JPEG 的宽和高不能超过 65535 像素".into());
        }
        let bytes = height
            .saturating_mul(u64::from(sheet_width))
            .saturating_mul(6);
        // The 16-bit canvas must fit in a Vec and the TIFF encoder uses 32-bit offsets.
        if bytes > isize::MAX as u64
            || (config.format == ContactSheetFormat::Tiff16 && bytes >= u64::from(u32::MAX))
        {
            return Err("接触表页面过大，请减小宽度或使用更多列".into());
        }
        Ok(height as u32)
    };
    let first_page_height = height_for(frames_per_page.min(frame_count))?;
    let final_count = (frame_count - 1) % frames_per_page + 1;
    let final_height = height_for(final_count)?;
    let mut page_heights = Vec::new();
    page_heights
        .try_reserve_exact(pages)
        .map_err(|_| "接触表页数过多")?;
    page_heights.resize(pages, first_page_height);
    page_heights[pages - 1] = final_height;
    Ok(ContactSheetLayoutPlan {
        pages,
        frames_per_page,
        sheet_width,
        first_page_height,
        page_heights,
        cell_width,
        cell_height,
        cell_image_max_side,
        margin,
        grid_x,
        column_gap,
        row_gap,
        border_width,
        header_height,
        caption_height,
        caption_gap,
        title_size,
        caption_size,
        detail_size,
    })
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ContactSheetPhase {
    #[default]
    Preparing,
    Rendering,
    Writing,
    Finished,
}

#[derive(Default)]
struct ActiveContactSheetState {
    phase: ContactSheetPhase,
    page: Option<usize>,
    label: Option<String>,
    export: Option<(Arc<ExportProgress>, u32)>,
}

pub(crate) struct ContactSheetProgress {
    total_frames: usize,
    completed_frames: AtomicUsize,
    total_pages: AtomicUsize,
    written_pages: AtomicUsize,
    cancelled: AtomicBool,
    active: Mutex<ActiveContactSheetState>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ContactSheetProgressSnapshot {
    pub total_frames: usize,
    pub completed_frames: usize,
    pub total_pages: usize,
    pub written_pages: usize,
    pub cancelled: bool,
    pub phase: ContactSheetPhase,
    /// One-based current page while rendering or writing.
    pub page: Option<usize>,
    pub label: Option<String>,
    pub page_write_per_mille: Option<u16>,
}

impl ContactSheetProgress {
    /// Create one handle for each contact sheet job.
    pub fn new(total_frames: usize) -> Self {
        Self {
            total_frames,
            completed_frames: AtomicUsize::new(0),
            total_pages: AtomicUsize::new(0),
            written_pages: AtomicUsize::new(0),
            cancelled: AtomicBool::new(false),
            active: Mutex::default(),
        }
    }

    pub fn cancel(&self) {
        // Registration and cancellation share this lock, including between pages.
        let active = self.active.lock().unwrap();
        self.cancelled.store(true, Ordering::Relaxed);
        if let Some((export, _)) = &active.export {
            export.cancel();
        }
    }

    pub fn snapshot(&self) -> ContactSheetProgressSnapshot {
        let active = self.active.lock().unwrap();
        ContactSheetProgressSnapshot {
            total_frames: self.total_frames,
            completed_frames: self.completed_frames.load(Ordering::Relaxed),
            total_pages: self.total_pages.load(Ordering::Relaxed),
            written_pages: self.written_pages.load(Ordering::Relaxed),
            cancelled: self.is_cancelled(),
            phase: active.phase,
            page: active.page,
            label: active.label.clone(),
            page_write_per_mille: active
                .export
                .as_ref()
                .map(|(export, height)| export.progress_per_mille(*height)),
        }
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }

    fn rendering(&self, page: usize, label: &str) {
        let mut active = self.active.lock().unwrap();
        active.phase = ContactSheetPhase::Rendering;
        active.page = Some(page);
        active.label = Some(label.to_owned());
    }

    fn writing(&self, page: usize, height: u32) -> Option<Arc<ExportProgress>> {
        let mut active = self.active.lock().unwrap();
        if self.is_cancelled() {
            return None;
        }
        let export = Arc::new(ExportProgress::default());
        *active = ActiveContactSheetState {
            phase: ContactSheetPhase::Writing,
            page: Some(page),
            export: Some((Arc::clone(&export), height)),
            label: None,
        };
        Some(export)
    }

    fn wrote_page(&self) {
        let mut active = self.active.lock().unwrap();
        *active = ActiveContactSheetState::default();
        self.written_pages.fetch_add(1, Ordering::Relaxed);
    }

    fn finish(&self) {
        *self.active.lock().unwrap() = ActiveContactSheetState {
            phase: ContactSheetPhase::Finished,
            ..Default::default()
        };
    }
}

#[derive(Debug)]
pub(crate) struct ContactSheetFailure {
    pub source: PathBuf,
    pub error: String,
}

#[derive(Debug, Default)]
pub(crate) struct ContactSheetReport {
    pub output_paths: Vec<PathBuf>,
    pub rendered_frames: usize,
    pub failed_frames: Vec<ContactSheetFailure>,
    pub cancelled: bool,
}

fn page_output_paths(output: &Path, pages: usize) -> Result<Vec<PathBuf>, String> {
    if pages == 1 {
        return Ok(vec![output.to_owned()]);
    }
    let stem = output.file_stem().ok_or("输出需要主文件名")?;
    let extension = output.extension().ok_or("输出需要扩展名")?;
    let digits = pages.to_string().len().max(2);
    Ok((1..=pages)
        .map(|page| {
            let mut name = stem.to_os_string();
            name.push(format!("-{page:0digits$}."));
            name.push(extension);
            output.with_file_name(name)
        })
        .collect())
}

struct Palette {
    background: [u16; 3],
    border: [u16; 3],
    primary: [u16; 3],
    secondary: [u16; 3],
    star: [u16; 3],
}

impl Palette {
    fn new(theme: ContactSheetTheme, color_space: OutputColorSpace) -> Result<Self, String> {
        let colors: [[u8; 3]; 5] = match theme {
            ContactSheetTheme::DarkroomBlack => [
                [0x10, 0x10, 0x10],
                [0x2c, 0x2e, 0x28],
                [0xeb, 0xeb, 0xe2],
                [0x9e, 0xa2, 0x95],
                [0xdb, 0xed, 0xa4],
            ],
            ContactSheetTheme::ProofLight => [
                [0xf3, 0xf1, 0xeb],
                [0xd2, 0xcf, 0xc6],
                [0x1e, 0x1f, 0x1c],
                [0x62, 0x65, 0x5d],
                [0x9b, 0x6b, 0x00],
            ],
        };
        let srgb = colors.map(|rgb| rgb.map(|channel| u16::from(channel) * 257));
        let mut encoded = srgb;
        if color_space != OutputColorSpace::Srgb {
            let make_error = |error| format!("无法转换接触表主题颜色 · {error}");
            let transform = output_profile(OutputColorSpace::Srgb, false)
                .create_transform_16bit(
                    Layout::Rgb,
                    &output_profile(color_space, false),
                    Layout::Rgb,
                    TransformOptions::default(),
                )
                .map_err(make_error)?;
            transform
                .transform(srgb.as_flattened(), encoded.as_flattened_mut())
                .map_err(make_error)?;
        }
        let [background, border, primary, secondary, star] = encoded;
        Ok(Self {
            background,
            border,
            primary,
            secondary,
            star,
        })
    }
}

pub(crate) fn render_contact_sheet(
    frames: &[ContactSheetFrame],
    recipe: &BatchRecipeSource,
    config: &ContactSheetConfig,
    output_path: &Path,
    progress: &ContactSheetProgress,
) -> Result<ContactSheetReport, String> {
    let result = (|| {
        let plan = plan_layout(frames.len(), config)?;
        if progress.total_frames != frames.len() {
            return Err("接触表进度的照片总数与输入不符".into());
        }
        let format = config.format.export_format();
        if !format.accepts(output_path) {
            return Err(format.extension_error().into());
        }
        progress.total_pages.store(plan.pages, Ordering::Relaxed);
        if progress.is_cancelled() {
            return Ok(ContactSheetReport {
                cancelled: true,
                ..Default::default()
            });
        }

        storage::file_name(output_path).ok_or("输出需要文件名")?;
        let outputs = page_output_paths(output_path, plan.pages)?;
        let protected = ProtectedSources::new(
            frames
                .iter()
                .map(|frame| frame.source.as_path())
                .chain(config.protected_sources.iter().map(PathBuf::as_path)),
        )
        .map_err(protection_error)?;
        let parent = output_path
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let directory = ensure_output_directory(parent)?;
        let mut claims = OutputClaims::default();
        let mut destinations = Vec::with_capacity(outputs.len());
        for output in &outputs {
            let destination = WriteTarget::in_directory(
                &directory,
                storage::file_name(output).ok_or("输出需要文件名")?,
            )
            .map_err(|error| error.message("输出"))?;
            claims.claim(&destination).map_err(claim_error)?;
            protected.check(&destination).map_err(protection_error)?;
            match destination.path().symlink_metadata() {
                Ok(metadata) if metadata.is_dir() => {
                    return Err(format!("输出路径是目录 · {}", output.display()));
                }
                Ok(_) if !config.replace_existing => {
                    return Err(format!("输出文件已存在 · {}", output.display()));
                }
                Ok(_) => {}
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(format!("无法检查输出路径 · {error}")),
            }
            destinations.push(destination);
        }
        if progress.is_cancelled() {
            return Ok(ContactSheetReport {
                cancelled: true,
                ..Default::default()
            });
        }

        let mut renderer = SheetRenderer {
            config,
            plan: &plan,
            palette: Palette::new(config.theme, config.color_space)?,
            text: TextRenderer::new(),
            engine: None,
            progress,
        };
        let mut report = ContactSheetReport::default();
        for (index, page_frames) in frames.chunks(plan.frames_per_page).enumerate() {
            let page = index + 1;
            if progress.is_cancelled() {
                break;
            }
            let height = plan.page_heights[index];
            let Some(mut sheet) = renderer.new_page(height)? else {
                break;
            };
            if config.show_header {
                renderer.draw_header(&mut sheet, frames.len(), page);
            }
            for (index, frame) in page_frames.iter().enumerate() {
                if progress.is_cancelled() {
                    break;
                }
                progress.rendering(page, &frame.label);
                let result = renderer.render_frame(frame, recipe);
                if progress.is_cancelled() {
                    break;
                }
                let (image, exif) = match result {
                    Ok((image, exif)) => {
                        report.rendered_frames += 1;
                        (Some(image), exif)
                    }
                    Err(error) => {
                        report.failed_frames.push(ContactSheetFailure {
                            source: frame.source.clone(),
                            error,
                        });
                        (None, None)
                    }
                };
                renderer.draw_frame(&mut sheet, index, frame, image.as_ref(), exif.as_deref());
                progress.completed_frames.fetch_add(1, Ordering::Relaxed);
            }
            let Some(export) = progress.writing(page, height) else {
                break;
            };
            let destination = &destinations[index];
            let result = export_encoded_rgb16(
                destination,
                &sheet,
                format,
                config.color_space,
                config.replace_existing,
                &export,
                || {
                    protected.check(destination).map_err(protection_error)?;
                    claims
                        .check_existing_identity(destination)
                        .map_err(claim_error)?;
                    if progress.is_cancelled() {
                        return Err("导出已取消".into());
                    }
                    Ok(())
                },
            );
            match result {
                Ok(()) => {
                    claims.remember_existing(destination).map_err(claim_error)?;
                    report.output_paths.push(outputs[index].clone());
                    progress.wrote_page();
                }
                Err(_) if progress.is_cancelled() => break,
                Err(error) => {
                    return Err(format!(
                        "无法写入「{}」 · {}",
                        outputs[index].display(),
                        String::from(error)
                    ));
                }
            }
        }
        report.cancelled = progress.is_cancelled();
        Ok(report)
    })();
    progress.finish();
    result
}

struct SheetRenderer<'a> {
    config: &'a ContactSheetConfig,
    plan: &'a ContactSheetLayoutPlan,
    palette: Palette,
    text: TextRenderer,
    engine: Option<(Settings, u64, Engine)>,
    progress: &'a ContactSheetProgress,
}

impl SheetRenderer<'_> {
    fn new_page(&self, height: u32) -> Result<Option<SheetImage>, String> {
        if self.progress.is_cancelled() {
            return Ok(None);
        }
        let count = self.plan.sheet_width as usize * height as usize * 3;
        let mut samples = Vec::new();
        samples
            .try_reserve_exact(count)
            .map_err(|_| "没有足够内存创建接触表页面")?;
        let row = self
            .palette
            .background
            .repeat(self.plan.sheet_width as usize);
        for _ in 0..height {
            if self.progress.is_cancelled() {
                return Ok(None);
            }
            samples.extend_from_slice(&row);
        }
        Ok(Some(
            SheetImage::from_raw(self.plan.sheet_width, height, samples)
                .expect("page sample count matches layout"),
        ))
    }

    fn draw_header(&mut self, sheet: &mut SheetImage, frame_count: usize, page: usize) {
        let plan = self.plan;
        let width = plan.sheet_width - 2 * plan.margin;
        let x = plan.margin;
        let mut y = plan.margin;
        self.text.draw(
            sheet,
            TextLine::new(x, y, width, plan.title_size),
            &self.config.title,
            self.palette.primary,
        );
        y += line_height(plan.title_size) + plan.caption_gap;
        let mut count = format!("共 {frame_count} 张");
        if plan.pages > 1 {
            count.push_str(&format!("  ·  第 {page} / {} 页", plan.pages));
        }
        // Reserve space for the count independently of the length of the recipe label.
        let count_width =
            ((count.chars().count() as u32 + 1) * plan.detail_size).min(width * 2 / 3);
        self.text.draw(
            sheet,
            TextLine::new(
                x,
                y,
                width - count_width - plan.caption_gap,
                plan.detail_size,
            ),
            &self.config.recipe_summary,
            self.palette.secondary,
        );
        self.text.draw(
            sheet,
            TextLine::new(x + width - count_width, y, count_width, plan.detail_size)
                .right_aligned(),
            &count,
            self.palette.secondary,
        );
        y += line_height(plan.detail_size) + plan.caption_gap;
        fill_rect(sheet, x, y, width, plan.border_width, self.palette.border);
    }

    fn render_frame(
        &mut self,
        frame: &ContactSheetFrame,
        recipe: &BatchRecipeSource,
    ) -> Result<(SheetImage, Option<String>), String> {
        let max_side = self.plan.cell_image_max_side;
        let input = recipe.input(
            &frame.source,
            self.config.default_encoding,
            self.config.default_raw_wb,
            self.config.auto_exposure,
        );
        let (photo, parameters) = input.open_for_contact_sheet(max_side)?;
        let cancelled = &self.progress.cancelled;
        if self.progress.is_cancelled() {
            return Err("导出已取消".into());
        }
        let auto = parameters.settings.auto_exposure;
        let auto_ev = if auto.enabled {
            photo.measure_auto_exposure_cancellable(
                parameters.rotation,
                parameters.crop,
                auto.method,
                cancelled,
            )?
        } else {
            0.0
        };
        let engine = engine_for_frame(&mut self.engine, parameters, auto_ev)?;
        let image = photo
            .render_cell_cancellable(
                max_side,
                parameters.rotation,
                parameters.crop,
                engine,
                self.config.color_space,
                cancelled,
            )
            .ok_or("无法渲染照片")?;
        let exif = if self.config.show_exif {
            photo.exif_capture_summary()
        } else {
            None
        };
        Ok((image, exif))
    }

    fn draw_frame(
        &mut self,
        sheet: &mut SheetImage,
        index: usize,
        frame: &ContactSheetFrame,
        image: Option<&SheetImage>,
        exif: Option<&str>,
    ) {
        let plan = self.plan;
        let cols = self.config.columns as usize;
        let x = plan.grid_x + (index % cols) as u32 * (plan.cell_width + plan.column_gap);
        let y = plan.margin
            + plan.header_height
            + (index / cols) as u32 * (plan.cell_height + plan.row_gap);
        let well = plan.cell_width;
        let inset = plan.border_width;
        let size = plan.cell_image_max_side;
        fill_rect(sheet, x, y, well, well, self.palette.border);
        fill_rect(
            sheet,
            x + inset,
            y + inset,
            size,
            size,
            self.palette.background,
        );
        if let Some(image) = image {
            let left = x + inset + (size - image.width()) / 2;
            let top = y + inset + (size - image.height()) / 2;
            sheet
                .copy_from(image, left, top)
                .expect("cell image fits the sheet");
        } else {
            let padding = plan.caption_gap + inset;
            let text_y =
                y + (well - line_height(plan.caption_size) - line_height(plan.detail_size)) / 2;
            let label_width = well - 2 * padding;
            self.text.draw(
                sheet,
                TextLine::new(x + padding, text_y, label_width, plan.caption_size),
                "无法读取",
                self.palette.primary,
            );
            self.text.draw(
                sheet,
                TextLine::new(
                    x + padding,
                    text_y + line_height(plan.caption_size),
                    label_width,
                    plan.detail_size,
                ),
                &frame.label,
                self.palette.secondary,
            );
        }

        let starred = self.config.show_stars && frame.starred;
        let star_size = plan.caption_size;
        let mut caption_y = y + well;
        if self.config.show_captions {
            caption_y += plan.caption_gap;
            let caption = if image.is_some() {
                format!("{:02}  {}", frame.frame_number, frame.label)
            } else {
                format!("{:02}", frame.frame_number)
            };
            let width = if starred {
                well - star_size - plan.caption_gap
            } else {
                well
            };
            self.text.draw(
                sheet,
                TextLine::new(x, caption_y, width, plan.caption_size),
                &caption,
                self.palette.primary,
            );
            if starred {
                let star_y = caption_y + (line_height(plan.caption_size) - star_size) / 2;
                draw_star(
                    sheet,
                    x + well - star_size,
                    star_y,
                    star_size,
                    self.palette.star,
                );
            }
            caption_y += line_height(plan.caption_size);
        } else if starred {
            let badge_size = star_size + 2 * plan.caption_gap;
            let badge_x = x + well - inset - badge_size;
            let badge_y = y + inset;
            fill_rect(
                sheet,
                badge_x,
                badge_y,
                badge_size,
                badge_size,
                self.palette.background,
            );
            draw_star(
                sheet,
                badge_x + plan.caption_gap,
                badge_y + plan.caption_gap,
                star_size,
                self.palette.star,
            );
        }
        if let Some(exif) = exif {
            self.text.draw(
                sheet,
                TextLine::new(x, caption_y + plan.caption_gap, well, plan.detail_size),
                exif,
                self.palette.secondary,
            );
        }
    }
}

fn fill_rect(sheet: &mut SheetImage, x: u32, y: u32, width: u32, height: u32, color: [u16; 3]) {
    let stride = sheet.width() as usize * 3;
    let samples = sheet.as_mut();
    let x = x as usize * 3;
    let width = width as usize * 3;
    for row in y..y + height {
        let offset = row as usize * stride + x;
        for pixel in samples[offset..offset + width].as_chunks_mut::<3>().0 {
            *pixel = color;
        }
    }
}
