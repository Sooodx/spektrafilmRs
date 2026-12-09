use super::{
    Darkroom, PREVIEW_MAX_SIDE, ViewMode,
    crop::{CropDrag, CropHandle, hit_test},
    layout::ACCENT,
    prepare_render_image, render_prepared_image,
};
use crate::{
    engine::{Engine, Settings},
    photo::{CropRect, PreviewRegion},
};
use gpui::{
    App, BorderStyle, Bounds, ContentMask, Context, Corners, CursorStyle, DispatchPhase,
    MouseButton, MouseMoveEvent, MouseUpEvent, Pixels, Point, RenderImage, ScrollDelta,
    ScrollWheelEvent, Window, canvas, fill, outline, point, px, rgb, rgba, size,
};
use image::RgbaImage;
use std::{
    collections::{HashMap, HashSet},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

const TILE_SIDE: u32 = 256;
// Publish a portion of the viewport at a time, even when diffusion benefits from batching.
const MAX_DETAIL_BATCH_TILES: usize = 12;
const MAX_ZOOM: f64 = 8.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Viewport {
    left: [f64; 2],
    size: [f64; 2],
    dpi: f32,
}

impl Viewport {
    fn new(bounds: Bounds<Pixels>, dpi: f32) -> Self {
        let device = |point: Point<Pixels>| {
            [f64::from(point.x), f64::from(point.y)].map(|value| value * f64::from(dpi))
        };
        let left = device(bounds.origin).map(f64::ceil);
        let right = device(bounds.bottom_right()).map(f64::floor);
        Self {
            left,
            size: [0, 1].map(|axis| (right[axis] - left[axis]).max(0.0)),
            dpi,
        }
    }

    fn midpoint(self) -> [f64; 2] {
        [0, 1].map(|axis| self.left[axis] + self.size[axis] * 0.5)
    }

    fn device(self, position: Point<Pixels>) -> [f64; 2] {
        [f64::from(position.x), f64::from(position.y)].map(|value| value * f64::from(self.dpi))
    }

    fn fit(self, source: [u32; 2]) -> f64 {
        (self.size[0] / f64::from(source[0]))
            .min(self.size[1] / f64::from(source[1]))
            .min(1.0)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
enum Framing {
    #[default]
    Fit,
    Zoom {
        scale: f64,
        center: [f64; 2],
    },
}

impl Framing {
    fn geometry(self, viewport: Viewport, source: [u32; 2]) -> Option<Geometry> {
        if viewport.size.contains(&0.0) {
            return None;
        }
        let (scale, center) = match self {
            Self::Fit => (viewport.fit(source), source.map(|dim| f64::from(dim) * 0.5)),
            Self::Zoom { scale, center } => (scale, clamp_center(viewport, source, scale, center)),
        };
        let mid = viewport.midpoint();
        Some(Geometry {
            viewport,
            source,
            scale,
            center,
            origin: [0, 1].map(|axis| (mid[axis] - center[axis] * scale).round()),
        })
    }
}

fn clamp_center(viewport: Viewport, source: [u32; 2], scale: f64, center: [f64; 2]) -> [f64; 2] {
    [0, 1].map(|axis| {
        let width = f64::from(source[axis]);
        let half_visible = viewport.size[axis] * 0.5 / scale;
        let min = half_visible.min(width * 0.5);
        center[axis].clamp(min, width - min)
    })
}

#[derive(Clone, Copy)]
struct Geometry {
    viewport: Viewport,
    source: [u32; 2],
    // Device pixels per source pixel, independent of the window DPI.
    scale: f64,
    center: [f64; 2],
    origin: [f64; 2],
}

impl Geometry {
    fn zoom(self, factor: f64, anchor: [f64; 2]) -> Framing {
        let fit = self.viewport.fit(self.source);
        let scale = (self.scale * factor).clamp(fit, MAX_ZOOM);
        if scale == fit {
            return Framing::Fit;
        }
        if scale == self.scale {
            return Framing::Zoom {
                scale,
                center: self.center,
            };
        }
        let mid = self.viewport.midpoint();
        let center = [0, 1].map(|axis| {
            let source_at_cursor = (anchor[axis] - self.origin[axis]) / self.scale;
            source_at_cursor - (anchor[axis] - mid[axis]) / scale
        });
        Framing::Zoom {
            scale,
            center: clamp_center(self.viewport, self.source, scale, center),
        }
    }

    fn pan(self, delta: [f64; 2]) -> Framing {
        let center = [0, 1].map(|axis| self.center[axis] - delta[axis] / self.scale);
        Framing::Zoom {
            scale: self.scale,
            center: clamp_center(self.viewport, self.source, self.scale, center),
        }
    }

    fn can_pan(self) -> bool {
        (0..2).any(|axis| f64::from(self.source[axis]) * self.scale > self.viewport.size[axis])
    }

    fn tiles(self) -> Vec<Tile> {
        let longest = f64::from(self.source[0].max(self.source[1]));
        if longest <= f64::from(PREVIEW_MAX_SIDE)
            || longest * self.scale <= f64::from(PREVIEW_MAX_SIDE)
        {
            return Vec::new();
        }
        // At subnative zoom choose the coarsest power-of-two grid that still
        // provides at least one sample per display pixel.
        let stride = 1 << self.scale.recip().log2().floor().max(0.0) as u32;
        let span = f64::from(stride) * f64::from(TILE_SIDE);
        let range = |axis: usize| {
            let left = self.viewport.left[axis] - self.origin[axis];
            let right = left + self.viewport.size[axis];
            let source_end = f64::from(self.source[axis]) * self.scale;
            let step = span * self.scale;
            (left.max(0.0) / step).floor() as u32..(right.min(source_end) / step).ceil() as u32
        };
        let mut tiles = Vec::new();
        for y in range(1) {
            tiles.extend(range(0).map(|x| Tile { x, y, stride }));
        }
        // Resolve the center of the image area first while detail is streaming.
        let mid = self.viewport.midpoint();
        tiles.sort_by_key(|tile| {
            let dist = [tile.x, tile.y].map(f64::from);
            ((0..2)
                .map(|axis| {
                    let center = self.origin[axis] + (dist[axis] + 0.5) * span * self.scale;
                    (center - mid[axis]).powi(2)
                })
                .sum::<f64>()) as u64
        });
        tiles
    }

    fn source_point(self, position: Point<Pixels>) -> [f64; 2] {
        let device = self.viewport.device(position);
        [0, 1].map(|axis| (device[axis] - self.origin[axis]) / self.scale)
    }

    fn device_point(self, source: [f64; 2]) -> [f64; 2] {
        [0, 1].map(|axis| (self.origin[axis] + source[axis] * self.scale).round())
    }

    fn crop_bounds(self, rect: CropRect) -> ([f64; 2], [f64; 2]) {
        let full_end = self.device_point(self.source.map(f64::from));
        let end_limit = [0, 1].map(|axis| full_end[axis].max(self.origin[axis] + 1.0));
        let start = self.device_point([rect.x, rect.y].map(f64::from));
        let start = [0, 1].map(|axis| start[axis].min(end_limit[axis] - 1.0));
        let end = self.device_point([rect.x + rect.width, rect.y + rect.height].map(f64::from));
        (start, [0, 1].map(|axis| end[axis].max(start[axis] + 1.0)))
    }

    fn crop_hit(self, rect: CropRect, position: Point<Pixels>) -> Option<CropHandle> {
        let (start, end) = self.crop_bounds(rect);
        let radius = 11.0 * f64::from(self.viewport.dpi);
        hit_test(start, end, self.viewport.device(position), radius)
    }

    fn bounds(self, start: [f64; 2], end: [f64; 2]) -> Bounds<Pixels> {
        let left = self.device_point(start);
        let right = self.device_point(end);
        let extent = [0, 1].map(|axis| {
            let full_axis = start[axis] == 0.0 && end[axis] == f64::from(self.source[axis]);
            (right[axis] - left[axis]).max(if full_axis { 1.0 } else { 0.0 })
        });
        device_bounds(left, extent, self.viewport.dpi)
    }
}

// GPUI floors sprite origins and ceils their sizes after reapplying the DPI
// factor. Correct float round-trip errors before those directional operations.
fn device_bounds(origin: [f64; 2], extent: [f64; 2], dpi: f32) -> Bounds<Pixels> {
    let origin = origin.map(|value| {
        let logical = value as f32 / dpi;
        px(if logical * dpi < value as f32 {
            logical.next_up()
        } else {
            logical
        })
    });
    let extent = extent.map(|value| {
        let logical = value as f32 / dpi;
        px(if logical * dpi > value as f32 {
            logical.next_down()
        } else {
            logical
        })
    });
    Bounds {
        origin: point(origin[0], origin[1]),
        size: size(extent[0], extent[1]),
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct Tile {
    x: u32,
    y: u32,
    stride: u32,
}

impl Tile {
    fn region(self, source: [u32; 2]) -> PreviewRegion {
        let [x, y] = [self.x, self.y].map(|tile| tile * TILE_SIDE);
        let [width, height] =
            [0, 1].map(|axis| (source[axis].div_ceil(self.stride) - [x, y][axis]).min(TILE_SIDE));
        // A one-sample gutter keeps bilinear filtering continuous across tiles.
        PreviewRegion {
            x: i64::from(x) - 1,
            y: i64::from(y) - 1,
            width: width + 2,
            height: height + 2,
            stride: self.stride,
        }
    }

    fn paint(self, frame: Geometry, image: &Arc<RenderImage>, window: &mut Window) {
        let region = self.region(frame.source);
        let stride = f64::from(region.stride);
        let start = [region.x as f64 * stride, region.y as f64 * stride];
        let end = [0, 1]
            .map(|axis| start[axis] + f64::from([region.width, region.height][axis]) * stride);
        let bounds = frame.bounds(start, end);
        let clip = frame.bounds(
            start.map(|value| value + stride),
            [0, 1].map(|axis| (end[axis] - stride).min(f64::from(frame.source[axis]))),
        );
        window.with_content_mask(Some(ContentMask { bounds: clip }), |window| {
            let _ = window.paint_image(bounds, Corners::default(), image.clone(), 0, false);
        });
    }
}

struct DetailJob {
    tiles: Vec<Tile>,
    mode: ViewMode,
    input_revision: u64,
    preview_revision: u64,
    display_profile_revision: u64,
    cancelled: Arc<AtomicBool>,
}

impl DetailJob {
    fn is_current(
        &self,
        visible: &[Tile],
        input_revision: u64,
        preview_revision: u64,
        display_profile_revision: u64,
    ) -> bool {
        !self.cancelled.load(Ordering::Relaxed)
            && self.input_revision == input_revision
            && self.display_profile_revision == display_profile_revision
            && (self.mode == ViewMode::Original || self.preview_revision == preview_revision)
            && self.has_visible_tile(visible)
    }

    fn has_visible_tile(&self, visible: &[Tile]) -> bool {
        self.tiles.iter().any(|tile| visible.contains(tile))
    }
}

#[derive(Default)]
pub(super) struct CanvasState {
    viewport: Option<Viewport>,
    framing: Framing,
    drag: Option<Point<Pixels>>,
    visible: Vec<Tile>,
    original: HashMap<Tile, Arc<RenderImage>>,
    processed: HashMap<Tile, Arc<RenderImage>>,
    running: Option<DetailJob>,
    detail_failed: HashSet<ViewMode>,
    engine: Option<(Settings, u64, u64, Arc<Engine>)>,
}

impl CanvasState {
    pub(super) fn cancel_running(&self) {
        if let Some(job) = &self.running {
            job.cancelled.store(true, Ordering::Relaxed);
        }
    }

    fn images(&self, mode: ViewMode) -> &HashMap<Tile, Arc<RenderImage>> {
        match mode {
            ViewMode::Original => &self.original,
            ViewMode::Processed => &self.processed,
        }
    }

    pub(super) fn cached_engine(
        &self,
        settings: Settings,
        seed: u64,
        auto_exposure_ev: f64,
    ) -> Option<Arc<Engine>> {
        let auto_ev_bits = (auto_exposure_ev + 0.0).to_bits();
        self.engine
            .as_ref()
            .filter(|(cached, cached_seed, cached_auto_ev, _)| {
                *cached == settings && *cached_seed == seed && *cached_auto_ev == auto_ev_bits
            })
            .map(|(_, _, _, engine)| Arc::clone(engine))
    }

    pub(super) fn cache_engine(
        &mut self,
        settings: Settings,
        seed: u64,
        auto_exposure_ev: f64,
        engine: Arc<Engine>,
    ) {
        self.engine = Some((settings, seed, (auto_exposure_ev + 0.0).to_bits(), engine));
    }

    pub(super) fn invalidate(&mut self, all: bool, window: &mut Window) {
        if let Some(job) = &self.running
            && (all || job.mode == ViewMode::Processed)
        {
            job.cancelled.store(true, Ordering::Relaxed);
        }
        self.detail_failed.remove(&ViewMode::Processed);
        for (_, image) in self.processed.drain() {
            let _ = window.drop_image(image);
        }
        if all {
            self.detail_failed.remove(&ViewMode::Original);
            for (_, image) in self.original.drain() {
                let _ = window.drop_image(image);
            }
        }
    }

    fn reconcile(&mut self, geometry: Option<Geometry>, window: &mut Window) {
        let visible = geometry.map_or_else(Vec::new, Geometry::tiles);
        if self.visible != visible {
            self.detail_failed.clear();
            self.visible = visible;
        }
        if let Some(job) = &self.running
            && !job.has_visible_tile(&self.visible)
        {
            job.cancelled.store(true, Ordering::Relaxed);
        }
        for images in [&mut self.original, &mut self.processed] {
            images.retain(|tile, image| {
                let keep = self.visible.contains(tile);
                if !keep {
                    let _ = window.drop_image(image.clone());
                }
                keep
            });
        }
        if let Some(geometry) = geometry
            && let Framing::Zoom { scale, .. } = self.framing
        {
            self.framing = Framing::Zoom {
                scale,
                center: geometry.center,
            };
        }
    }

    fn missing_tiles(&self, mode: ViewMode) -> impl Iterator<Item = Tile> + '_ {
        let failed = self.detail_failed.contains(&mode);
        self.visible
            .iter()
            .copied()
            .filter(move |tile| !failed && !self.images(mode).contains_key(tile))
    }

    fn finish_detail(
        &mut self,
        result: Option<Vec<RgbaImage>>,
        input_revision: Option<u64>,
        preview_revision: u64,
        display_profile_revision: u64,
    ) -> bool {
        let active = self.running.take().expect("active detail job");
        if !input_revision.is_some_and(|revision| {
            active.is_current(
                &self.visible,
                revision,
                preview_revision,
                display_profile_revision,
            )
        }) {
            return false;
        }
        if let Some(result) = result {
            let images = match active.mode {
                ViewMode::Original => &mut self.original,
                ViewMode::Processed => &mut self.processed,
            };
            for (tile, image) in active.tiles.into_iter().zip(result) {
                if self.visible.contains(&tile) {
                    images.insert(tile, render_prepared_image(image));
                }
            }
        } else if active.tiles.iter().all(|tile| self.visible.contains(tile)) {
            // Retrying the same failed job cannot advance detail progress.
            self.detail_failed.insert(active.mode);
        }
        true
    }

    fn detail_label(&self, mode: ViewMode) -> Option<String> {
        if self.detail_failed.contains(&mode) {
            return Some("细节预览不可用 · 显示已有预览".into());
        }
        tile_progress(&self.visible, self.images(mode)).map(detail_progress_label)
    }

    pub(super) fn stop_drag(&mut self) -> bool {
        self.drag.take().is_some()
    }

    pub(super) fn reset_framing(&mut self) {
        self.framing = Framing::Fit;
        self.stop_drag();
    }
}

fn tile_progress<T>(visible: &[Tile], cached: &HashMap<Tile, T>) -> Option<(usize, usize)> {
    let total = visible.len();
    if total == 0 {
        return None;
    }
    let ready = visible
        .iter()
        .filter(|tile| cached.contains_key(tile))
        .count();
    (ready < total).then_some((ready, total))
}

fn detail_progress_label((done, total): (usize, usize)) -> String {
    format!("正在渲染 1∶1 细节 · {done}/{total}")
}

impl Darkroom {
    fn geometry(&self, viewport: Viewport) -> Option<Geometry> {
        let rect = self.active_rect()?;
        self.canvas
            .framing
            .geometry(viewport, [rect.width, rect.height])
    }

    fn current_geometry(&self) -> Option<Geometry> {
        self.geometry(self.canvas.viewport?)
    }

    pub(super) fn canvas_is_fit(&self) -> bool {
        self.canvas.framing == Framing::Fit
    }

    pub(super) fn canvas_is_native(&self) -> bool {
        matches!(self.canvas.framing, Framing::Zoom { scale: 1.0, .. })
    }

    pub(super) fn canvas_status(&self) -> String {
        let scale = self.current_geometry().map_or(0.0, |frame| frame.scale);
        let mode = if self.canvas_is_fit() {
            "适应窗口 · "
        } else {
            ""
        };
        format!("{mode}{:.1}%", scale * 100.0)
    }

    pub(super) fn canvas_detail_label(&self, mode: ViewMode) -> Option<String> {
        self.canvas.detail_label(mode)
    }

    pub(super) fn fit_canvas(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.canvas.reset_framing();
        self.update_canvas(window, cx);
    }

    pub(super) fn native_canvas(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(frame) = self.current_geometry() {
            self.set_framing(
                Framing::Zoom {
                    scale: 1.0,
                    center: frame.center,
                },
                window,
                cx,
            );
        }
    }

    fn set_framing(&mut self, framing: Framing, window: &mut Window, cx: &mut Context<Self>) {
        if framing != self.canvas.framing {
            self.canvas.framing = framing;
            self.update_canvas(window, cx);
        }
    }

    pub(super) fn zoom_canvas(
        &mut self,
        factor: f64,
        anchor: Option<Point<Pixels>>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if let Some(frame) = self.current_geometry() {
            let anchor =
                anchor.map_or_else(|| frame.viewport.midpoint(), |p| frame.viewport.device(p));
            self.set_framing(frame.zoom(factor, anchor), window, cx);
        }
    }

    pub(super) fn scroll_canvas(
        &mut self,
        event: &ScrollWheelEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.crop_editor.is_some() {
            cx.stop_propagation();
            return;
        }
        let steps = match event.delta {
            ScrollDelta::Lines(delta) => f64::from(delta.y) / 3.0,
            ScrollDelta::Pixels(delta) => f64::from(delta.y) / 40.0,
        };
        if steps != 0.0 {
            self.zoom_canvas(
                1.2_f64.powf(steps.clamp(-8.0, 8.0)),
                Some(event.position),
                window,
                cx,
            );
            cx.stop_propagation();
        }
    }

    pub(super) fn canvas_mouse_down(
        &mut self,
        position: Point<Pixels>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(frame) = self.current_geometry() else {
            return;
        };
        if self.crop_editor.is_some() {
            if !self.dialog_open
                && let Some(editor) = &mut self.crop_editor
                && let Some(handle) = frame.crop_hit(editor.draft, position)
            {
                editor.drag = Some(CropDrag::new(
                    handle,
                    editor.draft,
                    frame.source_point(position),
                ));
                window.focus(&self.focus);
                cx.stop_propagation();
                cx.notify();
            }
        } else if frame.can_pan() {
            self.canvas.drag = Some(position);
            window.focus(&self.focus);
            cx.notify();
        }
    }

    fn pan_canvas(&mut self, event: &MouseMoveEvent, window: &mut Window, cx: &mut Context<Self>) {
        let Some(last) = self.canvas.drag else { return };
        if !event.dragging() {
            self.canvas.stop_drag();
            cx.notify();
            return;
        }
        self.canvas.drag = Some(event.position);
        if let Some(frame) = self.current_geometry() {
            let start = frame.viewport.device(last);
            let end = frame.viewport.device(event.position);
            self.set_framing(
                frame.pan([end[0] - start[0], end[1] - start[1]]),
                window,
                cx,
            );
        }
        cx.stop_propagation();
    }

    fn move_crop_pointer(&mut self, event: &MouseMoveEvent, cx: &mut Context<Self>) {
        let Some(frame) = self.current_geometry() else {
            return;
        };
        let Some(editor) = &mut self.crop_editor else {
            return;
        };
        if editor.drag.is_some() && event.dragging() {
            if editor.drag_to(frame.source_point(event.position), frame.source) {
                cx.notify();
            }
            cx.stop_propagation();
        } else {
            let stopped = editor.stop_drag();
            let hover = frame.crop_hit(editor.draft, event.position);
            if stopped || editor.hovered != hover {
                editor.hovered = hover;
                cx.notify();
            }
        }
    }

    fn end_crop_drag(&mut self, position: Point<Pixels>, cx: &mut Context<Self>) -> bool {
        let Some(frame) = self.current_geometry() else {
            return false;
        };
        let Some(editor) = &mut self.crop_editor else {
            return false;
        };
        if editor.drag.is_none() {
            return false;
        }
        editor.drag_to(frame.source_point(position), frame.source);
        editor.stop_drag();
        editor.hovered = frame.crop_hit(editor.draft, position);
        cx.notify();
        true
    }

    pub(super) fn stop_canvas_drag(&mut self) -> bool {
        let stopped = self.canvas.stop_drag();
        if let Some(editor) = &mut self.crop_editor {
            let dragging = editor.stop_drag();
            return editor.hovered.take().is_some() || dragging || stopped;
        }
        stopped
    }

    pub(super) fn canvas_cursor(&self) -> CursorStyle {
        if let Some(editor) = &self.crop_editor {
            let handle = editor.drag.map(|drag| drag.handle).or(editor.hovered);
            return match handle {
                Some(CropHandle::TopLeft | CropHandle::BottomRight) => {
                    CursorStyle::ResizeUpLeftDownRight
                }
                Some(CropHandle::TopRight | CropHandle::BottomLeft) => {
                    CursorStyle::ResizeUpRightDownLeft
                }
                Some(CropHandle::Top | CropHandle::Bottom) => CursorStyle::ResizeUpDown,
                Some(CropHandle::Left | CropHandle::Right) => CursorStyle::ResizeLeftRight,
                Some(CropHandle::Move) if editor.drag.is_some() => CursorStyle::ClosedHand,
                Some(CropHandle::Move) => CursorStyle::OpenHand,
                None => CursorStyle::Arrow,
            };
        }
        if self.canvas.drag.is_some() {
            CursorStyle::ClosedHand
        } else if self.current_geometry().is_some_and(Geometry::can_pan) {
            CursorStyle::OpenHand
        } else {
            CursorStyle::Arrow
        }
    }

    pub(super) fn update_canvas(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let geometry = self.current_geometry();
        self.canvas.reconcile(geometry, window);
        self.start_detail(window, cx);
        cx.notify();
    }

    pub(super) fn start_detail(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.canvas.running.is_some()
            || self.loads.pending().is_some()
            || self.export.is_running()
        {
            return;
        }
        let Some(loaded) = &self.photo else { return };
        let modes = [ViewMode::Original, ViewMode::Processed];
        let Some((mode, next_tile)) = modes.into_iter().find_map(|mode| {
            if mode == ViewMode::Processed
                && (self.preview_running || self.preview_pending || self.preview_error.is_some())
            {
                return None;
            }
            self.canvas
                .missing_tiles(mode)
                .next()
                .map(|tile| (mode, tile))
        }) else {
            return;
        };
        let photo = loaded.photo.clone();
        let input_revision = loaded.revision;
        let engine = if mode == ViewMode::Processed {
            let settings = self.settings;
            let seed = self.effect_seed;
            let auto_exposure_ev = self.effective_auto_exposure_ev();
            if let Some(engine) = self.canvas.cached_engine(settings, seed, auto_exposure_ev) {
                Some(engine)
            } else {
                match Engine::new_with_exposure(settings, seed, auto_exposure_ev) {
                    Ok(engine) => {
                        let engine = Arc::new(engine);
                        self.canvas.cache_engine(
                            settings,
                            seed,
                            auto_exposure_ev,
                            Arc::clone(&engine),
                        );
                        Some(engine)
                    }
                    Err(error) => {
                        self.preview_error = Some(format!("细节预览失败：{error}"));
                        cx.notify();
                        return;
                    }
                }
            }
        } else {
            None
        };
        let rotation = self.active_rotation();
        let crop = self.active_crop();
        let display_profile = self.display_profile.clone();
        let rect = crop.unwrap_or_else(|| photo.rotated_full_rect(rotation));
        let tiles = if engine.as_ref().is_some_and(|engine| {
            photo.prefers_preview_batch(rotation, rect, next_tile.stride, engine, TILE_SIDE)
        }) {
            self.canvas
                .missing_tiles(mode)
                .take(MAX_DETAIL_BATCH_TILES)
                .collect()
        } else {
            vec![next_tile]
        };
        let regions: Vec<_> = tiles
            .iter()
            .map(|tile| tile.region([rect.width, rect.height]))
            .collect();
        let cancelled = Arc::new(AtomicBool::new(false));
        self.canvas.running = Some(DetailJob {
            tiles,
            mode,
            input_revision,
            preview_revision: self.preview_revision,
            display_profile_revision: self.display_profile_revision,
            cancelled: cancelled.clone(),
        });
        let job = cx.background_executor().spawn(async move {
            let images = if let [region] = regions.as_slice() {
                vec![photo.preview_region(
                    rotation,
                    crop,
                    *region,
                    engine.as_deref(),
                    &cancelled,
                )?]
            } else {
                photo.preview_regions_batch(
                    rotation,
                    crop,
                    &regions,
                    engine.as_deref(),
                    &cancelled,
                )?
            };
            images
                .into_iter()
                .map(|image| {
                    (!cancelled.load(Ordering::Relaxed))
                        .then(|| prepare_render_image(image, display_profile.as_deref()))
                })
                .collect::<Option<Vec<_>>>()
        });
        cx.spawn_in(window, async move |view, cx| {
            let result = job.await;
            let _ = cx.update(|window, cx| {
                view.update(cx, |this, cx| {
                    if this.canvas.finish_detail(
                        result,
                        this.photo.as_ref().map(|loaded| loaded.revision),
                        this.preview_revision,
                        this.display_profile_revision,
                    ) {
                        cx.notify();
                    }
                    this.start_detail(window, cx);
                })
            });
        })
        .detach();
    }

    pub(super) fn photo_canvas(&self, cx: &Context<Self>) -> gpui::Canvas<Viewport> {
        let view = cx.weak_entity();
        let drawing_view = view.clone();
        canvas(
            move |bounds, window, cx| {
                let viewport = Viewport::new(bounds, window.scale_factor());
                if view
                    .upgrade()
                    .is_some_and(|view| view.read(cx).canvas.viewport != Some(viewport))
                {
                    window.defer(cx, move |window, cx| {
                        let _ = view.update(cx, |this, cx| {
                            this.canvas.viewport = Some(viewport);
                            this.update_canvas(window, cx);
                        });
                    });
                }
                viewport
            },
            move |_, viewport, window, cx: &mut App| {
                let Some(view) = drawing_view.upgrade() else {
                    return;
                };
                view.read(cx).paint_photo(viewport, window);
                let moving_view = drawing_view.clone();
                window.on_mouse_event(move |event: &MouseMoveEvent, phase, window, cx| {
                    if phase == DispatchPhase::Capture
                        && let Some(view) = moving_view.upgrade()
                    {
                        if view.read(cx).crop_editor.is_some() {
                            view.update(cx, |this, cx| this.move_crop_pointer(event, cx));
                        } else if view.read(cx).canvas.drag.is_some() {
                            view.update(cx, |this, cx| this.pan_canvas(event, window, cx));
                        }
                    }
                });
                window.on_mouse_event(move |event: &MouseUpEvent, phase, _, cx| {
                    if phase == DispatchPhase::Capture
                        && event.button == MouseButton::Left
                        && let Some(view) = drawing_view.upgrade()
                    {
                        view.update(cx, |this, cx| {
                            if this.end_crop_drag(event.position, cx) {
                                cx.stop_propagation();
                            } else if this.canvas.stop_drag() {
                                cx.notify();
                            }
                        });
                    }
                });
            },
        )
    }

    fn paint_photo(&self, viewport: Viewport, window: &mut Window) {
        let Some(loaded) = &self.photo else { return };
        let Some(frame) = self.geometry(viewport) else {
            return;
        };
        let visible = self.visible_mode();
        // Use the same transform for the overview and both sets of detail tiles.
        let original = if self.needs_transformed_original() {
            self.cropped_original.as_ref()
        } else {
            Some(&loaded.original)
        };
        let overview = match visible {
            ViewMode::Original => original,
            ViewMode::Processed => self.processed.as_ref().or(original),
        };
        let bounds = frame.bounds([0.0; 2], frame.source.map(f64::from));
        let clip = device_bounds(viewport.left, viewport.size, viewport.dpi);
        window.with_content_mask(Some(ContentMask { bounds: clip }), |window| {
            if let Some(overview) = overview {
                let _ = window.paint_image(bounds, Corners::default(), overview.clone(), 0, false);
            }
            let tiles = self.canvas.images(visible);
            for tile in frame.tiles() {
                if let Some(image) = tiles.get(&tile) {
                    tile.paint(frame, image, window);
                }
            }
        });
        if let Some(editor) = &self.crop_editor {
            paint_crop(editor.draft, frame, window);
        }
    }
}

fn paint_crop(draft: CropRect, frame: Geometry, window: &mut Window) {
    let (start, end) = frame.crop_bounds(draft);
    let (image_start, image_end) =
        frame.crop_bounds(CropRect::full(frame.source[0], frame.source[1]));
    let [left, top] = start;
    let [right, bottom] = end;
    let image_left = image_start[0];
    let image_right = image_end[0];
    let dpi = frame.viewport.dpi;
    let bounds = |start: [f64; 2], end: [f64; 2]| {
        device_bounds(start, [0, 1].map(|axis| end[axis] - start[axis]), dpi)
    };
    let scrim = rgba(0x00000099);
    for (min, max) in [
        (image_start, [image_right, top]),
        ([image_left, bottom], image_end),
        ([image_left, top], [left, bottom]),
        ([right, top], [image_right, bottom]),
    ] {
        if max[0] > min[0] && max[1] > min[1] {
            window.paint_quad(fill(bounds(min, max), scrim));
        }
    }
    let guide = rgba(0xf0f0e740);
    if right - left >= 3.0 && bottom - top >= 3.0 {
        for third in [1.0 / 3.0, 2.0 / 3.0] {
            let x = (left + (right - left) * third).round();
            let y = (top + (bottom - top) * third).round();
            window.paint_quad(fill(bounds([x, top], [x + 1.0, bottom]), guide));
            window.paint_quad(fill(bounds([left, y], [right, y + 1.0]), guide));
        }
    }
    let accent = rgb(ACCENT);
    window.paint_quad(outline(bounds(start, end), accent, BorderStyle::Solid));
    let handle_radius = (3.5 * f64::from(dpi)).round();
    for handle in CropHandle::CORNERS.into_iter().chain(CropHandle::EDGES) {
        let point = handle.point(start, end).map(f64::round);
        window.paint_quad(fill(
            bounds(
                point.map(|value| value - handle_radius),
                point.map(|value| value + handle_radius),
            ),
            accent,
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn viewport(width: f32, height: f32, dpi: f32) -> Viewport {
        Viewport::new(
            Bounds {
                origin: point(px(13.5), px(26.25)),
                size: size(px(width), px(height)),
            },
            dpi,
        )
    }

    #[test]
    fn native_tiles_land_on_exact_device_pixels_at_fractional_dpi() {
        for dpi in [1.0, 1.25, 4.0 / 3.0, 1.5, 1.75, 2.0] {
            for origin in [-12291, -2003, -3, 0, 19, 2003, 8191] {
                for width in [1, 19, 258, 1023] {
                    let bounds = device_bounds([f64::from(origin); 2], [f64::from(width); 2], dpi);
                    assert_eq!((f32::from(bounds.origin.x) * dpi).floor(), origin as f32);
                    assert_eq!((f32::from(bounds.size.width) * dpi).ceil(), width as f32);
                }
            }
            let frame = Framing::Zoom {
                scale: 1.0,
                center: [1536.3, 1024.7],
            }
            .geometry(viewport(611.0, 437.0, dpi), [3072, 2048])
            .unwrap();
            let bounds = frame.bounds([768.0, 1024.0], [1024.0, 1280.0]);
            assert_eq!((f32::from(bounds.size.width) * dpi).ceil(), 256.0);
            assert_eq!((f32::from(bounds.size.height) * dpi).ceil(), 256.0);
            assert!(frame.tiles().iter().all(|tile| tile.stride == 1));
        }
    }

    #[test]
    fn zoom_keeps_the_cursor_anchor_and_pan_clamps_at_the_edges() {
        let viewport = viewport(600.0, 400.0, 1.25);
        let source = [3200, 2200];
        let fit = Framing::Fit.geometry(viewport, source).unwrap();
        let anchor = [viewport.midpoint()[0] + 53.0, viewport.midpoint()[1] - 69.0];
        let zoomed = fit.zoom(2.0, anchor).geometry(viewport, source).unwrap();
        for (axis, cursor) in anchor.into_iter().enumerate() {
            let source_coordinate = (cursor - fit.origin[axis]) / fit.scale;
            assert!((zoomed.origin[axis] + source_coordinate * zoomed.scale - cursor).abs() <= 0.5);
        }
        let top_left = zoomed
            .pan([100_000.0; 2])
            .geometry(viewport, source)
            .unwrap();
        assert_eq!(top_left.origin, viewport.left);
        let bottom_right = zoomed
            .pan([-100_000.0; 2])
            .geometry(viewport, source)
            .unwrap();
        for (axis, length) in source.into_iter().enumerate() {
            let edge = bottom_right.origin[axis] + f64::from(length) * zoomed.scale;
            assert!((edge - (viewport.left[axis] + viewport.size[axis])).abs() <= 0.5);
        }
    }

    #[test]
    fn resize_refits_or_preserves_native_center_with_a_new_dpi() {
        let small = viewport(600.0, 400.0, 1.0);
        let large = viewport(950.0, 600.0, 1.5);
        let source = [4000, 3000];
        let fit = Framing::Fit.geometry(small, source).unwrap();
        assert!(Framing::Fit.geometry(large, source).unwrap().scale > fit.scale);
        let native = Framing::Zoom {
            scale: 1.0,
            center: [2201.0, 1301.0],
        };
        let small = native.geometry(small, source).unwrap();
        let large = native.geometry(large, source).unwrap();
        assert_eq!(small.center, large.center);
        assert_eq!(large.scale, 1.0);
        assert!(large.tiles().len() > small.tiles().len());
    }

    #[test]
    fn detail_tiles_cover_visible_source_only_and_reuse_overlap_on_pan() {
        let viewport = viewport(640.0, 480.0, 1.0);
        let source = [8197, 6149];
        let frame = Framing::Zoom {
            scale: 0.25,
            center: [4000.0, 3000.0],
        }
        .geometry(viewport, source)
        .unwrap();
        let first = frame.tiles();
        assert!((6..=12).contains(&first.len()));
        assert!(first.iter().all(|tile| tile.stride == 4));
        let next = frame
            .pan([300.0, 0.0])
            .geometry(viewport, source)
            .unwrap()
            .tiles();
        assert!(next.iter().any(|tile| first.contains(tile)));
        assert!(next.iter().any(|tile| !first.contains(tile)));
        let edge = frame
            .pan([-100_000.0; 2])
            .geometry(viewport, source)
            .unwrap();
        let corner = Tile {
            x: 8,
            y: 6,
            stride: 4,
        };
        assert!(edge.tiles().contains(&corner));
        let region = corner.region(source);
        assert_eq!((region.width, region.height), (4, 4));
    }

    #[test]
    fn obsolete_detail_cannot_be_accepted_after_edits_navigation_or_a_load() {
        let tile = Tile {
            x: 2,
            y: 1,
            stride: 1,
        };
        let other = Tile { x: 3, ..tile };
        let mut job = DetailJob {
            tiles: vec![tile, other],
            mode: ViewMode::Processed,
            input_revision: 3,
            preview_revision: 4,
            display_profile_revision: 2,
            cancelled: Arc::new(AtomicBool::new(false)),
        };
        assert!(job.is_current(&[tile], 3, 4, 2));
        assert!(job.is_current(&[other], 3, 4, 2));
        assert!(!job.is_current(&[tile], 3, 5, 2));
        assert!(!job.is_current(&[tile], 4, 4, 2));
        assert!(!job.is_current(&[tile], 3, 4, 3));
        assert!(!job.is_current(&[], 3, 4, 2));
        assert!(!job.is_current(&[Tile { stride: 2, ..tile }], 3, 4, 2));
        job.mode = ViewMode::Original;
        assert!(job.is_current(&[tile], 3, 5, 2));
        assert!(!job.is_current(&[tile], 4, 4, 2));
        assert!(!job.is_current(&[tile], 3, 5, 3));
        job.cancelled.store(true, Ordering::Relaxed);
        assert!(!job.is_current(&[tile], 3, 4, 2));
    }

    #[test]
    fn failed_detail_mode_does_not_reschedule_or_show_pending_progress() {
        let tile = Tile {
            x: 0,
            y: 0,
            stride: 1,
        };
        let detail_job = |cancelled| DetailJob {
            tiles: vec![tile],
            mode: ViewMode::Processed,
            input_revision: 3,
            preview_revision: 4,
            display_profile_revision: 2,
            cancelled: Arc::new(AtomicBool::new(cancelled)),
        };
        let mut canvas = CanvasState {
            visible: vec![tile],
            ..CanvasState::default()
        };
        canvas.running = Some(detail_job(true));
        assert!(!canvas.finish_detail(None, Some(3), 4, 2));
        canvas.running = Some(detail_job(false));
        assert!(!canvas.finish_detail(None, Some(3), 5, 2));
        assert!(canvas.missing_tiles(ViewMode::Processed).next().is_some());
        canvas.running = Some(detail_job(false));
        assert!(canvas.finish_detail(None, Some(3), 4, 2));
        assert!(canvas.running.is_none());
        assert!(canvas.missing_tiles(ViewMode::Processed).next().is_none());
        assert!(canvas.missing_tiles(ViewMode::Original).next().is_some());
        assert_eq!(
            canvas.detail_label(ViewMode::Processed).as_deref(),
            Some("细节预览不可用 · 显示已有预览"),
        );
    }

    #[test]
    fn detail_tile_progress_counts_ready_visible_tiles_and_formats_label() {
        let tiles = [
            Tile {
                x: 0,
                y: 0,
                stride: 1,
            },
            Tile {
                x: 1,
                y: 0,
                stride: 1,
            },
            Tile {
                x: 0,
                y: 1,
                stride: 1,
            },
            Tile {
                x: 1,
                y: 1,
                stride: 1,
            },
        ];
        let mut cached: HashMap<Tile, ()> = HashMap::new();
        assert_eq!(tile_progress(&[], &cached), None);
        assert_eq!(tile_progress(&tiles, &cached), Some((0, 4)));
        assert_eq!(detail_progress_label((0, 4)), "正在渲染 1∶1 细节 · 0/4");

        // Stale tiles outside the visible set do not inflate the ready count.
        cached.insert(
            Tile {
                x: 9,
                y: 9,
                stride: 1,
            },
            (),
        );
        assert_eq!(tile_progress(&tiles, &cached), Some((0, 4)));

        cached.insert(tiles[0], ());
        cached.insert(tiles[2], ());
        assert_eq!(tile_progress(&tiles, &cached), Some((2, 4)));
        assert_eq!(detail_progress_label((2, 4)), "正在渲染 1∶1 细节 · 2/4");

        cached.insert(tiles[1], ());
        cached.insert(tiles[3], ());
        assert_eq!(tile_progress(&tiles, &cached), None);
    }
}
