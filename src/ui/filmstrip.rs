use super::{
    Darkroom, EditHistory, EditParameters, file_name,
    layout::{
        ACCENT, ButtonStyle, CANVAS, LINE, MUTED, PANEL, SECONDARY, SELECTED, SHELL, SUBTLE_LINE,
        button, segment_button, segmented_group,
    },
    load::LoadInput,
    render_image,
};
use crate::{
    photo::{DisplayProfile, thumb::load_thumbnail},
    roll::{Roll, RollFilter, RollFrame, RollSort},
};
use gpui::{
    Context, Div, FontWeight, ObjectFit, PathPromptOptions, Point, RenderImage, ScrollHandle,
    Window, div, img, prelude::*, px, rgb,
};
use image::RgbaImage;
use std::{
    collections::{HashMap, HashSet, VecDeque},
    ops::Range,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

const SWITCH_DELAY: Duration = Duration::from_millis(120);
const METADATA_DELAY: Duration = Duration::from_millis(300);
const THUMB_MAX_SIDE: u32 = 240;
const THUMB_CAPACITY: usize = 256;
const THUMB_WORKERS: usize = 2;
const PREFETCH_RADIUS: usize = 24;
const CARD_WIDTH: f32 = 108.;
const CARD_GAP: f32 = 6.;
const CARD_STRIDE: f32 = CARD_WIDTH + CARD_GAP;
const STRIP_PADDING: f32 = 8.;

pub(super) struct FrameSessionState {
    pub parameters: EditParameters,
    history: EditHistory,
    baseline: Option<EditParameters>,
}

impl FrameSessionState {
    pub fn is_edited(&self) -> bool {
        self.baseline != Some(self.parameters)
    }
}

pub(super) struct RollSession {
    pub roll: Roll,
    pub revision: u64,
    pub active_index: Option<usize>,
    pub filmstrip_open: bool,
    pub frame_edits: HashMap<PathBuf, FrameSessionState>,
    pub warning: Option<String>,
    scroll: ScrollHandle,
    thumbs: ThumbnailCache,
    baseline: Option<EditParameters>,
    deferred_switch: Option<DeferredSwitch>,
    metadata_lane: Arc<MetadataLane>,
}

struct DeferredSwitch {
    outgoing: PathBuf,
    ready_at: Instant,
}

impl RollSession {
    fn new(roll: Roll, revision: u64, warning: Option<String>) -> Self {
        let active_index = (!roll.frames.is_empty()).then_some(0);
        Self {
            roll,
            revision,
            active_index,
            filmstrip_open: true,
            frame_edits: HashMap::new(),
            warning,
            scroll: ScrollHandle::new(),
            thumbs: ThumbnailCache::default(),
            baseline: None,
            deferred_switch: None,
            metadata_lane: Arc::new(MetadataLane::default()),
        }
    }

    pub fn active_frame(&self) -> Option<&RollFrame> {
        self.roll.frames.get(self.active_index?)
    }

    pub fn title(&self) -> String {
        file_name(&self.roll.root)
    }

    fn reveal_active(&self, window: &Window) {
        let visible = self.roll.visible_indices();
        if let Some(index) = self.active_index
            && let Ok(position) = visible.binary_search(&index)
        {
            let width = f32::from(window.viewport_size().width);
            let left = STRIP_PADDING + position as f32 * CARD_STRIDE;
            let right = left + CARD_WIDTH + STRIP_PADDING;
            let offset = f32::from(-self.scroll.offset().x)
                .min(left - STRIP_PADDING)
                .max(right - width)
                .max(0.);
            self.scroll.set_offset(Point::new(px(-offset), px(0.)));
        }
    }
}

#[derive(Default)]
struct ThumbnailCache {
    images: HashMap<PathBuf, Thumbnail>,
    lru: VecDeque<PathBuf>,
    in_flight: HashSet<PathBuf>,
    failed: HashSet<PathBuf>,
}

struct Thumbnail {
    image: Arc<RenderImage>,
    edited: bool,
}

impl ThumbnailCache {
    fn touch(&mut self, path: &Path) {
        if let Some(index) = self.lru.iter().position(|entry| entry == path)
            && let Some(path) = self.lru.remove(index)
        {
            self.lru.push_back(path);
        }
    }

    fn insert(
        &mut self,
        path: PathBuf,
        image: Arc<RenderImage>,
        edited: bool,
    ) -> Option<Arc<RenderImage>> {
        if !edited && self.images.get(&path).is_some_and(|entry| entry.edited) {
            return None;
        }
        self.failed.remove(&path);
        if let Some(index) = self.lru.iter().position(|entry| entry == &path) {
            self.lru.remove(index);
        }
        self.lru.push_back(path.clone());

        let previous = self.images.insert(path, Thumbnail { image, edited });
        if self.images.len() > THUMB_CAPACITY {
            let oldest = self
                .lru
                .pop_front()
                .expect("the cache contains the inserted frame");
            return self.images.remove(&oldest).map(|entry| entry.image);
        }
        previous.map(|entry| entry.image)
    }
}

#[derive(Default)]
struct MetadataLane {
    revision: AtomicU64,
    writing: Mutex<()>,
}

pub(super) struct PendingMetadata {
    snapshot: Roll,
    lane: Arc<MetadataLane>,
    revision: u64,
    result: Mutex<Option<Result<(), String>>>,
}

impl PendingMetadata {
    fn new(roll: &Roll, lane: &Arc<MetadataLane>) -> Self {
        Self {
            snapshot: roll.clone(),
            lane: lane.clone(),
            revision: lane.revision.fetch_add(1, Ordering::Relaxed) + 1,
            result: Mutex::default(),
        }
    }

    pub(super) fn save(&self) -> Option<Result<(), String>> {
        let _writing = self.lane.writing.lock().unwrap();
        if self.revision != self.lane.revision.load(Ordering::Relaxed) {
            return None;
        }
        let mut result = self.result.lock().unwrap();
        Some(
            result
                .get_or_insert_with(|| self.snapshot.save_metadata())
                .clone(),
        )
    }
}

pub(super) fn paths_match(a: &Path, b: &Path) -> bool {
    a == b
        || a.canonicalize()
            .is_ok_and(|a| b.canonicalize().is_ok_and(|b| a == b))
}

pub(super) fn preview_thumbnail(
    image: &RgbaImage,
    profile: Option<&DisplayProfile>,
) -> Arc<RenderImage> {
    let scale = f64::from(THUMB_MAX_SIDE) / f64::from(image.width().max(image.height()).max(1));
    let thumbnail = if scale >= 1. {
        image.clone()
    } else {
        let width = (f64::from(image.width()) * scale).round().max(1.) as u32;
        let height = (f64::from(image.height()) * scale).round().max(1.) as u32;
        image::imageops::thumbnail(image, width, height)
    };
    render_image(thumbnail, profile)
}

fn strip_viewport(length: usize, offset: f32, width: f32) -> Range<usize> {
    let content_width = length as f32 * CARD_STRIDE - CARD_GAP + 2. * STRIP_PADDING;
    let offset = offset.clamp(0., (content_width - width).max(0.));
    let first = ((offset - STRIP_PADDING).max(0.) / CARD_STRIDE) as usize;
    let end =
        (((offset + width - STRIP_PADDING).max(0.) / CARD_STRIDE).ceil() as usize).min(length);
    first.min(end)..end
}

fn strip_spacer(cards: usize) -> Option<Div> {
    (cards > 0).then(|| {
        div()
            .flex_none()
            .w(px(cards as f32 * CARD_STRIDE - CARD_GAP))
    })
}

fn prefetch_order(
    visible: &[usize],
    active: Option<usize>,
    first: usize,
    count: usize,
) -> Vec<usize> {
    let first = first.min(visible.len());
    let end = first.saturating_add(count).min(visible.len());
    let pivot = active.map(|index| visible.partition_point(|&candidate| candidate < index));
    let mut order = Vec::new();
    if let Some(pivot) = pivot.filter(|&pivot| (first..end).contains(&pivot)) {
        order.push(visible[pivot]);
        for distance in 1..=PREFETCH_RADIUS {
            if pivot + distance < end {
                order.push(visible[pivot + distance]);
            }
            if let Some(before) = pivot
                .checked_sub(distance)
                .filter(|&before| before >= first)
            {
                order.push(visible[before]);
            }
        }
        order.extend(
            (first..end)
                .filter(|&position| position.abs_diff(pivot) > PREFETCH_RADIUS)
                .map(|position| visible[position]),
        );
    } else {
        order.extend_from_slice(&visible[first..end]);
    }

    // Prefetch the next few nearby frames after every on-screen tile has an image.
    if let Some(pivot) = pivot
        && (first..=end).contains(&pivot)
    {
        for distance in 1..=PREFETCH_RADIUS {
            if let Some(&index) = visible
                .get(pivot + distance)
                .filter(|_| pivot + distance >= end)
            {
                order.push(index);
            }
            if let Some(before) = pivot.checked_sub(distance).filter(|&before| before < first) {
                order.push(visible[before]);
            }
        }
    }
    order
}

impl Darkroom {
    pub(super) fn choose_directory(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.has_open_dialog() || self.crop_editor.is_some() {
            return;
        }
        self.commit_edit_gesture(cx);
        self.dialog_open = true;
        let revision = self.roll_revision;
        let selection = cx.prompt_for_paths(PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some("打开拍摄目录".into()),
        });
        cx.notify();
        cx.spawn_in(window, async move |view, cx| {
            let result = selection.await;
            let _ = cx.update(|window, cx| {
                view.update(cx, |this, cx| {
                    this.dialog_open = false;
                    if this.roll_revision == revision {
                        match result {
                            Ok(Ok(Some(paths))) => {
                                if let Some(path) = paths.into_iter().next() {
                                    this.open_roll(path, window, cx);
                                }
                            }
                            Ok(Ok(None)) => {}
                            Ok(Err(error)) => {
                                this.load_error = Some(format!("无法打开目录选择器：{error}"))
                            }
                            Err(_) => this.load_error = Some("目录选择器意外关闭".into()),
                        }
                    }
                    cx.notify();
                })
            });
        })
        .detach();
    }

    pub(super) fn open_roll(&mut self, path: PathBuf, window: &mut Window, cx: &mut Context<Self>) {
        self.commit_edit_gesture(cx);
        self.close_roll(window, cx);
        self.roll_revision += 1;
        let revision = self.roll_revision;
        self.roll_scanning = true;
        self.loads.cancel();
        self.reconcile_applied_input();
        self.missing_edit = None;
        self.load_error = None;
        let pending_metadata = self.metadata_saves.clone();
        let scan = cx.background_executor().spawn(async move {
            let pending = path
                .canonicalize()
                .ok()
                .and_then(|root| pending_metadata.get(&root));
            let save_warning = pending
                .and_then(|pending| pending.save())
                .and_then(Result::err);
            Roll::open_with_warning(&path).map(|(roll, warning)| (roll, save_warning.or(warning)))
        });
        cx.spawn_in(window, async move |view, cx| {
            let result = scan.await;
            let _ = cx.update(|window, cx| {
                view.update(cx, |this, cx| {
                    if this.roll_revision != revision {
                        return;
                    }
                    this.roll_scanning = false;
                    match result {
                        Ok((roll, warning)) => {
                            this.crop_editor = None;
                            this.clear_roll_workspace(window);
                            this.roll = Some(RollSession::new(roll, revision, warning));
                            this.queue_selected_frame(Instant::now(), window, cx);
                        }
                        Err(error) => {
                            this.load_error = Some(error);
                            this.start_preview(window, cx);
                            this.start_detail(window, cx);
                        }
                    }
                    cx.notify();
                })
            });
        })
        .detach();
        cx.notify();
    }

    fn clear_roll_workspace(&mut self, window: &mut Window) {
        self.photo_session += 1;
        self.canvas.reset_framing();
        self.canvas.invalidate(true, window);
        if let Some(loaded) = self.photo.take() {
            let _ = window.drop_image(loaded.original);
        }
        for image in self
            .processed
            .take()
            .into_iter()
            .chain(self.cropped_original.take())
        {
            let _ = window.drop_image(image);
        }
        self.preview_revision += 1;
        if let Some(cancelled) = &self.preview_cancel {
            cancelled.store(true, Ordering::Relaxed);
        }
        self.preview_pending = false;
        self.preview_error = None;
        self.rotation = crate::photo::Rotation::None;
        self.crop = None;
        self.metered_ev = None;
    }

    pub(super) fn close_roll(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.roll.is_none() && !self.roll_scanning {
            return;
        }
        self.roll_revision += 1;
        self.roll_scanning = false;
        if let Some(session) = self.roll.take() {
            for entry in session.thumbs.images.into_values() {
                let _ = window.drop_image(entry.image);
            }
        }
        if self
            .loads
            .pending()
            .is_some_and(|request| matches!(request.input, LoadInput::RollFrame { .. }))
        {
            self.loads.cancel();
        }
        self.load_error = None;
        self.start_preview(window, cx);
        self.start_detail(window, cx);
        cx.notify();
    }

    pub(super) fn roll_frame_index(&self, path: &Path) -> Option<usize> {
        let frames = &self.roll.as_ref()?.roll.frames;
        frames
            .iter()
            .position(|frame| frame.path == path)
            .or_else(|| {
                let canonical = path.canonicalize().ok()?;
                frames.iter().position(|frame| {
                    frame.path == canonical
                        || frame
                            .path
                            .canonicalize()
                            .is_ok_and(|path| path == canonical)
                })
            })
    }

    pub(super) fn roll_frame_unsettled(&self) -> bool {
        self.roll_scanning
            || self
                .roll
                .as_ref()
                .and_then(RollSession::active_frame)
                .is_some_and(|frame| {
                    self.photo
                        .as_ref()
                        .is_none_or(|loaded| loaded.path != frame.path)
                })
    }

    fn roll_controls_enabled(&self) -> bool {
        self.roll.is_some() && !self.has_open_dialog()
    }

    fn can_navigate_roll(&self) -> bool {
        self.roll_controls_enabled() && self.crop_editor.is_none()
    }

    fn save_displayed_frame(&mut self, outgoing: &Path) {
        if self.loads.pending().is_some()
            || self
                .photo
                .as_ref()
                .is_none_or(|loaded| loaded.path != outgoing)
        {
            return;
        }
        if let Some(parameters) = self.edit_parameters()
            && let Some(session) = &mut self.roll
        {
            session.frame_edits.insert(
                outgoing.to_owned(),
                FrameSessionState {
                    parameters,
                    history: self.history.clone(),
                    baseline: session.baseline,
                },
            );
        }
    }

    pub(super) fn select_roll_frame(
        &mut self,
        index: usize,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if !self.can_navigate_roll() {
            return;
        }
        let session = self
            .roll
            .as_ref()
            .expect("navigation requires an open roll");
        if index >= session.roll.frames.len() {
            return;
        }
        if session.active_index == Some(index) && self.load_error.is_none() {
            return;
        }

        self.commit_edit_gesture(cx);
        let outgoing = self
            .roll
            .as_ref()
            .and_then(RollSession::active_frame)
            .map(|frame| frame.path.clone());
        if let Some(path) = &outgoing {
            self.save_displayed_frame(path);
        }
        let input_pending = self
            .loads
            .pending()
            .is_some_and(|request| request.input.is_photo_edit());
        let session = self
            .roll
            .as_mut()
            .expect("navigation requires an open roll");
        session.active_index = Some(index);
        session.reveal_active(window);
        let ready_at = Instant::now() + SWITCH_DELAY;
        if input_pending {
            // Let a queued RAW WB or encoding change settle before capturing that frame's history.
            if let Some(deferred) = &mut session.deferred_switch {
                deferred.ready_at = ready_at;
            } else if let Some(outgoing) = outgoing.filter(|path| {
                self.photo
                    .as_ref()
                    .is_some_and(|loaded| &loaded.path == path)
            }) {
                session.deferred_switch = Some(DeferredSwitch { outgoing, ready_at });
            }
        } else {
            self.queue_selected_frame(ready_at, window, cx);
        }
        self.load_error = None;
        cx.notify();
    }

    pub(super) fn complete_deferred_switch(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(deferred) = self
            .roll
            .as_mut()
            .and_then(|session| session.deferred_switch.take())
        else {
            return;
        };
        self.save_displayed_frame(&deferred.outgoing);
        self.queue_selected_frame(deferred.ready_at, window, cx);
    }

    fn queue_selected_frame(
        &mut self,
        ready_at: Instant,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(session) = &self.roll else { return };
        let Some(frame) = session.active_frame() else {
            return;
        };
        if self
            .photo
            .as_ref()
            .is_some_and(|loaded| loaded.path == frame.path)
        {
            // The user stepped back before a different frame could replace the canvas.
            self.loads.cancel();
            self.start_preview(window, cx);
            self.start_detail(window, cx);
            return;
        }
        self.load_error = None;
        self.loads.open_roll_frame(
            frame.path.clone(),
            self.encoding,
            frame.has_sidecar,
            session
                .frame_edits
                .get(&frame.path)
                .map(|saved| saved.parameters),
            ready_at,
        );
        self.start_load(window, cx);
    }

    pub(super) fn restore_roll_frame_history(&mut self, restored: bool) {
        let Some(loaded) = &self.photo else { return };
        let Some(session) = &mut self.roll else {
            return;
        };
        session.baseline = if restored {
            if let Some(saved) = session.frame_edits.get(&loaded.path) {
                self.history = saved.history.clone();
                saved.baseline
            } else {
                None
            }
        } else {
            session.frame_edits.remove(&loaded.path);
            self.history.current()
        };
    }

    pub(super) fn displayed_roll_parameters(&self) -> Option<(&Path, EditParameters, bool)> {
        let session = self.roll.as_ref()?;
        let path = &self.photo.as_ref()?.path;
        let parameters = self.edit_parameters()?;
        session
            .roll
            .frames
            .iter()
            .any(|frame| &frame.path == path)
            .then_some((path, parameters, session.baseline != Some(parameters)))
    }

    pub(super) fn mark_roll_sidecar(&mut self, source: &Path, saved: &Path) {
        if let Some(index) = self.roll_frame_index(source)
            && paths_match(&source.with_extension("spektrafilm.json"), saved)
            && let Some(session) = &mut self.roll
        {
            session.roll.frames[index].has_sidecar = true;
            if let Some(state) = session.frame_edits.get_mut(source) {
                state.baseline = None;
            }
            if self
                .photo
                .as_ref()
                .is_some_and(|loaded| loaded.path == source)
            {
                session.baseline = None;
            }
        }
    }

    pub(super) fn step_roll(&mut self, forward: bool, window: &mut Window, cx: &mut Context<Self>) {
        let Some(session) = &self.roll else { return };
        let index = match session.active_index {
            Some(index) if forward => session.roll.next_visible(index),
            Some(index) => session.roll.prev_visible(index),
            None => session.roll.visible_indices().first().copied(),
        };
        if let Some(index) = index {
            self.select_roll_frame(index, window, cx);
        }
    }

    fn filter_roll(&mut self, filter: RollFilter, window: &mut Window, cx: &mut Context<Self>) {
        if !self.can_navigate_roll() {
            return;
        }
        let session = self
            .roll
            .as_mut()
            .expect("navigation requires an open roll");
        if session.roll.filter == filter {
            return;
        }
        session.roll.filter = filter;
        session.scroll.set_offset(Point::default());
        if filter == RollFilter::Starred
            && session.active_frame().is_none_or(|frame| !frame.starred)
            && let Some(index) = session.roll.visible_indices().first().copied()
        {
            self.select_roll_frame(index, window, cx);
        } else {
            session.reveal_active(window);
        }
        cx.notify();
    }

    fn sort_roll(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.can_navigate_roll() {
            return;
        }
        let session = self
            .roll
            .as_mut()
            .expect("navigation requires an open roll");
        let active = session.active_frame().map(|frame| frame.path.clone());
        let sort = match session.roll.sort {
            RollSort::NameAsc => RollSort::NameDesc,
            RollSort::NameDesc => RollSort::NameAsc,
        };
        session.roll.set_sort(sort);
        session.active_index = active.and_then(|path| {
            session
                .roll
                .frames
                .iter()
                .position(|frame| frame.path == path)
        });
        session.reveal_active(window);
        cx.notify();
    }

    pub(super) fn toggle_filmstrip(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.roll_controls_enabled() {
            return;
        }
        let session = self
            .roll
            .as_mut()
            .expect("navigation requires an open roll");
        session.filmstrip_open = !session.filmstrip_open;
        if session.filmstrip_open {
            session.reveal_active(window);
        }
        cx.notify();
    }

    pub(super) fn toggle_active_star(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(index) = self.roll.as_ref().and_then(|session| session.active_index) {
            self.toggle_roll_star(index, window, cx);
        }
    }

    fn toggle_roll_star(&mut self, index: usize, window: &mut Window, cx: &mut Context<Self>) {
        if !self.roll_controls_enabled() {
            return;
        }
        let session = self
            .roll
            .as_mut()
            .expect("navigation requires an open roll");
        if index >= session.roll.frames.len() {
            return;
        }
        session.roll.toggle_star(index);
        let root = session.roll.root.clone();
        let revision = session.revision;
        let pending = Arc::new(PendingMetadata::new(&session.roll, &session.metadata_lane));
        self.metadata_saves.insert(root.clone(), pending.clone());
        let executor = cx.background_executor().clone();
        let save = executor.spawn({
            let pending = pending.clone();
            let timer = executor.timer(METADATA_DELAY);
            async move {
                timer.await;
                pending.save()
            }
        });
        cx.spawn_in(window, async move |view, cx| {
            let result = save.await;
            let _ = view.update(cx, |this, cx| {
                if this
                    .metadata_saves
                    .get(&root)
                    .is_none_or(|entry| !Arc::ptr_eq(entry, &pending))
                {
                    return;
                }
                this.metadata_saves.remove(&root);
                if let Some(session) = this
                    .roll
                    .as_mut()
                    .filter(|session| session.revision == revision)
                    && let Some(result) = result
                {
                    session.warning = result.err();
                    cx.notify();
                }
            });
        })
        .detach();
        cx.notify();
    }

    pub(super) fn preview_thumb_target(&self, path: &Path) -> Option<(u64, PathBuf)> {
        let session = self.roll.as_ref()?;
        (self.crop_editor.is_none()
            && session
                .active_frame()
                .is_some_and(|frame| frame.path == path))
        .then(|| (session.revision, path.to_owned()))
    }

    pub(super) fn store_preview_thumb(
        &mut self,
        (revision, path): (u64, PathBuf),
        image: Arc<RenderImage>,
        window: &mut Window,
    ) {
        if let Some(session) = self
            .roll
            .as_mut()
            .filter(|session| session.revision == revision)
            && let Some(old) = session.thumbs.insert(path, image, true)
        {
            let _ = window.drop_image(old);
        }
    }

    pub(super) fn prefetch_roll_thumbnails(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(session) = self.roll.as_mut().filter(|session| session.filmstrip_open) else {
            return;
        };
        let visible = session.roll.visible_indices();
        let viewport = strip_viewport(
            visible.len(),
            f32::from(-session.scroll.offset().x),
            f32::from(window.viewport_size().width),
        );
        for &index in &visible[viewport.clone()] {
            session.thumbs.touch(&session.roll.frames[index].path);
        }
        if self.thumb_workers >= THUMB_WORKERS {
            return;
        }
        let mut paths = Vec::new();
        for index in prefetch_order(
            &visible,
            session.active_index,
            viewport.start,
            viewport.len(),
        ) {
            let path = &session.roll.frames[index].path;
            if !session.thumbs.images.contains_key(path)
                && !session.thumbs.failed.contains(path)
                && session.thumbs.in_flight.insert(path.clone())
            {
                paths.push(path.clone());
                if paths.len() + self.thumb_workers == THUMB_WORKERS {
                    break;
                }
            }
        }
        let revision = session.revision;
        self.thumb_workers += paths.len();
        for path in paths {
            let source = path.clone();
            let job = cx.background_executor().spawn(async move {
                load_thumbnail(&source, THUMB_MAX_SIDE).map(|mut image| {
                    for pixel in image.pixels_mut() {
                        let alpha = u16::from(pixel.0[3]);
                        for color in &mut pixel.0[..3] {
                            *color = ((u16::from(*color) * alpha + 127) / 255) as u8;
                        }
                    }
                    render_image(image, None)
                })
            });
            cx.spawn_in(window, async move |view, cx| {
                let result = job.await;
                let _ = cx.update(|window, cx| {
                    view.update(cx, |this, cx| {
                        this.thumb_workers -= 1;
                        if let Some(session) = this
                            .roll
                            .as_mut()
                            .filter(|session| session.revision == revision)
                        {
                            session.thumbs.in_flight.remove(&path);
                            match result {
                                Ok(image) => {
                                    if let Some(old) = session.thumbs.insert(path, image, false) {
                                        let _ = window.drop_image(old);
                                    }
                                }
                                Err(_) => {
                                    session.thumbs.failed.insert(path);
                                }
                            }
                        }
                        cx.notify();
                    })
                });
            })
            .detach();
        }
    }

    pub(super) fn roll_workspace_controls(&self, cx: &Context<Self>) -> Option<Div> {
        let session = self.roll.as_ref()?;
        let index = self
            .photo
            .as_ref()
            .and_then(|loaded| {
                session
                    .roll
                    .frames
                    .iter()
                    .position(|frame| frame.path == loaded.path)
            })
            .or(session.active_index)?;
        let frame = &session.roll.frames[index];
        Some(
            div()
                .flex()
                .flex_none()
                .items_center()
                .gap_2()
                .child(div().text_xs().text_color(rgb(SECONDARY)).child(format!(
                    "{:02} / {:02}",
                    index + 1,
                    session.roll.frames.len()
                )))
                .child(
                    button(
                        "workspace-roll-star",
                        if frame.starred {
                            "★ 已星标"
                        } else {
                            "☆ 标星"
                        },
                        if frame.starred {
                            ButtonStyle::Selected
                        } else {
                            ButtonStyle::Normal
                        },
                        self.roll_controls_enabled(),
                        cx.listener(move |this, _, window, cx| {
                            this.toggle_roll_star(index, window, cx)
                        }),
                    )
                    .h(px(22.))
                    .px_2(),
                ),
        )
    }

    pub(super) fn filmstrip(&self, window: &Window, cx: &Context<Self>) -> Option<Div> {
        let session = self.roll.as_ref()?;
        let enabled = self.can_navigate_roll();
        let filters = [
            (
                RollFilter::All,
                format!("全部 ({})", session.roll.frames.len()),
            ),
            (
                RollFilter::Starred,
                format!("已星标 ({})", session.roll.starred_count()),
            ),
        ];
        let header = div()
            .flex()
            .flex_none()
            .items_center()
            .justify_between()
            .h(px(34.))
            .px_2()
            .gap_2()
            .bg(rgb(PANEL))
            .border_t_1()
            .border_color(rgb(LINE))
            .child(
                div()
                    .flex()
                    .flex_1()
                    .min_w_0()
                    .items_center()
                    .gap_2()
                    .child(
                        div()
                            .truncate()
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .child(session.title()),
                    )
                    .child(
                        div()
                            .flex_none()
                            .text_xs()
                            .text_color(rgb(SECONDARY))
                            .child(format!("共 {} 张", session.roll.frames.len())),
                    )
                    .child(
                        segmented_group().flex_none().children(
                            filters
                                .into_iter()
                                .enumerate()
                                .map(|(index, (filter, label))| {
                                    segment_button(
                                        ("roll-filter", index),
                                        label,
                                        session.roll.filter == filter,
                                        enabled,
                                        cx.listener(move |this, _, window, cx| {
                                            this.filter_roll(filter, window, cx)
                                        }),
                                    )
                                    .h(px(20.))
                                }),
                        ),
                    )
                    .child(
                        button(
                            "roll-sort",
                            match session.roll.sort {
                                RollSort::NameAsc => "文件名 ↑",
                                RollSort::NameDesc => "文件名 ↓",
                            },
                            ButtonStyle::Normal,
                            enabled,
                            cx.listener(|this, _, window, cx| this.sort_roll(window, cx)),
                        )
                        .flex_none()
                        .h(px(24.))
                        .px_2(),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_none()
                    .items_center()
                    .gap_1()
                    .child(
                        button(
                            "roll-contact-sheet",
                            "接触印相…",
                            ButtonStyle::Normal,
                            self.can_contact_sheet(),
                            cx.listener(|this, _, window, cx| this.open_contact_sheet(window, cx)),
                        )
                        .h(px(24.))
                        .px_2(),
                    )
                    .child(
                        button(
                            "roll-batch-export",
                            "批量导出…",
                            ButtonStyle::Normal,
                            self.can_batch_export(),
                            cx.listener(|this, _, window, cx| this.open_batch_export(window, cx)),
                        )
                        .h(px(24.))
                        .px_2(),
                    )
                    .child(
                        button(
                            "roll-collapse",
                            if session.filmstrip_open {
                                "收起 ▾"
                            } else {
                                "展开底片条 ▸"
                            },
                            ButtonStyle::Normal,
                            self.roll_controls_enabled(),
                            cx.listener(|this, _, window, cx| this.toggle_filmstrip(window, cx)),
                        )
                        .h(px(24.))
                        .px_2(),
                    )
                    .child(
                        button(
                            "roll-close",
                            "关闭目录",
                            ButtonStyle::Normal,
                            self.roll_controls_enabled(),
                            cx.listener(|this, _, window, cx| this.close_roll(window, cx)),
                        )
                        .h(px(24.))
                        .px_2(),
                    ),
            );
        Some(
            div()
                .flex()
                .flex_col()
                .flex_none()
                .min_w_0()
                .child(header)
                .when(session.filmstrip_open, |bar| {
                    let visible = session.roll.visible_indices();
                    let strip = div()
                        .id("filmstrip-scroll")
                        .flex()
                        .flex_none()
                        .items_center()
                        .min_w_0()
                        .h(px(114.))
                        .px(px(STRIP_PADDING))
                        .gap(px(CARD_GAP))
                        .bg(rgb(SHELL))
                        .overflow_x_scroll()
                        .track_scroll(&session.scroll);
                    bar.child(if visible.is_empty() {
                        strip
                            .justify_center()
                            .child(div().text_xs().text_color(rgb(MUTED)).child(
                                if session.roll.frames.is_empty() {
                                    "此目录没有可打开的照片"
                                } else {
                                    "暂无星标照片"
                                },
                            ))
                    } else {
                        let viewport = strip_viewport(
                            visible.len(),
                            f32::from(-session.scroll.offset().x),
                            f32::from(window.viewport_size().width),
                        );
                        let first = viewport.start.saturating_sub(2);
                        let end = (viewport.end + 2).min(visible.len());
                        strip
                            .children(strip_spacer(first))
                            .children(
                                visible[first..end]
                                    .iter()
                                    .map(|&index| self.filmstrip_tile(session, index, enabled, cx)),
                            )
                            .children(strip_spacer(visible.len() - end))
                    })
                }),
        )
    }

    fn filmstrip_tile(
        &self,
        session: &RollSession,
        index: usize,
        enabled: bool,
        cx: &Context<Self>,
    ) -> impl IntoElement {
        let frame = &session.roll.frames[index];
        let active = session.active_index == Some(index);
        let edited = frame.has_sidecar
            || session
                .frame_edits
                .get(&frame.path)
                .is_some_and(FrameSessionState::is_edited)
            || active
                && self
                    .photo
                    .as_ref()
                    .is_some_and(|loaded| loaded.path == frame.path)
                && self.edit_parameters() != session.baseline;
        let image = div()
            .relative()
            .h(px(68.))
            .bg(rgb(CANVAS))
            .rounded_sm()
            .overflow_hidden()
            .flex()
            .items_center()
            .justify_center()
            .child(
                if let Some(thumb) = session.thumbs.images.get(&frame.path) {
                    img(thumb.image.clone())
                        .size_full()
                        .object_fit(ObjectFit::Contain)
                        .into_any_element()
                } else {
                    div()
                        .text_xs()
                        .text_color(rgb(MUTED))
                        .child(if session.thumbs.failed.contains(&frame.path) {
                            "无预览"
                        } else {
                            "加载中"
                        })
                        .into_any_element()
                },
            )
            .child(
                div()
                    .absolute()
                    .top(px(2.))
                    .left(px(2.))
                    .px_1()
                    .flex()
                    .items_center()
                    .rounded_sm()
                    .bg(rgb(SHELL))
                    .text_xs()
                    .text_color(rgb(SECONDARY))
                    .child(format!("{:02}", index + 1))
                    .when(edited, |chip| {
                        chip.child(div().ml_1().text_color(rgb(ACCENT)).child("●"))
                    }),
            )
            .child(
                button(
                    ("filmstrip-star", index),
                    if frame.starred { "★" } else { "☆" },
                    if frame.starred {
                        ButtonStyle::Selected
                    } else {
                        ButtonStyle::Normal
                    },
                    self.roll_controls_enabled(),
                    cx.listener(move |this, _, window, cx| {
                        cx.stop_propagation();
                        this.toggle_roll_star(index, window, cx);
                    }),
                )
                .absolute()
                .top(px(2.))
                .right(px(2.))
                .size(px(20.))
                .px_0(),
            );

        div()
            .id(("filmstrip-frame", index))
            .flex()
            .flex_col()
            .flex_none()
            .gap_1()
            .w(px(CARD_WIDTH))
            .h(px(102.))
            .p_1()
            .rounded_md()
            .border_1()
            .border_color(rgb(if active { ACCENT } else { SUBTLE_LINE }))
            .bg(rgb(if active { SELECTED } else { PANEL }))
            .child(image)
            .child(
                div()
                    .px_1()
                    .truncate()
                    .text_xs()
                    .child(frame.file_name.clone()),
            )
            .when(enabled, |tile| {
                tile.cursor_pointer()
                    .on_click(cx.listener(move |this, _, window, cx| {
                        this.select_roll_frame(index, window, cx);
                    }))
            })
    }
}

#[cfg(test)]
mod tests;
