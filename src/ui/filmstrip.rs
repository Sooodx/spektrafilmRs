use super::{
    Darkroom, DarkroomSession, file_name,
    layout::{
        ACCENT, ButtonStyle, CANVAS, LINE, MUTED, PANEL, SECONDARY, SELECTED, SHELL, SUBTLE_LINE,
        button, segment_button, segmented_group,
    },
    preview::ThumbnailTarget,
    render_image,
    session::RollState,
};
use crate::{
    photo::{DisplayProfile, thumb::load_thumbnail},
    roll::{Roll, RollFilter, RollSort},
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

const METADATA_DELAY: Duration = Duration::from_millis(300);
const THUMB_MAX_SIDE: u32 = 240;
const THUMB_CAPACITY: usize = 256;
const THUMB_WORKERS: usize = 2;
const PREFETCH_RADIUS: usize = 24;
const CARD_WIDTH: f32 = 108.;
const CARD_GAP: f32 = 6.;
const CARD_STRIDE: f32 = CARD_WIDTH + CARD_GAP;
const STRIP_PADDING: f32 = 8.;

pub(super) struct FilmstripState {
    open: bool,
    scroll: ScrollHandle,
    thumbs: ThumbnailCache,
    metadata_lane: Arc<MetadataLane>,
}

impl Default for FilmstripState {
    fn default() -> Self {
        Self {
            open: true,
            scroll: ScrollHandle::new(),
            thumbs: ThumbnailCache::default(),
            metadata_lane: Arc::new(MetadataLane::default()),
        }
    }
}

impl FilmstripState {
    fn reveal_active(&self, roll: &RollState, window: &Window) {
        let visible = roll.roll.visible_indices();
        if let Some(index) = roll.active_index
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
        if !self.capabilities().can_choose_directory {
            return;
        }
        self.commit_edit_gesture(window, cx);
        self.dialog_open = true;
        let revision = self.session.roll_revision();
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
                    if this.session.roll_revision() == revision {
                        match result {
                            Ok(Ok(Some(paths))) => {
                                if let Some(path) = paths.into_iter().next() {
                                    this.open_roll(path, window, cx);
                                }
                            }
                            Ok(Ok(None)) => {}
                            Ok(Err(error)) => this.set_load_error(
                                Some(format!("无法打开目录选择器：{error}")),
                                window,
                                cx,
                            ),
                            Err(_) => {
                                this.set_load_error(Some("目录选择器意外关闭".into()), window, cx)
                            }
                        }
                    }
                    cx.notify();
                })
            });
        })
        .detach();
    }

    pub(super) fn open_roll(&mut self, path: PathBuf, window: &mut Window, cx: &mut Context<Self>) {
        self.commit_edit_gesture(window, cx);
        let revision = self.session_transaction(window, cx, DarkroomSession::begin_roll_scan);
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
                    this.update_session(window, cx, |session| {
                        session.finish_roll_scan(revision, result, Instant::now())
                    });
                })
            });
        })
        .detach();
    }

    fn close_roll(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.update_session(window, cx, DarkroomSession::close_roll);
    }

    pub(super) fn reset_filmstrip(&mut self, window: &mut Window) {
        if let Some(strip) = self.filmstrip.take() {
            for entry in strip.thumbs.images.into_values() {
                let _ = window.drop_image(entry.image);
            }
        }
        self.filmstrip = self.session.roll().map(|_| FilmstripState::default());
    }

    pub(super) fn reset_roll_scroll(&self) {
        if let Some(strip) = &self.filmstrip {
            strip.scroll.set_offset(Point::default());
        }
    }

    pub(super) fn reveal_active_frame(&self, window: &Window) {
        if let (Some(strip), Some(roll)) = (&self.filmstrip, self.session.roll()) {
            strip.reveal_active(roll, window);
        }
    }

    fn select_roll_frame(&mut self, index: usize, window: &mut Window, cx: &mut Context<Self>) {
        if self.capabilities().can_navigate_roll {
            self.commit_edit_gesture(window, cx);
            self.update_session(window, cx, |session| {
                session.select_roll_frame(index, Instant::now())
            });
        }
    }

    pub(super) fn step_roll(&mut self, forward: bool, window: &mut Window, cx: &mut Context<Self>) {
        if self.capabilities().can_navigate_roll {
            self.commit_edit_gesture(window, cx);
            self.update_session(window, cx, |session| {
                session.step_roll(forward, Instant::now())
            });
        }
    }

    fn filter_roll(&mut self, filter: RollFilter, window: &mut Window, cx: &mut Context<Self>) {
        if self.capabilities().can_navigate_roll {
            self.commit_edit_gesture(window, cx);
            self.update_session(window, cx, |session| {
                session.filter_roll(filter, Instant::now())
            });
        }
    }

    fn sort_roll(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.capabilities().can_navigate_roll {
            self.update_session(window, cx, DarkroomSession::sort_roll);
        }
    }

    pub(super) fn toggle_filmstrip(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.capabilities().roll_controls_enabled
            && let Some(strip) = &mut self.filmstrip
        {
            strip.open = !strip.open;
            if strip.open {
                self.reveal_active_frame(window);
            }
            cx.notify();
        }
    }

    pub(super) fn toggle_active_star(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(index) = self.session.roll().and_then(|roll| roll.active_index) {
            self.toggle_roll_star(index, window, cx);
        }
    }

    fn toggle_roll_star(&mut self, index: usize, window: &mut Window, cx: &mut Context<Self>) {
        if self.capabilities().roll_controls_enabled {
            self.update_session(window, cx, |session| session.toggle_star(index));
        }
    }

    pub(super) fn save_roll_stars(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let (Some(roll), Some(strip)) = (self.session.roll(), &self.filmstrip) else {
            return;
        };
        let root = roll.roll.root.clone();
        let revision = roll.revision;
        let pending = Arc::new(PendingMetadata::new(&roll.roll, &strip.metadata_lane));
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
            let _ = cx.update(|window, cx| {
                view.update(cx, |this, cx| {
                    if this
                        .metadata_saves
                        .get(&root)
                        .is_none_or(|entry| !Arc::ptr_eq(entry, &pending))
                    {
                        return;
                    }
                    this.metadata_saves.remove(&root);
                    if let Some(result) = result {
                        this.update_session(window, cx, |session| {
                            session.finish_star_update(revision, result)
                        });
                    }
                })
            });
        })
        .detach();
    }

    pub(super) fn preview_thumb_target(&self, path: &Path) -> Option<ThumbnailTarget> {
        let session = self.session.roll()?;
        (self.crop_editor.is_none()
            && session
                .active_frame()
                .is_some_and(|frame| frame.path == path))
        .then(|| ThumbnailTarget {
            roll_revision: session.revision,
            path: path.to_owned(),
        })
    }

    pub(super) fn store_preview_thumb(
        &mut self,
        ThumbnailTarget {
            roll_revision,
            path,
        }: ThumbnailTarget,
        image: Arc<RenderImage>,
        window: &mut Window,
    ) {
        if self.session.roll_revision() == roll_revision
            && let Some(strip) = &mut self.filmstrip
            && let Some(old) = strip.thumbs.insert(path, image, true)
        {
            let _ = window.drop_image(old);
        }
    }

    pub(super) fn prefetch_roll_thumbnails(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let (Some(session), Some(strip)) = (
            self.session.roll(),
            self.filmstrip.as_mut().filter(|strip| strip.open),
        ) else {
            return;
        };
        let visible = session.roll.visible_indices();
        let viewport = strip_viewport(
            visible.len(),
            f32::from(-strip.scroll.offset().x),
            f32::from(window.viewport_size().width),
        );
        for &index in &visible[viewport.clone()] {
            strip.thumbs.touch(&session.roll.frames[index].path);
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
            if !strip.thumbs.images.contains_key(path)
                && !strip.thumbs.failed.contains(path)
                && strip.thumbs.in_flight.insert(path.clone())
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
                        if this.session.roll_revision() == revision
                            && let Some(strip) = &mut this.filmstrip
                        {
                            strip.thumbs.in_flight.remove(&path);
                            match result {
                                Ok(image) => {
                                    if let Some(old) = strip.thumbs.insert(path, image, false) {
                                        let _ = window.drop_image(old);
                                    }
                                }
                                Err(_) => {
                                    strip.thumbs.failed.insert(path);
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
        let session = self.session.roll()?;
        let index = self
            .session
            .photo()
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
                        self.capabilities().roll_controls_enabled,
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
        let session = self.session.roll()?;
        let strip = self.filmstrip.as_ref()?;
        let actions = self.capabilities();
        let enabled = actions.can_navigate_roll;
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
                            .child(file_name(&session.roll.root)),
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
                            actions.can_contact_sheet,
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
                            actions.can_batch_export,
                            cx.listener(|this, _, window, cx| this.open_batch_export(window, cx)),
                        )
                        .h(px(24.))
                        .px_2(),
                    )
                    .child(
                        button(
                            "roll-collapse",
                            if strip.open {
                                "收起 ▾"
                            } else {
                                "展开底片条 ▸"
                            },
                            ButtonStyle::Normal,
                            actions.roll_controls_enabled,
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
                            actions.roll_controls_enabled,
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
                .when(strip.open, |bar| {
                    let visible = session.roll.visible_indices();
                    let tiles = div()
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
                        .track_scroll(&strip.scroll);
                    bar.child(if visible.is_empty() {
                        tiles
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
                            f32::from(-strip.scroll.offset().x),
                            f32::from(window.viewport_size().width),
                        );
                        let first = viewport.start.saturating_sub(2);
                        let end = (viewport.end + 2).min(visible.len());
                        tiles
                            .children(strip_spacer(first))
                            .children(visible[first..end].iter().map(|&index| {
                                self.filmstrip_tile(
                                    session,
                                    strip,
                                    index,
                                    enabled,
                                    actions.roll_controls_enabled,
                                    cx,
                                )
                            }))
                            .children(strip_spacer(visible.len() - end))
                    })
                }),
        )
    }

    fn filmstrip_tile(
        &self,
        session: &RollState,
        strip: &FilmstripState,
        index: usize,
        enabled: bool,
        star_enabled: bool,
        cx: &Context<Self>,
    ) -> impl IntoElement {
        let frame = &session.roll.frames[index];
        let active = session.active_index == Some(index);
        let edited = self.session.is_frame_edited(index);
        let image = div()
            .relative()
            .h(px(68.))
            .bg(rgb(CANVAS))
            .rounded_sm()
            .overflow_hidden()
            .flex()
            .items_center()
            .justify_center()
            .child(if let Some(thumb) = strip.thumbs.images.get(&frame.path) {
                img(thumb.image.clone())
                    .size_full()
                    .object_fit(ObjectFit::Contain)
                    .into_any_element()
            } else {
                div()
                    .text_xs()
                    .text_color(rgb(MUTED))
                    .child(if strip.thumbs.failed.contains(&frame.path) {
                        "无预览"
                    } else {
                        "加载中"
                    })
                    .into_any_element()
            })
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
                    star_enabled,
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
