use crate::photo::CropRect;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CropAspect {
    Free,
    Original,
    Ratio(u32, u32),
}

impl CropAspect {
    fn ratio(self, image: [u32; 2], swapped: bool) -> Option<[f64; 2]> {
        let [width, height] = match self {
            Self::Free => return None,
            Self::Original => image,
            Self::Ratio(width, height) => [width, height],
        };
        let sides = if swapped {
            [height, width]
        } else {
            [width, height]
        };
        let longest = f64::from(width.max(height));
        Some(sides.map(|side| f64::from(side) / longest))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CropHandle {
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
    Top,
    Right,
    Bottom,
    Left,
    Move,
}

impl CropHandle {
    pub(super) const CORNERS: [Self; 4] = [
        Self::TopLeft,
        Self::TopRight,
        Self::BottomLeft,
        Self::BottomRight,
    ];
    pub(super) const EDGES: [Self; 4] = [Self::Top, Self::Right, Self::Bottom, Self::Left];

    // Each axis describes which side of the box follows the pointer.
    fn direction(self) -> [i64; 2] {
        match self {
            Self::TopLeft => [-1, -1],
            Self::TopRight => [1, -1],
            Self::BottomLeft => [-1, 1],
            Self::BottomRight => [1, 1],
            Self::Top => [0, -1],
            Self::Right => [1, 0],
            Self::Bottom => [0, 1],
            Self::Left => [-1, 0],
            Self::Move => [0, 0],
        }
    }

    pub(super) fn point(self, start: [f64; 2], end: [f64; 2]) -> [f64; 2] {
        let direction = self.direction();
        [0, 1].map(|axis| match direction[axis] {
            -1 => start[axis],
            1 => end[axis],
            _ => (start[axis] + end[axis]) * 0.5,
        })
    }
}

pub(super) fn hit_test(
    start: [f64; 2],
    end: [f64; 2],
    pointer: [f64; 2],
    radius: f64,
) -> Option<CropHandle> {
    [CropHandle::CORNERS, CropHandle::EDGES]
        .into_iter()
        .find_map(|handles| {
            handles
                .into_iter()
                .map(|handle| {
                    let direction = handle.direction();
                    let handle_point = handle.point(start, end);
                    let delta = [0, 1].map(|axis| {
                        let nearest = if direction[axis] == 0 {
                            pointer[axis].clamp(start[axis], end[axis])
                        } else {
                            handle_point[axis]
                        };
                        pointer[axis] - nearest
                    });
                    (handle, delta[0].hypot(delta[1]))
                })
                .filter(|&(_, distance)| distance <= radius)
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(handle, _)| handle)
        })
        .or_else(|| {
            (0..2)
                .all(|axis| (start[axis]..=end[axis]).contains(&pointer[axis]))
                .then_some(CropHandle::Move)
        })
}

pub(super) struct CropEditor {
    pub(super) draft: CropRect,
    pub(super) aspect: CropAspect,
    pub(super) hovered: Option<CropHandle>,
    pub(super) drag: Option<CropDrag>,
    swapped: bool,
}

impl CropEditor {
    pub(super) fn new(draft: CropRect) -> Self {
        Self {
            draft,
            aspect: CropAspect::Free,
            hovered: None,
            drag: None,
            swapped: false,
        }
    }

    pub(super) fn reset(&mut self, full: CropRect) {
        *self = Self::new(full);
    }

    pub(super) fn select_aspect(&mut self, aspect: CropAspect, image: [u32; 2]) {
        if aspect != self.aspect {
            self.aspect = aspect;
            self.swapped = false;
            self.fit_aspect(image);
        }
    }

    pub(super) fn can_swap(&self, image: [u32; 2]) -> bool {
        self.aspect
            .ratio(image, self.swapped)
            .is_some_and(|[x, y]| x != y)
    }

    pub(super) fn swap_orientation(&mut self, image: [u32; 2]) {
        if self.can_swap(image) {
            self.swapped = !self.swapped;
            self.fit_aspect(image);
        }
    }

    fn fit_aspect(&mut self, image: [u32; 2]) {
        self.hovered = None;
        self.drag = None;
        if let Some(ratio) = self.aspect.ratio(image, self.swapped) {
            let min = min_side(image);
            let size = [self.draft.width, self.draft.height];
            let fitted = locked_size(ratio, size, min, f64::INFINITY);
            let container = if fitted.iter().all(|&side| side >= min) {
                self.draft
            } else {
                CropRect::full(image[0], image[1])
            };
            let extent = [container.width, container.height];
            let origin = [container.x, container.y];
            let size = locked_size(ratio, extent, min, f64::INFINITY);
            self.draft = rect(
                [0, 1].map(|axis| origin[axis] + (extent[axis] - size[axis]) / 2),
                size,
            );
        }
    }

    pub(super) fn drag_to(&mut self, pointer: [f64; 2], image: [u32; 2]) -> bool {
        let Some(drag) = self.drag else { return false };
        let next = drag.update(pointer, image, self.aspect.ratio(image, self.swapped));
        let changed = self.draft != next;
        self.draft = next;
        changed
    }

    pub(super) fn stop_drag(&mut self) -> bool {
        self.drag.take().is_some()
    }
}

#[derive(Clone, Copy)]
pub(super) struct CropDrag {
    pub(super) handle: CropHandle,
    initial: CropRect,
    pointer: [f64; 2],
}

impl CropDrag {
    pub(super) fn new(handle: CropHandle, initial: CropRect, pointer: [f64; 2]) -> Self {
        Self {
            handle,
            initial,
            pointer,
        }
    }

    fn update(self, pointer: [f64; 2], image: [u32; 2], ratio: Option<[f64; 2]>) -> CropRect {
        let start = [self.initial.x, self.initial.y];
        let size = [self.initial.width, self.initial.height];
        let delta = [0, 1].map(|axis| pointer[axis] - self.pointer[axis]);
        if delta == [0.0; 2] {
            return self.initial;
        }
        if self.handle == CropHandle::Move {
            return rect(
                [0, 1].map(|axis| {
                    (f64::from(start[axis]) + delta[axis])
                        .round()
                        .clamp(0.0, f64::from(image[axis] - size[axis])) as u32
                }),
                size,
            );
        }

        let direction = self.handle.direction();
        let min = min_side(image);
        let desired =
            [0, 1].map(|axis| f64::from(size[axis]) + direction[axis] as f64 * delta[axis]);
        let max = [0, 1].map(|axis| match direction[axis] {
            -1 => start[axis] + size[axis],
            1 => image[axis] - start[axis],
            // Keep the perpendicular center of an edge drag fixed.
            _ => size[axis] + 2 * start[axis].min(image[axis] - start[axis] - size[axis]),
        });
        let size_after = if let Some(ratio) = ratio {
            // Project the moving axes onto the aspect ratio from the fixed anchor.
            let (projection, length_squared) = (0..2).filter(|&axis| direction[axis] != 0).fold(
                (0.0, 0.0),
                |(dot, length), axis| {
                    (
                        dot + desired[axis] * ratio[axis],
                        length + ratio[axis].powi(2),
                    )
                },
            );
            locked_size(ratio, max, min, projection / length_squared)
        } else {
            [0, 1].map(|axis| {
                if direction[axis] == 0 {
                    size[axis]
                } else {
                    desired[axis]
                        .round()
                        .clamp(f64::from(min.min(max[axis])), f64::from(max[axis]))
                        as u32
                }
            })
        };
        let origin = [0, 1].map(|axis| match direction[axis] {
            -1 => start[axis] + size[axis] - size_after[axis],
            1 => start[axis],
            _ => {
                ((2 * i64::from(start[axis]) + i64::from(size[axis]) - i64::from(size_after[axis]))
                    / 2) as u32
            }
        });
        rect(origin, size_after)
    }
}

fn rect([x, y]: [u32; 2], [width, height]: [u32; 2]) -> CropRect {
    CropRect {
        x,
        y,
        width,
        height,
    }
}

fn min_side([width, height]: [u32; 2]) -> u32 {
    16.min(width).min(height).max(1)
}

fn locked_size(ratio: [f64; 2], max: [u32; 2], min: u32, desired: f64) -> [u32; 2] {
    let max_scale = (f64::from(max[0]) / ratio[0]).min(f64::from(max[1]) / ratio[1]);
    let min_scale = f64::from(min) / ratio[0].min(ratio[1]);
    // Round the longest side first, then derive the other side from it.
    // Even coprime original ratios can resize in single-pixel increments.
    let scale = desired.clamp(min_scale.min(max_scale), max_scale).round();
    [0, 1].map(|axis| {
        (ratio[axis] * scale)
            .round()
            .clamp(1.0, f64::from(max[axis])) as u32
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn drag(editor: &mut CropEditor, handle: CropHandle, delta: [f64; 2], image: [u32; 2]) {
        editor.drag = Some(CropDrag::new(handle, editor.draft, [0.0; 2]));
        editor.drag_to(delta, image);
        editor.stop_drag();
    }

    #[test]
    fn hit_testing_prefers_corners_then_edges_then_the_interior() {
        let hit = |pointer| hit_test([100.0, 200.0], [200.0, 300.0], pointer, 12.0);
        for (pointer, expected) in [
            ([106.0, 205.0], CropHandle::TopLeft),
            ([197.0, 206.0], CropHandle::TopRight),
            ([103.0, 295.0], CropHandle::BottomLeft),
            ([195.0, 296.0], CropHandle::BottomRight),
            ([120.0, 205.0], CropHandle::Top),
            ([195.0, 230.0], CropHandle::Right),
            ([180.0, 308.0], CropHandle::Bottom),
            ([91.0, 260.0], CropHandle::Left),
            ([150.0, 250.0], CropHandle::Move),
        ] {
            assert_eq!(hit(pointer), Some(expected));
        }
        assert_eq!(hit([60.0, 180.0]), None);
        assert_eq!(
            hit_test([0.0, 0.0], [8.0, 8.0], [7.0, 7.0], 12.0),
            Some(CropHandle::BottomRight)
        );
    }

    #[test]
    fn free_drags_clamp_each_edge_and_keep_the_opposite_anchor() {
        let image = [100, 80];
        let initial = rect([20, 15], [60, 50]);
        let mut editor = CropEditor::new(initial);
        for (handle, delta, expected) in [
            (
                CropHandle::TopLeft,
                [999.0, 999.0],
                rect([64, 49], [16, 16]),
            ),
            (
                CropHandle::BottomRight,
                [-999.0, -999.0],
                rect([20, 15], [16, 16]),
            ),
            (
                CropHandle::TopRight,
                [999.0, -999.0],
                rect([20, 0], [80, 65]),
            ),
            (
                CropHandle::BottomLeft,
                [-999.0, 999.0],
                rect([0, 15], [80, 65]),
            ),
            (CropHandle::Top, [999.0, -999.0], rect([20, 0], [60, 65])),
            (CropHandle::Right, [999.0, -999.0], rect([20, 15], [80, 50])),
            (CropHandle::Bottom, [999.0, 999.0], rect([20, 15], [60, 65])),
            (CropHandle::Left, [-999.0, 999.0], rect([0, 15], [80, 50])),
            (CropHandle::Move, [-999.0, 999.0], rect([0, 30], [60, 50])),
            (CropHandle::Move, [999.0, -999.0], rect([40, 0], [60, 50])),
        ] {
            editor.reset(initial);
            drag(&mut editor, handle, delta, image);
            assert_eq!(editor.draft, expected);
        }

        let small = CropRect::full(15, 9);
        editor.reset(small);
        drag(&mut editor, CropHandle::BottomRight, [-100.0; 2], [15, 9]);
        assert_eq!(editor.draft, rect([0; 2], [9; 2]));
    }

    #[test]
    fn all_locked_aspects_keep_their_ratio_and_bounds_for_corner_edge_and_move_drags() {
        let image = [653, 417];
        for (aspect, [width, height]) in [
            (CropAspect::Original, image),
            (CropAspect::Ratio(3, 2), [3, 2]),
            (CropAspect::Ratio(4, 3), [4, 3]),
            (CropAspect::Ratio(1, 1), [1, 1]),
            (CropAspect::Ratio(16, 9), [16, 9]),
        ] {
            let initial = rect([90, 70], [390, 264]);
            let mut editor = CropEditor::new(initial);
            editor.select_aspect(aspect, image);
            assert!(editor.draft.x >= initial.x && editor.draft.y >= initial.y);
            assert!(editor.draft.width == initial.width || editor.draft.height == initial.height);
            assert_eq!(editor.can_swap(image), width != height);
            for swapped in [false, true] {
                let base = editor.draft;
                let ratio = if swapped {
                    [height, width]
                } else {
                    [width, height]
                };
                for handle in CropHandle::CORNERS
                    .into_iter()
                    .chain(CropHandle::EDGES)
                    .chain([CropHandle::Move])
                {
                    for delta in [[900.0, 990.0], [-999.0, -888.0], [-180.0, 80.0]] {
                        editor.draft = base;
                        drag(&mut editor, handle, delta, image);
                        let draft = editor.draft;
                        assert!(draft.validate_for(image[0], image[1]).is_ok());
                        assert!(draft.width >= 16 && draft.height >= 16);
                        let cross = u64::from(draft.width) * u64::from(ratio[1]);
                        let inverse = u64::from(draft.height) * u64::from(ratio[0]);
                        assert!(
                            cross.abs_diff(inverse) <= u64::from(ratio[0].max(ratio[1])) / 2,
                            "{draft:?}, {ratio:?}"
                        );
                    }
                }
                editor.draft = base;
                editor.swap_orientation(image);
            }
            editor.reset(CropRect::full(image[0], image[1]));
            assert_eq!(editor.aspect, CropAspect::Free);
            assert!(!editor.can_swap(image));
            assert_eq!(editor.draft, CropRect::full(image[0], image[1]));
        }
    }

    #[test]
    fn locked_drag_recomputes_from_the_initial_rectangle_and_pointer() {
        let initial = rect([15, 20], [90, 60]);
        let image = [240, 200];
        let make_editor = || {
            let mut editor = CropEditor::new(initial);
            editor.select_aspect(CropAspect::Ratio(3, 2), image);
            editor.drag = Some(CropDrag::new(
                CropHandle::Right,
                editor.draft,
                [113.5, 49.2],
            ));
            editor
        };
        let target = [142.5, 89.2];
        let mut direct = make_editor();
        direct.drag_to(target, image);
        let mut stepped = make_editor();
        for point in [[112.5, 49.2], [5.0, 49.2], [300.0, 50.0], target] {
            stepped.drag_to(point, image);
        }
        assert_eq!(stepped.draft, direct.draft);
        assert_eq!(stepped.draft.x, initial.x);
        let center = stepped.draft.y * 2 + stepped.draft.height;
        let initial_center = initial.y * 2 + initial.height;
        assert!(center.abs_diff(initial_center) <= 1);
        stepped.drag_to([113.5, 49.2], image);
        assert_eq!(stepped.draft, initial);
    }

    #[test]
    fn ratio_selection_can_expand_from_a_tiny_crop_and_supports_tiny_images() {
        let mut editor = CropEditor::new(rect([42, 29], [2, 3]));
        editor.select_aspect(CropAspect::Ratio(4, 3), [640, 480]);
        assert_eq!(editor.draft, CropRect::full(640, 480));
        editor.reset(CropRect::full(1, 1));
        editor.select_aspect(CropAspect::Ratio(16, 9), [1, 1]);
        assert_eq!(editor.draft, CropRect::full(1, 1));
    }
}
