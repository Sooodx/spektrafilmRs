use super::SheetImage;
use cosmic_text::{Attrs, Buffer, Color, Family, FontSystem, Metrics, Shaping, SwashCache, Wrap};
use std::borrow::Cow;

pub(super) struct TextRenderer {
    fonts: FontSystem,
    cache: SwashCache,
    buffer: Buffer,
}

#[derive(Clone, Copy)]
pub(super) struct TextLine {
    x: u32,
    y: u32,
    width: u32,
    size: u32,
    right_aligned: bool,
}

impl TextLine {
    pub(super) fn new(x: u32, y: u32, width: u32, size: u32) -> Self {
        Self {
            x,
            y,
            width,
            size,
            right_aligned: false,
        }
    }

    pub(super) fn right_aligned(mut self) -> Self {
        self.right_aligned = true;
        self
    }
}

pub(super) fn line_height(font_size: u32) -> u32 {
    (font_size * 5).div_ceil(4)
}

impl TextRenderer {
    pub(super) fn new() -> Self {
        Self::with_fonts(FontSystem::new())
    }

    pub(super) fn with_fonts(mut fonts: FontSystem) -> Self {
        // Prefer a system face with Simplified Chinese coverage even when the
        // system locale is English. Advanced shaping supplies other fallback faces.
        let families = [
            "Noto Sans CJK SC",
            "Source Han Sans SC",
            "Microsoft YaHei",
            "PingFang SC",
            "WenQuanYi Micro Hei",
            "Noto Sans",
            "Open Sans",
            "DejaVu Sans",
            "Segoe UI",
            "Helvetica Neue",
        ];
        let family = families
            .into_iter()
            .find(|family| {
                fonts
                    .db()
                    .faces()
                    .any(|face| face.families.iter().any(|entry| entry.0 == *family))
            })
            .map(str::to_owned)
            .or_else(|| {
                fonts
                    .db()
                    .faces()
                    .find_map(|face| face.families.first())
                    .map(|entry| entry.0.clone())
            });
        if let Some(family) = family {
            fonts.db_mut().set_sans_serif_family(family);
        }
        let mut buffer = Buffer::new_empty(Metrics::new(12.0, 15.0));
        buffer.set_wrap(&mut fonts, Wrap::None);
        Self {
            fonts,
            cache: SwashCache::new(),
            buffer,
        }
    }

    fn shape(&mut self, text: &str) -> f32 {
        self.buffer.set_text(
            &mut self.fonts,
            text,
            &Attrs::new().family(Family::SansSerif),
            Shaping::Advanced,
        );
        self.buffer
            .layout_runs()
            .next()
            .map_or(0.0, |run| run.line_w)
    }

    fn fit(&mut self, text: &str, width: f32) -> Option<f32> {
        let full_width = self.shape(text);
        if full_width <= width {
            return Some(full_width);
        }
        if self.shape("…") > width {
            return None;
        }

        let ends: Vec<_> = text.char_indices().map(|(index, _)| index).collect();
        let mut candidate = String::new();
        let (mut lo, mut hi) = (0, ends.len());
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            candidate.clear();
            candidate.push_str(&text[..ends[mid]]);
            candidate.push('…');
            if self.shape(&candidate) <= width {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        candidate.clear();
        candidate.push_str(text[..ends[lo]].trim_end());
        candidate.push('…');
        Some(self.shape(&candidate))
    }

    pub(super) fn draw(
        &mut self,
        image: &mut SheetImage,
        line: TextLine,
        text: &str,
        color: [u16; 3],
    ) {
        if self.fonts.db().is_empty() || line.width == 0 || text.is_empty() {
            return;
        }
        let height = line_height(line.size);
        let text = if text.chars().any(char::is_control) || text.contains(['\u{2028}', '\u{2029}'])
        {
            Cow::Owned(text.replace(
                |ch: char| ch.is_control() || matches!(ch, '\u{2028}' | '\u{2029}'),
                " ",
            ))
        } else {
            Cow::Borrowed(text)
        };
        self.buffer.set_metrics(
            &mut self.fonts,
            Metrics::new(line.size as f32, height as f32),
        );
        let Some(width) = self.fit(&text, line.width as f32) else {
            return;
        };
        let offset = if line.right_aligned {
            line.width.saturating_sub(width.ceil() as u32)
        } else {
            0
        };
        self.buffer.draw(
            &mut self.fonts,
            &mut self.cache,
            Color::rgb(255, 255, 255),
            |x, y, _, _, mask| {
                if x >= 0
                    && y >= 0
                    && (x as u32) < line.width - offset
                    && (y as u32) < height
                    && let Some(pixel) =
                        image.get_pixel_mut_checked(line.x + offset + x as u32, line.y + y as u32)
                {
                    blend(&mut pixel.0, color, u32::from(mask.a()));
                }
            },
        );
    }
}

fn blend(pixel: &mut [u16; 3], color: [u16; 3], alpha: u32) {
    for (base, ink) in pixel.iter_mut().zip(color) {
        *base = ((u32::from(*base) * (255 - alpha) + u32::from(ink) * alpha + 127) / 255) as u16;
    }
}

/// A five-point polygon with four-by-four coverage samples per output pixel.
pub(super) fn draw_star(image: &mut SheetImage, x: u32, y: u32, size: u32, color: [u16; 3]) {
    let radius = size as f32 / 2.0;
    let vertices: [(f32, f32); 10] = std::array::from_fn(|index| {
        let angle = -std::f32::consts::FRAC_PI_2 + index as f32 * std::f32::consts::PI / 5.0;
        let r = if index.is_multiple_of(2) {
            radius
        } else {
            radius * 0.382
        };
        (radius + r * angle.cos(), radius + r * angle.sin())
    });
    for row in 0..size {
        for col in 0..size {
            let mut covered = 0;
            for sy in 0..4 {
                for sx in 0..4 {
                    let px = col as f32 + (sx as f32 + 0.5) / 4.0;
                    let py = row as f32 + (sy as f32 + 0.5) / 4.0;
                    let inside = vertices.iter().zip(vertices.iter().cycle().skip(1)).fold(
                        false,
                        |inside, (&(ax, ay), &(bx, by))| {
                            inside
                                ^ ((ay > py) != (by > py)
                                    && px < (bx - ax) * (py - ay) / (by - ay) + ax)
                        },
                    );
                    covered += u32::from(inside);
                }
            }
            if covered != 0
                && let Some(pixel) = image.get_pixel_mut_checked(x + col, y + row)
            {
                blend(&mut pixel.0, color, (covered * 255 + 8) / 16);
            }
        }
    }
}
