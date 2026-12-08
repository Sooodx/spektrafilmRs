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

    pub(crate) fn thumbnail_dimensions(self, max_side: u32) -> (u32, u32) {
        let scale = f64::from(max_side) / f64::from(self.width.max(self.height));
        let width = (f64::from(self.width) * scale).round().max(1.) as u32;
        let height = (f64::from(self.height) * scale).round().max(1.) as u32;
        (width, height)
    }

    pub(super) fn padded(self, pad: u32, (width, height): (u32, u32)) -> Self {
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

    pub(super) fn union(self, other: Self) -> Self {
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

    pub(super) fn pixels(self) -> u64 {
        u64::from(self.width) * u64::from(self.height)
    }

    pub(super) fn pixel_index(self, x: u32, y: u32) -> usize {
        (y - self.y) as usize * self.width as usize + (x - self.x) as usize
    }
}
