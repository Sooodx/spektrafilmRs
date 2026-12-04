use super::{
    CropRect, RawWhiteBalance, Rotation, downsample_linear, is_raw_path, openexr,
    raw::{RawThumbnail, decode_raw_half, extract_raw_thumbnail},
};
use crate::engine::encode_srgb;
use image::{
    DynamicImage, ImageBuffer, ImageDecoder, ImageFormat, ImageReader, Rgb32FImage, Rgba,
    RgbaImage, codecs::jpeg::JpegDecoder, imageops::FilterType, metadata::Orientation,
};
use std::{io::Cursor, path::Path, sync::atomic::AtomicBool};

pub(crate) fn load_thumbnail(path: &Path, max_side: u32) -> Result<RgbaImage, String> {
    let max_side = max_side.max(1);
    if is_raw_path(path) {
        if let Ok(Some(image)) = extract_raw_thumbnail(path).and_then(decode_raw_thumbnail) {
            return Ok(fit(image, max_side).into_rgba8());
        }
        let (linear, _, _) = decode_raw_half(path, RawWhiteBalance::Camera)?;
        return Ok(linear_thumbnail(linear, max_side, false));
    }

    let reader = ImageReader::open(path)
        .and_then(ImageReader::with_guessed_format)
        .map_err(|error| error.to_string())?;
    if reader.format() == Some(ImageFormat::OpenExr) {
        let (linear, _, _) = openexr::decode(reader.into_inner())?;
        return Ok(linear_thumbnail(linear, max_side, true));
    }
    let decoder = reader.into_decoder().map_err(|error| error.to_string())?;
    let image = decode_oriented(decoder, Orientation::NoTransforms)?;
    Ok(fit(image, max_side).into_rgba8())
}

fn fit(image: DynamicImage, max_side: u32) -> DynamicImage {
    if image.width().max(image.height()) > max_side {
        image.resize(max_side, max_side, FilterType::Triangle)
    } else {
        image
    }
}

fn decode_oriented(
    mut decoder: impl ImageDecoder,
    fallback: Orientation,
) -> Result<DynamicImage, String> {
    image::Limits::default()
        .reserve(decoder.total_bytes())
        .map_err(|error| error.to_string())?;
    let orientation = match decoder.orientation().unwrap_or(Orientation::NoTransforms) {
        Orientation::NoTransforms => fallback,
        orientation => orientation,
    };
    let mut image = DynamicImage::from_decoder(decoder).map_err(|error| error.to_string())?;
    image.apply_orientation(orientation);
    Ok(image)
}

fn raw_orientation(flip: i32) -> Orientation {
    match flip {
        3 => Orientation::Rotate180,
        5 => Orientation::Rotate270,
        6 => Orientation::Rotate90,
        _ => Orientation::NoTransforms,
    }
}

fn decode_raw_thumbnail(thumbnail: RawThumbnail) -> Result<Option<DynamicImage>, String> {
    let (mut image, flip) = match thumbnail {
        RawThumbnail::Jpeg { bytes, flip } => {
            let decoder =
                JpegDecoder::new(Cursor::new(bytes)).map_err(|error| error.to_string())?;
            return decode_oriented(decoder, raw_orientation(flip)).map(Some);
        }
        RawThumbnail::BitmapRgb8 {
            width,
            height,
            pixels,
            flip,
        } => (
            ImageBuffer::from_raw(width, height, pixels).map(DynamicImage::ImageRgb8),
            flip,
        ),
        RawThumbnail::BitmapRgb16 {
            width,
            height,
            pixels,
            flip,
        } => (
            ImageBuffer::from_raw(width, height, pixels).map(DynamicImage::ImageRgb16),
            flip,
        ),
        RawThumbnail::Missing => return Ok(None),
    };
    if let Some(image) = &mut image {
        image.apply_orientation(raw_orientation(flip));
    }
    Ok(Some(image.ok_or("RAW 缩略图尺寸无效")?))
}

fn linear_thumbnail(linear: Rgb32FImage, max_side: u32, tone_map: bool) -> RgbaImage {
    let linear = if linear.width().max(linear.height()) > max_side {
        // Keep extended-range values through resizing so highlights survive tone mapping.
        downsample_linear(
            &linear,
            max_side,
            Rotation::None,
            CropRect::full(linear.width(), linear.height()),
            &AtomicBool::new(false),
        )
        .expect("thumbnail downsampling has no cancellation source")
    } else {
        linear
    };
    RgbaImage::from_fn(linear.width(), linear.height(), |x, y| {
        let rgb = linear.get_pixel(x, y).0.map(f64::from);
        // Apply the same highlight compression to all channels to maintain their ratios.
        let scale = if tone_map {
            1.0 / (1.0 + rgb.into_iter().fold(0.0, f64::max))
        } else {
            1.0
        };
        let [r, g, b] =
            rgb.map(|value| (255.0 * encode_srgb((value * scale).clamp(0.0, 1.0))).round() as u8);
        Rgba([r, g, b, 255])
    })
}

#[cfg(test)]
mod tests;
