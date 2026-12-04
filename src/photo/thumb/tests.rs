use super::*;
use crate::photo::{InputEncoding, Photo};
use image::{
    ImageEncoder, Rgb, RgbImage,
    codecs::{jpeg::JpegEncoder, png::PngEncoder},
};
use std::fs::File;
use tiff::{
    encoder::{TiffEncoder, colortype::RGB8},
    tags::Tag,
};

fn pixels() -> RgbImage {
    RgbImage::from_fn(12, 8, |x, y| Rgb([x as u8 * 20, y as u8 * 30, 100]))
}

fn exif_orientation(value: u8) -> Vec<u8> {
    vec![
        b'I', b'I', 42, 0, 8, 0, 0, 0, 1, 0, 0x12, 0x01, 3, 0, 1, 0, 0, 0, value, 0, 0, 0, 0, 0, 0,
        0,
    ]
}

fn write_jpeg(writer: impl std::io::Write, pixels: &RgbImage, orientation: Option<u8>) {
    let mut jpeg = JpegEncoder::new_with_quality(writer, 98);
    if let Some(value) = orientation {
        jpeg.set_exif_metadata(exif_orientation(value)).unwrap();
    }
    jpeg.encode_image(pixels).unwrap();
}

#[test]
fn raster_thumbnails_are_upright_and_fit_the_requested_size() {
    let temp = tempfile::tempdir().unwrap();
    let jpeg = temp.path().join("photo.jpg");
    let png = temp.path().join("photo.png");
    let tiff = temp.path().join("photo.tiff");
    let pixels = pixels();
    write_jpeg(File::create(&jpeg).unwrap(), &pixels, Some(6));

    let mut encoder = PngEncoder::new(File::create(&png).unwrap());
    encoder.set_exif_metadata(exif_orientation(6)).unwrap();
    encoder
        .write_image(pixels.as_raw(), 12, 8, image::ExtendedColorType::Rgb8)
        .unwrap();

    let mut encoder = TiffEncoder::new(File::create(&tiff).unwrap()).unwrap();
    let mut tiff_image = encoder.new_image::<RGB8>(12, 8).unwrap();
    tiff_image
        .encoder()
        .write_tag(Tag::Orientation, 6_u16)
        .unwrap();
    tiff_image.write_data(pixels.as_raw()).unwrap();

    for path in [&jpeg, &png, &tiff] {
        let unrotated = image::open(path).unwrap();
        let expected = unrotated
            .rotate90()
            .resize(6, 6, FilterType::Triangle)
            .into_rgba8();
        assert_eq!(
            load_thumbnail(path, 6).unwrap(),
            expected,
            "{}",
            path.display()
        );
        assert_eq!(expected.dimensions(), (4, 6));
        assert_eq!(load_thumbnail(path, 0).unwrap().dimensions(), (1, 1));
        assert_eq!(load_thumbnail(path, 1000).unwrap().dimensions(), (8, 12));
    }
    let photo =
        Photo::open_for_thumbnail_render(&jpeg, InputEncoding::Srgb, RawWhiteBalance::Tungsten, 6)
            .unwrap();
    assert_eq!((photo.width(), photo.height()), (8, 12));
}

#[test]
fn makes_tone_mapped_exr_thumbnails() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("linear.exr");
    exr::prelude::write_rgb_file(&path, 16, 8, |_, _| (2.0_f32, 0.5_f32, 0.0_f32)).unwrap();
    let thumbnail = load_thumbnail(&path, 5).unwrap();
    assert_eq!(thumbnail.dimensions(), (5, 3));
    let [r, g, b, a] = thumbnail.get_pixel(0, 0).0;
    assert!((200..230).contains(&r));
    assert!((108..122).contains(&g));
    assert_eq!((b, a), (0, 255));
}

#[test]
fn embedded_jpeg_uses_exif_orientation_before_raw_flip() {
    let pixels = pixels();
    for (exif, flip) in [(None, 6), (Some(1), 6), (Some(6), 3), (Some(6), 6)] {
        let mut bytes = Vec::new();
        write_jpeg(&mut bytes, &pixels, exif);
        let unoriented = image::load_from_memory_with_format(&bytes, ImageFormat::Jpeg).unwrap();
        let oriented = decode_raw_thumbnail(RawThumbnail::Jpeg { bytes, flip })
            .unwrap()
            .unwrap();
        assert_eq!(oriented, unoriented.rotate90());
    }
}

#[test]
fn raw_bitmap_converts_both_depths_and_applies_flip() {
    let original = pixels();
    let pixels = original.as_raw().clone();
    let rgb8 = RawThumbnail::BitmapRgb8 {
        width: 12,
        height: 8,
        pixels: pixels.clone(),
        flip: 5,
    };
    let rgb16 = RawThumbnail::BitmapRgb16 {
        width: 12,
        height: 8,
        pixels: pixels
            .into_iter()
            .map(|sample| u16::from(sample) * 257)
            .collect(),
        flip: 5,
    };
    for bitmap in [rgb8, rgb16] {
        let decoded = decode_raw_thumbnail(bitmap).unwrap().unwrap();
        assert_eq!(decoded.into_rgb8(), image::imageops::rotate270(&original));
    }
    assert!(
        decode_raw_thumbnail(RawThumbnail::Missing)
            .unwrap()
            .is_none()
    );
}

fn write_dng(path: &Path, jpeg_thumb: bool) {
    use tiff::encoder::{Rational, SRational, colortype::Gray16};

    let mut encoder = TiffEncoder::new(File::create(path).unwrap()).unwrap();
    let mut image = encoder.new_image::<Gray16>(96, 64).unwrap();
    let ifd = image.encoder();
    ifd.write_tag(Tag::PhotometricInterpretation, 32803_u16)
        .unwrap(); // CFA
    ifd.write_tag(Tag::Orientation, 6_u16).unwrap();
    ifd.write_tag(Tag::Unknown(33421), &[2_u16, 2][..]).unwrap(); // CFARepeatPatternDim
    ifd.write_tag(Tag::Unknown(33422), &[0_u8, 1, 1, 2][..])
        .unwrap(); // RGGB
    ifd.write_tag(Tag::Unknown(50706), &[1_u8, 4, 0, 0][..])
        .unwrap(); // DNGVersion
    ifd.write_tag(Tag::Unknown(50708), "Synthetic Bayer")
        .unwrap(); // UniqueCameraModel
    ifd.write_tag(Tag::Unknown(50717), 65535_u32).unwrap(); // WhiteLevel
    let matrix =
        [4361, 3851, 1431, 2225, 7169, 606, 139, 971, 7142].map(|n| SRational { n, d: 10000 });
    ifd.write_tag(Tag::Unknown(50721), &matrix[..]).unwrap(); // ColorMatrix1
    let neutral = [const { Rational { n: 1, d: 1 } }; 3];
    ifd.write_tag(Tag::Unknown(50728), &neutral[..]).unwrap(); // AsShotNeutral
    ifd.write_tag(Tag::Unknown(50778), 21_u16).unwrap(); // CalibrationIlluminant1 (D65)
    image.write_data(&vec![16384; 96 * 64]).unwrap();

    if jpeg_thumb {
        let preview = image::imageops::resize(&pixels(), 48, 32, FilterType::Triangle);
        let mut jpeg = Vec::new();
        write_jpeg(&mut jpeg, &preview, None);
        let mut ifd = encoder.image_directory().unwrap();
        let offset = u32::try_from(ifd.write_data(jpeg.as_slice()).unwrap()).unwrap();
        ifd.write_tag(Tag::NewSubfileType, 1_u32).unwrap();
        ifd.write_tag(Tag::ImageWidth, 48_u32).unwrap();
        ifd.write_tag(Tag::ImageLength, 32_u32).unwrap();
        ifd.write_tag(Tag::Compression, 6_u16).unwrap(); // JPEG interchange
        ifd.write_tag(Tag::PhotometricInterpretation, 6_u16)
            .unwrap(); // YCbCr
        ifd.write_tag(Tag::SamplesPerPixel, 3_u16).unwrap();
        ifd.write_tag(Tag::Unknown(513), offset).unwrap(); // JPEGInterchangeFormat
        ifd.write_tag(Tag::Unknown(514), jpeg.len() as u32).unwrap(); // JPEGInterchangeFormatLength
        ifd.finish().unwrap();
    }
}

#[test]
fn dng_without_preview_falls_back_to_oriented_half_size_raw() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("no-thumb.DNG");
    write_dng(&path, false);
    assert!(matches!(
        extract_raw_thumbnail(&path).unwrap(),
        RawThumbnail::Missing
    ));
    let render_at = |size| {
        Photo::open_for_thumbnail_render(&path, InputEncoding::Srgb, RawWhiteBalance::Camera, size)
            .unwrap()
    };
    let full = render_at(1201);
    let half = render_at(1200);
    assert_eq!((full.width(), full.height()), (64, 96));
    assert_eq!((half.width(), half.height()), (32, 48));
    assert!(matches!(
        half.input_color,
        crate::photo::InputColor::RawAces
    ));
    assert_eq!(half.bits_per_channel, 16);
    let thumbnail = load_thumbnail(&path, 24).unwrap();
    assert_eq!(thumbnail.dimensions(), (16, 24));
    let [r, g, b, a] = thumbnail.get_pixel(8, 12).0;
    assert!(r > 0 && g > 0 && b > 0);
    assert_eq!(a, 255);
}

#[test]
fn dng_with_jpeg_preview_extracts_and_orients_it() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("with-thumb.DNG");
    write_dng(&path, true);
    let RawThumbnail::Jpeg { bytes, flip } = extract_raw_thumbnail(&path).unwrap() else {
        panic!("expected an embedded JPEG");
    };
    assert_eq!(flip, 6);
    let expected = image::load_from_memory_with_format(&bytes, ImageFormat::Jpeg)
        .unwrap()
        .rotate90()
        .resize(24, 24, FilterType::Triangle)
        .into_rgba8();
    assert_eq!(load_thumbnail(&path, 24).unwrap(), expected);
}
