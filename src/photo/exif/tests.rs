use super::*;
use crate::{
    engine::{Engine, OutputColorSpace, Settings},
    photo::{
        CropRect, ExportFormat, ExportProgress, InputEncoding, Photo, Rotation, output_profile,
    },
};
use image::{
    DynamicImage, ImageDecoder, ImageEncoder, Rgb, RgbImage,
    codecs::{
        jpeg::{JpegDecoder, JpegEncoder},
        png::PngEncoder,
        tiff::TiffDecoder,
    },
    metadata::Orientation,
};
use std::{fs, path::Path};
use tiff::{
    decoder::{Decoder, DecodingResult, ifd::Value},
    encoder::colortype::RGB16,
    tags::IfdPointer,
};

fn fixture() -> PhotoExif {
    PhotoExif {
        make: Some("Canon".into()),
        model: Some("Canon EOS 5D Mark II".into()),
        date_time: Some("2024:05:30 10:23:46".into()),
        artist: Some("A. Photographer".into()),
        copyright: Some("Copyright 2024".into()),
        image_description: Some("Near the coast".into()),
        exposure_time: Some((1, 250)),
        f_number: Some((28, 10)),
        iso: Some(400),
        date_time_original: Some("2024:05:30 10:23:45".into()),
        date_time_digitized: Some("2024:05:30 10:23:45".into()),
        exposure_bias: Some((-1, 3)),
        focal_length: Some((50, 1)),
        focal_length_35mm: Some(50),
        lens_make: Some("Canon".into()),
        lens_model: Some("EF 50mm f/1.8 STM".into()),
    }
}

fn photo_pixels() -> RgbImage {
    RgbImage::from_fn(19, 13, |x, y| {
        Rgb([20 + x as u8 * 11, 28 + y as u8 * 17, 120])
    })
}

fn write_jpeg(path: &Path, image: &RgbImage, metadata: Vec<u8>) {
    let mut encoder = JpegEncoder::new_with_quality(fs::File::create(path).unwrap(), 95);
    encoder.set_exif_metadata(metadata).unwrap();
    encoder.encode_image(image).unwrap();
}

fn write_png(path: &Path, image: &RgbImage, metadata: Vec<u8>) {
    let mut encoder = PngEncoder::new(fs::File::create(path).unwrap());
    encoder.set_exif_metadata(metadata).unwrap();
    encoder
        .write_image(
            image.as_raw(),
            image.width(),
            image.height(),
            image::ExtendedColorType::Rgb8,
        )
        .unwrap();
}

fn assert_sorted(reader: &ExifReader<impl Read + Seek>, directory: &[u8]) {
    let tags = directory
        .chunks_exact(4 + 2 * reader.offset_width)
        .map(|entry| reader.endian.short(&entry[..2]).unwrap());
    assert!(tags.is_sorted());
}

fn assert_normalized_tags(bytes: &[u8], size: (u32, u32), space: u16) {
    let (mut reader, offset) = ExifReader::new(Cursor::new(bytes)).unwrap();
    let root = reader.directory(offset).unwrap();
    assert_sorted(&reader, &root);
    assert_eq!(reader.unsigned(&root, Tag::Orientation), Some(1));
    assert_eq!(
        reader.ascii(&root, Tag::Software).as_deref(),
        Some("spektrafilmRs"),
    );
    let exif_offset = reader.unsigned(&root, Tag::ExifDirectory).unwrap();
    let sub_ifd = reader.directory(exif_offset).unwrap();
    assert_sorted(&reader, &sub_ifd);
    assert_eq!(reader.unsigned(&sub_ifd, COLOR_SPACE), Some(space.into()));
    assert_eq!(
        reader.unsigned(&sub_ifd, PIXEL_X_DIMENSION),
        Some(size.0.into()),
    );
    assert_eq!(
        reader.unsigned(&sub_ifd, PIXEL_Y_DIMENSION),
        Some(size.1.into()),
    );
}

#[test]
fn rotated_jpeg_exports_upright_with_all_metadata() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("rotated.jpg");
    let exif = fixture();
    let pixels = photo_pixels();
    let mut metadata = ExportExif::new(&exif, pixels.width(), pixels.height(), true)
        .jpeg_metadata()
        .unwrap();
    let (mut reader, ifd0_offset) = ExifReader::new(Cursor::new(&metadata)).unwrap();
    let root = reader.directory(ifd0_offset).unwrap();
    let index = root
        .as_chunks::<12>()
        .0
        .iter()
        .position(|entry| reader.endian.short(&entry[..2]) == Some(Tag::Orientation.to_u16()))
        .unwrap();
    let position = ifd0_offset as usize + 2 + index * 12 + 8;
    metadata[position..position + 2].copy_from_slice(&6u16.to_ne_bytes());
    write_jpeg(&source, &pixels, metadata);

    let mut decoder = JpegDecoder::new(Cursor::new(fs::read(&source).unwrap())).unwrap();
    assert_eq!(decoder.orientation().unwrap(), Orientation::Rotate90);
    let upright = DynamicImage::from_decoder(decoder)
        .unwrap()
        .rotate90()
        .into_rgb32f();
    let photo = Photo::open(&source, InputEncoding::LinearSrgb).unwrap();
    assert_eq!(photo.linear, upright);
    assert_eq!(photo.exif, exif);
    assert_eq!(
        photo.exif_summary().as_deref(),
        Some("Canon EOS 5D Mark II · EF 50mm f/1.8 STM · 50mm · f/2.8 · 1/250s · ISO 400")
    );

    let engine = Engine::new(Settings::default()).unwrap();
    let rotation = Rotation::Cw90;
    let crop = CropRect {
        x: 2,
        y: 3,
        width: 11,
        height: 7,
    };
    let size = (crop.width, crop.height);
    for space in [OutputColorSpace::Srgb, OutputColorSpace::DisplayP3] {
        for format in [
            ExportFormat::Jpeg,
            ExportFormat::Tiff16,
            ExportFormat::Tiff32F,
        ] {
            let path = dir.path().join(format!("print.{}", format.extension()));
            photo
                .export(
                    &path,
                    &engine,
                    format,
                    space,
                    rotation,
                    Some(crop),
                    true,
                    &ExportProgress::default(),
                )
                .unwrap();
            let bytes = fs::read(&path).unwrap();
            let strip_icc_timestamp = |mut icc: Vec<u8>| {
                if icc.len() >= 36 {
                    icc[24..36].fill(0);
                }
                icc
            };
            let expected_icc =
                strip_icc_timestamp(output_profile(space, format.is_linear()).encode().unwrap());
            let expected_space = if space == OutputColorSpace::Srgb && !format.is_linear() {
                1
            } else {
                u16::MAX
            };

            if format == ExportFormat::Jpeg {
                let mut jpeg = JpegDecoder::new(Cursor::new(&bytes)).unwrap();
                assert_eq!(jpeg.dimensions(), size);
                assert_eq!(jpeg.orientation().unwrap(), Orientation::NoTransforms);
                assert_eq!(
                    strip_icc_timestamp(jpeg.icc_profile().unwrap().unwrap()),
                    expected_icc
                );
                let exif_bytes = jpeg.exif_metadata().unwrap().unwrap();
                assert_eq!(PhotoExif::read(Cursor::new(&exif_bytes)), Some(fixture()));
                assert_normalized_tags(&exif_bytes, size, expected_space);
            } else {
                assert_normalized_tags(&bytes, size, expected_space);
                let mut tiff = Decoder::new(Cursor::new(&bytes)).unwrap();
                assert_eq!(tiff.dimensions().unwrap(), size);
                assert_eq!(
                    strip_icc_timestamp(tiff.get_tag_u8_vec(Tag::IccProfile).unwrap()),
                    expected_icc
                );
                assert_eq!(tiff.get_tag(Tag::Orientation).unwrap(), Value::Short(1));
                assert_tiff_tags(&mut tiff, &exif, size, expected_space);
                let mut image_tiff = TiffDecoder::new(Cursor::new(&bytes)).unwrap();
                assert_eq!(image_tiff.orientation().unwrap(), Orientation::NoTransforms);
                assert_eq!(
                    strip_icc_timestamp(image_tiff.icc_profile().unwrap().unwrap()),
                    expected_icc
                );

                let output = engine.output_transform(space, !format.is_linear());
                let progress = ExportProgress::default();
                match (format, tiff.read_image().unwrap()) {
                    (ExportFormat::Tiff16, DecodingResult::U16(pixels)) => {
                        let expected = photo
                            .render_export(
                                rotation,
                                crop,
                                &engine,
                                &output,
                                &progress,
                                &std::env::temp_dir(),
                                |value| (65535. * value.clamp(0., 1.)).round() as u16,
                            )
                            .unwrap();
                        assert_eq!(&pixels, expected.as_raw());
                        let decoded = DynamicImage::from_decoder(image_tiff).unwrap().into_rgb16();
                        assert_eq!(decoded, expected);
                    }
                    (ExportFormat::Tiff32F, DecodingResult::F32(pixels)) => {
                        let expected = photo
                            .render_export(
                                rotation,
                                crop,
                                &engine,
                                &output,
                                &progress,
                                &std::env::temp_dir(),
                                |value| value as f32,
                            )
                            .unwrap();
                        assert_eq!(&pixels, expected.as_raw());
                        let decoded = DynamicImage::from_decoder(image_tiff)
                            .unwrap()
                            .into_rgb32f();
                        assert_eq!(decoded, expected);
                    }
                    _ => panic!("unexpected TIFF pixel type"),
                }
            }

            let reopened = Photo::open(&path, InputEncoding::Srgb).unwrap();
            assert_eq!(reopened.exif, exif);
            assert_eq!((reopened.width(), reopened.height()), size);
        }
    }
}

fn assert_tiff_tags(
    decoder: &mut Decoder<impl Read + Seek>,
    exif: &PhotoExif,
    size: (u32, u32),
    space: u16,
) {
    for (tag, expected) in [
        (Tag::ImageDescription, exif.image_description.as_deref()),
        (Tag::Make, exif.make.as_deref()),
        (Tag::Model, exif.model.as_deref()),
        (Tag::DateTime, exif.date_time.as_deref()),
        (Tag::Artist, exif.artist.as_deref()),
        (Tag::Copyright, exif.copyright.as_deref()),
        (Tag::Software, Some("spektrafilmRs")),
    ] {
        assert_eq!(
            decoder.get_tag_ascii_string(tag).unwrap(),
            expected.unwrap()
        );
    }
    let offset = decoder.get_tag_u64(Tag::ExifDirectory).unwrap();
    let directory = decoder.read_directory(IfdPointer(offset)).unwrap();
    let mut sub_ifd = decoder.read_directory_tags(&directory);
    for (tag, expected) in [
        (EXPOSURE_TIME, Value::Rational(1, 250)),
        (F_NUMBER, Value::Rational(28, 10)),
        (ISO_SPEED, Value::Short(400)),
        (
            DATE_TIME_ORIGINAL,
            Value::Ascii(exif.date_time_original.clone().unwrap()),
        ),
        (
            DATE_TIME_DIGITIZED,
            Value::Ascii(exif.date_time_digitized.clone().unwrap()),
        ),
        (EXPOSURE_BIAS, Value::SRational(-1, 3)),
        (FOCAL_LENGTH, Value::Rational(50, 1)),
        (FOCAL_LENGTH_35MM, Value::Short(50)),
        (LENS_MAKE, Value::Ascii(exif.lens_make.clone().unwrap())),
        (LENS_MODEL, Value::Ascii(exif.lens_model.clone().unwrap())),
        (COLOR_SPACE, Value::Short(space)),
        (PIXEL_X_DIMENSION, Value::Unsigned(size.0)),
        (PIXEL_Y_DIMENSION, Value::Unsigned(size.1)),
    ] {
        assert_eq!(sub_ifd.get_tag(tag).unwrap(), expected, "{tag:?}");
    }
    assert!(!decoder.more_images());
}

#[test]
fn png_exif_round_trips_through_tiff_with_long_iso() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("source.png");
    let tiff = dir.path().join("photo.tiff");
    let pixels = photo_pixels();
    let exif = PhotoExif {
        iso: Some(102_400),
        ..fixture()
    };
    write_png(
        &source,
        &pixels,
        ExportExif::new(&exif, pixels.width(), pixels.height(), true)
            .jpeg_metadata()
            .unwrap(),
    );
    let photo = Photo::open(&source, InputEncoding::Srgb).unwrap();
    assert_eq!(photo.exif, exif);
    photo
        .export(
            &tiff,
            &Engine::new(Settings::default()).unwrap(),
            ExportFormat::Tiff16,
            OutputColorSpace::Srgb,
            Rotation::None,
            None,
            false,
            &ExportProgress::default(),
        )
        .unwrap();
    assert_eq!(Photo::open(&tiff, InputEncoding::Srgb).unwrap().exif, exif);
    let mut decoder = Decoder::new(Cursor::new(fs::read(&tiff).unwrap())).unwrap();
    let offset = decoder.get_tag_u64(Tag::ExifDirectory).unwrap();
    let directory = decoder.read_directory(IfdPointer(offset)).unwrap();
    let mut sub_ifd = decoder.read_directory_tags(&directory);
    assert_eq!(sub_ifd.find_tag(ISO_SPEED).unwrap(), None);
    assert_eq!(
        sub_ifd.get_tag(RECOMMENDED_EXPOSURE_INDEX).unwrap(),
        Value::Unsigned(102_400),
    );
}

#[test]
fn malformed_exif_does_not_block_raster_import() {
    let dir = tempfile::tempdir().unwrap();
    let pixels = photo_pixels();
    let bad_data = b"MM\x00\x2a\xff\xff\xff\xfc".to_vec();
    let jpeg = dir.path().join("bad-exif.jpg");
    let png = dir.path().join("bad-exif.png");
    write_jpeg(&jpeg, &pixels, bad_data.clone());
    write_png(&png, &pixels, bad_data);
    for path in [jpeg, png] {
        let photo = Photo::open(&path, InputEncoding::Srgb).unwrap();
        assert_eq!((photo.width(), photo.height()), pixels.dimensions());
        assert_eq!(photo.exif_summary(), None);
    }
}

fn classic_fixture(little: bool) -> Vec<u8> {
    let short = |value: u16| {
        if little {
            value.to_le_bytes()
        } else {
            value.to_be_bytes()
        }
    };
    let long = |value: u32| {
        if little {
            value.to_le_bytes()
        } else {
            value.to_be_bytes()
        }
    };
    let mut bytes = if little {
        b"II".to_vec()
    } else {
        b"MM".to_vec()
    };
    let entry = |tag: Tag, ty: Type, count: u32, value: [u8; 4]| {
        [
            short(tag.to_u16()).as_slice(),
            &short(ty.to_u16()),
            &long(count),
            &value,
        ]
        .concat()
    };

    bytes.extend(short(42));
    bytes.extend(long(8));
    bytes.extend(short(3));
    bytes.extend(entry(Tag::Make, Type::ASCII, 7, long(104)));
    bytes.extend(entry(Tag::Model, Type::ASCII, 4, *b"X2\0 "));
    bytes.extend(entry(Tag::ExifDirectory, Type::LONG, 1, long(50)));
    bytes.extend(long(0));
    bytes.extend(short(4));
    bytes.extend(entry(EXPOSURE_TIME, Type::RATIONAL, 1, long(112)));
    let iso = short(800);
    bytes.extend(entry(ISO_SPEED, Type::SHORT, 1, [iso[0], iso[1], 0, 0]));
    bytes.extend(entry(EXPOSURE_BIAS, Type::SRATIONAL, 1, long(120)));
    bytes.extend(entry(LENS_MODEL, Type::ASCII, 4, *b"Z\0  "));
    bytes.extend(long(0));
    bytes.extend(b" Acme\0 \0");
    bytes.extend(long(1));
    bytes.extend(long(60));
    bytes.extend(long((-2i32) as u32));
    bytes.extend(long(3));
    bytes
}

#[test]
fn reads_classic_exif_in_both_byte_orders_and_ignores_truncated_fields() {
    for little_endian in [true, false] {
        let bytes = classic_fixture(little_endian);
        let expected = PhotoExif {
            make: Some("Acme".into()),
            model: Some("X2".into()),
            exposure_time: Some((1, 60)),
            iso: Some(800),
            exposure_bias: Some((-2, 3)),
            lens_model: Some("Z".into()),
            ..PhotoExif::default()
        };
        assert_eq!(PhotoExif::read(Cursor::new(&bytes)), Some(expected));
        let partial = PhotoExif::read(Cursor::new(&bytes[..125])).unwrap();
        assert_eq!(partial.make.as_deref(), Some("Acme"));
        assert_eq!(partial.exposure_time, Some((1, 60)));
        assert_eq!(partial.exposure_bias, None);
        for len in 0..bytes.len() {
            let _ = PhotoExif::read(Cursor::new(&bytes[..len]));
        }
    }
}

#[test]
fn big_tiff_exif_reads_inline_rational_and_64_bit_ifd_pointer() {
    let mut buffer = Cursor::new(Vec::new());
    let mut encoder = TiffEncoder::new_big(&mut buffer).unwrap();
    let mut sub_ifd = encoder.extra_directory().unwrap();
    sub_ifd
        .write_tag(EXPOSURE_TIME, Rational { n: 5, d: 2 })
        .unwrap();
    let offset = sub_ifd.finish_with_offsets().unwrap().offset;
    let mut image = encoder.new_image::<RGB16>(1, 1).unwrap();
    image
        .encoder()
        .write_tag(Tag::ExifDirectory, offset)
        .unwrap();
    image.encoder().write_tag(Tag::Model, "Camera").unwrap();
    image.write_data(&[0, 0, 0]).unwrap();
    let exif = PhotoExif::read(buffer).unwrap();
    assert_eq!(exif.model.as_deref(), Some("Camera"));
    assert_eq!(exif.exposure_time, Some((5, 2)));
}

#[test]
fn summary_formats_fractional_values_and_omits_long_lens_names() {
    let exif = PhotoExif {
        make: Some("acme".into()),
        model: Some("ACME X2".into()),
        date_time: Some("2024:05:30 10:23:46".into()),
        exposure_time: Some((5, 2)),
        focal_length: Some((355, 10)),
        f_number: Some((8, 1)),
        lens_model: Some("A lens name too long to appear in the photo inspector".into()),
        ..PhotoExif::default()
    };
    assert_eq!(
        exif.summary().as_deref(),
        Some("ACME X2 · 35.5mm · f/8 · 2.5s")
    );
    assert_eq!(
        PhotoExif {
            artist: Some("Photographer".into()),
            ..PhotoExif::default()
        }
        .summary(),
        None,
    );
}

#[test]
fn jpeg_rejects_metadata_larger_than_an_app1_segment() {
    let exif = PhotoExif {
        image_description: Some("x".repeat(65_530)),
        ..PhotoExif::default()
    };
    assert!(
        ExportExif::new(&exif, 1, 1, true)
            .jpeg_metadata()
            .unwrap_err()
            .contains("JPEG APP1")
    );
}

#[test]
fn compact_exif_summary_formats_available_exposure_values() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("exposure.jpg");
    let pixels = photo_pixels();
    for (mut exif, expected) in [
        (fixture(), Some("35mm · f/2.8 · 1/250s · ISO 400")),
        (
            PhotoExif {
                exposure_time: Some((5, 2)),
                iso: Some(80),
                ..PhotoExif::default()
            },
            Some("2.5s · ISO 80"),
        ),
        (
            PhotoExif {
                make: Some("Canon".into()),
                ..PhotoExif::default()
            },
            None,
        ),
    ] {
        if exif.focal_length.is_some() {
            exif.focal_length = Some((35, 1));
        }
        let metadata = ExportExif::new(&exif, pixels.width(), pixels.height(), true)
            .jpeg_metadata()
            .unwrap();
        write_jpeg(&path, &pixels, metadata);
        let photo = Photo::open(&path, InputEncoding::Srgb).unwrap();
        assert_eq!(photo.exif_capture_summary().as_deref(), expected);
    }
}
