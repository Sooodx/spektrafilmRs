use super::*;
use image::{DynamicImage, ImageDecoder, codecs::jpeg::JpegDecoder};
use std::io::Cursor;
use tiff::{
    decoder::{Decoder, DecodingResult},
    tags::IfdPointer,
};

const SPACE: OutputColorSpace = OutputColorSpace::DisplayP3;

fn encode(output: ImageOutput<'_>, progress: &ExportProgress) -> Result<Vec<u8>, String> {
    let mut bytes = Cursor::new(Vec::new());
    CancellableWriter::encode(&mut bytes, progress, |writer| {
        writer.write_image(output, SPACE)
    })?;
    Ok(bytes.into_inner())
}

fn assert_profile(mut actual: Vec<u8>, linear: bool) {
    let mut expected = output_profile(SPACE, linear).encode().unwrap();
    for icc in [&mut actual, &mut expected] {
        icc[24..36].fill(0);
    }
    assert_eq!(actual, expected);
}

#[test]
fn jpeg_page_rounds_samples_like_prequantized_photo_but_omits_exif() {
    let source = PhotoExif::default();
    let rgb16 = Rgb16Image::from_raw(2, 1, vec![0, 128, 129, 65406, 65407, 65535]).unwrap();
    let rgb8 = RgbImage::from_raw(2, 1, vec![0, 0, 1, 254, 255, 255]).unwrap();
    let progress = ExportProgress::default();
    let view = JpegRgb16 {
        rgb: &rgb16,
        progress: &progress,
    };
    for (x, y, pixel) in rgb8.enumerate_pixels() {
        assert_eq!(view.get_pixel(x, y), *pixel);
    }
    let photo = encode(ImageOutput::Jpeg(&rgb8, &source), &progress).unwrap();
    assert_eq!(progress.rows(), 0);
    let page = encode(ImageOutput::JpegRgb16(&rgb16), &progress).unwrap();
    assert_eq!(progress.rows(), 1);
    let decode = |bytes, has_exif| {
        let mut decoder = JpegDecoder::new(Cursor::new(bytes)).unwrap();
        assert_eq!(decoder.dimensions(), rgb8.dimensions());
        assert_profile(decoder.icc_profile().unwrap().unwrap(), false);
        assert_eq!(decoder.exif_metadata().unwrap().is_some(), has_exif);
        DynamicImage::from_decoder(decoder).unwrap().into_rgb8()
    };
    assert_eq!(decode(photo, true), decode(page, false));
}

#[test]
fn tiff16_photo_and_page_preserve_samples_but_only_photo_has_exif() {
    let source = PhotoExif::default();
    let rgb = Rgb16Image::from_raw(2, 1, vec![0, 127, 128, 129, 12345, 65535]).unwrap();
    for (output, photo) in [
        (ImageOutput::Tiff16(&rgb, &source), true),
        (ImageOutput::TiffPage(&rgb), false),
    ] {
        let bytes = encode(output, &ExportProgress::default()).unwrap();
        let mut decoder = Decoder::new(Cursor::new(bytes)).unwrap();
        assert_eq!(decoder.dimensions().unwrap(), rgb.dimensions());
        assert_profile(decoder.get_tag_u8_vec(Tag::IccProfile).unwrap(), false);
        if photo {
            assert_eq!(decoder.get_tag_u32(Tag::Orientation).unwrap(), 1);
            let offset = decoder.get_tag_u64(Tag::ExifDirectory).unwrap();
            let directory = decoder.read_directory(IfdPointer(offset)).unwrap();
            let mut tags = decoder.read_directory_tags(&directory);
            assert_eq!(tags.get_tag_u32(Tag::Unknown(40962)).unwrap(), rgb.width());
            assert_eq!(tags.get_tag_u32(Tag::Unknown(40963)).unwrap(), rgb.height());
        } else {
            assert!(decoder.find_tag(Tag::ExifDirectory).unwrap().is_none());
        }
        assert!(
            matches!(decoder.read_image().unwrap(), DecodingResult::U16(data) if &data == rgb.as_raw())
        );
        assert!(!decoder.more_images());
    }
}

#[test]
fn classic_tiff_pads_only_odd_external_icc_values() {
    let samples = [0, 12345, 65535];
    let mut offsets = Vec::new();
    for len in 3..=6 {
        let icc = vec![42; len];
        let mut bytes = Cursor::new(Vec::new());
        write_tiff::<RGB16>(&mut bytes, (1, 1), &samples, &icc, None, None).unwrap();
        bytes.set_position(0);
        let mut decoder = Decoder::new(bytes).unwrap();
        // The decoder exposes inline BYTEs as Unsigned and external ones as Byte.
        assert_eq!(
            decoder.get_tag_u32_vec(Tag::IccProfile).unwrap(),
            vec![42; len]
        );
        let offset = decoder.get_tag_u32(Tag::StripOffsets).unwrap();
        assert_eq!(offset % 2, 0);
        offsets.push(offset);
        assert!(
            matches!(decoder.read_image().unwrap(), DecodingResult::U16(data) if data == samples)
        );
    }
    assert_eq!(
        offsets,
        [offsets[0], offsets[0], offsets[0] + 6, offsets[0] + 6]
    );
}

#[test]
fn float_outputs_preserve_hdr_samples_and_linear_color_space() {
    use exr::prelude::{ReadChannels, ReadLayers, SampleType, read};
    let rgb = Rgb32FImage::from_raw(2, 1, vec![-0.125, 0.5, 1.75, 3.12345, -2.1, 0.0]).unwrap();
    let progress = ExportProgress::default();
    let bytes = encode(ImageOutput::Tiff32F(&rgb, &PhotoExif::default()), &progress).unwrap();
    let mut decoder = Decoder::new(Cursor::new(bytes)).unwrap();
    assert_profile(decoder.get_tag_u8_vec(Tag::IccProfile).unwrap(), true);
    assert!(
        matches!(decoder.read_image().unwrap(), DecodingResult::F32(data) if &data == rgb.as_raw())
    );
    let bytes = encode(ImageOutput::Exr(&rgb), &progress).unwrap();
    let chunks = exr::block::read(Cursor::new(bytes), false).unwrap();
    let header = &chunks.headers()[0];
    assert_eq!(header.channels.uniform_sample_type, Some(SampleType::F32));
    let tag = header.shared_attributes.chromaticities.unwrap();
    assert_eq!(
        [tag.red, tag.green, tag.blue, tag.white].map(|p| [p.x(), p.y()]),
        SPACE.chromaticities().map(|p| p.map(|v| v as f32))
    );
    let image = read()
        .no_deep_data()
        .largest_resolution_level()
        .rgba_channels(
            |size, _| Rgb32FImage::new(size.width() as u32, size.height() as u32),
            |image, pos, (r, g, b, _): (f32, f32, f32, f32)| {
                image.put_pixel(pos.x() as u32, pos.y() as u32, Rgb([r, g, b]))
            },
        )
        .first_valid_layer()
        .all_attributes()
        .from_chunks(chunks)
        .unwrap();
    assert_eq!(image.layer_data.channel_data.pixels, rgb);
}

#[test]
fn both_float_outputs_reject_nonfinite_samples() {
    let source = PhotoExif::default();
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let rgb = Rgb32FImage::from_pixel(1, 1, Rgb([0.0, value, 1.0]));
        for output in [ImageOutput::Tiff32F(&rgb, &source), ImageOutput::Exr(&rgb)] {
            assert_eq!(
                encode(output, &ExportProgress::default()).unwrap_err(),
                "导出包含非有限的颜色值"
            );
        }
    }
}

#[test]
fn jpeg_dimension_limits_apply_to_both_axes() {
    for (w, h) in [(65535, 1), (1, 65535)] {
        validate_dimensions(ExportFormat::Jpeg, w, h).unwrap();
    }
    for (w, h) in [(65536, 1), (1, 65536)] {
        assert_eq!(
            validate_dimensions(ExportFormat::Jpeg, w, h).unwrap_err(),
            "JPEG 的宽和高不能超过 65535 像素"
        );
        validate_dimensions(ExportFormat::Tiff16, w, h).unwrap();
    }
    for (w, h) in [(0, 1), (1, 0)] {
        assert_eq!(
            validate_dimensions(ExportFormat::Jpeg, w, h).unwrap_err(),
            "图像宽高必须大于 0"
        );
    }
}

struct ObservedCursor<F> {
    bytes: Cursor<Vec<u8>>,
    on_write: F,
}

impl<F: FnMut(usize)> Write for ObservedCursor<F> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let written = self.bytes.write(bytes)?;
        (self.on_write)(written);
        Ok(written)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.bytes.flush()
    }
}

impl<F> Seek for ObservedCursor<F> {
    fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
        self.bytes.seek(position)
    }
}

#[test]
fn cancellation_during_each_codec_takes_precedence() {
    let source = PhotoExif::default();
    // Force a sink write before JPEG encoding returns, even with the export buffer.
    let rgb8 = RgbImage::from_fn(768, 768, |x, y| Rgb([(x * y) as u8, x as u8, y as u8]));
    let rgb16 = Rgb16Image::new(8, 8);
    let rgb32 = Rgb32FImage::new(8, 8);
    for output in [
        ImageOutput::Jpeg(&rgb8, &source),
        ImageOutput::Tiff16(&rgb16, &source),
        ImageOutput::Tiff32F(&rgb32, &source),
        ImageOutput::Exr(&rgb32),
    ] {
        let progress = ExportProgress::default();
        let sink = ObservedCursor {
            bytes: Cursor::default(),
            on_write: |_| progress.cancel(),
        };
        let result = CancellableWriter::encode(sink, &progress, |writer| {
            let result = writer.write_image(output, SPACE);
            assert!(progress.is_cancelled());
            result
        });
        assert_eq!(result.unwrap_err(), CANCELLED);
    }
}

#[test]
fn cancelled_scope_discards_buffer_on_error_and_before_final_flush() {
    for result in [Err("渲染失败".to_owned()), Ok(())] {
        let progress = ExportProgress::default();
        let mut sink = Cursor::new(Vec::new());
        let error = CancellableWriter::encode(&mut sink, &progress, |writer| {
            writer.write_all(b"pending").unwrap();
            progress.cancel();
            assert_ne!(
                writer.stream_position().unwrap_err().kind(),
                io::ErrorKind::Interrupted
            );
            result
        })
        .unwrap_err();
        assert_eq!(error, CANCELLED);
        assert!(sink.into_inner().is_empty());
    }
}

#[test]
fn cancellation_during_internal_flush_blocks_the_next_write() {
    let progress = ExportProgress::default();
    let mut sink = ObservedCursor {
        bytes: Cursor::default(),
        on_write: |_| progress.cancel(),
    };
    let error = CancellableWriter::encode(&mut sink, &progress, |writer| {
        writer.write_all(b"pending").unwrap();
        assert_eq!(writer.inner.capacity(), EXPORT_WRITE_BUFFER_BYTES);
        let bytes = vec![1; writer.inner.capacity()];
        assert_ne!(
            writer.write(&bytes).unwrap_err().kind(),
            io::ErrorKind::Interrupted
        );
        Ok(())
    })
    .unwrap_err();
    assert_eq!(error, CANCELLED);
    assert_eq!(sink.bytes.into_inner(), b"pending");
}

#[test]
fn multi_strip_rows_advance_only_for_pages_even_when_photo_is_cancelled() {
    let rgb = Rgb16Image::new(512, 1024);
    let height = rgb.height();
    let source = PhotoExif::default();
    for (photo, cancel) in [(false, false), (true, false), (true, true)] {
        let progress = ExportProgress::default();
        let output = if photo {
            progress.report_render(ProgressUpdate {
                per_mille: 1000,
                rows_completed: height,
            });
            ImageOutput::Tiff16(&rgb, &source)
        } else {
            ImageOutput::TiffPage(&rgb)
        };
        let mut rows = Vec::new();
        let mut strips = 0;
        let sink = ObservedCursor {
            bytes: Cursor::default(),
            on_write: |len| {
                rows.push(progress.rows());
                if len >= 512 * 6 {
                    strips += 1;
                    if cancel && strips == 2 {
                        progress.cancel();
                    }
                }
            },
        };
        let result =
            CancellableWriter::encode(sink, &progress, |writer| writer.write_image(output, SPACE));
        if cancel {
            assert_eq!(result.unwrap_err(), CANCELLED);
        } else {
            result.unwrap();
        }
        assert!(strips >= 2);
        assert_eq!(progress.rows(), height);
        if photo {
            assert!(rows.iter().all(|&row| row == height));
        } else {
            assert!(rows.is_sorted());
            assert!(rows.iter().any(|&row| row > 0 && row < height));
        }
    }
}

#[test]
fn export_progress_prefers_render_reports_and_falls_back_to_encoded_rows() {
    let progress = ExportProgress::default();
    assert_eq!(progress.progress_per_mille(100), 0);
    progress.rows.store(35, Ordering::Relaxed);
    assert_eq!(progress.progress_per_mille(100), 349);
    progress.rows.store(100, Ordering::Relaxed);
    assert_eq!(progress.progress_per_mille(100), 1000);

    let progress = ExportProgress::default();
    for ((per_mille, rows_completed), expected) in [
        ((0, 0), (0, 0)),
        ((321, 0), (321, 0)),
        ((999, 100), (999, 100)),
        ((900, 40), (999, 100)),
        ((1000, 100), (1000, 100)),
    ] {
        progress.report_render(ProgressUpdate {
            per_mille,
            rows_completed,
        });
        assert_eq!(
            (progress.progress_per_mille(100), progress.rows()),
            expected
        );
    }
}
