use std::{
    borrow::Cow,
    io::{Cursor, Read, Seek, SeekFrom, Write},
};
use tiff::{
    TiffResult,
    encoder::{
        DirectoryEncoder, Rational, SRational, TiffEncoder, TiffKindStandard, TiffValue,
        colortype::ColorType,
    },
    tags::{Tag, Type},
};

const EXPOSURE_TIME: Tag = Tag::Unknown(33434);
const F_NUMBER: Tag = Tag::Unknown(33437);
const ISO_SPEED: Tag = Tag::Unknown(34855);
const RECOMMENDED_EXPOSURE_INDEX: Tag = Tag::Unknown(34866);
const DATE_TIME_ORIGINAL: Tag = Tag::Unknown(36867);
const DATE_TIME_DIGITIZED: Tag = Tag::Unknown(36868);
const EXPOSURE_BIAS: Tag = Tag::Unknown(37380);
const FOCAL_LENGTH: Tag = Tag::Unknown(37386);
const COLOR_SPACE: Tag = Tag::Unknown(40961);
const PIXEL_X_DIMENSION: Tag = Tag::Unknown(40962);
const PIXEL_Y_DIMENSION: Tag = Tag::Unknown(40963);
const FOCAL_LENGTH_35MM: Tag = Tag::Unknown(41989);
const LENS_MAKE: Tag = Tag::Unknown(42035);
const LENS_MODEL: Tag = Tag::Unknown(42036);

#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct PhotoExif {
    pub(super) make: Option<String>,
    pub(super) model: Option<String>,
    pub(super) date_time: Option<String>,
    pub(super) artist: Option<String>,
    pub(super) copyright: Option<String>,
    pub(super) image_description: Option<String>,
    pub(super) exposure_time: Option<(u32, u32)>,
    pub(super) f_number: Option<(u32, u32)>,
    pub(super) iso: Option<u32>,
    pub(super) date_time_original: Option<String>,
    pub(super) date_time_digitized: Option<String>,
    pub(super) exposure_bias: Option<(i32, i32)>,
    pub(super) focal_length: Option<(u32, u32)>,
    pub(super) focal_length_35mm: Option<u16>,
    pub(super) lens_make: Option<String>,
    pub(super) lens_model: Option<String>,
}

impl PhotoExif {
    pub(super) fn read(reader: impl Read + Seek) -> Option<Self> {
        let (mut reader, ifd0_offset) = ExifReader::new(reader)?;
        let ifd0 = reader.directory(ifd0_offset)?;
        let mut exif = Self {
            make: reader.ascii(&ifd0, Tag::Make),
            model: reader.ascii(&ifd0, Tag::Model),
            date_time: reader.ascii(&ifd0, Tag::DateTime),
            artist: reader.ascii(&ifd0, Tag::Artist),
            copyright: reader.ascii(&ifd0, Tag::Copyright),
            image_description: reader.ascii(&ifd0, Tag::ImageDescription),
            ..Self::default()
        };
        let exif_offset = reader.unsigned(&ifd0, Tag::ExifDirectory);
        if let Some(ifd) = exif_offset
            .filter(|&offset| offset != ifd0_offset)
            .and_then(|offset| reader.directory(offset))
        {
            exif.exposure_time = reader.rational(&ifd, EXPOSURE_TIME);
            exif.f_number = reader.rational(&ifd, F_NUMBER);
            let iso = reader.unsigned(&ifd, ISO_SPEED);
            exif.iso = iso
                .filter(|&iso| iso != 0 && iso != u64::from(u16::MAX))
                .or_else(|| reader.unsigned(&ifd, RECOMMENDED_EXPOSURE_INDEX))
                .or(iso)
                .and_then(|iso| u32::try_from(iso).ok())
                .filter(|&iso| iso > 0);
            exif.date_time_original = reader.ascii(&ifd, DATE_TIME_ORIGINAL);
            exif.date_time_digitized = reader.ascii(&ifd, DATE_TIME_DIGITIZED);
            exif.exposure_bias = reader.signed_rational(&ifd, EXPOSURE_BIAS);
            exif.focal_length = reader.rational(&ifd, FOCAL_LENGTH);
            exif.focal_length_35mm = reader
                .unsigned(&ifd, FOCAL_LENGTH_35MM)
                .and_then(|value| u16::try_from(value).ok());
            exif.lens_make = reader.ascii(&ifd, LENS_MAKE);
            exif.lens_model = reader.ascii(&ifd, LENS_MODEL);
        }
        Some(exif)
    }

    pub(super) fn summary(&self) -> Option<String> {
        let mut parts = Vec::new();
        match (&self.make, &self.model) {
            (Some(make), Some(model))
                if !model.to_lowercase().starts_with(&make.to_lowercase()) =>
            {
                parts.push(format!("{make} {model}"));
            }
            (_, Some(model)) | (Some(model), None) => parts.push(model.clone()),
            (None, None) => {}
        }
        if let Some(lens) = self
            .lens_model
            .as_ref()
            .filter(|lens| lens.chars().count() <= 32)
        {
            parts.push(lens.clone());
        }
        self.append_capture_details(&mut parts);
        (!parts.is_empty()).then(|| parts.join(" · "))
    }

    pub(super) fn capture_summary(&self) -> Option<String> {
        let mut parts = Vec::new();
        self.append_capture_details(&mut parts);
        (!parts.is_empty()).then(|| parts.join(" · "))
    }

    fn append_capture_details(&self, parts: &mut Vec<String>) {
        if let Some(focal_length) = positive_ratio(self.focal_length) {
            parts.push(format!("{}mm", decimal(focal_length, 1)));
        } else if let Some(focal_length) = self.focal_length_35mm.filter(|&mm| mm > 0) {
            parts.push(format!("{focal_length}mm (35mm eq.)"));
        }
        if let Some(aperture) = positive_ratio(self.f_number) {
            parts.push(format!("f/{}", decimal(aperture, 1)));
        }
        if let Some(shutter) = positive_ratio(self.exposure_time) {
            let reciprocal = (1.0 / shutter).round();
            if reciprocal >= 2.0 && (shutter * reciprocal - 1.0).abs() <= 0.01 {
                parts.push(format!("1/{reciprocal:.0}s"));
            } else {
                parts.push(format!("{}s", decimal(shutter, 3)));
            }
        }
        if let Some(iso) = self.iso {
            parts.push(format!("ISO {iso}"));
        }
    }
}

fn positive_ratio(value: Option<(u32, u32)>) -> Option<f64> {
    let (n, d) = value?;
    (n != 0 && d != 0).then(|| f64::from(n) / f64::from(d))
}

fn decimal(value: f64, precision: usize) -> String {
    let rounded = format!("{value:.precision$}");
    rounded.trim_end_matches('0').trim_end_matches('.').into()
}

pub(super) fn trim_text(text: &str) -> Option<String> {
    let text = text.trim_matches(|c: char| c == '\0' || c.is_whitespace());
    (!text.is_empty()).then(|| text.to_owned())
}

#[derive(Clone, Copy)]
enum Endian {
    Little,
    Big,
}

impl Endian {
    fn short(self, bytes: &[u8]) -> Option<u16> {
        let bytes = bytes.try_into().ok()?;
        Some(match self {
            Self::Little => u16::from_le_bytes(bytes),
            Self::Big => u16::from_be_bytes(bytes),
        })
    }

    fn long(self, bytes: &[u8]) -> Option<u32> {
        let bytes = bytes.try_into().ok()?;
        Some(match self {
            Self::Little => u32::from_le_bytes(bytes),
            Self::Big => u32::from_be_bytes(bytes),
        })
    }

    fn offset(self, bytes: &[u8]) -> Option<u64> {
        match bytes.len() {
            2 => self.short(bytes).map(u64::from),
            4 => self.long(bytes).map(u64::from),
            8 => {
                let bytes = bytes.try_into().ok()?;
                Some(match self {
                    Self::Little => u64::from_le_bytes(bytes),
                    Self::Big => u64::from_be_bytes(bytes),
                })
            }
            _ => None,
        }
    }
}

struct ExifReader<R> {
    reader: R,
    length: u64,
    endian: Endian,
    offset_width: usize,
}

impl<R: Read + Seek> ExifReader<R> {
    fn new(mut reader: R) -> Option<(Self, u64)> {
        let length = reader.seek(SeekFrom::End(0)).ok()?;
        reader.rewind().ok()?;
        let mut header = [0; 8];
        reader.read_exact(&mut header).ok()?;
        let endian = match &header[..2] {
            b"II" => Endian::Little,
            b"MM" => Endian::Big,
            _ => return None,
        };
        let (offset_width, ifd_offset) = match endian.short(&header[2..4])? {
            42 => (4, endian.offset(&header[4..])?),
            43 if endian.short(&header[4..6])? == 8 && header[6..] == [0, 0] => {
                let mut offset = [0; 8];
                reader.read_exact(&mut offset).ok()?;
                (8, endian.offset(&offset)?)
            }
            _ => return None,
        };
        Some((
            Self {
                reader,
                length,
                endian,
                offset_width,
            },
            ifd_offset,
        ))
    }

    fn read_at(&mut self, offset: u64, bytes: &mut [u8]) -> Option<()> {
        if offset.checked_add(bytes.len() as u64)? > self.length {
            return None;
        }
        self.reader.seek(SeekFrom::Start(offset)).ok()?;
        self.reader.read_exact(bytes).ok()
    }

    fn directory(&mut self, offset: u64) -> Option<Vec<u8>> {
        let count_width = match self.offset_width {
            4 if offset >= 8 => 2,
            8 if offset >= 16 => 8,
            _ => return None,
        };
        let mut count = [0; 8];
        self.read_at(offset, &mut count[..count_width])?;
        let count = self.endian.offset(&count[..count_width])?;
        // Bound directory allocation even for BigTIFF. Never read strips or tiles.
        let count = usize::from(u16::try_from(count).ok()?);
        let mut entries = vec![0; count * (4 + 2 * self.offset_width)];
        self.read_at(offset.checked_add(count_width as u64)?, &mut entries)?;
        Some(entries)
    }

    fn entry<'a>(&self, directory: &'a [u8], tag: Tag) -> Option<(Type, u64, &'a [u8])> {
        let entry_size = 4 + 2 * self.offset_width;
        let entry = directory
            .chunks_exact(entry_size)
            .find(|entry| self.endian.short(&entry[..2]) == Some(tag.to_u16()))?;
        let ty = Type::from_u16(self.endian.short(&entry[2..4])?)?;
        let (count, value) = entry[4..].split_at(self.offset_width);
        Some((ty, self.endian.offset(count)?, value))
    }

    fn value(&mut self, inline: &[u8], bytes: &mut [u8]) -> Option<()> {
        if let Some(value) = inline.get(..bytes.len()) {
            bytes.copy_from_slice(value);
            Some(())
        } else {
            let offset = self.endian.offset(inline)?;
            if offset < (2 * self.offset_width) as u64 {
                return None;
            }
            self.read_at(offset, bytes)
        }
    }

    fn ascii(&mut self, directory: &[u8], tag: Tag) -> Option<String> {
        const MAX_TEXT_BYTES: usize = 1024 * 1024;
        let (ty, count, inline) = self.entry(directory, tag)?;
        let length = usize::try_from(count).ok()?;
        if ty != Type::ASCII || length == 0 || length > MAX_TEXT_BYTES {
            return None;
        }
        let mut bytes = vec![0; length];
        self.value(inline, &mut bytes)?;
        trim_text(&String::from_utf8_lossy(&bytes))
    }

    fn unsigned(&self, directory: &[u8], tag: Tag) -> Option<u64> {
        let (ty, count, inline) = self.entry(directory, tag)?;
        if count != 1 {
            return None;
        }
        let width = match ty {
            Type::SHORT => 2,
            Type::LONG | Type::IFD => 4,
            Type::LONG8 | Type::IFD8 if self.offset_width == 8 => 8,
            _ => return None,
        };
        self.endian.offset(inline.get(..width)?)
    }

    fn rational(&mut self, directory: &[u8], tag: Tag) -> Option<(u32, u32)> {
        let (n, d) = self.ratio(directory, tag, Type::RATIONAL)?;
        (d != 0).then_some((n, d))
    }

    fn signed_rational(&mut self, directory: &[u8], tag: Tag) -> Option<(i32, i32)> {
        let (n, d) = self.ratio(directory, tag, Type::SRATIONAL)?;
        (d != 0).then_some((n as i32, d as i32))
    }

    fn ratio(&mut self, directory: &[u8], tag: Tag, expected: Type) -> Option<(u32, u32)> {
        let (ty, count, inline) = self.entry(directory, tag)?;
        if ty != expected || count != 1 {
            return None;
        }
        let mut bytes = [0; 8];
        self.value(inline, &mut bytes)?;
        Some((
            self.endian.long(&bytes[..4])?,
            self.endian.long(&bytes[4..])?,
        ))
    }
}

pub(super) struct ExportExif<'a> {
    source: &'a PhotoExif,
    width: u32,
    height: u32,
    color_space: u16,
}

impl<'a> ExportExif<'a> {
    pub(super) fn new(source: &'a PhotoExif, width: u32, height: u32, srgb: bool) -> Self {
        Self {
            source,
            width,
            height,
            color_space: if srgb { 1 } else { u16::MAX },
        }
    }

    pub(super) fn jpeg_metadata(&self) -> Result<Vec<u8>, String> {
        fn encode(exif: &ExportExif<'_>) -> TiffResult<Vec<u8>> {
            let mut buffer = Cursor::new(Vec::new());
            let mut encoder = TiffEncoder::new(&mut buffer)?;
            let exif_offset = exif.write_sub_ifd(&mut encoder)?;
            let mut ifd0 = encoder.image_directory()?;
            exif.write_ifd0(&mut ifd0, exif_offset)?;
            ifd0.finish()?;
            Ok(buffer.into_inner())
        }

        // An APP1 segment has a two-byte length and a six-byte EXIF identifier.
        let bytes = encode(self).map_err(|e| e.to_string())?;
        if bytes.len() > usize::from(u16::MAX) - 8 {
            return Err("EXIF 元数据超出 JPEG APP1 段的大小限制".into());
        }
        Ok(bytes)
    }

    pub(super) fn write_tiff<C: ColorType>(
        &self,
        writer: impl Write + Seek,
        icc: &[u8],
        pixels: &[C::Inner],
    ) -> TiffResult<()>
    where
        [C::Inner]: TiffValue,
    {
        let mut encoder = TiffEncoder::new(writer)?;
        let exif_offset = self.write_sub_ifd(&mut encoder)?;
        let mut image = encoder.new_image::<C>(self.width, self.height)?;
        self.write_ifd0(image.encoder(), exif_offset)?;
        image.encoder().write_tag(Tag::IccProfile, icc)?;
        if icc.len() > 4 && !icc.len().is_multiple_of(2) {
            image.encoder().write_data(0u8)?;
        }
        image.write_data(pixels)
    }

    fn write_ifd0(
        &self,
        directory: &mut DirectoryEncoder<'_, impl Write + Seek, TiffKindStandard>,
        exif_offset: u32,
    ) -> TiffResult<()> {
        let source = self.source;
        for (tag, value) in [
            (Tag::ImageDescription, source.image_description.as_deref()),
            (Tag::Make, source.make.as_deref()),
            (Tag::Model, source.model.as_deref()),
            (Tag::Software, Some("spektrafilmRs")),
            (Tag::DateTime, source.date_time.as_deref()),
            (Tag::Artist, source.artist.as_deref()),
            (Tag::Copyright, source.copyright.as_deref()),
        ] {
            write_ascii(directory, tag, value)?;
        }
        directory.write_tag(Tag::Orientation, 1u16)?;
        directory.write_tag(Tag::ExifDirectory, exif_offset)
    }

    fn write_sub_ifd(&self, encoder: &mut TiffEncoder<impl Write + Seek>) -> TiffResult<u32> {
        // This directory is referenced by the ExifIFD tag, outside the image chain.
        let mut directory = encoder.extra_directory()?;
        let source = self.source;
        for (tag, value) in [
            (EXPOSURE_TIME, source.exposure_time),
            (F_NUMBER, source.f_number),
            (FOCAL_LENGTH, source.focal_length),
        ] {
            if let Some((n, d)) = value {
                directory.write_tag(tag, Rational { n, d })?;
            }
        }
        if let Some(iso) = source.iso {
            match u16::try_from(iso) {
                Ok(iso) => directory.write_tag(ISO_SPEED, iso)?,
                Err(_) => directory.write_tag(RECOMMENDED_EXPOSURE_INDEX, iso)?,
            }
        }
        for (tag, value) in [
            (DATE_TIME_ORIGINAL, source.date_time_original.as_deref()),
            (DATE_TIME_DIGITIZED, source.date_time_digitized.as_deref()),
            (LENS_MAKE, source.lens_make.as_deref()),
            (LENS_MODEL, source.lens_model.as_deref()),
        ] {
            write_ascii(&mut directory, tag, value)?;
        }
        if let Some((n, d)) = source.exposure_bias {
            directory.write_tag(EXPOSURE_BIAS, SRational { n, d })?;
        }
        if let Some(mm) = source.focal_length_35mm {
            directory.write_tag(FOCAL_LENGTH_35MM, mm)?;
        }
        directory.write_tag(COLOR_SPACE, self.color_space)?;
        directory.write_tag(PIXEL_X_DIMENSION, self.width)?;
        directory.write_tag(PIXEL_Y_DIMENSION, self.height)?;
        Ok(directory.finish_with_offsets()?.offset)
    }
}

// Some cameras put UTF-8 text in ASCII tags. Keep that text and embedded NUL
// separators (used by the Copyright tag) when copying the field to an export.
struct ExifAscii<'a>(&'a str);

impl TiffValue for ExifAscii<'_> {
    const BYTE_LEN: u8 = 1;
    const FIELD_TYPE: Type = Type::ASCII;

    fn count(&self) -> usize {
        self.0.len() + 1
    }

    fn data(&self) -> Cow<'_, [u8]> {
        Cow::Owned([self.0.as_bytes(), &[0]].concat())
    }
}

fn write_ascii(
    directory: &mut DirectoryEncoder<'_, impl Write + Seek, TiffKindStandard>,
    tag: Tag,
    value: Option<&str>,
) -> TiffResult<()> {
    if let Some(value) = value {
        let value = ExifAscii(value);
        let count = value.count();
        directory.write_tag(tag, value)?;
        // Keep out-of-line classic TIFF values and subsequent IFDs word aligned.
        if count > 4 && !count.is_multiple_of(2) {
            directory.write_data(0u8)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
