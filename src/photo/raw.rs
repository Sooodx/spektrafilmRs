mod color;

use super::exif::{PhotoExif, trim_text};
use image::Rgb32FImage;
use rayon::prelude::*;
use std::{
    ffi::{CStr, c_char, c_void},
    fs::File,
    io::Read,
    mem::MaybeUninit,
    path::Path,
    slice,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) enum RawWhiteBalance {
    #[default]
    Camera,
    Daylight,
    Tungsten,
    Custom {
        kelvin: u16,
        tint: i16,
    },
}

pub(crate) struct RawMetadata {
    pub(crate) camera_model: Option<String>,
    pub(crate) camera_wb_fallback: bool,
}

#[derive(Clone, Copy)]
#[repr(C)]
enum RawFormat {
    Dng = 0,
    Cr2 = 1,
    Rw2 = 2,
}

impl RawFormat {
    fn from_path(path: &Path) -> Option<Self> {
        let extension = path.extension()?.as_encoded_bytes();
        if extension.eq_ignore_ascii_case(b"dng") {
            Some(Self::Dng)
        } else if extension.eq_ignore_ascii_case(b"cr2") {
            Some(Self::Cr2)
        } else if extension.eq_ignore_ascii_case(b"rw2") {
            Some(Self::Rw2)
        } else {
            None
        }
    }

    fn validate_header(self, path: &Path) -> Result<(), String> {
        match self {
            Self::Dng => Ok(()), // LibRaw checks the DNG version tag.
            Self::Cr2 => {
                // CR2 has a TIFF header with an additional four-byte signature.
                let mut header = [0; 12];
                File::open(path)
                    .and_then(|mut file| file.read_exact(&mut header))
                    .map_err(|err| format!("无法读取 Canon CR2 文件 · {err}"))?;
                if &header[8..] != b"CR\x02\x00" {
                    return Err("RAW 内容与 Canon CR2 扩展名不符".into());
                }
                Ok(())
            }
            Self::Rw2 => {
                // The signature after the IFD offset distinguishes RW2/RWL from older Panasonic RAW.
                const SIGNATURE: &[u8; 16] =
                    b"\x88\xe7\x74\xd8\xf8\x25\x1d\x4d\x94\x7a\x6e\x77\x82\x2b\x5d\x6a";
                let mut header = [0; 24];
                File::open(path)
                    .and_then(|mut file| file.read_exact(&mut header))
                    .map_err(|err| format!("无法读取 Panasonic RW2 文件 · {err}"))?;
                let ifd_offset = u32::from_le_bytes([header[4], header[5], header[6], header[7]]);
                if &header[..4] != b"II\x55\x00" || ifd_offset < 24 || &header[8..] != SIGNATURE {
                    return Err("RAW 内容与 Panasonic RW2 扩展名不符".into());
                }
                Ok(())
            }
        }
    }
}

pub(crate) fn is_raw_path(path: &Path) -> bool {
    RawFormat::from_path(path).is_some()
}

#[repr(C)]
struct DecodedRaw {
    image: *mut c_void,
    pixels: *const u16,
    width: u32,
    height: u32,
    make: [c_char; 64],
    model: [c_char; 64],
    artist: [c_char; 64],
    description: [c_char; 512],
    lens_make: [c_char; 128],
    lens_model: [c_char; 128],
    date_time_original: [c_char; 20],
    iso_speed: f32,
    shutter: f32,
    aperture: f32,
    focal_length: f32,
    focal_length_35mm: u16,
    camera_wb_fallback: bool,
}

impl DecodedRaw {
    fn exif(&self) -> PhotoExif {
        PhotoExif {
            make: bridge_text(&self.make),
            model: bridge_text(&self.model),
            artist: bridge_text(&self.artist),
            image_description: bridge_text(&self.description),
            iso: positive_rounded(f64::from(self.iso_speed)),
            exposure_time: exposure_rational(self.shutter),
            f_number: tenths_rational(self.aperture),
            focal_length: tenths_rational(self.focal_length),
            lens_make: bridge_text(&self.lens_make),
            lens_model: bridge_text(&self.lens_model),
            focal_length_35mm: (self.focal_length_35mm > 0).then_some(self.focal_length_35mm),
            date_time_original: bridge_text(&self.date_time_original),
            ..PhotoExif::default()
        }
    }
}

fn bridge_text(text: &[c_char]) -> Option<String> {
    // Each array is NUL-terminated by the bridge before it transfers the bitmap.
    let text = unsafe { CStr::from_ptr(text.as_ptr()) }.to_string_lossy();
    trim_text(&text)
}

fn positive_rounded(value: f64) -> Option<u32> {
    let rounded = value.round();
    (1.0..=f64::from(u32::MAX))
        .contains(&rounded)
        .then_some(rounded as u32)
}

fn tenths_rational(value: f32) -> Option<(u32, u32)> {
    Some((positive_rounded(f64::from(value) * 10.0)?, 10))
}

fn exposure_rational(value: f32) -> Option<(u32, u32)> {
    let value = f64::from(value);
    if !value.is_finite() || value <= 0.0 {
        return None;
    }
    let reciprocal = value.recip();
    if let Some(denominator) = positive_rounded(reciprocal)
        && (reciprocal - f64::from(denominator)).abs() <= reciprocal * f64::from(f32::EPSILON)
    {
        return Some((1, denominator));
    }
    let denominator = 1_000_000;
    let numerator = positive_rounded(value * f64::from(denominator))?;
    let (mut a, mut b) = (numerator, denominator);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    Some((numerator / a, denominator / a))
}

unsafe extern "C" {
    #[cfg(not(windows))]
    fn spektrafilm_decode_raw(
        path: *const c_char,
        format: RawFormat,
        camera_wb: bool,
        output: *mut DecodedRaw,
    ) -> *const c_char;
    #[cfg(windows)]
    fn spektrafilm_decode_raw_w(
        path: *const u16,
        format: RawFormat,
        camera_wb: bool,
        output: *mut DecodedRaw,
    ) -> *const c_char;
    fn spektrafilm_free_raw_image(image: *mut c_void);
}

impl Drop for DecodedRaw {
    fn drop(&mut self) {
        // The bridge transfers ownership of the bitmap on success.
        unsafe { spektrafilm_free_raw_image(self.image) };
    }
}

fn decode_bridge(path: &Path, format: RawFormat, camera_wb: bool) -> Result<DecodedRaw, String> {
    let mut decoded = MaybeUninit::<DecodedRaw>::uninit();
    // The bridge fills all fields on success and returns a static C string on failure.
    #[cfg(windows)]
    let error = {
        use std::os::windows::ffi::OsStrExt;
        let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
        if wide.contains(&0) {
            return Err("RAW 文件路径包含空字节".into());
        }
        wide.push(0);
        unsafe { spektrafilm_decode_raw_w(wide.as_ptr(), format, camera_wb, decoded.as_mut_ptr()) }
    };
    #[cfg(not(windows))]
    let error = {
        use std::ffi::CString;
        let path = CString::new(path.as_os_str().as_encoded_bytes())
            .map_err(|_| "RAW 文件路径包含空字节")?;
        unsafe { spektrafilm_decode_raw(path.as_ptr(), format, camera_wb, decoded.as_mut_ptr()) }
    };
    if !error.is_null() {
        let message = unsafe { CStr::from_ptr(error) }.to_string_lossy();
        return Err(format!("无法解码 RAW · {message}"));
    }
    Ok(unsafe { decoded.assume_init() })
}

pub(super) fn decode(
    path: &Path,
    white_balance: RawWhiteBalance,
) -> Result<(Rgb32FImage, RawMetadata, PhotoExif), String> {
    let matrix = color::working_transform(white_balance)?;
    let format =
        RawFormat::from_path(path).ok_or("仅支持 DNG、Canon CR2 和 Panasonic RW2 RAW 文件")?;
    format.validate_header(path)?;

    let decoded = decode_bridge(path, format, white_balance == RawWhiteBalance::Camera)?;

    let exif = decoded.exif();
    let metadata = RawMetadata {
        camera_model: exif.model.clone(),
        camera_wb_fallback: decoded.camera_wb_fallback,
    };
    let (width, height) = (decoded.width, decoded.height);
    let samples = width as usize * height as usize * 3;
    // The bridge validates bitmap size and alignment. `decoded` owns the unchanged
    // buffer for the duration of this slice, including all rayon reads.
    let pixels = unsafe { slice::from_raw_parts(decoded.pixels, samples) };
    let linear: Vec<[f32; 3]> = pixels
        .par_chunks_exact(3)
        .map(|pixel| {
            let aces = std::array::from_fn(|channel| f64::from(pixel[channel]) / 65535.0);
            color::transform(matrix, aces).map(|value| value as f32)
        })
        .collect();
    let image =
        Rgb32FImage::from_raw(width, height, linear.into_flattened()).ok_or("RAW 图像尺寸无效")?;
    Ok((image, metadata, exif))
}
