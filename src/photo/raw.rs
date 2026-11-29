mod color;

use image::Rgb32FImage;
use rayon::prelude::*;
use std::{
    ffi::{CStr, CString, c_char, c_void},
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
    model: [c_char; 64],
    camera_wb_fallback: bool,
}

unsafe extern "C" {
    fn spektrafilm_decode_raw(
        path: *const c_char,
        format: RawFormat,
        camera_wb: bool,
        output: *mut DecodedRaw,
    ) -> *const c_char;
    fn libraw_dcraw_clear_mem(image: *mut c_void);
}

impl Drop for DecodedRaw {
    fn drop(&mut self) {
        // The bridge transfers ownership of the bitmap on success.
        unsafe { libraw_dcraw_clear_mem(self.image) };
    }
}

pub(super) fn decode(
    path: &Path,
    white_balance: RawWhiteBalance,
) -> Result<(Rgb32FImage, RawMetadata), String> {
    let matrix = color::working_transform(white_balance)?;
    let format =
        RawFormat::from_path(path).ok_or("仅支持 DNG、Canon CR2 和 Panasonic RW2 RAW 文件")?;
    format.validate_header(path)?;

    let path =
        CString::new(path.as_os_str().as_encoded_bytes()).map_err(|_| "RAW 文件路径包含空字节")?;
    let mut decoded = MaybeUninit::<DecodedRaw>::uninit();
    // The bridge fills all fields on success and returns a static C string on failure.
    let decoded = unsafe {
        let error = spektrafilm_decode_raw(
            path.as_ptr(),
            format,
            white_balance == RawWhiteBalance::Camera,
            decoded.as_mut_ptr(),
        );
        if !error.is_null() {
            return Err(format!(
                "无法解码 RAW · {}",
                CStr::from_ptr(error).to_string_lossy()
            ));
        }
        decoded.assume_init()
    };

    let metadata = RawMetadata {
        // The model is copied and NUL-terminated by the bridge.
        camera_model: {
            let model = unsafe { CStr::from_ptr(decoded.model.as_ptr()) }.to_string_lossy();
            let model = model.trim();
            (!model.is_empty()).then(|| model.to_owned())
        },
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
    Ok((image, metadata))
}
