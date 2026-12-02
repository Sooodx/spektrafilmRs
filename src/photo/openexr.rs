use std::io::{BufRead, Seek, Write};

use exr::{
    meta::attribute::Chromaticities,
    prelude::{
        Encoding, Image, ReadChannels, ReadLayers, SampleType, SpecificChannels, Vec2,
        WritableImage, read,
    },
};
use image::{Rgb, Rgb32FImage};
use moxcms::{ColorProfile, Matrix3d, Vector3d, XyY};
use rayon::prelude::*;

use super::{CancellableWriter, InputColor, NON_FINITE_INPUT, TRANSPARENT_INPUT};
use crate::engine::OutputColorSpace;

const INVALID_COVERAGE: &str = "OpenEXR 像素块不完整或存在重复覆盖";

struct DecodedPixels {
    rgb: Rgb32FImage,
    coverage: Vec<u64>,
    written_pixels: usize,
    invalid_coverage: bool,
    non_finite: bool,
    transparent: bool,
}

fn chromaticities(color_space: OutputColorSpace) -> Chromaticities {
    let [red, green, blue, white] = color_space
        .chromaticities()
        .map(|[x, y]| Vec2(x as f32, y as f32));
    Chromaticities {
        red,
        green,
        blue,
        white,
    }
}

pub(super) fn decode(reader: impl BufRead + Seek) -> Result<(Rgb32FImage, InputColor, u8), String> {
    let chunks = exr::block::read(reader, false).map_err(|e| e.to_string())?;
    let [header] = chunks.headers() else {
        return Err("目前仅支持单层 OpenEXR 照片".into());
    };
    let (width, height) = (
        u32::try_from(header.layer_size.width()).map_err(|e| e.to_string())?,
        u32::try_from(header.layer_size.height()).map_err(|e| e.to_string())?,
    );
    if width == 0 || height == 0 {
        return Err("照片没有可读取的像素".into());
    }
    image::Limits::default()
        .reserve_buffer(width, height, image::ColorType::Rgb32F)
        .map_err(|e| e.to_string())?;
    let total_pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or(INVALID_COVERAGE)?;

    let mut bits_per_channel = 16;
    for channel in &header.channels.list {
        let is_alpha = channel.name == *"A";
        let is_rgb = channel.name == *"R" || channel.name == *"G" || channel.name == *"B";
        if is_rgb || is_alpha {
            match channel.sample_type {
                SampleType::U32 => return Err("OpenEXR 照片需要半精度或单精度浮点通道".into()),
                SampleType::F32 if is_rgb => bits_per_channel = 32,
                _ => {}
            }
        }
    }

    let image = read()
        .no_deep_data()
        .largest_resolution_level()
        .rgba_channels(
            |_, _| DecodedPixels {
                rgb: Rgb32FImage::new(width, height),
                coverage: vec![0_u64; total_pixels.div_ceil(64)],
                written_pixels: 0,
                invalid_coverage: false,
                non_finite: false,
                transparent: false,
            },
            move |pixels, Vec2(x, y), (r, g, b, a): (f32, f32, f32, f32)| {
                if x >= width as usize || y >= height as usize {
                    pixels.invalid_coverage = true;
                    return;
                }
                let index = y * width as usize + x;
                let bit = 1_u64 << (index % 64);
                let word = &mut pixels.coverage[index / 64];
                if *word & bit != 0 {
                    pixels.invalid_coverage = true;
                } else {
                    *word |= bit;
                    pixels.written_pixels += 1;
                }
                pixels.non_finite |= [r, g, b, a].into_iter().any(|v| !v.is_finite());
                pixels.transparent |= a != 1.0;
                pixels.rgb.put_pixel(x as u32, y as u32, Rgb([r, g, b]));
            },
        )
        .first_valid_layer()
        .all_attributes()
        .from_chunks(chunks)
        .map_err(|e| e.to_string())?;
    let pixels = image.layer_data.channel_data.pixels;
    if pixels.invalid_coverage || pixels.written_pixels != total_pixels {
        return Err(INVALID_COVERAGE.into());
    }
    if pixels.non_finite {
        return Err(NON_FINITE_INPUT.into());
    }
    if pixels.transparent {
        return Err(TRANSPARENT_INPUT.into());
    }
    let mut rgb = pixels.rgb;

    let name = if let Some(tag) = image.attributes.chromaticities {
        if tag != chromaticities(OutputColorSpace::Srgb) {
            let matrix = to_linear_srgb(tag)?;
            rgb.par_pixels_mut().for_each(|p| {
                let source = Vector3d {
                    v: p.0.map(f64::from),
                };
                p.0 = matrix.mul_vector(source).v.map(|v| v as f32);
            });
            if rgb.as_raw().par_iter().any(|v| !v.is_finite()) {
                return Err(NON_FINITE_INPUT.into());
            }
        }
        OutputColorSpace::ALL
            .into_iter()
            .find(|&space| {
                let xy = |c: Chromaticities| [c.red, c.green, c.blue, c.white];
                xy(tag)
                    .into_iter()
                    .zip(xy(chromaticities(space)))
                    .all(|(a, b)| (a.x() - b.x()).abs() <= 1e-5 && (a.y() - b.y()).abs() <= 1e-5)
            })
            .map_or("自定义原色", OutputColorSpace::label)
    } else {
        // OpenEXR defines untagged RGB as linear Rec.709.
        "默认 Rec.709"
    };
    let color = InputColor::Embedded {
        name: Some(format!("OpenEXR · {name}")),
        linear: true,
    };
    Ok((rgb, color, bits_per_channel))
}

fn rgb_to_xyz(xy: [[f64; 2]; 4]) -> Result<(Matrix3d, Vector3d), String> {
    let [[rx, ry], [gx, gy], [bx, by], [wx, wy]] = xy;
    let primaries = Matrix3d {
        v: [
            [rx, gx, bx],
            [ry, gy, by],
            [1.0 - rx - ry, 1.0 - gx - gy, 1.0 - bx - by],
        ],
    };
    if !xy.iter().flatten().all(|v| v.is_finite()) || wy <= 0.0 || primaries.determinant().is_none()
    {
        return Err("无效的 OpenEXR 色度坐标".into());
    }
    let white = XyY::new(wx, wy, 1.0).to_xyzd();
    let matrix = ColorProfile::rgb_to_xyz_d(primaries, white);
    if matrix.determinant().is_none() || !matrix.v.iter().flatten().all(|v| v.is_finite()) {
        return Err("无效的 OpenEXR 色度坐标".into());
    }
    Ok((
        matrix,
        Vector3d {
            v: [white.x, white.y, white.z],
        },
    ))
}

fn to_linear_srgb(source: Chromaticities) -> Result<Matrix3d, String> {
    const BRADFORD: Matrix3d = Matrix3d {
        v: [
            [0.8951, 0.2664, -0.1614],
            [-0.7502, 1.7135, 0.0367],
            [0.0389, -0.0685, 1.0296],
        ],
    };
    let (srgb_to_xyz, d65) = rgb_to_xyz(OutputColorSpace::Srgb.chromaticities())?;
    let xy = [source.red, source.green, source.blue, source.white];
    let (source_to_xyz, white) = rgb_to_xyz(xy.map(|Vec2(x, y)| [f64::from(x), f64::from(y)]))?;
    let from = BRADFORD.mul_vector(white).v;
    let to = BRADFORD.mul_vector(d65).v;
    let scaled = Matrix3d {
        v: std::array::from_fn(|row| BRADFORD.v[row].map(|value| value * (to[row] / from[row]))),
    };
    let matrix = srgb_to_xyz
        .inverse()
        .mat_mul(BRADFORD.inverse())
        .mat_mul(scaled)
        .mat_mul(source_to_xyz);
    if !matrix.v.iter().flatten().all(|v| v.is_finite()) {
        return Err("无效的 OpenEXR 色度坐标".into());
    }
    Ok(matrix)
}

pub(super) fn encode(
    writer: &mut CancellableWriter<'_, impl Write + Seek>,
    rgb: &Rgb32FImage,
    color_space: OutputColorSpace,
) -> Result<(), String> {
    let size = (rgb.width() as usize, rgb.height() as usize);
    let channels = SpecificChannels::rgb(|position: Vec2<usize>| {
        let [r, g, b] = rgb.get_pixel(position.x() as u32, position.y() as u32).0;
        (r, g, b)
    });
    let mut image = Image::from_encoded_channels(size, Encoding::SMALL_LOSSLESS, channels);
    image.attributes.chromaticities = Some(chromaticities(color_space));
    image.write().to_buffered(writer).map_err(|e| e.to_string())
}
