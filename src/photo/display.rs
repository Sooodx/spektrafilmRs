use super::profile_name;
use image::RgbaImage;
use moxcms::{ColorProfile, DataColorSpace, Layout, Transform8BitExecutor, TransformOptions};
use rayon::prelude::*;
use std::{
    fs::{self, File},
    io::Read,
    path::{Path, PathBuf},
    sync::Arc,
};

const MAX_DISPLAY_ICC_BYTES: u64 = 16 * 1024 * 1024;

/// Converts sRGB canvas pixels to the selected monitor's RGB space.
#[allow(dead_code)] // Used by the canvas UI.
pub struct DisplayProfile {
    name: String,
    path: PathBuf,
    transform: Arc<Transform8BitExecutor>,
}

#[allow(dead_code)] // Used by the canvas UI.
impl DisplayProfile {
    pub fn load(path: &Path) -> Result<Arc<Self>, String> {
        let read_error = |e| format!("无法读取显示器 ICC 文件 · {e}");
        let metadata = fs::metadata(path).map_err(read_error)?;
        if !metadata.is_file() {
            return Err("显示器 ICC 路径必须指向普通文件".into());
        }
        Self::check_size(metadata.len())?;

        let mut bytes = Vec::with_capacity(metadata.len() as usize);
        File::open(path)
            .map_err(read_error)?
            .take(MAX_DISPLAY_ICC_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(read_error)?;
        Self::check_size(bytes.len() as u64)?;

        let fallback = path
            .file_stem()
            .or_else(|| path.file_name())
            .map(|name| name.to_string_lossy())
            .unwrap_or_else(|| "显示器 ICC".into());
        Self::from_bytes(path, &bytes, &fallback)
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn apply_rgba(&self, image: &mut RgbaImage) {
        let pixel_bytes = image.width() as usize * image.height() as usize * 4;
        image.as_flat_samples_mut().samples[..pixel_bytes]
            .par_chunks_mut(4 * 8192)
            .for_each_init(Vec::new, |converted, chunk| {
                converted.resize(chunk.len(), 0);
                if self.transform.transform(chunk, converted).is_ok() {
                    for (source, target) in chunk
                        .as_chunks_mut::<4>()
                        .0
                        .iter_mut()
                        .zip(converted.as_chunks::<4>().0)
                    {
                        source[..3].copy_from_slice(&target[..3]);
                    }
                }
            });
    }

    fn check_size(size: u64) -> Result<(), String> {
        if size == 0 {
            return Err("显示器 ICC 文件为空".into());
        }
        if size > MAX_DISPLAY_ICC_BYTES {
            return Err("显示器 ICC 文件不能超过 16 MiB".into());
        }
        Ok(())
    }

    fn from_bytes(path: &Path, bytes: &[u8], fallback_name: &str) -> Result<Arc<Self>, String> {
        let profile = ColorProfile::new_from_slice(bytes)
            .map_err(|e| format!("无效的显示器 ICC 配置 · {e}"))?;
        if profile.color_space != DataColorSpace::Rgb {
            return Err("显示器配置必须是 RGB ICC 文件".into());
        }
        let transform = ColorProfile::new_srgb()
            .create_transform_8bit(
                Layout::Rgba,
                &profile,
                Layout::Rgba,
                TransformOptions::default(),
            )
            .map_err(|e| format!("无法建立显示器色彩转换 · {e}"))?;
        Ok(Arc::new(Self {
            name: profile_name(profile.description).unwrap_or_else(|| fallback_name.into()),
            path: path.to_owned(),
            transform,
        }))
    }

    #[cfg(test)]
    pub fn from_icc_bytes(bytes: &[u8], fallback_name: &str) -> Result<Arc<Self>, String> {
        Self::check_size(bytes.len() as u64)?;
        Self::from_bytes(Path::new(fallback_name), bytes, fallback_name)
    }
}

#[cfg(test)]
mod tests;
