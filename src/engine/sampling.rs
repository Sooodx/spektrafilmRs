use super::{Channels, check_cancelled};
use image::Rgb32FImage;
use rayon::prelude::*;
use std::{ops::Range, sync::atomic::AtomicBool};

#[inline]
pub(super) fn average(
    x: Range<u32>,
    y: Range<u32>,
    sample: impl Fn(u32, u32) -> Channels,
) -> Channels {
    let count = f64::from(x.end - x.start) * f64::from(y.end - y.start);
    let mut sum = [0.0; 3];
    for y in y {
        for x in x.clone() {
            let [r, g, b] = sample(x, y);
            sum[0] += r;
            sum[1] += g;
            sum[2] += b;
        }
    }
    sum.map(|value| value / count)
}

/// Integer-bin reduction shared by the preview pipeline and unprocessed photo reads.
/// Every bin is accumulated in f64 and stored with the original f32 rounding.
pub(crate) fn downsample_linear(
    [width, height]: [u32; 2],
    [source_width, source_height]: [u32; 2],
    cancelled: &AtomicBool,
    sample: impl Fn(u32, u32) -> Channels + Sync,
) -> Option<Rgb32FImage> {
    check_cancelled(cancelled).ok()?;
    let boundary = |i, size, target| (u64::from(i) * u64::from(size) / u64::from(target)) as u32;
    let mut pixels = Rgb32FImage::new(width, height);
    let samples: &mut [f32] = pixels.as_mut();
    samples
        .par_chunks_exact_mut(width as usize * 3)
        .enumerate()
        .try_for_each(|(y, row)| {
            check_cancelled(cancelled)?;
            let y = y as u32;
            let top = boundary(y, source_height, height);
            let bottom = boundary(y + 1, source_height, height);
            for (x, pixel) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                let x = x as u32;
                let left = boundary(x, source_width, width);
                let right = boundary(x + 1, source_width, width);
                *pixel = average(left..right, top..bottom, &sample).map(|value| value as f32);
            }
            Ok::<_, ()>(())
        })
        .ok()?;
    check_cancelled(cancelled).ok()?;
    Some(pixels)
}
