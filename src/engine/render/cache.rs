use super::*;
use crate::engine::DiffusionFilterFamily;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(in crate::engine) struct NegativeKey {
    film: usize,
    auto_exposure_scale_bits: u64,
    camera_scale_bits: u64,
    filming_bw_scale_bits: u64,
    spatial: Option<SpatialNegativeKey>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct SpatialNegativeKey {
    film_format_bits: u64,
    camera_diffusion: Option<(DiffusionFilterFamily, [u64; 3])>,
    halation: Option<[u64; 2]>,
    scatter: Option<[u64; 2]>,
    dir_diffusion: Option<u64>,
    grain: Option<GrainNegativeKey>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct GrainNegativeKey {
    sublayers: bool,
    size_bits: u64,
    blur_bits: u64,
    effect_seed: u64,
}

impl Engine {
    pub(in crate::engine) fn negative_key(&self) -> NegativeKey {
        let spatial = self.spatial;
        NegativeKey {
            film: self.film_index,
            auto_exposure_scale_bits: self.auto_exposure_scale.to_bits(),
            camera_scale_bits: self.camera_scale.to_bits(),
            filming_bw_scale_bits: self.filming_bw_scale.to_bits(),
            spatial: spatial
                .has_active_film_effects()
                .then(|| SpatialNegativeKey {
                    film_format_bits: spatial.film_format_mm.to_bits(),
                    camera_diffusion: spatial.has_active_camera_diffusion().then(|| {
                        let df = spatial.camera_diffusion;
                        (
                            df.family,
                            [df.strength, df.spatial_scale, df.halo_warmth].map(f64::to_bits),
                        )
                    }),
                    halation: spatial.has_active_halation().then(|| {
                        [spatial.halation_amount, spatial.halation_scale].map(f64::to_bits)
                    }),
                    scatter: spatial
                        .has_active_scatter()
                        .then(|| [spatial.scatter_amount, spatial.scatter_scale].map(f64::to_bits)),
                    dir_diffusion: spatial
                        .has_active_dir_diffusion()
                        .then(|| spatial.dir_diffusion_scale.to_bits()),
                    grain: spatial.has_active_grain().then(|| GrainNegativeKey {
                        sublayers: spatial.grain_sublayers,
                        size_bits: spatial.grain_size.to_bits(),
                        blur_bits: spatial.grain_blur.to_bits(),
                        effect_seed: self.effect_seed(),
                    }),
                }),
        }
    }
}

/// Each immutable source owns one handle. Views of that source may share it;
/// different decoded images must not. The three slots never evict each other.
#[derive(Default)]
pub(crate) struct PreviewCache {
    pub(super) thumbnail: Mutex<CacheSlot<ThumbnailKey, Rgb32FImage>>,
    pub(super) overview: Mutex<CacheSlot<PreviewNegativeKey, Vec<Channels>>>,
    pub(super) detail: Mutex<CacheSlot<DetailNegativeKey, Vec<Channels>>>,
    pub(super) diffusion: DiffusionCache,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct ThumbnailKey {
    pub dims: [u32; 2],
    pub origin: SpatialOrigin,
    pub view_tag: u16,
    pub max_side: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct PreviewNegativeKey {
    pub layout: ThumbnailKey,
    pub pixel_um_bits: u64,
    pub negative: NegativeKey,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct DetailNegativeKey {
    pub grid: SampleGrid,
    pub view_tag: u16,
    pub enlarger_rect: CropRect,
    pub camera_multiscale: bool,
    pub pixel_um_bits: u64,
    pub negative: NegativeKey,
}

pub(super) struct CacheSlot<K, V> {
    requested: Option<K>,
    ready: Option<(K, Arc<V>)>,
}

impl<K, V> Default for CacheSlot<K, V> {
    fn default() -> Self {
        Self {
            requested: None,
            ready: None,
        }
    }
}

/// Never develop or downsample under the mutex. An older miss can finish after
/// a newer request; its result is still valid for its own render, not the slot.
pub(super) fn cached<K: Copy + Eq, V>(
    slot: Option<&Mutex<CacheSlot<K, V>>>,
    key: K,
    cancelled: &AtomicBool,
    compute: impl FnOnce() -> Option<V>,
) -> Option<Arc<V>> {
    try_cached(slot, key, cancelled, || compute().ok_or(())).ok()
}

pub(super) fn try_cached<K: Copy + Eq, V, E: From<()>>(
    slot: Option<&Mutex<CacheSlot<K, V>>>,
    key: K,
    cancelled: &AtomicBool,
    compute: impl FnOnce() -> Result<V, E>,
) -> Result<Arc<V>, E> {
    check_cancelled(cancelled)?;
    if let Some(slot) = slot {
        let mut state = slot.lock().unwrap();
        check_cancelled(cancelled)?;
        state.requested = Some(key);
        if let Some((_, value)) = state.ready.as_ref().filter(|(ready, _)| *ready == key) {
            return Ok(value.clone());
        }
    }
    let value = Arc::new(compute()?);
    if let Some(slot) = slot {
        let mut state = slot.lock().unwrap();
        if state.requested == Some(key) && !cancelled.load(Ordering::Relaxed) {
            state.ready = Some((key, value.clone()));
        }
    }
    Ok(value)
}
