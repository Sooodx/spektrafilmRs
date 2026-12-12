use super::*;
use crate::engine::{DiffusionFilterFamily, OutputStage, PaperCalibration};

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct NegativeKey {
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
    pub(super) fn camera_diffusion_source_id(
        &self,
        view_tag: u16,
        native_dims: [u32; 2],
        origin: SpatialOrigin,
    ) -> diffusion::DiffusionSourceId {
        diffusion::DiffusionSourceId {
            view_tag,
            native_dims,
            origin,
            stage: diffusion::DiffusionStageKey::Camera {
                film_index: self.film_index,
                auto_exposure_scale_bits: self.auto_exposure_scale.to_bits(),
                camera_scale_bits: self.camera_scale.to_bits(),
            },
        }
    }

    pub(super) fn enlarger_diffusion_source_id(
        &self,
        view_tag: u16,
        native_dims: [u32; 2],
        origin: SpatialOrigin,
        native_pixel_um: f64,
    ) -> diffusion::DiffusionSourceId {
        use std::hash::{Hash, Hasher};

        // Two independent deterministic 64-bit hashers (128-bit fingerprint) reusing
        // `self.negative_key()` plus enlarger exposure fields (excluding enlarger diffusion
        // settings, paper curve morph, print glare, and scanner settings).
        struct DualMixer {
            h1: u64,
            h2: u64,
        }
        impl DualMixer {
            fn new() -> Self {
                Self {
                    h1: 0xcbf2_9ce4_8422_2325,
                    h2: 0x9e37_79b9_7f4a_7c15,
                }
            }
            #[inline]
            fn mix_u64(&mut self, v: u64) {
                self.h1 = (self.h1 ^ v).wrapping_mul(0x0000_0100_0000_01b3);
                self.h2 = self.h2.wrapping_add(v ^ 0x517c_c1b7_2722_0a95);
                self.h2 = (self.h2 ^ (self.h2 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                self.h2 ^= self.h2 >> 27;
            }
        }
        impl Hasher for DualMixer {
            fn write(&mut self, bytes: &[u8]) {
                let (chunks, rem) = bytes.as_chunks::<8>();
                for &chunk in chunks {
                    self.mix_u64(u64::from_le_bytes(chunk));
                }
                if !rem.is_empty() {
                    let mut tail = [0_u8; 8];
                    tail[..rem.len()].copy_from_slice(rem);
                    self.mix_u64(u64::from_le_bytes(tail));
                }
                self.mix_u64(bytes.len() as u64);
            }
            fn finish(&self) -> u64 {
                self.h1
            }
        }

        let mut mixer = DualMixer::new();
        self.negative_key().hash(&mut mixer);
        if self.has_active_film_spatial_effects() {
            mixer.mix_u64(native_pixel_um.to_bits());
        }
        if let OutputStage::Print { printer, .. } = &self.output {
            // The static paper pointer identifies a calibration only within this process.
            mixer.mix_u64((printer.paper as *const PaperCalibration) as usize as u64);
            mixer.mix_u64(printer.print_scale.to_bits());
            mixer.mix_u64(printer.bw_print_scale.to_bits());
            mixer.mix_u64(printer.print_normalization.to_bits());
            for v in printer.raw_preflash {
                mixer.mix_u64(v.to_bits());
            }
            mixer.mix_u64(printer.enlarger.len() as u64);
            for band in &printer.enlarger {
                for v in band.dyes {
                    mixer.mix_u64(v.to_bits());
                }
                for v in band.weights {
                    mixer.mix_u64(v.to_bits());
                }
            }
        }
        diffusion::DiffusionSourceId {
            view_tag,
            native_dims,
            origin,
            stage: diffusion::DiffusionStageKey::Enlarger {
                fingerprint: [mixer.h1, mixer.h2],
            },
        }
    }

    pub(super) fn negative_key(&self) -> NegativeKey {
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
