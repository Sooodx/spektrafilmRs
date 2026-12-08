use super::*;
use super::{
    plan::{ScanSource, TileJob},
    progress::{Progress, Work},
};
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom, Write},
};

pub(super) struct SampleBlockEntry {
    pub bx: u32,
    pub by: u32,
    pub stride: u32,
    pub samples: Arc<Vec<[f64; 3]>>,
}

#[derive(Default)]
pub(super) struct BlockSampleCache {
    // Most recently used entry last.
    pub entries: Vec<SampleBlockEntry>,
}

pub(super) struct BlockWindow {
    bx0: u32,
    by0: u32,
    bx_span: usize,
    blocks: Vec<(u32, Arc<Vec<[f64; 3]>>)>,
}

impl BlockWindow {
    #[inline]
    pub(super) fn sample(&self, sx: u32, sy: u32) -> [f64; 3] {
        let bx = (sx / SAMPLE_BLOCK_SIDE - self.bx0) as usize;
        let by = (sy / SAMPLE_BLOCK_SIDE - self.by0) as usize;
        let lx = (sx % SAMPLE_BLOCK_SIDE) as usize;
        let ly = (sy % SAMPLE_BLOCK_SIDE) as usize;
        let (stride, ref data) = self.blocks[by * self.bx_span + bx];
        data[ly * stride as usize + lx]
    }
}

impl BlockSampleCache {
    fn get_promote(&mut self, bx: u32, by: u32) -> Option<(u32, Arc<Vec<[f64; 3]>>)> {
        let pos = self
            .entries
            .iter()
            .position(|entry| entry.bx == bx && entry.by == by)?;
        let entry = self.entries.remove(pos);
        let out = (entry.stride, Arc::clone(&entry.samples));
        self.entries.push(entry);
        Some(out)
    }

    pub(super) fn contains(&self, bx: u32, by: u32) -> bool {
        self.entries
            .iter()
            .any(|entry| entry.bx == bx && entry.by == by)
    }

    pub(super) fn prepare_window(
        &mut self,
        [wx, wy, ww, wh]: [u32; 4],
        cancelled: &AtomicBool,
        mut fill_missing: impl FnMut(u32, u32, u32, &AtomicBool, &mut Self) -> Option<()>,
    ) -> Option<BlockWindow> {
        check_cancelled(cancelled).ok()?;
        let bx0 = wx / SAMPLE_BLOCK_SIDE;
        let bx1 = (wx + ww - 1) / SAMPLE_BLOCK_SIDE;
        let by0 = wy / SAMPLE_BLOCK_SIDE;
        let by1 = (wy + wh - 1) / SAMPLE_BLOCK_SIDE;
        let bx_span = (bx1 - bx0 + 1) as usize;
        let by_span = (by1 - by0 + 1) as usize;
        let window_blocks = bx_span * by_span;
        let mut blocks = Vec::with_capacity(window_blocks);

        // Make room for the entire window before allocating any misses.
        // Keep all existing blocks that overlap it and then the most recent
        // blocks outside it, so peak live samples obey the cache budget.
        let outside = |entry: &SampleBlockEntry| {
            !(bx0..=bx1).contains(&entry.bx) || !(by0..=by1).contains(&entry.by)
        };
        let mut excess = self
            .entries
            .iter()
            .filter(|entry| outside(entry))
            .count()
            .saturating_sub(MAX_CACHED_SAMPLE_BLOCKS.saturating_sub(window_blocks));
        if excess > 0 {
            self.entries.retain(|entry| {
                if excess > 0 && outside(entry) {
                    excess -= 1;
                    false
                } else {
                    true
                }
            });
        }

        for by in by0..=by1 {
            for bx in bx0..=bx1 {
                if let Some(found) = self.get_promote(bx, by) {
                    blocks.push(found);
                } else {
                    fill_missing(bx, by, bx1, cancelled, self)?;
                    let found = self
                        .get_promote(bx, by)
                        .expect("fill_missing must insert requested block");
                    blocks.push(found);
                }
            }
        }
        if self.entries.len() > MAX_CACHED_SAMPLE_BLOCKS {
            let drop_count = self.entries.len() - MAX_CACHED_SAMPLE_BLOCKS;
            self.entries.drain(0..drop_count);
        }
        Some(BlockWindow {
            bx0,
            by0,
            bx_span,
            blocks,
        })
    }
}

#[derive(Default)]
pub(super) struct TileSampleCaches {
    pub cam_raw: BlockSampleCache,
    pub print_raw: BlockSampleCache,
}

/// A file-backed linear print exposure grid for two large optical filters.
/// Develop the camera stage once per tile, then let the enlarger read bounded
/// sample windows without repeating the camera FFT on cache misses.
pub(super) struct PrintExposureScratch<'a> {
    file: Mutex<File>,
    directory: &'a Path,
    dims: (u32, u32),
}

impl PrintExposureScratch<'_> {
    fn block_offset(dims: (u32, u32), bx: u32, by: u32) -> u64 {
        let cols = u64::from(dims.0.div_ceil(SAMPLE_BLOCK_SIDE));
        let index = u64::from(by) * cols + u64::from(bx);
        index * u64::from(SAMPLE_BLOCK_SIDE).pow(2) * size_of::<[f64; 3]>() as u64
    }

    fn write_tile(
        &mut self,
        rect: CropRect,
        raw: &[[f64; 3]],
        cancelled: &AtomicBool,
    ) -> Result<(), RenderError> {
        debug_assert_eq!(rect.x % SAMPLE_BLOCK_SIDE, 0);
        debug_assert_eq!(rect.y % SAMPLE_BLOCK_SIDE, 0);
        debug_assert!(
            rect.width.is_multiple_of(SAMPLE_BLOCK_SIDE) || rect.x + rect.width == self.dims.0
        );
        debug_assert!(
            rect.height.is_multiple_of(SAMPLE_BLOCK_SIDE) || rect.y + rect.height == self.dims.1
        );
        let file = self.file.get_mut().unwrap();
        let mut bytes = Vec::with_capacity(
            rect.width.min(SAMPLE_BLOCK_SIDE) as usize
                * rect.height.min(SAMPLE_BLOCK_SIDE) as usize
                * size_of::<[f64; 3]>(),
        );
        for y in (0..rect.height).step_by(SAMPLE_BLOCK_SIDE as usize) {
            let bh = (rect.height - y).min(SAMPLE_BLOCK_SIDE) as usize;
            for x in (0..rect.width).step_by(SAMPLE_BLOCK_SIDE as usize) {
                let bw = (rect.width - x).min(SAMPLE_BLOCK_SIDE) as usize;
                bytes.clear();
                for dy in 0..bh {
                    check_cancelled(cancelled)?;
                    let start = (y as usize + dy) * rect.width as usize + x as usize;
                    for sample in raw[start..start + bw].as_flattened() {
                        bytes.extend_from_slice(&sample.to_ne_bytes());
                    }
                }
                let bx = (rect.x + x) / SAMPLE_BLOCK_SIDE;
                let by = (rect.y + y) / SAMPLE_BLOCK_SIDE;
                file.seek(SeekFrom::Start(Self::block_offset(self.dims, bx, by)))
                    .and_then(|_| file.write_all(&bytes))
                    .map_err(|error| Self::io_error(self.directory, error))?;
            }
        }
        check_cancelled(cancelled)?;
        Ok(())
    }

    fn read_block(&self, bx: u32, by: u32) -> io::Result<SampleBlockEntry> {
        let bw = (self.dims.0 - bx * SAMPLE_BLOCK_SIDE).min(SAMPLE_BLOCK_SIDE);
        let bh = (self.dims.1 - by * SAMPLE_BLOCK_SIDE).min(SAMPLE_BLOCK_SIDE);
        let count = bw as usize * bh as usize;
        let mut bytes = vec![0; count * size_of::<[f64; 3]>()];
        // Hold the file lock for the seek and read only. This section never
        // enters the Rayon pool.
        {
            let mut file = self.file.lock().unwrap();
            file.seek(SeekFrom::Start(Self::block_offset(self.dims, bx, by)))?;
            file.read_exact(&mut bytes)?;
        }
        let samples = bytes
            .as_chunks::<24>()
            .0
            .iter()
            .map(|pixel| {
                let channels = pixel.as_chunks::<8>().0;
                [channels[0], channels[1], channels[2]].map(f64::from_ne_bytes)
            })
            .collect();
        Ok(SampleBlockEntry {
            bx,
            by,
            stride: bw,
            samples: Arc::new(samples),
        })
    }

    fn io_error(directory: &Path, source: io::Error) -> RenderError {
        RenderError::ScratchIo {
            directory: directory.to_path_buf(),
            source,
        }
    }

    pub(super) fn prepare<'a, G: PixelGrid>(
        directory: &'a Path,
        input: &Input<G>,
        plan: SpatialTilePlan,
        jobs: &[TileJob],
        engine: &Engine,
        progress: &Progress<'_>,
    ) -> Result<PrintExposureScratch<'a>, RenderError> {
        let cancelled = progress.cancelled;
        check_cancelled(cancelled)?;
        let file =
            tempfile::tempfile_in(directory).map_err(|error| Self::io_error(directory, error))?;
        let mut scratch = PrintExposureScratch {
            file: Mutex::new(file),
            directory,
            dims: plan.grid.dimensions(),
        };
        let mut cache = BlockSampleCache::default();
        for job in jobs {
            check_cancelled(cancelled)?;
            let negative = job.prepare.expect("scratch jobs have a preparation stage");
            let mut densities = Arc::unwrap_or_clone(
                input
                    .develop_tile_negative(
                        plan,
                        negative,
                        engine,
                        cancelled,
                        None,
                        &mut cache,
                        Some(progress),
                    )
                    .ok_or(RenderError::Cancelled)?,
            );
            engine
                .map_print_linear_exposure_in_place(&mut densities, cancelled)
                .ok_or(RenderError::Cancelled)?;
            scratch.write_tile(negative.interior, &densities, cancelled)?;
            Work::ScratchWrite.tick(progress, 0);
        }
        Ok(scratch)
    }

    pub(super) fn diffuse_tile(
        &self,
        plan: SpatialTilePlan,
        job: &TileJob,
        engine: &Engine,
        progress: &Progress<'_>,
        cache: &mut BlockSampleCache,
    ) -> Result<SpatialTile, RenderError> {
        let ScanSource::Scratch(window) = job.source else {
            unreachable!("expected a scratch job")
        };
        let mut io_error = None;
        let cancelled = progress.cancelled;
        let print_raw = Work::Enlarger(window.steps())
            .run(Some(progress), |on_step| {
                window.run(
                    cancelled,
                    |win, cancelled| {
                        cache.prepare_window(win, cancelled, |bx, by, _, cancelled, cache| {
                            check_cancelled(cancelled).ok()?;
                            match self.read_block(bx, by) {
                                Ok(block) => {
                                    check_cancelled(cancelled).ok()?;
                                    cache.entries.push(block);
                                    Some(())
                                }
                                Err(error) => {
                                    io_error = Some(error);
                                    None
                                }
                            }
                        })
                    },
                    BlockWindow::sample,
                    on_step,
                )
            })
            .ok_or_else(|| {
                io_error.map_or(RenderError::Cancelled, |e| {
                    Self::io_error(self.directory, e)
                })
            })?;
        let rect = job.scan_rect;
        let glare = Work::Glare
            .once(
                Some(progress),
                plan.grid.print_glare(engine, rect, cancelled),
            )
            .ok_or(RenderError::Cancelled)?;
        Ok(SpatialTile {
            rect,
            stage: SpatialTileStage::PrintRaw(print_raw),
            glare,
        })
    }
}
