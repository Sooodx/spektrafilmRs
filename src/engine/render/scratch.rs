use super::*;
use super::{
    plan::{ScanSource, TileJob},
    progress::{Progress, Work},
};
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom, Write},
};

#[derive(Default)]
pub(super) struct TileSampleCaches {
    pub print_raw: InternalBlockCache,
}

/// A file-backed linear print exposure grid for two large optical filters.
/// Develop the camera stage once per tile, then let the enlarger read bounded
/// sample windows without repeating the camera FFT on cache misses.
pub(super) struct PrintExposureScratch<'a> {
    file: Mutex<File>,
    directory: &'a Path,
    dims: (u32, u32),
}

impl DiffusionSource for PrintExposureScratch<'_> {
    fn fill_rect(
        &self,
        [rx, ry, rw, rh]: [u32; 4],
        dst: &mut [Channels],
        cancelled: &AtomicBool,
    ) -> Result<(), DiffusionError> {
        check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
        // InternalBlockCache requests aligned single blocks (max_coalesce_blocks == 1).
        debug_assert_eq!(rx % SAMPLE_BLOCK_SIDE, 0);
        debug_assert_eq!(ry % SAMPLE_BLOCK_SIDE, 0);
        debug_assert!(rw <= SAMPLE_BLOCK_SIDE && rh <= SAMPLE_BLOCK_SIDE);
        let bx = rx / SAMPLE_BLOCK_SIDE;
        let by = ry / SAMPLE_BLOCK_SIDE;
        let count = rw as usize * rh as usize;
        debug_assert_eq!(dst.len(), count);
        let mut bytes = vec![0; count * size_of::<Channels>()];
        {
            let mut file = self.file.lock().unwrap();
            file.seek(SeekFrom::Start(Self::block_offset(self.dims, bx, by)))
                .and_then(|_| file.read_exact(&mut bytes))
                .map_err(DiffusionError::SourceIo)?;
        }
        check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
        for (slot, pixel) in dst.iter_mut().zip(bytes.as_chunks::<24>().0) {
            let channels = pixel.as_chunks::<8>().0;
            *slot = [channels[0], channels[1], channels[2]].map(f64::from_ne_bytes);
        }
        Ok(())
    }

    fn is_expensive(&self) -> bool {
        true
    }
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
        for job in jobs {
            check_cancelled(cancelled)?;
            let negative = job.prepare.expect("scratch jobs have a preparation stage");
            let mut densities = Arc::unwrap_or_clone(
                input
                    .develop_tile_negative(plan, negative, engine, cancelled, None, Some(progress))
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
        cache: &mut InternalBlockCache,
    ) -> Result<SpatialTile, RenderError> {
        let ScanSource::Scratch(window) = job.source else {
            unreachable!("expected a scratch job")
        };
        let cancelled = progress.cancelled;
        let mut result: Result<Vec<Channels>, DiffusionError> = Err(DiffusionError::Cancelled);
        let print_raw = Work::Enlarger(window.steps()).run(Some(progress), |on_step| {
            result = window.execute_windowed(self, None, Some(cache), cancelled, on_step);
            match &mut result {
                Ok(pixels) => Some(std::mem::take(pixels)),
                Err(_) => None,
            }
        });
        let print_raw = match print_raw {
            Some(pixels) => pixels,
            None => {
                return Err(match result {
                    Err(DiffusionError::SourceIo(e)) => Self::io_error(self.directory, e),
                    _ => RenderError::Cancelled,
                });
            }
        };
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
