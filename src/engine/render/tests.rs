use super::plan::{ExportPlan, ScanSource, TILE_SCRATCH_BUDGET_BYTES, TileAdmission};
use super::*;
use crate::engine::{
    DiffusionFilterFamily, DiffusionFilterSettings, OutputPath, ScannerSettings, Settings,
    SpatialSettings,
};
use std::sync::atomic::AtomicUsize;

/// Test adapter can model an immutable view without ever allocating its source raster.
#[derive(Clone, Copy)]
struct Grid<F> {
    info: GridInfo,
    pixel: F,
}

impl<F: Fn(u32, u32) -> Channels + Sync> PixelGrid for Grid<F> {
    fn info(&self) -> GridInfo {
        self.info
    }
    fn sample(&self, x: u32, y: u32) -> Channels {
        assert!(x < self.info.dims[0] && y < self.info.dims[1]);
        (self.pixel)(x, y)
    }
}

fn grid_info(dims: [u32; 2], pixel_um: f64) -> GridInfo {
    GridInfo {
        dims,
        pixel_um,
        origin: SpatialOrigin {
            x: 0,
            y: 0,
            coord_step: 1,
        },
        view_tag: 0,
        resident_input_bytes: u64::from(dims[0]) * u64::from(dims[1]) * 12,
    }
}

fn preview_input() -> Grid<impl Fn(u32, u32) -> Channels + Copy> {
    Grid {
        info: grid_info([43, 31], 35_000.0 / 43.0),
        pixel: |x, y| {
            [
                x as f32 / 27.0,
                y as f32 / 24.0 - 0.15,
                ((x + y) % 7) as f32 / 7.0,
            ]
            .map(f64::from)
        },
    }
}

struct F64;
impl PixelMap for F64 {
    type Pixel = Rgb<f64>;
    fn map(&self, rgb: Channels) -> Self::Pixel {
        Rgb(rgb)
    }
}

fn linear_target() -> ExportTarget<F64> {
    ExportTarget::new(OutputColorSpace::Srgb, Transfer::Linear, F64)
}

fn assert_reports(updates: &[ProgressUpdate], height: u32, success: bool) {
    assert_eq!(
        updates.first(),
        Some(&ProgressUpdate {
            per_mille: 0,
            rows_completed: 0
        })
    );
    assert!(
        updates
            .iter()
            .all(|p| p.per_mille <= 1000 && p.rows_completed <= height)
    );
    assert!(updates.windows(2).all(|w| w[0].per_mille <= w[1].per_mille && w[0].rows_completed <= w[1].rows_completed));
    if success {
        assert_eq!(
            updates[updates.len() - 2],
            ProgressUpdate {
                per_mille: 999,
                rows_completed: height,
            }
        );
        assert_eq!(
            updates.last(),
            Some(&ProgressUpdate {
                per_mille: 1000,
                rows_completed: height
            })
        );
        assert!(
            updates[..updates.len() - 1]
                .iter()
                .all(|p| p.per_mille < 1000)
        );
    } else {
        assert!(updates.iter().all(|p| p.per_mille < 1000));
    }
}

fn filter() -> DiffusionFilterSettings {
    DiffusionFilterSettings {
        enabled: true,
        family: DiffusionFilterFamily::CineBloom,
        strength: 1.0,
        spatial_scale: 1.5,
        halo_warmth: 0.5,
    }
}

#[test]
fn camera_window_tracks_active_filter_even_on_one_pixel() {
    let grid = SampleGrid {
        native_dims: [1, 1],
        origin: SpatialOrigin::default(),
        stride: 1,
    };
    for (strength, bypass, active) in [
        (f64::MIN_POSITIVE, false, true),
        (0.0, false, false),
        (1.0, true, false),
    ] {
        let engine = Engine::new(Settings {
            spatial: SpatialSettings {
                bypass,
                camera_diffusion: DiffusionFilterSettings {
                    strength,
                    spatial_scale: 0.25,
                    ..filter()
                },
                ..Default::default()
            },
            ..Default::default()
        })
        .unwrap();
        let plan = SpatialTilePlan::new(grid, 36_000.0, &engine);
        let (job, _) = plan
            .tile_job(CropRect::full(1, 1), &engine, false, TileAdmission::Export)
            .unwrap();
        let ScanSource::Negative(negative) = job.source else {
            panic!("no enlarger")
        };
        assert_eq!(plan.camera_exact_pad() > 0, active);
        assert_eq!(negative.camera.is_some(), active);
    }
}

#[test]
fn film_tile_without_camera_matches_in_place_before_halo_crop() {
    let mut info = grid_info([512, 512], 15.0);
    info.origin.x = 17;
    info.origin.y = 29;
    let input = Input::bind(Grid {
        info,
        pixel: |x, y| [0.03 + f64::from((x * 7 + y) % 19) / 20.0; 3],
    })
    .unwrap();
    let grid = input.sampling(2);
    let interior = CropRect {
        x: 112,
        y: 117,
        width: 11,
        height: 9,
    };
    let cancelled = AtomicBool::new(false);
    for dir_diffusion_enabled in [false, true] {
        let engine = Engine::new(Settings {
            spatial: SpatialSettings {
                halation_enabled: true,
                scatter_enabled: true,
                dir_diffusion_enabled,
                dir_diffusion_scale: 0.25,
                grain_enabled: true,
                ..Default::default()
            },
            ..Default::default()
        })
        .unwrap();
        let plan = SpatialTilePlan::new(grid, info.pixel_um, &engine);
        let (job, _) = plan
            .tile_job(interior, &engine, false, TileAdmission::Export)
            .unwrap();
        let ScanSource::Negative(negative) = job.source else {
            panic!("no enlarger")
        };
        let rect = negative.padded;
        assert!(rect.x > 0 && rect.y > 0 && rect.x < interior.x && rect.y < interior.y);
        let actual = input
            .develop_tile_negative(plan, negative, &engine, &cancelled, None, None, None)
            .unwrap();
        let mut reference = input.sample_grid(grid, rect, &cancelled).unwrap();
        let origin = SpatialOrigin {
            x: info.origin.x + 2 * rect.x,
            y: info.origin.y + 2 * rect.y,
            coord_step: 2,
        };
        engine
            .develop_negative_in_place(
                &mut reference,
                rect.width as usize,
                rect.height as usize,
                plan.pixel_um,
                origin,
                None,
                &cancelled,
            )
            .unwrap();
        assert_eq!(actual.len(), interior.pixels() as usize);
        for y in interior.y..interior.y + interior.height {
            for x in interior.x..interior.x + interior.width {
                assert_eq!(
                    actual[interior.pixel_index(x, y)],
                    reference[rect.pixel_index(x, y)]
                );
            }
        }
    }
}

#[test]
fn post_negative_only_tiles_apply_exposure_once() {
    let input = Input::bind(preview_input()).unwrap();
    let grid = input.sampling(1);
    let cancelled = AtomicBool::new(false);
    let interior = CropRect {
        x: 4,
        y: 7,
        width: 9,
        height: 5,
    };
    // Give the fused pointwise path an extra border to discard before development.
    let negative = plan::NegativePlan {
        interior,
        padded: interior.padded(2, grid.dimensions()),
        camera: None,
    };
    for (enlarger, glare, unsharp) in [
        (true, false, false),
        (false, true, false),
        (false, false, true),
    ] {
        let engine = Engine::new_with_exposure(
            Settings {
                camera_ev: 0.5,
                spatial: SpatialSettings {
                    enlarger_diffusion: DiffusionFilterSettings {
                        enabled: enlarger,
                        ..filter()
                    },
                    print_glare_enabled: glare,
                    ..Default::default()
                },
                scanner: ScannerSettings {
                    unsharp_enabled: unsharp,
                    ..Default::default()
                },
                ..Default::default()
            },
            7,
            1.25,
        )
        .unwrap();
        assert!(!engine.has_active_film_spatial_effects());
        let plan = SpatialTilePlan::new(grid, input.info.pixel_um, &engine);
        let actual = input
            .develop_tile_negative(plan, negative, &engine, &cancelled, None, None, None)
            .unwrap();
        let expected: Vec<_> = input
            .sample_grid(grid, interior, &cancelled)
            .unwrap()
            .into_iter()
            .map(|p| engine.develop_negative(p))
            .collect();
        assert_eq!(*actual, expected);
    }
}

const DUAL_OPTICAL_DIMS: [u32; 2] = [1531, 1873];

fn dual_optical_engine() -> Engine {
    Engine::new(Settings {
        spatial: SpatialSettings {
            camera_diffusion: DiffusionFilterSettings {
                halo_warmth: -0.85, // CineBloom's base warmth is 0.85.
                ..filter()
            },
            enlarger_diffusion: DiffusionFilterSettings {
                family: DiffusionFilterFamily::Glimmerglass,
                spatial_scale: 0.25,
                halo_warmth: 0.0,
                ..filter()
            },
            ..SpatialSettings::default()
        },
        ..Settings::default()
    })
    .unwrap()
}

#[test]
fn export_resources_select_full_frame_or_scratch_and_cancel_without_completion() {
    // The windowed camera working set exceeds the tile budget.
    let dims = DUAL_OPTICAL_DIMS;
    let samples = AtomicUsize::new(0);
    let grid = Grid {
        info: grid_info(dims, 6.0),
        pixel: |x, y| {
            samples.fetch_add(1, Ordering::Relaxed);
            [if (x + y) % 77 == 0 { 4.0 } else { 0.12 }; 3]
        },
    };
    let engine = dual_optical_engine();
    let export = Export::bind(&engine, grid).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("missing");
    let run = |available, scratch_dir, cancel_on_work| {
        let cancelled = AtomicBool::new(false);
        let updates = Mutex::new(Vec::new());
        let result = export.render(
            ExportTarget::rgb8(OutputColorSpace::Srgb),
            ExportResources {
                memory_headroom: Some(available),
                scratch_dir,
            },
            &cancelled,
            &|update| {
                updates.lock().unwrap().push(update);
                if cancel_on_work && update.per_mille > 0 {
                    cancelled.store(true, Ordering::Relaxed);
                }
            },
        );
        let updates = updates.into_inner().unwrap();
        assert_reports(&updates, dims[1], false);
        (result, updates)
    };
    let (result, updates) = run(0, &missing, false);
    assert!(
        matches!(result, Err(RenderError::ScratchIo { directory, source }) if directory == missing && source.kind() == io::ErrorKind::NotFound)
    );
    assert_eq!(updates.len(), 1);
    assert_eq!(samples.load(Ordering::Relaxed), 0);
    for (available, directory) in [(8_u64 << 30, missing.as_path()), (0, dir.path())] {
        let (result, updates) = run(available, directory, true);
        assert!(matches!(result, Err(RenderError::Cancelled)));
        assert!(
            updates
                .iter()
                .any(|p| p.per_mille > 0 && p.rows_completed == 0)
        );
        assert!(samples.swap(0, Ordering::Relaxed) > 0);
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
    }
}

fn rotated_hdr_input() -> Grid<impl Fn(u32, u32) -> Channels + Copy> {
    // The original 52×1620 fixture after clockwise rotation, then crop (9,7,1600,36).
    Grid {
        info: GridInfo {
            origin: SpatialOrigin {
                x: 9,
                y: 7,
                coord_step: 1,
            },
            view_tag: 90,
            resident_input_bytes: 52 * 1620 * 12,
            ..grid_info([1600, 36], 35_000.0 / 1620.0)
        },
        pixel: |x, y| {
            let (x, y) = (y + 7, 1619 - (x + 9));
            let near_seam = (508..516).contains(&y) || (1532..1540).contains(&y);
            let bright = if near_seam && x % 7 == 2 {
                6.5
            } else if y % 197 < 3 && x % 11 < 2 {
                3.2
            } else {
                0.03
            };
            [
                bright + (x % 29) as f32 * 0.004,
                bright * 0.9 + (y % 71) as f32 * 0.001,
                bright * 0.8 + ((x ^ y) % 37) as f32 * 0.002,
            ]
            .map(f64::from)
        },
    }
}

#[test]
fn rotated_hdr_ols_windows_match_reflected_fft_across_block_seams() {
    struct FrameSamples<'a> {
        pixels: &'a [Channels],
        width: usize,
    }
    impl DiffusionSource for FrameSamples<'_> {
        fn fill_rect(
            &self,
            [x, y, w, h]: [u32; 4],
            dst: &mut [Channels],
            cancelled: &AtomicBool,
        ) -> Result<(), DiffusionError> {
            check_cancelled(cancelled).map_err(|_| DiffusionError::Cancelled)?;
            for (dy, row) in dst
                .chunks_exact_mut(w as usize)
                .enumerate()
                .take(h as usize)
            {
                let start = (y as usize + dy) * self.width + x as usize;
                row.copy_from_slice(&self.pixels[start..start + w as usize]);
            }
            Ok(())
        }
    }
    let grid = rotated_hdr_input();
    let dims @ [w, h] = grid.info.dims;
    let cancelled = AtomicBool::new(false);
    let pixels: Vec<_> = (0..h)
        .flat_map(|y| (0..w).map(move |x| grid.sample(x, y)))
        .collect();
    let mut expected = pixels.clone();
    let pixel_um = grid.info.pixel_um;
    let settings = DiffusionFilterSettings {
        family: DiffusionFilterFamily::BlackProMist,
        spatial_scale: 0.25,
        halo_warmth: -0.25,
        ..filter()
    };
    let fft = reference_optics(settings, pixel_um, dims, dims);
    assert!(!fft.uses_ols());
    fft.execute_in_place(&mut expected, &cancelled, &mut |_| {})
        .unwrap();
    let source = FrameSamples {
        pixels: &pixels,
        width: w as usize,
    };
    let support = DiffusionSupport::new(settings, pixel_um, dims, DiffusionMode::Exact);
    // The small fixture fits the export FFT ceiling. At the numerical seam,
    // a zero direct-FFT allowance selects OLS without modifying an admitted plan.
    for [x, width] in [[0, 520], [500, 540], [1024, 576]] {
        let plan = WindowDiffusionPlan::exact(
            DiffusionSpec {
                settings,
                pixel_um,
                full_dims: dims,
                out_rect: [x, 0, width, h],
                mode: DiffusionMode::Exact,
                budget: DiffusionBudget {
                    scratch_bytes: 0,
                    ..DiffusionBudget::EXPORT_TILE
                },
            },
            support,
        );
        assert!(plan.uses_ols());
        let actual = plan
            .execute_windowed(&source, None, None, &cancelled, &mut |_| {})
            .unwrap();
        for (y, row) in actual.chunks_exact(width as usize).enumerate() {
            let start = y * w as usize + x as usize;
            assert_linear_agrees(
                row.as_flattened(),
                expected[start..start + width as usize].as_flattened(),
            );
        }
    }
}

fn reference_frame<G: PixelGrid>(
    grid: G,
    engine: &Engine,
    stride: u32,
    output: Option<&OutputTransform>,
) -> Vec<Channels> {
    reference_frame_with_optical_extent(grid, engine, stride, output, None)
}

fn reference_frame_with_optical_extent<G: PixelGrid>(
    grid: G,
    engine: &Engine,
    stride: u32,
    output: Option<&OutputTransform>,
    optical_extent: Option<[u32; 2]>,
) -> Vec<Channels> {
    let input = Input::bind(grid).unwrap();
    let sampling = input.sampling(stride);
    let (w, h) = sampling.dimensions();
    let rect = CropRect::full(w, h);
    let pixel_um = input.info.pixel_um * f64::from(stride);
    let cancelled = AtomicBool::new(false);
    let mut densities = input.sample_grid(sampling, rect, &cancelled).unwrap();
    let dims = [w, h];
    let optical_extent = optical_extent.unwrap_or(dims);
    engine
        .develop_negative_in_place(
            &mut densities,
            w as usize,
            h as usize,
            pixel_um,
            sampling.origin(),
            Some(reference_optics(
                engine.active_camera_diffusion(),
                pixel_um,
                optical_extent,
                dims,
            )),
            &cancelled,
        )
        .unwrap();
    let print = engine.has_active_enlarger_diffusion().then(|| {
        let mut raw: Vec<_> = densities
            .iter()
            .map(|&d| engine.print_linear_exposure(d).unwrap())
            .collect();
        reference_optics(
            engine.active_enlarger_diffusion(),
            pixel_um,
            optical_extent,
            dims,
        )
        .execute_in_place(&mut raw, &cancelled, &mut |_| {})
        .unwrap();
        raw
    });
    let glare = sampling.print_glare(engine, rect, &cancelled).unwrap();
    let mut linear: Vec<_> = densities
        .into_iter()
        .enumerate()
        .map(|(i, density)| {
            let glare = glare.as_ref().map(|g| g.amount(i as u32 % w, i as u32 / w));
            match (&print, output) {
                (Some(print), Some(output)) => {
                    engine.linear_output_from_print_raw_in(print[i], glare, output)
                }
                (Some(print), None) => engine.linear_output_from_print_raw(print[i], glare),
                (None, Some(output)) => engine.linear_output_in(density, glare, output),
                (None, None) => engine.linear_output(density, glare),
            }
        })
        .collect();
    if let Some((sigma, amount)) = engine.unsharp_mask() {
        apply_unsharp_mask_cancellable(
            &mut linear,
            w as usize,
            h as usize,
            sigma / f64::from(stride),
            amount,
            &cancelled,
        )
        .unwrap();
    }
    linear
}

fn reference_optics(
    settings: DiffusionFilterSettings,
    pixel_um: f64,
    full_dims: [u32; 2],
    dims: [u32; 2],
) -> InPlaceDiffusionPlan {
    DiffusionPlan::for_in_place(
        settings,
        pixel_um,
        full_dims,
        dims,
        diffusion::BoundaryReflect::ALL,
        DiffusionBudget::full_frame(PrecisionPolicy::ExactF64),
    )
}

fn assert_linear_agrees(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    let max_err = actual
        .iter()
        .zip(expected)
        .map(|(a, b)| {
            assert!(a.is_finite() && b.is_finite());
            (a - b).abs()
        })
        .fold(0.0, f64::max);
    assert!(max_err < 1e-8, "max error {max_err:e}");
}

#[test]
fn rotated_hdr_frame_and_viewport_match_full_reflected_reference() {
    let grid = rotated_hdr_input();
    let [w, h] = grid.info.dims;
    let engine = Engine::new_with_seed(
        Settings {
            film: 10,
            spatial: SpatialSettings {
                camera_diffusion: DiffusionFilterSettings {
                    enabled: true,
                    family: DiffusionFilterFamily::CineBloom,
                    strength: 0.75,
                    spatial_scale: 0.3,
                    halo_warmth: 0.35,
                },
                enlarger_diffusion: DiffusionFilterSettings {
                    enabled: true,
                    family: DiffusionFilterFamily::BlackProMist,
                    strength: 0.75,
                    spatial_scale: 0.25,
                    halo_warmth: -0.25,
                },
                halation_enabled: true,
                halation_amount: 3.5,
                scatter_enabled: true,
                dir_diffusion_enabled: true,
                grain_enabled: true,
                print_glare_enabled: true,
                print_glare_percent: 0.12,
                ..SpatialSettings::default()
            },
            scanner: ScannerSettings {
                unsharp_enabled: true,
                unsharp_sigma: 1.4,
                unsharp_amount: 0.65,
                ..ScannerSettings::default()
            },
            ..Settings::default()
        },
        0x51a7_1a1e,
    )
    .unwrap();
    let cancelled = AtomicBool::new(false);
    let transform = engine.output_transform(OutputColorSpace::Srgb, false);
    let expected = reference_frame(grid, &engine, 1, Some(&transform));
    let dir = tempfile::tempdir().unwrap();
    let updates = Mutex::new(Vec::new());
    let actual = SpatialRender::bind(&engine, grid)
        .unwrap()
        .render(
            Frame {
                target: linear_target(),
                scratch_dir: dir.path(),
                report: &|p| updates.lock().unwrap().push(p),
            },
            RenderContext {
                cancelled: &cancelled,
                memory_headroom: Some(0),
            },
        )
        .unwrap();
    assert_eq!(actual.dimensions(), (w, h));
    assert_linear_agrees(actual.as_raw(), expected.as_flattened());
    assert_reports(&updates.into_inner().unwrap(), h, true);
    let preview = Preview::bind(Some(&engine), grid).unwrap();
    for stride in [1, 2] {
        let dims = (w.div_ceil(stride), h.div_ceil(stride));
        let reference = reference_frame(grid, &engine, stride, None);
        for x in if stride == 1 {
            [-1, 496, 1516]
        } else {
            [-1, 240, 752]
        } {
            let region = PreviewRegion {
                x,
                y: -1,
                width: 64,
                height: dims.1 + 2,
                stride,
            };
            let tile = preview.region(region, None, &cancelled).unwrap();
            for (x, y, p) in tile.enumerate_pixels() {
                let sx = (region.x + i64::from(x)).clamp(0, i64::from(dims.0 - 1)) as u32;
                let sy = y.saturating_sub(1).min(dims.1 - 1);
                assert_eq!(
                    *p,
                    display_pixel(encode_scan(reference[(sy * dims.0 + sx) as usize]))
                );
            }
        }
    }
}

#[test]
fn full_frame_request_matches_the_reflected_reference() {
    assert_frame_request_matches_reflected_reference(8_u64 << 30);
}

#[test]
fn disk_request_matches_the_reflected_reference() {
    assert_frame_request_matches_reflected_reference(0);
}

fn assert_frame_request_matches_reflected_reference(memory_headroom: u64) {
    // A long axis exceeds the tile FFT budget with few pixels and small halos.
    let [w, h] = [203_161_u32, 7];
    let motif_dims @ [mw, mh] = [31, 4];
    // Both ends of each frame axis lie on reflection axes of the motif.
    assert!((w - 1).is_multiple_of(mw - 1) && (h - 1).is_multiple_of(mh - 1));
    let reflect = |coordinate: u32, side: u32| {
        let period = 2 * (side - 1);
        let phase = coordinate % period;
        phase.min(period - phase)
    };
    let motif_pixel = |x: u32, y: u32| {
        let near_seam = x.abs_diff(reflect(OLS_TILE_SIDE, mw)) < 4;
        let near_edge = x < 4 || y == 0;
        let bright = if (near_seam || near_edge) && (2 * x + y) % 7 == 2 {
            6.5
        } else if (x + y) % 17 < 3 {
            3.2
        } else {
            0.03
        };
        [
            bright + f64::from(x % 29) * 0.004,
            bright * 0.9 + f64::from(y % 71) * 0.001,
            bright * 0.8 + f64::from((x ^ y) % 37) * 0.002,
        ]
    };
    let grid = Grid {
        info: GridInfo {
            origin: SpatialOrigin {
                x: 9,
                y: 7,
                coord_step: 1,
            },
            view_tag: 90,
            ..grid_info([w, h], 6.0)
        },
        pixel: |x, y| motif_pixel(reflect(x, mw), reflect(y, mh)),
    };
    let engine = dual_optical_engine();
    // Keep these CPU-intensive comparisons off the global pool used by the
    // other spatial regressions running in parallel.
    static POOL: std::sync::OnceLock<rayon::ThreadPool> = std::sync::OnceLock::new();
    // The working estimate includes per-worker FFT scratch.
    let pool = POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(12)
            .build()
            .unwrap()
    });
    // Even PSFs and pointwise film/print transforms preserve the motif's
    // reflection axes. The oracle uses the full-frame kernel radii, while its
    // independently assembled in-place stages only need the reflected motif.
    static REFERENCE_MOTIF: std::sync::OnceLock<Vec<Channels>> = std::sync::OnceLock::new();
    let motif = REFERENCE_MOTIF.get_or_init(|| {
        pool.install(|| {
            let transform = engine.output_transform(OutputColorSpace::Srgb, false);
            reference_frame_with_optical_extent(
                Grid {
                    info: GridInfo {
                        dims: motif_dims,
                        ..grid.info
                    },
                    pixel: motif_pixel,
                },
                &engine,
                1,
                Some(&transform),
                Some([w, h]),
            )
        })
    });
    let pipeline = SpatialRender::bind(&engine, grid).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("no-scratch-in-full-frame");
    let cancelled = AtomicBool::new(false);
    let run = |scratch_dir, report: &(dyn Fn(ProgressUpdate) + Sync)| {
        pipeline.render(
            Frame {
                target: linear_target(),
                scratch_dir,
                report,
            },
            RenderContext {
                cancelled: &cancelled,
                memory_headroom: Some(memory_headroom),
            },
        )
    };
    let updates = Mutex::new(Vec::new());
    let actual = pool.install(|| {
        let plan = ExportPlan::new(
            &engine,
            pipeline.input.sampling(1),
            grid.info,
            || Some(memory_headroom),
            output_bytes::<Rgb<f64>>(w, h).unwrap() as u64,
            &cancelled,
        )
        .unwrap();
        let scratch_dir = if memory_headroom == 0 {
            let ExportPlan::Tiled(_, disk) = plan else {
                panic!("zero headroom selects tiled export");
            };
            assert!(disk.separate);
            assert_eq!(disk.tile_dims, [OLS_TILE_SIDE, h]);
            assert_eq!(disk.jobs.len(), w.div_ceil(OLS_TILE_SIDE) as usize);
            assert!(matches!(
                run(&missing, &|_| {}),
                Err(RenderError::ScratchIo { .. })
            ));
            dir.path()
        } else {
            assert!(matches!(plan, ExportPlan::FullFrame(..)));
            missing.as_path()
        };
        run(scratch_dir, &|update| updates.lock().unwrap().push(update)).unwrap()
    });
    assert_eq!(actual.dimensions(), (w, h));
    let mut expected_row = Vec::with_capacity(w as usize);
    for (y, row) in (0..h).zip(actual.as_raw().chunks_exact(w as usize * 3)) {
        let start = (reflect(y, mh) * mw) as usize;
        expected_row.extend((0..w).map(|x| motif[start + reflect(x, mw) as usize]));
        assert_linear_agrees(row, expected_row.as_flattened());
        expected_row.clear();
    }
    assert_reports(&updates.into_inner().unwrap(), h, true);
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
}

#[test]
fn pointwise_export_binds_transfer_and_quantization_and_reports_complete_rows() {
    let grid = preview_input();
    let engine = Engine::new(Settings::default()).unwrap();
    let export = Export::bind(&engine, grid).unwrap();
    let scratch = tempfile::tempdir().unwrap();
    let missing = scratch.path().join("pointwise-does-not-open-scratch");
    let resources = ExportResources {
        memory_headroom: Some(0),
        scratch_dir: &missing,
    };
    let cancelled = AtomicBool::new(false);
    let updates = Mutex::new(Vec::new());
    let space = OutputColorSpace::DisplayP3;
    let encoded = export
        .render(
            ExportTarget::rgb16(space),
            resources,
            &cancelled,
            &|update| updates.lock().unwrap().push(update),
        )
        .unwrap();
    let linear = export
        .render(
            ExportTarget::linear_rgb32f(space),
            resources,
            &cancelled,
            &|_| {},
        )
        .unwrap();
    for (x, y, p) in encoded.enumerate_pixels() {
        assert_eq!(
            *p,
            Rgb16.map(engine.pixel_in(grid.sample(x, y), space, true))
        );
        assert_eq!(
            linear[(x, y)],
            Rgb32f.map(engine.pixel_in(grid.sample(x, y), space, false))
        );
    }
    let height = grid.info.dims[1];
    assert_reports(&updates.into_inner().unwrap(), height, true);

    let updates = Mutex::new(Vec::new());
    let result = export.render(
        ExportTarget::rgb16(space),
        resources,
        &cancelled,
        &|update| {
            updates.lock().unwrap().push(update);
            if update.rows_completed == height && update.per_mille < 1000 {
                cancelled.store(true, Ordering::Relaxed);
            }
        },
    );
    assert!(matches!(result, Err(RenderError::Cancelled)));
    let updates = updates.into_inner().unwrap();
    assert_eq!(updates.last().unwrap().rows_completed, height);
    assert_reports(&updates, height, false);
}

#[test]
fn tiled_export_can_cancel_after_the_last_complete_band() {
    let dims @ [w, h] = [577, 9];
    let grid = Grid {
        info: grid_info(dims, 80.0),
        pixel: |x, y| [f64::from((x + y) % 29) / 29.0; 3],
    };
    let engine = Engine::new(Settings {
        scanner: ScannerSettings {
            unsharp_enabled: true,
            unsharp_sigma: 1.4,
            unsharp_amount: 0.65,
            ..ScannerSettings::default()
        },
        ..Settings::default()
    })
    .unwrap();
    let pipeline = SpatialRender::bind(&engine, grid).unwrap();
    let cancelled = AtomicBool::new(false);
    let ExportPlan::Tiled(_, plan) = ExportPlan::new(
        &engine,
        pipeline.input.sampling(1),
        grid.info,
        || Some(0),
        output_bytes::<Rgb<f64>>(w, h).unwrap() as u64,
        &cancelled,
    )
    .unwrap() else {
        panic!("unsharp masking uses spatial tiles");
    };
    assert!(plan.tile_dims[0] < w);
    let dir = tempfile::tempdir().unwrap();
    let updates = Mutex::new(Vec::new());
    let result = pipeline.render(
        Frame {
            target: linear_target(),
            scratch_dir: dir.path(),
            report: &|update| {
                updates.lock().unwrap().push(update);
                if update.rows_completed == h && update.per_mille < 1000 {
                    cancelled.store(true, Ordering::Relaxed);
                }
            },
        },
        RenderContext {
            cancelled: &cancelled,
            memory_headroom: Some(0),
        },
    );
    assert!(matches!(result, Err(RenderError::Cancelled)));
    let updates = updates.into_inner().unwrap();
    assert_reports(&updates, h, false);
    assert_eq!(updates.last().unwrap().rows_completed, h);
    assert!(
        updates[..updates.len() - 1]
            .iter()
            .all(|p| p.rows_completed == 0)
    );
}

#[test]
fn oversized_spatial_viewport_is_refused_before_sampling() {
    let grid = Grid {
        info: grid_info([6000, 4000], 6.0),
        pixel: |_, _| panic!("a refused viewport must not pull any pixels"),
    };
    let engine = Engine::new(Settings {
        spatial: SpatialSettings {
            camera_diffusion: filter(),
            ..SpatialSettings::default()
        },
        ..Settings::default()
    })
    .unwrap();
    let preview = Preview::bind(Some(&engine), grid).unwrap();
    let oversized = PreviewRegion {
        x: 0,
        y: 0,
        width: 6000,
        height: 4000,
        stride: 1,
    };
    let cancelled = AtomicBool::new(false);
    assert!(matches!(
        preview.region(oversized, None, &cancelled),
        Err(RenderError::WindowTooLarge)
    ));
    let small = PreviewRegion {
        width: 32,
        height: 32,
        ..oversized
    };
    assert!(matches!(
        preview.regions(&[small, oversized], None, &cancelled),
        Err(RenderError::WindowTooLarge)
    ));
}

#[test]
fn spatial_viewport_rejects_unrepresentable_working_set_before_sampling() {
    let dims = [600_000_000; 2];
    let grid = Grid {
        info: grid_info(dims, 6.0),
        pixel: |_, _| panic!("viewport admission must finish before sampling"),
    };
    let engine = Engine::new(Settings {
        spatial: SpatialSettings {
            dir_diffusion_enabled: true,
            ..SpatialSettings::default()
        },
        ..Settings::default()
    })
    .unwrap();
    let preview = Preview::bind(Some(&engine), grid).unwrap();
    let cancelled = AtomicBool::new(false);
    let oversized = PreviewRegion {
        x: 0,
        y: 0,
        width: dims[0],
        height: dims[1],
        stride: 1,
    };
    let valid = PreviewRegion {
        width: 1,
        height: 1,
        stride: 16,
        ..oversized
    };
    assert!(matches!(
        preview.region(oversized, None, &cancelled),
        Err(RenderError::OutputTooLarge)
    ));
    assert!(matches!(
        preview.regions(&[valid, oversized], None, &cancelled),
        Err(RenderError::OutputTooLarge)
    ));
    assert!(!preview.prefers_batch(1, 512));
    let empty = PreviewRegion {
        width: 0,
        ..oversized
    };
    assert_eq!(
        preview
            .region(empty, None, &cancelled)
            .unwrap()
            .dimensions(),
        (0, dims[1])
    );
    assert!(preview.regions(&[], None, &cancelled).unwrap().is_empty());

    let original = Preview::bind(
        None,
        Grid {
            info: grid.info,
            pixel: |_, _| [0.18; 3],
        },
    )
    .unwrap();
    let one_pixel = PreviewRegion { stride: 1, ..valid };
    let pixel = original.region(one_pixel, None, &cancelled).unwrap();
    assert_eq!(pixel[(0, 0)], display_pixel([encode_srgb(0.18); 3]));
}

#[test]
fn no_engine_preview_keeps_hdr_bins_partial_edges_and_validates_requests() {
    let grid = Grid {
        info: grid_info([5, 3], 12.0),
        pixel: |x, y| [f64::from(x + y) * 0.12, f64::from(x) - 1.5, 0.03],
    };
    let cancel = AtomicBool::new(false);
    let preview = Preview::bind(None, grid).unwrap();
    assert!(!preview.prefers_batch(1, 1));
    assert!(matches!(
        preview.overview_rgb16(5, OutputColorSpace::Srgb, None, &cancel),
        Err(RenderError::MissingEngine)
    ));
    let native = preview.overview(100, None, &cancel).unwrap();
    assert_eq!(native.dimensions(), (5, 3));
    assert_eq!(
        native[(0, 0)],
        display_pixel(grid.sample(0, 0).map(encode_srgb))
    );
    let small = preview.overview(2, None, &cancel).unwrap();
    assert_eq!(small.dimensions(), (2, 1));
    for (x, start, end) in [(0, 0, 2), (1, 2, 5)] {
        let mean = super::super::sampling::average(start..end, 0..3, |x, y| grid.sample(x, y));
        assert_eq!(
            small[(x, 0)],
            display_pixel(mean.map(|v| encode_srgb(f64::from(v as f32))))
        );
    }
    assert_eq!(
        preview.overview(0, None, &cancel).unwrap().dimensions(),
        (1, 1)
    );
    let region = PreviewRegion {
        x: -1,
        y: 0,
        width: 5,
        height: 4,
        stride: 2,
    };
    let detail = preview.region(region, None, &cancel).unwrap();
    assert_eq!(detail[(0, 0)], detail[(1, 0)]);
    assert_eq!(
        detail[(4, 3)],
        display_pixel(grid.sample(4, 2).map(encode_srgb))
    );
    assert_eq!(
        preview
            .region(PreviewRegion { width: 0, ..region }, None, &cancel)
            .unwrap()
            .dimensions(),
        (0, 4)
    );
    assert!(preview.regions(&[], None, &cancel).unwrap().is_empty());
    assert!(matches!(
        preview.region(
            PreviewRegion {
                stride: 0,
                ..region
            },
            None,
            &cancel
        ),
        Err(RenderError::InvalidInput(_))
    ));
    assert!(matches!(
        preview.region(
            PreviewRegion {
                width: u32::MAX,
                height: u32::MAX,
                ..region
            },
            None,
            &cancel
        ),
        Err(RenderError::OutputTooLarge)
    ));
    let invalid = Grid {
        info: GridInfo {
            origin: SpatialOrigin {
                x: u32::MAX,
                ..grid.info.origin
            },
            ..grid.info
        },
        ..grid
    };
    assert!(matches!(
        Preview::bind(None, invalid),
        Err(RenderError::InvalidInput(_))
    ));
    cancel.store(true, Ordering::Relaxed);
    assert!(matches!(
        preview.regions(&[], None, &cancel),
        Err(RenderError::Cancelled)
    ));
}

#[test]
fn native_and_scaled_dual_diffusion_overviews_match_the_exact_reference() {
    let dims @ [w, h] = [83, 61];
    let reads = AtomicUsize::new(0);
    let pixel = |x, y| {
        let x = f64::from(x);
        let y = f64::from(y);
        [
            0.02 + 1.7 * (x / 82.0).powi(4),
            0.005 + y * 0.004,
            0.08 + (2.0 * x + y) * 0.003,
        ]
    };
    let info = GridInfo {
        origin: SpatialOrigin {
            x: 11,
            y: 7,
            coord_step: 1,
        },
        view_tag: 90,
        ..grid_info(dims, 15.0)
    };
    let grid = Grid {
        info,
        pixel: |x, y| {
            reads.fetch_add(1, Ordering::Relaxed);
            pixel(x, y)
        },
    };
    let settings = Settings {
        film: 10,
        spatial: SpatialSettings {
            camera_diffusion: filter(),
            enlarger_diffusion: DiffusionFilterSettings {
                family: DiffusionFilterFamily::BlackProMist,
                halo_warmth: -0.35,
                ..filter()
            },
            grain_enabled: true,
            print_glare_enabled: true,
            print_glare_percent: 0.12,
            ..SpatialSettings::default()
        },
        scanner: ScannerSettings {
            unsharp_enabled: true,
            unsharp_sigma: 2.4,
            ..ScannerSettings::default()
        },
        ..Settings::default()
    };
    let engine = Engine::new_with_seed(settings, 31).unwrap();
    let preview = Preview::bind(Some(&engine), grid).unwrap();
    let cache = PreviewCache::default();
    let cancelled = AtomicBool::new(false);
    for [width, height] in [[83, 61], [49, 36]] {
        let scale = f64::from(width) / f64::from(w);
        let reference_engine = Engine::new_with_seed(
            Settings {
                scanner: ScannerSettings {
                    unsharp_sigma: settings.scanner.unsharp_sigma * scale,
                    ..settings.scanner
                },
                ..settings
            },
            31,
        )
        .unwrap();
        // Build the proportional f32 bins independently of the Overview adapter.
        let reference_grid = Grid {
            info: GridInfo {
                dims: [width, height],
                pixel_um: info.pixel_um * (f64::from(w) / f64::from(width)),
                ..info
            },
            pixel: |x, y| {
                if width == w {
                    return pixel(x, y);
                }
                super::super::sampling::average(
                    x * w / width..(x + 1) * w / width,
                    y * h / height..(y + 1) * h / height,
                    pixel,
                )
                .map(|v| f64::from(v as f32))
            },
        };
        let display = preview.overview(width, Some(&cache), &cancelled).unwrap();
        assert_eq!(display.dimensions(), (width, height));
        assert_eq!(reads.swap(0, Ordering::Relaxed), (w * h) as usize);
        let reference = reference_frame(reference_grid, &reference_engine, 1, None);
        assert!(
            display.pixels().copied().eq(reference
                .into_iter()
                .map(|rgb| display_pixel(encode_scan(rgb))))
        );
        assert_eq!(
            display,
            preview.overview(width, Some(&cache), &cancelled).unwrap()
        );
        let rgb16 = preview
            .overview_rgb16(width, OutputColorSpace::DisplayP3, Some(&cache), &cancelled)
            .unwrap();
        let transform = reference_engine.output_transform(OutputColorSpace::DisplayP3, true);
        let reference = reference_frame(reference_grid, &reference_engine, 1, Some(&transform));
        assert!(
            rgb16.pixels().copied().eq(reference
                .into_iter()
                .map(|rgb| Rgb16.map(transform.encode_rgb(rgb))))
        );
        assert_ne!(
            rgb16,
            preview
                .overview_rgb16(width, OutputColorSpace::Srgb, Some(&cache), &cancelled)
                .unwrap()
        );
        assert_eq!(
            reads.load(Ordering::Relaxed),
            0,
            "both targets reuse the exact overview negative"
        );
    }
}

#[test]
fn bounded_overview_uses_exact_tiles_and_lazy_proportional_bins() {
    let [w, h] = [230, 151];
    let info = grid_info([w, h], 700.0);
    let reads = AtomicUsize::new(0);
    let grid = Grid {
        info,
        pixel: |x, y| {
            reads.fetch_add(1, Ordering::Relaxed);
            let bright = if x % 27 < 2 && y % 41 < 2 { 6.0 } else { 0.02 };
            [
                bright + f64::from(x % 19) * 0.004,
                bright,
                bright + f64::from(y % 17) * 0.005,
            ]
        },
    };
    let optical = DiffusionFilterSettings {
        spatial_scale: 0.25,
        ..filter()
    };
    let engine = Engine::new(Settings {
        spatial: SpatialSettings {
            camera_diffusion: optical,
            enlarger_diffusion: optical,
            ..SpatialSettings::default()
        },
        scanner: ScannerSettings {
            unsharp_enabled: true,
            unsharp_sigma: 1.8,
            ..ScannerSettings::default()
        },
        ..Settings::default()
    })
    .unwrap();
    let cancelled = AtomicBool::new(false);
    let max_side = 173;
    let [width, height] = [173, 114];
    let context = |channels, scratch| RenderContext {
        cancelled: &cancelled,
        memory_headroom: Some(
            2 * (info.resident_input_bytes + u64::from(width * height) * channels + scratch),
        ),
    };
    let cache = PreviewCache::default();
    let pipeline = SpatialRender::bind(Some(&engine), grid).unwrap();
    let request = || Overview {
        max_side,
        cache: Some(&cache),
        color_space: Some(OutputColorSpace::DisplayP3),
        map: Rgb16,
    };
    let expected = pipeline
        .render(request(), context(6, TILE_SCRATCH_BUDGET_BYTES))
        .unwrap();
    reads.store(0, Ordering::Relaxed);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let bounded = pool
        .install(|| pipeline.render(request(), context(6, 1_400_000)))
        .unwrap();
    assert_eq!(bounded.dimensions(), (width, height));
    assert!(
        reads.swap(0, Ordering::Relaxed) > (w * h) as usize,
        "bounded tiles resample overlapping proportional halos"
    );
    assert!(
        bounded
            .as_raw()
            .iter()
            .zip(expected.as_raw())
            .all(|(a, b)| a.abs_diff(*b) <= 1)
    );
    assert!(matches!(
        pipeline.render(
            request(),
            RenderContext {
                cancelled: &cancelled,
                memory_headroom: Some(0)
            }
        ),
        Err(RenderError::WindowTooLarge)
    ));
    assert_eq!(
        reads.load(Ordering::Relaxed),
        0,
        "rejected overview does not sample"
    );

    let display = || Overview {
        max_side,
        cache: None,
        color_space: None,
        map: DisplayRgba,
    };
    let expected = pipeline
        .render(display(), context(4, TILE_SCRATCH_BUDGET_BYTES))
        .unwrap();
    let bounded = pool
        .install(|| pipeline.render(display(), context(4, 1_400_000)))
        .unwrap();
    assert!(
        bounded
            .as_raw()
            .iter()
            .zip(expected.as_raw())
            .all(|(a, b)| a.abs_diff(*b) <= 1)
    );

    let original = SpatialRender::bind(None, grid).unwrap();
    let expected = original
        .render(display(), context(4, TILE_SCRATCH_BUDGET_BYTES))
        .unwrap();
    let actual = original
        .render(
            display(),
            RenderContext {
                cancelled: &cancelled,
                memory_headroom: Some(0),
            },
        )
        .unwrap();
    assert_eq!(actual, expected, "lazy f32 bins preserve no-Engine sRGB");
}

#[test]
fn preview_keeps_separate_thumbnail_overview_and_detail_cache_slots() {
    let reads = AtomicUsize::new(0);
    let source = preview_input();
    let grid = Grid {
        info: source.info,
        pixel: |x, y| {
            reads.fetch_add(1, Ordering::Relaxed);
            source.sample(x, y)
        },
    };
    let cancel = AtomicBool::new(false);
    let cache = PreviewCache::default();
    let original = Preview::bind(None, grid).unwrap();
    original.overview(43, Some(&cache), &cancel).unwrap();
    assert!(reads.swap(0, Ordering::Relaxed) > 0);
    original.overview(43, Some(&cache), &cancel).unwrap();
    assert!(
        reads.swap(0, Ordering::Relaxed) > 0,
        "native original is not cached as a thumbnail"
    );
    let original_small = original.overview(23, Some(&cache), &cancel).unwrap();
    assert!(reads.swap(0, Ordering::Relaxed) > 0);
    let cfg = Settings {
        spatial: SpatialSettings {
            halation_enabled: true,
            ..SpatialSettings::default()
        },
        ..Settings::default()
    };
    let engine = Engine::new(cfg).unwrap();
    let preview = Preview::bind(Some(&engine), grid).unwrap();
    let small = preview.overview(23, Some(&cache), &cancel).unwrap();
    assert_ne!(small, original_small);
    assert_eq!(
        reads.load(Ordering::Relaxed),
        0,
        "overview uses the f32 thumbnail"
    );
    let native = preview.overview(43, Some(&cache), &cancel).unwrap();
    assert!(reads.swap(0, Ordering::Relaxed) > 0);
    let region = PreviewRegion {
        x: -1,
        y: 2,
        width: 18,
        height: 18,
        stride: 2,
    };
    let tile = preview.region(region, Some(&cache), &cancel).unwrap();
    assert!(reads.swap(0, Ordering::Relaxed) > 0);
    assert_eq!(preview.overview(43, Some(&cache), &cancel).unwrap(), native);
    assert_eq!(preview.region(region, Some(&cache), &cancel).unwrap(), tile);
    assert_eq!(
        original.overview(23, Some(&cache), &cancel).unwrap(),
        original_small
    );
    assert_eq!(reads.load(Ordering::Relaxed), 0);
    let edited = Engine::new(Settings {
        print_ev: 0.75,
        paper: 1,
        scanner: ScannerSettings {
            unsharp_enabled: true,
            ..ScannerSettings::default()
        },
        ..cfg
    })
    .unwrap();
    let edit = Preview::bind(Some(&edited), grid).unwrap();
    assert_ne!(edit.overview(43, Some(&cache), &cancel).unwrap(), native);
    let rgb16 = edit
        .overview_rgb16(43, OutputColorSpace::DisplayP3, Some(&cache), &cancel)
        .unwrap();
    assert_eq!(
        reads.load(Ordering::Relaxed),
        0,
        "print edits, unsharp and color spaces reuse the negative"
    );
    assert_eq!(
        rgb16,
        edit.overview_rgb16(43, OutputColorSpace::DisplayP3, None, &cancel)
            .unwrap()
    );
    assert!(reads.swap(0, Ordering::Relaxed) > 0);
    let rotated = Grid {
        info: GridInfo {
            view_tag: 180,
            ..grid.info
        },
        pixel: |x, y| {
            reads.fetch_add(1, Ordering::Relaxed);
            source.sample(42 - x, 30 - y)
        },
    };
    let rotated_preview = Preview::bind(Some(&engine), rotated).unwrap();
    assert_ne!(
        rotated_preview.overview(43, Some(&cache), &cancel).unwrap(),
        native
    );
    assert!(
        reads.swap(0, Ordering::Relaxed) > 0,
        "same-sized rotations have distinct keys"
    );
    // Film-space changes replace the negative but don't invalidate the linear thumbnail.
    let reexposed = Engine::new_with_exposure(cfg, 0, 1.0).unwrap();
    let edit = Preview::bind(Some(&reexposed), grid).unwrap();
    assert_ne!(edit.overview(43, Some(&cache), &cancel).unwrap(), native);
    assert!(reads.swap(0, Ordering::Relaxed) > 0);
    assert_ne!(edit.region(region, Some(&cache), &cancel).unwrap(), tile);
    assert!(reads.swap(0, Ordering::Relaxed) > 0);
}

#[test]
fn negative_key_distinguishes_filming_not_post_negative_edits() {
    let settings = Settings {
        film: 10,
        spatial: SpatialSettings {
            camera_diffusion: filter(),
            halation_enabled: true,
            scatter_enabled: true,
            dir_diffusion_enabled: true,
            grain_enabled: true,
            ..SpatialSettings::default()
        },
        ..Settings::default()
    };
    let key = |settings, seed| {
        Engine::new_with_seed(settings, seed)
            .unwrap()
            .negative_key()
    };
    let original = key(settings, 42);
    let edited_print = Settings {
        paper: 1,
        print_ev: 0.75,
        yellow: -10.0,
        magenta: 5.0,
        spatial: SpatialSettings {
            enlarger_diffusion: filter(),
            print_glare_enabled: true,
            ..settings.spatial
        },
        scanner: ScannerSettings {
            unsharp_enabled: true,
            ..ScannerSettings::default()
        },
        ..settings
    };
    assert!(key(edited_print, 42) == original);
    assert!(
        key(
            Settings {
                camera_ev: 1.0,
                ..settings
            },
            42
        ) != original
    );
    assert!(
        key(
            Settings {
                film: 4,
                ..settings
            },
            42
        ) != original
    );
    assert!(key(settings, 43) != original);
    for spatial in [
        SpatialSettings {
            film_format_mm: 56.0,
            ..settings.spatial
        },
        SpatialSettings {
            camera_diffusion: DiffusionFilterSettings {
                strength: 0.75,
                ..filter()
            },
            ..settings.spatial
        },
        SpatialSettings {
            halation_enabled: false,
            ..settings.spatial
        },
        SpatialSettings {
            scatter_scale: 1.8,
            ..settings.spatial
        },
        SpatialSettings {
            dir_diffusion_scale: 1.6,
            ..settings.spatial
        },
        SpatialSettings {
            grain_blur: 1.1,
            ..settings.spatial
        },
        SpatialSettings {
            bypass: true,
            ..settings.spatial
        },
    ] {
        assert!(
            key(
                Settings {
                    spatial,
                    ..settings
                },
                42
            ) != original
        );
    }
    let without_grain = Settings {
        spatial: SpatialSettings {
            grain_enabled: false,
            ..settings.spatial
        },
        ..settings
    };
    assert!(key(without_grain, 42) == key(without_grain, 43));
}

#[test]
fn preview_concurrent_miss_cannot_overwrite_the_newer_negative() {
    use std::sync::Barrier;
    let source = preview_input();
    let old = Engine::new(Settings {
        spatial: SpatialSettings {
            halation_enabled: true,
            ..SpatialSettings::default()
        },
        ..Settings::default()
    })
    .unwrap();
    let edited = Engine::new(Settings {
        camera_ev: 1.0,
        spatial: old.spatial,
        ..Settings::default()
    })
    .unwrap();
    let cache = PreviewCache::default();
    let reads = AtomicUsize::new(0);
    let new_grid = Grid {
        info: source.info,
        pixel: |x, y| {
            reads.fetch_add(1, Ordering::Relaxed);
            source.sample(x, y)
        },
    };
    let new = Preview::bind(Some(&edited), new_grid).unwrap();
    let uncancelled = AtomicBool::new(false);
    for cancel_old in [false, true] {
        // A separate one-thread pool keeps the blocked adapter from occupying
        // a worker needed by the newer request, even on single-core CI.
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let started = Barrier::new(2);
        let resume = Barrier::new(2);
        let blocked = AtomicBool::new(false);
        let cancel = AtomicBool::new(false);
        let old_grid = Grid {
            info: source.info,
            pixel: |x, y| {
                if !blocked.swap(true, Ordering::Relaxed) {
                    started.wait();
                    resume.wait();
                }
                source.sample(x, y)
            },
        };
        let older = Preview::bind(Some(&old), old_grid).unwrap();
        std::thread::scope(|s| {
            let task = s.spawn(|| pool.install(|| older.overview(43, Some(&cache), &cancel)));
            started.wait();
            let latest = new.overview(43, Some(&cache), &uncancelled);
            cancel.store(cancel_old, Ordering::Relaxed);
            resume.wait();
            let obsolete = task.join().unwrap();
            let latest = latest.unwrap();
            if cancel_old {
                assert!(matches!(obsolete, Err(RenderError::Cancelled)));
            } else {
                assert_ne!(obsolete.unwrap(), latest);
            }
            reads.store(0, Ordering::Relaxed);
            assert_eq!(
                new.overview(43, Some(&cache), &uncancelled).unwrap(),
                latest
            );
            assert_eq!(reads.load(Ordering::Relaxed), 0);
        });
    }
    assert!(
        Preview::bind(Some(&old), source)
            .unwrap()
            .overview(43, Some(&cache), &uncancelled)
            .is_ok()
    );
}

#[test]
fn detail_batch_merges_work_preserving_order_and_gutters() {
    let reads = AtomicUsize::new(0);
    let source = preview_input();
    let grid = Grid {
        info: source.info,
        pixel: |x, y| {
            reads.fetch_add(1, Ordering::Relaxed);
            source.sample(x, y)
        },
    };
    let engine = Engine::new(Settings {
        scanner: ScannerSettings {
            unsharp_enabled: true,
            unsharp_sigma: 5.0,
            ..ScannerSettings::default()
        },
        ..Settings::default()
    })
    .unwrap();
    let preview = Preview::bind(Some(&engine), grid).unwrap();
    assert!(preview.prefers_batch(2, 16));
    assert!(!preview.prefers_batch(0, 16));
    let cancel = AtomicBool::new(false);
    let regions = [
        PreviewRegion {
            x: 10,
            y: 0,
            width: 14,
            height: 17,
            stride: 2,
        },
        PreviewRegion {
            x: -1,
            y: -1,
            width: 13,
            height: 17,
            stride: 2,
        },
    ];
    let batch = preview.regions(&regions, None, &cancel).unwrap();
    let merged_reads = reads.swap(0, Ordering::Relaxed);
    let separate = regions
        .iter()
        .map(|&r| preview.region(r, None, &cancel).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(batch, separate);
    assert!(merged_reads < reads.load(Ordering::Relaxed));
    let mixed = [
        regions[0],
        PreviewRegion {
            stride: 3,
            ..regions[1]
        },
    ];
    assert_eq!(
        preview.regions(&mixed, None, &cancel).unwrap(),
        mixed
            .iter()
            .map(|&r| preview.region(r, None, &cancel).unwrap())
            .collect::<Vec<_>>()
    );
}

#[test]
fn viewport_headroom_preflights_mixed_strides_and_counts_the_union_raster() {
    let reads = AtomicUsize::new(0);
    let info = grid_info([128, 96], 80.0);
    let grid = Grid {
        info,
        pixel: |x, y| {
            reads.fetch_add(1, Ordering::Relaxed);
            [f64::from(1 + (x + 3 * y) % 41) / 42.0; 3]
        },
    };
    let engine = Engine::new(Settings {
        scanner: ScannerSettings {
            unsharp_enabled: true,
            unsharp_sigma: 1.8,
            ..Default::default()
        },
        ..Default::default()
    })
    .unwrap();
    let pipeline = SpatialRender::bind(Some(&engine), grid).unwrap();
    let original = SpatialRender::bind(None, grid).unwrap();
    let cancelled = AtomicBool::new(false);
    let zero = || RenderContext {
        cancelled: &cancelled,
        memory_headroom: Some(0),
    };
    let context = |requests: &[PreviewRegion], scratch| {
        let final_bytes: u64 = requests
            .iter()
            .map(|r| u64::from(r.width) * u64::from(r.height) * 4)
            .sum();
        RenderContext {
            cancelled: &cancelled,
            memory_headroom: Some(2 * (info.resident_input_bytes + final_bytes + scratch)),
        }
    };
    let first = PreviewRegion {
        x: -1,
        y: 11,
        width: 35,
        height: 27,
        stride: 1,
    };
    let second = PreviewRegion {
        x: 8,
        y: 11,
        ..first
    };
    let empty = PreviewRegion { width: 0, ..first };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    pool.install(|| {
        let requests = [first, empty, second];
        let sampling = pipeline.input.sampling(1);
        let plan = SpatialTilePlan::new_preview(sampling, info.pixel_um, &engine, false);
        let first_rect = CropRect {
            x: 0,
            y: 11,
            width: 34,
            height: 27,
        };
        let second_rect = CropRect {
            x: 8,
            y: 11,
            width: 35,
            height: 27,
        };
        let working = |rect| {
            plan.tile_job(rect, &engine, false, TileAdmission::Export)
                .unwrap()
                .1
                .render_peak_bytes
        };
        let union_working = working(first_rect.union(second_rect));
        assert!(union_working > working(first_rect).max(working(second_rect)));
        let run = |requests: &[PreviewRegion], ctx| {
            pipeline.render(
                ViewportRegions {
                    requests,
                    cache: None,
                },
                ctx,
            )
        };
        let high = run(&requests, context(&requests, TILE_SCRATCH_BUDGET_BYTES)).unwrap();
        let merged_reads = reads.swap(0, Ordering::Relaxed);
        let split = run(&requests, context(&requests, union_working)).unwrap();
        let split_reads = reads.swap(0, Ordering::Relaxed);
        assert!(
            merged_reads < split_reads,
            "the union fits only before its raster is charged"
        );
        let singles = requests
            .iter()
            .map(|r| {
                let one = std::slice::from_ref(r);
                run(one, context(one, union_working))
                    .unwrap()
                    .pop()
                    .unwrap()
            })
            .collect::<Vec<_>>();
        assert_eq!(split_reads, reads.swap(0, Ordering::Relaxed));
        assert_eq!(high, singles);
        assert_eq!(split, singles);
        assert_eq!(split[1].dimensions(), (0, empty.height));
        assert_eq!(
            split[0][(0, 0)],
            split[0][(1, 0)],
            "the gutter repeats the edge"
        );
        assert!(matches!(
            run(&requests, zero()),
            Err(RenderError::WindowTooLarge)
        ));
        let mixed = [
            first,
            PreviewRegion {
                x: 0,
                y: 0,
                width: 64,
                height: 48,
                stride: 2,
            },
        ];
        assert!(matches!(
            run(&mixed, context(&mixed, union_working)),
            Err(RenderError::WindowTooLarge)
        ));
        assert_eq!(
            reads.load(Ordering::Relaxed),
            0,
            "even the first valid mixed-stride job must not sample"
        );
        assert_eq!(
            run(&[empty], zero()).unwrap()[0].dimensions(),
            (0, empty.height)
        );
        assert!(run(&[], zero()).unwrap().is_empty());
        let pointwise = ViewportRegions {
            requests: &requests,
            cache: None,
        };
        assert_eq!(
            original.render(pointwise, zero()).unwrap()[0].dimensions(),
            (first.width, first.height)
        );
    });
}

#[test]
fn viewport_detail_admits_an_uncached_24mp_cinebloom_leaf() {
    let info = grid_info([6000, 4000], 35_000.0 / 6000.0);
    let request = PreviewRegion {
        x: 2000,
        y: 1500,
        width: 1280,
        height: 800,
        stride: 1,
    };
    let cancelled = AtomicBool::new(false);
    let grid = Grid {
        info,
        pixel: |_, _| {
            // Observe the first source pull without running the large convolution in debug.
            cancelled.store(true, Ordering::Relaxed);
            [0.25; 3]
        },
    };
    let engine = Engine::new(Settings {
        spatial: SpatialSettings {
            camera_diffusion: DiffusionFilterSettings {
                family: DiffusionFilterFamily::CineBloom,
                strength: 0.75,
                halo_warmth: 0.35,
                ..filter()
            },
            ..Default::default()
        },
        ..Default::default()
    })
    .unwrap();
    let pipeline = SpatialRender::bind(Some(&engine), grid).unwrap();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(6)
        .build()
        .unwrap();
    let neighbour = PreviewRegion {
        x: 2300,
        y: 1700,
        ..request
    };
    let mixed = PreviewRegion {
        x: 575,
        y: 425,
        width: 32,
        height: 32,
        stride: 4,
    };
    pool.install(|| {
        for requests in [&[request][..], &[request, neighbour], &[request, mixed]] {
            cancelled.store(false, Ordering::Relaxed);
            let result = pipeline.render(
                ViewportRegions {
                    requests,
                    cache: None,
                },
                RenderContext {
                    cancelled: &cancelled,
                    memory_headroom: Some(2 << 30),
                },
            );
            assert!(matches!(result, Err(RenderError::Cancelled)), "{result:?}");
            assert!(cancelled.load(Ordering::Relaxed));
        }
    });
}

#[test]
fn viewport_detail_cache_distinguishes_exact_and_multiscale_camera() {
    let info = grid_info([2112, 2112], 0.6);
    let reads = AtomicUsize::new(0);
    let grid = Grid {
        info,
        pixel: |x, y| {
            reads.fetch_add(1, Ordering::Relaxed);
            let bright = if x / 37 % 2 == y / 41 % 2 { 5.0 } else { 0.08 };
            [bright, bright * 0.5, bright * 0.25]
        },
    };
    let engine = Engine::new(Settings {
        spatial: SpatialSettings {
            camera_diffusion: DiffusionFilterSettings {
                strength: 0.75,
                spatial_scale: 3.0,
                halo_warmth: 0.0,
                ..filter()
            },
            ..Default::default()
        },
        ..Default::default()
    })
    .unwrap();
    let pipeline = SpatialRender::bind(Some(&engine), grid).unwrap();
    let region = PreviewRegion {
        x: 99,
        y: 87,
        width: 32,
        height: 24,
        stride: 8,
    };
    let requests = [region];
    let cancelled = AtomicBool::new(false);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    pool.install(|| {
        let grid = pipeline.input.sampling(region.stride);
        let interior = CropRect {
            x: 99,
            y: 87,
            width: region.width,
            height: region.height,
        };
        let exact_plan = SpatialTilePlan::new_preview(grid, info.pixel_um, &engine, false);
        let (_, peaks) = exact_plan
            .tile_job(interior, &engine, false, TileAdmission::Export)
            .unwrap();
        let low = peaks.render_peak_bytes;
        let high = TILE_SCRATCH_BUDGET_BYTES;
        let plan = SpatialTilePlan::new_preview(grid, info.pixel_um, &engine, true);
        for (cap, multiscale) in [(low, false), (high, true)] {
            let (job, _) = plan
                .tile_job(
                    interior,
                    &engine,
                    false,
                    TileAdmission::Bounded {
                        max_render_bytes: cap,
                        may_share_negative: true,
                    },
                )
                .unwrap();
            let ScanSource::Negative(negative) = job.source else {
                panic!("camera-only preview")
            };
            let camera = negative.camera.unwrap();
            assert_eq!(camera.is_multiscale(), multiscale, "scratch cap {cap}");
            if !multiscale {
                assert_eq!(camera.local_pad_px(), plan.camera_exact_pad());
            }
        }
        let run = |cap, cache: &PreviewCache| {
            let bytes = u64::from(region.width * region.height) * 4;
            pipeline
                .render(
                    ViewportRegions {
                        requests: &requests,
                        cache: Some(cache),
                    },
                    RenderContext {
                        cancelled: &cancelled,
                        memory_headroom: Some(2 * (info.resident_input_bytes + bytes + cap)),
                    },
                )
                .unwrap()
        };
        let exact_cache = PreviewCache::default();
        let multiscale_cache = PreviewCache::default();
        let exact = run(low, &exact_cache);
        let multiscale = run(high, &multiscale_cache);
        for (a, b, cache, expected_a, expected_b) in [
            (low, high, &exact_cache, &exact, &multiscale),
            (high, low, &multiscale_cache, &multiscale, &exact),
        ] {
            reads.store(0, Ordering::Relaxed);
            assert_eq!(&run(a, cache), expected_a);
            assert_eq!(
                reads.load(Ordering::Relaxed),
                0,
                "same mode reuses densities"
            );
            assert_eq!(&run(b, cache), expected_b);
            assert!(
                reads.load(Ordering::Relaxed) > 0,
                "different mode must redevelop even if quantization hides the difference"
            );
        }
    });
}

#[test]
fn bypass_and_direct_scan_ignore_inactive_optical_stages() {
    let grid = preview_input();
    let scratch = tempfile::tempdir().unwrap();
    let resources = ExportResources {
        memory_headroom: Some(8 << 30),
        scratch_dir: scratch.path(),
    };
    let cancel = AtomicBool::new(false);
    for output_path in [OutputPath::Print, OutputPath::DirectScan] {
        let base = Settings {
            output_path,
            ..Settings::default()
        };
        let off = Engine::new(base).unwrap();
        let on = Engine::new(Settings {
            spatial: SpatialSettings {
                bypass: output_path == OutputPath::Print,
                camera_diffusion: DiffusionFilterSettings {
                    enabled: output_path == OutputPath::Print,
                    ..filter()
                },
                enlarger_diffusion: filter(),
                print_glare_enabled: true,
                ..SpatialSettings::default()
            },
            ..base
        })
        .unwrap();
        assert!(!on.has_spatial_effects());
        assert!(on.negative_key() == off.negative_key());
        let run = |engine| {
            Export::bind(engine, grid)
                .unwrap()
                .render(linear_target(), resources, &cancel, &|_| {})
                .unwrap()
        };
        assert_eq!(run(&off), run(&on));
        let preview = |engine| {
            Preview::bind(Some(engine), grid)
                .unwrap()
                .overview(23, None, &cancel)
                .unwrap()
        };
        assert_eq!(preview(&off), preview(&on));
    }
}

#[test]
fn enlarger_and_dual_multiscale_preview_are_seamless_and_respect_cache_invalidation() {
    let dims @ [w, h] = [512_u32, 384];
    let reads = AtomicUsize::new(0);
    let grid = Grid {
        info: grid_info(dims, 4.5),
        pixel: |x, y| {
            reads.fetch_add(1, Ordering::Relaxed);
            let bright = if (x == 140 || x == 360) && (y == 120 || y == 260) {
                7.5
            } else {
                0.08
            };
            [
                bright + 0.0005 * f64::from(x),
                bright * 0.9 + 0.0004 * f64::from(y),
                bright * 0.8 + 0.0002 * f64::from((x ^ y) & 63),
            ]
        },
    };
    let cancel = AtomicBool::new(false);
    let cache = PreviewCache::default();

    let make_engine = |cam: bool, enl_strength: f64, print_ev: f64, glare: bool| {
        Engine::new_with_seed(
            Settings {
                print_ev,
                spatial: SpatialSettings {
                    camera_diffusion: DiffusionFilterSettings {
                        enabled: cam,
                        family: DiffusionFilterFamily::BlackProMist,
                        strength: 0.75,
                        spatial_scale: 1.0,
                        halo_warmth: 0.3,
                    },
                    enlarger_diffusion: DiffusionFilterSettings {
                        enabled: true,
                        family: DiffusionFilterFamily::CineBloom,
                        strength: enl_strength,
                        spatial_scale: 1.0,
                        halo_warmth: -0.25,
                    },
                    print_glare_enabled: glare,
                    print_glare_percent: 0.1,
                    ..SpatialSettings::default()
                },
                ..Settings::default()
            },
            7,
        )
        .unwrap()
    };

    // 1. Dual camera + enlarger multiscale preview: seamless across tiles vs full frame.
    let dual = make_engine(true, 0.75, 0.0, false);
    let preview = Preview::bind(Some(&dual), grid).unwrap();
    let full = preview
        .region(
            PreviewRegion {
                x: 0,
                y: 0,
                width: w,
                height: h,
                stride: 1,
            },
            Some(&cache),
            &cancel,
        )
        .unwrap();
    let tile_a = PreviewRegion {
        x: 128,
        y: 96,
        width: 128,
        height: 128,
        stride: 1,
    };
    let rendered_tile = preview.region(tile_a, Some(&cache), &cancel).unwrap();
    let max_seam_diff = (0..128)
        .flat_map(|dy| (0..128).map(move |dx| (dx, dy)))
        .flat_map(|(dx, dy)| {
            let a = rendered_tile[(dx, dy)].0;
            let b = full[(128 + dx, 96 + dy)].0;
            (0..3).map(move |c| a[c].abs_diff(b[c]))
        })
        .max()
        .unwrap_or(0);
    assert!(
        max_seam_diff <= 1,
        "dual multiscale tile vs full frame max 8-bit diff={max_seam_diff}"
    );

    // 2. Enlarger-only: pan, strength change, and print glare reuse cached L1/far-field
    // (no full-frame 512x384 scan); print_ev edit invalidates the enlarger cache and changes output.
    let enl_base = make_engine(false, 0.75, 0.0, false);
    let enl_strong = make_engine(false, 1.5, 0.0, false);
    let enl_glare = make_engine(false, 0.75, 0.0, true);
    let enl_bright = make_engine(false, 0.75, 1.0, false);
    let cache2 = PreviewCache::default();
    let small_a = PreviewRegion {
        x: 64,
        y: 64,
        width: 64,
        height: 64,
        stride: 1,
    };
    let small_b = PreviewRegion {
        x: 240,
        y: 180,
        width: 64,
        height: 64,
        stride: 1,
    };

    reads.store(0, Ordering::Relaxed);
    let img_base = Preview::bind(Some(&enl_base), grid)
        .unwrap()
        .region(small_a, Some(&cache2), &cancel)
        .unwrap();
    let cold_reads = reads.swap(0, Ordering::Relaxed);
    assert!(
        cold_reads >= (w * h) as usize,
        "cold start should build L1 pyramid from full frame, got {cold_reads}"
    );

    // Pan + strength edit + glare edit must reuse cached far field (far fewer reads than full frame).
    let _ = Preview::bind(Some(&enl_base), grid)
        .unwrap()
        .region(small_b, Some(&cache2), &cancel)
        .unwrap();
    let pan_reads = reads.swap(0, Ordering::Relaxed);
    assert!(
        pan_reads < (w * h / 2) as usize,
        "pan should skip full-frame L1 rebuild, got {pan_reads}"
    );

    let img_strong = Preview::bind(Some(&enl_strong), grid)
        .unwrap()
        .region(small_a, Some(&cache2), &cancel)
        .unwrap();
    let strength_reads = reads.swap(0, Ordering::Relaxed);
    assert_ne!(img_strong, img_base);
    assert!(
        strength_reads < (w * h / 2) as usize,
        "strength edit should reuse far field, got {strength_reads}"
    );

    let _ = Preview::bind(Some(&enl_glare), grid)
        .unwrap()
        .region(small_b, Some(&cache2), &cancel)
        .unwrap();
    let glare_reads = reads.swap(0, Ordering::Relaxed);
    assert!(
        glare_reads < (w * h / 2) as usize,
        "print glare edit should reuse enlarger far field, got {glare_reads}"
    );

    // Changing print_ev invalidates enlarger BasePyramid and rescans full frame.
    let img_bright = Preview::bind(Some(&enl_bright), grid)
        .unwrap()
        .region(small_a, Some(&cache2), &cancel)
        .unwrap();
    let ev_reads = reads.swap(0, Ordering::Relaxed);
    assert_ne!(img_bright, img_base);
    assert!(
        ev_reads >= (w * h) as usize,
        "print_ev change must rebuild enlarger L1 pyramid, got {ev_reads}"
    );

    // 3. Changing camera_diffusion parameters must invalidate enlarger cache in dual mode.
    let dual_cam_b = Engine::new_with_seed(
        Settings {
            spatial: SpatialSettings {
                camera_diffusion: DiffusionFilterSettings {
                    enabled: true,
                    family: DiffusionFilterFamily::CineBloom,
                    strength: 1.5,
                    spatial_scale: 1.2,
                    halo_warmth: -0.3,
                },
                enlarger_diffusion: DiffusionFilterSettings {
                    enabled: true,
                    family: DiffusionFilterFamily::CineBloom,
                    strength: 0.75,
                    spatial_scale: 1.0,
                    halo_warmth: -0.25,
                },
                ..SpatialSettings::default()
            },
            ..Settings::default()
        },
        7,
    )
    .unwrap();
    reads.store(0, Ordering::Relaxed);
    let dual_tile_b = Preview::bind(Some(&dual_cam_b), grid)
        .unwrap()
        .region(tile_a, Some(&cache), &cancel)
        .unwrap();
    let cam_change_reads = reads.swap(0, Ordering::Relaxed);
    assert_ne!(dual_tile_b, rendered_tile);
    assert!(
        cam_change_reads >= (w * h) as usize,
        "changing camera_diffusion must rebuild enlarger L1 pyramid, got {cam_change_reads}"
    );

    // 4. Cropping (origin/dims) and same-sized rotation (view_tag) must invalidate caches.
    let cropped = Grid {
        info: GridInfo {
            dims: [w - 32, h - 32],
            origin: SpatialOrigin {
                x: 16,
                y: 16,
                coord_step: 1,
            },
            ..grid.info
        },
        pixel: grid.pixel,
    };
    reads.store(0, Ordering::Relaxed);
    let _ = Preview::bind(Some(&enl_base), cropped)
        .unwrap()
        .region(small_a, Some(&cache2), &cancel)
        .unwrap();
    assert!(
        reads.swap(0, Ordering::Relaxed) >= ((w - 32) * (h - 32)) as usize,
        "crop origin/dims change must invalidate enlarger cache"
    );

    let rotated = Grid {
        info: GridInfo {
            view_tag: 180,
            ..grid.info
        },
        pixel: |x, y| (grid.pixel)(w - 1 - x, h - 1 - y),
    };
    reads.store(0, Ordering::Relaxed);
    let img_rot = Preview::bind(Some(&enl_base), rotated)
        .unwrap()
        .region(small_a, Some(&cache2), &cancel)
        .unwrap();
    assert!(
        reads.swap(0, Ordering::Relaxed) >= (w * h) as usize,
        "same-sized rotation (view_tag) must invalidate enlarger cache"
    );
    assert_ne!(img_rot, img_base);

    // 5. Cancellation mid-multiscale-build must not poison DiffusionCache; a fresh token succeeds.
    let cache_cancel = PreviewCache::default();
    let cancel_mid = AtomicBool::new(false);
    let seen = AtomicUsize::new(0);
    let cancellable_grid = Grid {
        info: grid.info,
        pixel: |x, y| {
            if seen.fetch_add(1, Ordering::Relaxed) == 2000 {
                cancel_mid.store(true, Ordering::Relaxed);
            }
            (grid.pixel)(x, y)
        },
    };
    let aborted = Preview::bind(Some(&enl_base), cancellable_grid)
        .unwrap()
        .region(small_a, Some(&cache_cancel), &cancel_mid);
    assert!(matches!(aborted, Err(RenderError::Cancelled)));

    let fresh_cancel = AtomicBool::new(false);
    let recovered = Preview::bind(Some(&enl_base), grid)
        .unwrap()
        .region(small_a, Some(&cache_cancel), &fresh_cancel)
        .unwrap();
    assert_eq!(recovered, img_base);
}

#[test]
fn enlarger_and_dual_multiscale_track_exact_with_dark_isolated_hdr_highlights() {
    // Dark background with isolated single-pixel HDR spikes: directly exercises the
    // nonlinear film + 10^(-D) print exposure path where naive pre-averaging caused >3x error.
    let dims = [512_u32, 384];
    let grid = Grid {
        info: grid_info(dims, 4.5),
        pixel: |x, y| {
            let is_spike = (x == 160 && y == 140)
                || (x == 256 && y == 192)
                || (x == 350 && y == 240)
                || (x == 90 && y == 280);
            if is_spike {
                [12.0, 10.5, 9.0]
            } else {
                [
                    0.02 + 0.0002 * f64::from(x),
                    0.02 + 0.0002 * f64::from(y),
                    0.02,
                ]
            }
        },
    };
    let cancel = AtomicBool::new(false);
    let region = PreviewRegion {
        x: 128,
        y: 96,
        width: 256,
        height: 192,
        stride: 1,
    };

    for (enable_camera, max_rmse, max_abs_diff) in [(false, 1.5_f64, 6_u8), (true, 2.5_f64, 12_u8)]
    {
        let engine = Engine::new_with_seed(
            Settings {
                spatial: SpatialSettings {
                    camera_diffusion: DiffusionFilterSettings {
                        enabled: enable_camera,
                        family: DiffusionFilterFamily::BlackProMist,
                        strength: 0.75,
                        spatial_scale: 1.0,
                        halo_warmth: 0.25,
                    },
                    enlarger_diffusion: DiffusionFilterSettings {
                        enabled: true,
                        family: DiffusionFilterFamily::CineBloom,
                        strength: 0.75,
                        spatial_scale: 1.0,
                        halo_warmth: -0.2,
                    },
                    ..SpatialSettings::default()
                },
                ..Settings::default()
            },
            11,
        )
        .unwrap();
        let preview = Preview::bind(Some(&engine), grid).unwrap();
        let cache = PreviewCache::default();
        let multiscale = preview.region(region, Some(&cache), &cancel).unwrap();
        let exact = preview.region(region, None, &cancel).unwrap();

        let mut sq = 0.0_f64;
        let mut count = 0.0_f64;
        let mut peak_diff = 0_u8;
        for (m, e) in multiscale.pixels().zip(exact.pixels()) {
            for c in 0..3 {
                let d = m.0[c].abs_diff(e.0[c]);
                peak_diff = peak_diff.max(d);
                sq += f64::from(d) * f64::from(d);
                count += 1.0;
            }
        }
        let rmse = (sq / count).sqrt();
        assert!(
            rmse <= max_rmse && peak_diff <= max_abs_diff,
            "enable_camera={enable_camera}: multiscale vs exact rmse={rmse:.3} (limit {max_rmse}), peak_diff={peak_diff} (limit {max_abs_diff})"
        );
    }
}

#[test]
fn staged_camera_matches_full_frame_and_supports_bands_2d_tiles_and_cancellation() {
    use super::plan::{FullFramePlan, StagedCameraPlan};
    use crate::engine::diffusion;

    let [w, h] = [192_u32, 144];
    let pixel_um = 48.0;
    let grid = Grid {
        info: GridInfo {
            origin: SpatialOrigin {
                x: 5,
                y: 9,
                coord_step: 1,
            },
            view_tag: 7,
            ..grid_info([w, h], pixel_um)
        },
        pixel: |x, y| {
            let spike = if (x == 64 && y == 48) || (x == 132 && y == 96) {
                8.0
            } else {
                0.0
            };
            [
                0.08 + 0.003 * f64::from(x) + spike,
                0.06 + 0.004 * f64::from(y) + spike * 0.7,
                0.05 + 0.002 * f64::from((x ^ y) & 63) + spike * 0.4,
            ]
        },
    };
    let engine = Engine::new_with_seed(
        Settings {
            spatial: SpatialSettings {
                camera_diffusion: DiffusionFilterSettings {
                    enabled: true,
                    family: DiffusionFilterFamily::CineBloom,
                    strength: 0.8,
                    spatial_scale: 0.6,
                    halo_warmth: 0.25,
                },
                halation_enabled: true,
                halation_amount: 3.0,
                scatter_enabled: true,
                dir_diffusion_enabled: true,
                grain_enabled: true,
                grain_sublayers: true,
                print_glare_enabled: true,
                print_glare_percent: 0.1,
                ..SpatialSettings::default()
            },
            scanner: ScannerSettings {
                unsharp_enabled: true,
                unsharp_sigma: 1.3,
                unsharp_amount: 0.7,
                ..ScannerSettings::default()
            },
            ..Settings::default()
        },
        0x57a6_ed01,
    )
    .unwrap();
    let pipeline = SpatialRender::bind(&engine, grid).unwrap();
    let spatial = SpatialTilePlan::new(pipeline.input.sampling(1), pixel_um, &engine);
    let cancelled = AtomicBool::new(false);
    let dir = tempfile::tempdir().unwrap();

    let full_diffusion = engine
        .full_frame_diffusion_export_plans([w, h], pixel_um, u64::MAX)
        .unwrap();
    let full_updates = Mutex::new(Vec::new());
    let expected = pipeline
        .execute_frame(
            linear_target(),
            ExportPlan::FullFrame(
                spatial,
                Box::new(FullFramePlan::new(spatial, &engine, full_diffusion)),
            ),
            dir.path(),
            &cancelled,
            &|p| full_updates.lock().unwrap().push(p),
        )
        .unwrap();
    assert_reports(&full_updates.into_inner().unwrap(), h, true);

    let direct_camera = DiffusionPlan::for_in_place(
        engine.active_camera_diffusion(),
        pixel_um,
        [w, h],
        [w, h],
        diffusion::BoundaryReflect::ALL,
        DiffusionBudget::full_frame(PrecisionPolicy::ExactF64),
    );
    assert!(!direct_camera.uses_ols());
    let ols_camera = DiffusionPlan::for_in_place(
        engine.active_camera_diffusion(),
        pixel_um,
        [w, h],
        [w, h],
        diffusion::BoundaryReflect::ALL,
        DiffusionBudget {
            scratch_bytes: 1,
            precision: PrecisionPolicy::ExactF64,
        },
    );
    assert!(ols_camera.uses_ols());

    // Verify both full-width horizontal bands and 2D tiles, with both DirectFft and in-place OLS.
    for (camera, tile_dims) in [
        (direct_camera, [w, 64]),
        (direct_camera, [96, 64]),
        (ols_camera, [96, 64]),
    ] {
        let updates = Mutex::new(Vec::new());
        let staged = StagedCameraPlan::for_test(spatial, camera, tile_dims);
        let actual = pipeline
            .execute_frame(
                linear_target(),
                ExportPlan::StagedCamera(spatial, Box::new(staged)),
                dir.path(),
                &cancelled,
                &|p| updates.lock().unwrap().push(p),
            )
            .unwrap();
        assert_eq!(actual.dimensions(), (w, h));
        assert_linear_agrees(actual.as_raw(), expected.as_raw());
        assert_reports(&updates.into_inner().unwrap(), h, true);
    }

    // Verify clean cancellation mid-stage during StagedCamera execution.
    let cancel_mid = AtomicBool::new(false);
    let cancel_updates = Mutex::new(Vec::new());
    let staged = StagedCameraPlan::for_test(spatial, direct_camera, [96, 64]);
    let aborted = pipeline.execute_frame(
        linear_target(),
        ExportPlan::StagedCamera(spatial, Box::new(staged)),
        dir.path(),
        &cancel_mid,
        &|p| {
            cancel_updates.lock().unwrap().push(p);
            if p.per_mille >= 200 {
                cancel_mid.store(true, Ordering::Relaxed);
            }
        },
    );
    assert!(matches!(aborted, Err(RenderError::Cancelled)));
    assert_reports(&cancel_updates.into_inner().unwrap(), h, false);
}

// Bump the fixture version if inputs, layout or case semantics change. Build
// identities intentionally differ between the producer and consumer.
fn bench_header(case: &str, precision: &str, len: usize) -> String {
    format!("spektrafilm-bench-v1 {case} {precision} {len} f64le\n")
}

fn compare_bench<T: Copy + Into<f64>>(
    mut reader: impl std::io::Read,
    header: &str,
    values: &[T],
    against_f64: bool,
) -> String {
    let mut actual = vec![0; header.len()];
    reader.read_exact(&mut actual).unwrap();
    assert_eq!(
        actual,
        header.as_bytes(),
        "wrong reference, expected {header}"
    );
    let mut max_abs = 0.0_f64;
    let mut max_rel = 0.0_f64;
    for (i, &value) in values.iter().enumerate() {
        let mut bytes = [0; 8];
        reader.read_exact(&mut bytes).unwrap();
        let expected = f64::from_le_bytes(bytes);
        let got = value.into();
        assert!(
            expected.is_finite() && got.is_finite(),
            "non-finite sample {i}"
        );
        let abs = (got - expected).abs();
        if against_f64 {
            assert!(abs < 1e-5, "sample {i}: f32 vs f64 abs={abs:e}");
        } else {
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "sample {i}: {got} vs {expected}"
            );
        }
        max_abs = max_abs.max(abs);
        max_rel = max_rel.max(abs / expected.abs().max(1e-12));
    }
    assert_eq!(reader.read(&mut [0]).unwrap(), 0, "trailing reference data");
    let check = if against_f64 { "f32_vs_f64" } else { "bitwise" };
    format!(" check={check} max_abs={max_abs:.3e} max_rel={max_rel:.3e}")
}

fn bench_validate<T: Copy + Into<f64>>(
    case: &str,
    precision: &str,
    values: &[T],
    expected_len: usize,
) -> String {
    use std::io::{BufReader, BufWriter, Write};
    assert!(expected_len > 0);
    assert_eq!(values.len(), expected_len, "wrong output length for {case}");
    assert!(
        values.iter().all(|&v| v.into().is_finite()),
        "non-finite output for {case}"
    );
    let reference = std::env::var_os("OLS_REF_PATH");
    let dump = std::env::var_os("OLS_DUMP_PATH");
    assert!(
        reference.is_none() || dump.is_none(),
        "choose dump or compare"
    );
    let against_f64 = std::env::var_os("OLS_COMPARE_F64").is_some();
    if against_f64 {
        assert_eq!(precision, "f32");
        assert!(reference.is_some());
    }
    let header = bench_header(
        case,
        if against_f64 { "f64" } else { precision },
        expected_len,
    );
    if let Some(path) = reference {
        let reader = BufReader::new(std::fs::File::open(path).unwrap());
        return compare_bench(reader, &header, values, against_f64);
    }
    if let Some(path) = dump {
        let mut writer = BufWriter::new(std::fs::File::create(path).unwrap());
        writer.write_all(header.as_bytes()).unwrap();
        for &v in values {
            writer.write_all(&v.into().to_le_bytes()).unwrap();
        }
        writer.flush().unwrap();
        return " check=dump".into();
    }
    String::new()
}

#[test]
fn benchmark_reference_rejects_invalid_samples_and_metadata() {
    let header = bench_header("window", "f64", 1);
    let reference = |v: f64| [header.as_bytes(), &v.to_le_bytes()].concat();
    let data = reference(0.0);
    let check = |bytes: &[u8], got: f64, cross| compare_bench(bytes, &header, &[got], cross);
    assert!(check(&data, 0.0, false).contains("bitwise"));
    assert!(check(&data, 9e-6, true).contains("f32_vs_f64"));
    let rejects = |bytes: &[u8], got, cross| {
        assert!(std::panic::catch_unwind(|| check(bytes, got, cross)).is_err())
    };
    rejects(&data, -0.0, false);
    rejects(&data, 1e-5, true);
    rejects(&data, f64::NAN, true);
    rejects(&reference(f64::INFINITY), 0.0, true);
    rejects(&data[..data.len() - 1], 0.0, false);
    rejects(&[&data[..], &[0]].concat(), 0.0, false);
    for field in ["v1", "window", "f64", " 1 "] {
        let mut bad = data.clone();
        bad[header.find(field).unwrap()] ^= 1;
        rejects(&bad, 0.0, false);
    }
}

#[test]
#[ignore = "run separately in release with RENDER_CASE=overview|detail|export"]
fn render_schedule_benchmark() {
    use super::plan::StagedCameraPlan;
    use crate::engine::diffusion;
    use std::hash::{DefaultHasher, Hash, Hasher};
    let case = std::env::var("RENDER_CASE").unwrap();
    let dims = [2048, 768];
    let pixel_um = 40.0;
    let grid = Grid {
        info: grid_info(dims, pixel_um),
        pixel: |x: u32, y: u32| {
            [
                0.08 + f64::from(x % 97) / 100.,
                0.12 + f64::from(y % 61) / 100.,
                if x == 512 && y == 256 { 9.0 } else { 0.2 },
            ]
        },
    };
    let engine = Engine::new_with_seed(
        Settings {
            spatial: SpatialSettings {
                camera_diffusion: DiffusionFilterSettings {
                    enabled: true,
                    family: DiffusionFilterFamily::Glimmerglass,
                    strength: 0.75,
                    spatial_scale: 0.5,
                    halo_warmth: 0.0,
                },
                ..SpatialSettings::default()
            },
            ..Settings::default()
        },
        17,
    )
    .unwrap();
    let pipeline = SpatialRender::bind(&engine, grid).unwrap();
    let preview = Preview::bind(Some(&engine), grid).unwrap();
    let cancel = AtomicBool::new(false);
    let dir = tempfile::tempdir().unwrap();
    let mut hash = DefaultHasher::new();
    let validation;
    diffusion::reset_ols_counters();
    let start = std::time::Instant::now();
    let elapsed;
    match case.as_str() {
        "overview" | "detail" => {
            let cache = PreviewCache::default();
            let image = if case == "overview" {
                preview.overview(768, Some(&cache), &cancel)
            } else {
                preview.region(
                    PreviewRegion {
                        x: 250,
                        y: 100,
                        width: 640,
                        height: 480,
                        stride: 1,
                    },
                    Some(&cache),
                    &cancel,
                )
            }
            .unwrap();
            elapsed = start.elapsed();
            let pixels = if case == "overview" {
                768 * 288
            } else {
                640 * 480
            };
            validation = bench_validate(&case, "rgba8", image.as_raw(), pixels * 4);
            image.as_raw().hash(&mut hash);
        }
        "export" => {
            let spatial = SpatialTilePlan::new(pipeline.input.sampling(1), pixel_um, &engine);
            let camera = DiffusionPlan::for_in_place(
                engine.active_camera_diffusion(),
                pixel_um,
                dims,
                dims,
                diffusion::BoundaryReflect::ALL,
                DiffusionBudget {
                    scratch_bytes: 1,
                    precision: PrecisionPolicy::ExactF64,
                },
            );
            assert!(camera.uses_ols());
            let plan = StagedCameraPlan::for_test(spatial, camera, [512, 384]);
            let image = pipeline
                .execute_frame(
                    linear_target(),
                    ExportPlan::StagedCamera(spatial, Box::new(plan)),
                    dir.path(),
                    &cancel,
                    &|_| {},
                )
                .unwrap();
            elapsed = start.elapsed();
            validation = bench_validate(&case, "f64", image.as_raw(), 2048 * 768 * 3);
            for value in image.as_raw() {
                value.to_bits().hash(&mut hash);
            }
        }
        _ => panic!("unknown case"),
    }
    eprintln!(
        "{case} us={} psf_fft={} hash={:x}{validation}",
        elapsed.as_micros(),
        diffusion::ols_counters().psf_ffts,
        hash.finish()
    );
}

#[test]
#[ignore = "run separately in release with OLS_BENCH_CASE=..."]
fn ols_multipartition_benchmark() {
    use super::plan::StagedCameraPlan;
    use crate::engine::diffusion;
    use std::hash::{DefaultHasher, Hash, Hasher};

    let case = std::env::var("OLS_BENCH_CASE").unwrap();
    let f64_reference = std::env::var_os("OLS_F64_REFERENCE").is_some();
    if f64_reference {
        assert!(case.starts_with("win_f32_") && std::env::var_os("OLS_DUMP_PATH").is_some());
    }
    let precision = if case.starts_with("win_f32_") && !f64_reference {
        "f32"
    } else {
        "f64"
    };
    let cancel = AtomicBool::new(false);

    struct SynthSource {
        width: u32,
        pixels: Vec<[f64; 3]>,
    }

    impl diffusion::DiffusionSource for SynthSource {
        fn fill_rect(
            &self,
            [x, y, w, h]: [u32; 4],
            dst: &mut [[f64; 3]],
            _: &AtomicBool,
        ) -> Result<(), diffusion::DiffusionError> {
            let stride = w as usize;
            for (row, sy) in dst.chunks_exact_mut(stride).zip(y..y + h) {
                let start = (sy * self.width + x) as usize;
                row.copy_from_slice(&self.pixels[start..][..stride]);
            }
            Ok(())
        }
    }

    let synth_pixel = |x: u32, y: u32| -> [f64; 3] {
        [
            0.08 + f64::from(x % 97) / 100.0,
            0.12 + f64::from(y % 61) / 100.0,
            if x == 512 && y == 256 { 9.0 } else { 0.2 },
        ]
    };
    let make_pixels = |[w, h]: [u32; 2]| -> Vec<[f64; 3]> {
        (0..h)
            .flat_map(|y| (0..w).map(move |x| synth_pixel(x, y)))
            .collect()
    };
    let make_settings = |warmth: f64| DiffusionFilterSettings {
        enabled: true,
        family: DiffusionFilterFamily::Glimmerglass,
        strength: 0.75,
        spatial_scale: 1.0,
        halo_warmth: warmth,
    };

    let mut hash = DefaultHasher::new();
    let flat_out: Vec<f64>;
    let selection: &str;
    let pixels_count: usize;
    let scratch_est: u64;
    let elapsed;

    diffusion::reset_ols_counters();

    match case.as_str() {
        "ip_f64_2x2_shared"
        | "ip_f64_2x2_tinted"
        | "ip_f64_2x2_nat_shared"
        | "ip_f64_3x3_shared"
        | "ip_f64_4x4_shared"
        | "ip_f64_4x4_tinted"
        | "ip_f64_4x4_nat_tinted" => {
            let (dims, pixel_um, warmth, expect_natural) = match case.as_str() {
                "ip_f64_2x2_shared" => ([3072, 2048], 10.4, 0.0, false),
                "ip_f64_2x2_tinted" => ([3072, 2048], 10.4, 0.6, false),
                "ip_f64_2x2_nat_shared" => ([3584, 2560], 10.4, 0.0, true),
                "ip_f64_3x3_shared" => ([2048, 1536], 8.0, 0.0, false),
                "ip_f64_4x4_shared" => ([2048, 2048], 5.78, 0.0, true),
                "ip_f64_4x4_tinted" => ([2048, 2048], 5.78, 0.6, false),
                "ip_f64_4x4_nat_tinted" => ([2560, 2560], 5.4, 0.6, true),
                _ => unreachable!(),
            };
            let settings = make_settings(warmth);
            let natural = DiffusionPlan::for_in_place(
                settings,
                pixel_um,
                dims,
                dims,
                diffusion::BoundaryReflect::ALL,
                DiffusionBudget::EXPORT_TILE,
            );
            let (plan, sel) = if natural.uses_ols() {
                (natural, "natural")
            } else {
                assert!(!expect_natural, "expected natural OLS for {case}");
                (
                    DiffusionPlan::for_in_place(
                        settings,
                        pixel_um,
                        dims,
                        dims,
                        diffusion::BoundaryReflect::ALL,
                        DiffusionBudget {
                            scratch_bytes: 1,
                            precision: PrecisionPolicy::ExactF64,
                        },
                    ),
                    "forced",
                )
            };
            assert!(plan.uses_ols());
            selection = sel;
            scratch_est = plan.in_place_scratch_bytes();
            pixels_count = dims[0] as usize * dims[1] as usize;
            let mut buf = make_pixels(dims);
            let start = std::time::Instant::now();
            plan.execute_in_place(&mut buf, &cancel, &mut |_| {})
                .unwrap();
            elapsed = start.elapsed();
            flat_out = buf.into_iter().flatten().collect();
        }
        "win_f64_4x4_shared" | "win_f64_4x4_tinted" => {
            let (dims, out_rect, pixel_um, warmth) = if case.ends_with("shared") {
                ([2560, 2048], [0, 0, 2048, 1536], 5.1, 0.0)
            } else {
                ([2560, 2560], [0, 0, 2560, 2048], 5.1, 0.6)
            };
            let settings = make_settings(warmth);
            let support =
                diffusion::DiffusionSupport::new(settings, pixel_um, dims, DiffusionMode::Exact);
            let natural = WindowDiffusionPlan::exact(
                diffusion::DiffusionSpec {
                    settings,
                    pixel_um,
                    full_dims: dims,
                    out_rect,
                    mode: DiffusionMode::Exact,
                    budget: DiffusionBudget::EXPORT_TILE,
                },
                support,
            );
            assert!(natural.uses_ols(), "expected natural OLS for {case}");
            selection = "natural";
            scratch_est = natural.windowed_scratch_bytes(0, false);
            pixels_count = out_rect[2] as usize * out_rect[3] as usize;
            let source = SynthSource {
                width: dims[0],
                pixels: make_pixels(dims),
            };
            let start = std::time::Instant::now();
            let out = natural
                .execute_windowed(&source, None, None, &cancel, &mut |_| {})
                .unwrap();
            elapsed = start.elapsed();
            flat_out = out.into_iter().flatten().collect();
        }
        "win_f32_2x2_shared" | "win_f32_3x3_shared" | "win_f32_3x3_tinted"
        | "win_f32_4x4_shared" => {
            let (dims, pixel_um, warmth) = match case.as_str() {
                "win_f32_2x2_shared" => ([3072, 2048], 10.4, 0.0),
                "win_f32_3x3_shared" => ([2048, 1536], 8.0, 0.0),
                "win_f32_3x3_tinted" => ([2048, 1536], 8.0, 0.6),
                "win_f32_4x4_shared" => ([2048, 2048], 5.78, 0.0),
                _ => unreachable!(),
            };
            let out_rect = [0, 0, dims[0], dims[1]];
            let settings = make_settings(warmth);
            let support =
                diffusion::DiffusionSupport::new(settings, pixel_um, dims, DiffusionMode::Exact);
            let plan = WindowDiffusionPlan::exact(
                diffusion::DiffusionSpec {
                    settings,
                    pixel_um,
                    full_dims: dims,
                    out_rect,
                    mode: DiffusionMode::Exact,
                    budget: DiffusionBudget {
                        scratch_bytes: 1,
                        precision: if f64_reference {
                            PrecisionPolicy::ExactF64
                        } else {
                            PrecisionPolicy::PreviewF32
                        },
                    },
                },
                support,
            );
            assert!(plan.uses_ols());
            selection = "forced";
            scratch_est = plan.windowed_scratch_bytes(0, false);
            pixels_count = dims[0] as usize * dims[1] as usize;
            let source = SynthSource {
                width: dims[0],
                pixels: make_pixels(dims),
            };
            let start = std::time::Instant::now();
            let out = plan
                .execute_windowed(&source, None, None, &cancel, &mut |_| {})
                .unwrap();
            elapsed = start.elapsed();
            flat_out = out.into_iter().flatten().collect();
        }
        "export_staged_2x2_shared" | "export_staged_4x4_tinted" => {
            let (dims, pixel_um, warmth) = if case == "export_staged_2x2_shared" {
                ([3584, 2560], 10.4, 0.0)
            } else {
                ([2560, 2560], 5.4, 0.6)
            };
            let grid = Grid {
                info: grid_info(dims, pixel_um),
                pixel: synth_pixel,
            };
            let engine = Engine::new_with_seed(
                Settings {
                    spatial: SpatialSettings {
                        camera_diffusion: make_settings(warmth),
                        ..SpatialSettings::default()
                    },
                    ..Settings::default()
                },
                17,
            )
            .unwrap();
            let pipeline = SpatialRender::bind(&engine, grid).unwrap();
            let dir = tempfile::tempdir().unwrap();
            let spatial = SpatialTilePlan::new(pipeline.input.sampling(1), pixel_um, &engine);
            let camera = DiffusionPlan::for_in_place(
                engine.active_camera_diffusion(),
                pixel_um,
                dims,
                dims,
                diffusion::BoundaryReflect::ALL,
                DiffusionBudget::EXPORT_TILE,
            );
            assert!(
                camera.uses_ols(),
                "expected natural OLS under EXPORT_TILE for {case}"
            );
            selection = "natural_tile_budget";
            scratch_est = camera.in_place_scratch_bytes();
            pixels_count = dims[0] as usize * dims[1] as usize;
            let plan = StagedCameraPlan::for_test(spatial, camera, [dims[0], 512]);
            let start = std::time::Instant::now();
            let image = pipeline
                .execute_frame(
                    linear_target(),
                    ExportPlan::StagedCamera(spatial, Box::new(plan)),
                    dir.path(),
                    &cancel,
                    &|_| {},
                )
                .unwrap();
            elapsed = start.elapsed();
            flat_out = image.as_raw().iter().map(|&v| f64::from(v)).collect();
        }
        _ => panic!("unknown OLS_BENCH_CASE: {case}"),
    }

    for &v in &flat_out {
        v.to_bits().hash(&mut hash);
    }

    let c = diffusion::ols_counters();
    assert!(c.inv_ffts > 0, "missing OLS counters for {case}");
    assert_eq!(
        c.f32_inv_ffts,
        if precision == "f32" { c.inv_ffts } else { 0 },
        "unexpected precision or fallback in {case}"
    );
    let err_str = bench_validate(&case, precision, &flat_out, pixels_count * 3);
    let mp_s = pixels_count as f64 / elapsed.as_secs_f64() / 1e6;
    eprintln!(
        "{case} sel={selection} precision={precision} us={} mp_s={mp_s:.3} in_fft={} psf_fft={} inv_fft={} est_mib={:.2} hash={:x}{err_str}",
        elapsed.as_micros(),
        c.input_ffts,
        c.psf_ffts,
        c.inv_ffts,
        scratch_est as f64 / (1024.0 * 1024.0),
        hash.finish()
    );
}

#[test]
fn staged_camera_covers_zero_pad_variants_cross_512_ols_and_band_cancellation() {
    use super::plan::{FullFramePlan, StagedCameraPlan};
    use crate::engine::diffusion;

    let cancelled = AtomicBool::new(false);
    let dir = tempfile::tempdir().unwrap();

    // 1. Zero post-camera padding variants: camera-only, camera + USM, camera + glare,
    //    with non-divisible tile dimensions and non-zero spatial origin.
    let [zw, zh] = [137_u32, 97];
    let z_pixel_um = 45.0;
    let z_grid = Grid {
        info: GridInfo {
            origin: SpatialOrigin {
                x: 11,
                y: 13,
                coord_step: 1,
            },
            view_tag: 90,
            ..grid_info([zw, zh], z_pixel_um)
        },
        pixel: |x, y| {
            let spike = if x == 70 && y == 41 { 7.5 } else { 0.0 };
            [
                0.07 + 0.004 * f64::from(x) + spike,
                0.05 + 0.005 * f64::from(y) + spike * 0.6,
                0.04 + 0.003 * f64::from((x + 2 * y) & 31) + spike * 0.3,
            ]
        },
    };
    for (unsharp, glare) in [(false, false), (true, false), (false, true)] {
        let engine = Engine::new_with_seed(
            Settings {
                spatial: SpatialSettings {
                    camera_diffusion: DiffusionFilterSettings {
                        enabled: true,
                        family: DiffusionFilterFamily::Glimmerglass,
                        strength: 0.75,
                        spatial_scale: 0.5,
                        halo_warmth: 0.0,
                    },
                    print_glare_enabled: glare,
                    print_glare_percent: 0.15,
                    ..SpatialSettings::default()
                },
                scanner: ScannerSettings {
                    unsharp_enabled: unsharp,
                    unsharp_sigma: 1.5,
                    unsharp_amount: 0.7,
                    ..ScannerSettings::default()
                },
                ..Settings::default()
            },
            0x57a6_ed02,
        )
        .unwrap();
        let pipeline = SpatialRender::bind(&engine, z_grid).unwrap();
        let spatial = SpatialTilePlan::new(pipeline.input.sampling(1), z_pixel_um, &engine);
        let full_diffusion = engine
            .full_frame_diffusion_export_plans([zw, zh], z_pixel_um, u64::MAX)
            .unwrap();
        let expected = pipeline
            .execute_frame(
                linear_target(),
                ExportPlan::FullFrame(
                    spatial,
                    Box::new(FullFramePlan::new(spatial, &engine, full_diffusion)),
                ),
                dir.path(),
                &cancelled,
                &|_| {},
            )
            .unwrap();
        let direct_camera = DiffusionPlan::for_in_place(
            engine.active_camera_diffusion(),
            z_pixel_um,
            [zw, zh],
            [zw, zh],
            diffusion::BoundaryReflect::ALL,
            DiffusionBudget::full_frame(PrecisionPolicy::ExactF64),
        );
        let updates = Mutex::new(Vec::new());
        let staged = StagedCameraPlan::for_test(spatial, direct_camera, [67, 43]);
        assert!(staged.tiles.iter().all(|t| t.padded == t.scan_rect));
        let actual = pipeline
            .execute_frame(
                linear_target(),
                ExportPlan::StagedCamera(spatial, Box::new(staged)),
                dir.path(),
                &cancelled,
                &|p| updates.lock().unwrap().push(p),
            )
            .unwrap();
        assert_linear_agrees(actual.as_raw(), expected.as_raw());
        assert_reports(&updates.into_inner().unwrap(), zh, true);
    }

    // 2. Cross-512px OLS block boundary with non-divisible tiles, non-zero origin,
    //    and cancellation during the final post-camera band.
    let [w, h] = [577_u32, 145];
    let pixel_um = 36_000.0 / f64::from(w);
    let grid = Grid {
        info: GridInfo {
            origin: SpatialOrigin {
                x: 17,
                y: 23,
                coord_step: 1,
            },
            view_tag: 270,
            ..grid_info([w, h], pixel_um)
        },
        pixel: |x: u32, y: u32| {
            let near_seam = x.abs_diff(512) < 4 && y == 72;
            let spike = if near_seam || (x == 288 && y == 36) {
                6.0
            } else {
                0.0
            };
            [
                0.06 + 0.001 * f64::from(x) + spike,
                0.05 + 0.002 * f64::from(y) + spike * 0.8,
                0.04 + 0.0015 * f64::from((x ^ y) & 63) + spike * 0.5,
            ]
        },
    };
    let engine = Engine::new_with_seed(
        Settings {
            spatial: SpatialSettings {
                camera_diffusion: DiffusionFilterSettings {
                    enabled: true,
                    family: DiffusionFilterFamily::BlackProMist,
                    strength: 0.75,
                    spatial_scale: 0.5,
                    halo_warmth: 0.3,
                },
                dir_diffusion_enabled: true,
                grain_enabled: true,
                grain_sublayers: true,
                ..SpatialSettings::default()
            },
            scanner: ScannerSettings {
                unsharp_enabled: true,
                unsharp_sigma: 1.2,
                unsharp_amount: 0.6,
                ..ScannerSettings::default()
            },
            ..Settings::default()
        },
        0x57a6_ed03,
    )
    .unwrap();
    let pipeline = SpatialRender::bind(&engine, grid).unwrap();
    let spatial = SpatialTilePlan::new(pipeline.input.sampling(1), pixel_um, &engine);
    let full_diffusion = engine
        .full_frame_diffusion_export_plans([w, h], pixel_um, u64::MAX)
        .unwrap();
    let expected = pipeline
        .execute_frame(
            linear_target(),
            ExportPlan::FullFrame(
                spatial,
                Box::new(FullFramePlan::new(spatial, &engine, full_diffusion)),
            ),
            dir.path(),
            &cancelled,
            &|_| {},
        )
        .unwrap();

    let ols_camera = DiffusionPlan::for_in_place(
        engine.active_camera_diffusion(),
        pixel_um,
        [w, h],
        [w, h],
        diffusion::BoundaryReflect::ALL,
        DiffusionBudget {
            scratch_bytes: 1,
            precision: PrecisionPolicy::ExactF64,
        },
    );
    assert!(ols_camera.uses_ols());

    let updates = Mutex::new(Vec::new());
    let staged = StagedCameraPlan::for_test(spatial, ols_camera, [289, 73]);
    let actual = pipeline
        .execute_frame(
            linear_target(),
            ExportPlan::StagedCamera(spatial, Box::new(staged)),
            dir.path(),
            &cancelled,
            &|p| updates.lock().unwrap().push(p),
        )
        .unwrap();
    assert_reports(&updates.into_inner().unwrap(), h, true);

    // Cross-512px in-place OLS must match full-frame DirectFft under identical post-camera tiling
    // within exact f64 tolerance (< 1e-8), while interior DIR tile truncation matches spatial::filter_padding_weighted.
    let direct_camera = DiffusionPlan::for_in_place(
        engine.active_camera_diffusion(),
        pixel_um,
        [w, h],
        [w, h],
        diffusion::BoundaryReflect::ALL,
        DiffusionBudget::full_frame(PrecisionPolicy::ExactF64),
    );
    let staged_direct = pipeline
        .execute_frame(
            linear_target(),
            ExportPlan::StagedCamera(
                spatial,
                Box::new(StagedCameraPlan::for_test(
                    spatial,
                    direct_camera,
                    [289, 73],
                )),
            ),
            dir.path(),
            &cancelled,
            &|_| {},
        )
        .unwrap();
    assert_linear_agrees(actual.as_raw(), staged_direct.as_raw());
    let dir_max_err = actual
        .as_raw()
        .iter()
        .zip(expected.as_raw())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        dir_max_err < 1e-4,
        "interior DIR tile boundary error {dir_max_err:e} exceeds budget"
    );

    // Without recursive DIR boundary truncation, cross-512px OLS + grain + USM agrees with FullFrame < 1e-8.
    let no_dir_engine = Engine::new_with_seed(
        Settings {
            spatial: SpatialSettings {
                dir_diffusion_enabled: false,
                ..engine.spatial
            },
            scanner: engine.scanner,
            ..Settings::default()
        },
        0x57a6_ed03,
    )
    .unwrap();
    let no_dir_pipeline = SpatialRender::bind(&no_dir_engine, grid).unwrap();
    let no_dir_spatial =
        SpatialTilePlan::new(no_dir_pipeline.input.sampling(1), pixel_um, &no_dir_engine);
    let no_dir_full = no_dir_pipeline
        .execute_frame(
            linear_target(),
            ExportPlan::FullFrame(
                no_dir_spatial,
                Box::new(FullFramePlan::new(
                    no_dir_spatial,
                    &no_dir_engine,
                    no_dir_engine
                        .full_frame_diffusion_export_plans([w, h], pixel_um, u64::MAX)
                        .unwrap(),
                )),
            ),
            dir.path(),
            &cancelled,
            &|_| {},
        )
        .unwrap();
    let no_dir_staged = no_dir_pipeline
        .execute_frame(
            linear_target(),
            ExportPlan::StagedCamera(
                no_dir_spatial,
                Box::new(StagedCameraPlan::for_test(
                    no_dir_spatial,
                    ols_camera,
                    [289, 73],
                )),
            ),
            dir.path(),
            &cancelled,
            &|_| {},
        )
        .unwrap();
    assert_linear_agrees(no_dir_staged.as_raw(), no_dir_full.as_raw());

    // Cancel after the first band completes (inside the final post-camera band).
    let cancel_last_band = AtomicBool::new(false);
    let cancel_updates = Mutex::new(Vec::new());
    let staged_cancel = StagedCameraPlan::for_test(spatial, direct_camera, [w, 73]);
    let aborted = pipeline.execute_frame(
        linear_target(),
        ExportPlan::StagedCamera(spatial, Box::new(staged_cancel)),
        dir.path(),
        &cancel_last_band,
        &|p| {
            cancel_updates.lock().unwrap().push(p);
            if p.rows_completed >= 73 {
                cancel_last_band.store(true, Ordering::Relaxed);
            }
        },
    );
    assert!(matches!(aborted, Err(RenderError::Cancelled)));
    assert_reports(&cancel_updates.into_inner().unwrap(), h, false);
}

#[path = "auto_bench.rs"]
mod auto_bench;
