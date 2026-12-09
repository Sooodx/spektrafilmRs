use super::plan::{ExportPlan, FullFramePlan, ScanSource, TiledPlan};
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
fn export_resources_select_full_frame_or_scratch_and_cancel_without_completion() {
    // Above the direct FFT limit, but small enough to fit the full-frame budget.
    let dims = [2400, 1600];
    let samples = AtomicUsize::new(0);
    let grid = Grid {
        info: grid_info(dims, 6.0),
        pixel: |x, y| {
            samples.fetch_add(1, Ordering::Relaxed);
            [if (x + y) % 77 == 0 { 4.0 } else { 0.12 }; 3]
        },
    };
    let engine = Engine::new(Settings {
        spatial: SpatialSettings {
            camera_diffusion: filter(),
            enlarger_diffusion: filter(),
            ..SpatialSettings::default()
        },
        ..Settings::default()
    })
    .unwrap();
    let export = Export::bind(&engine, grid).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("missing");
    let run = |available, scratch_dir, cancel_on_work| {
        let cancelled = AtomicBool::new(false);
        let updates = Mutex::new(Vec::new());
        let result = export.render(
            ExportTarget::rgb8(OutputColorSpace::Srgb),
            ExportResources {
                available_memory_bytes: available,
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

fn reference_frame<G: PixelGrid>(
    grid: G,
    engine: &Engine,
    stride: u32,
    output: Option<&OutputTransform>,
) -> Vec<Channels> {
    let input = Input::bind(grid).unwrap();
    let sampling = input.sampling(stride);
    let (w, h) = sampling.dimensions();
    let rect = CropRect::full(w, h);
    let pixel_um = input.info.pixel_um * f64::from(stride);
    let cancelled = AtomicBool::new(false);
    let pixels = input.sample_grid(sampling, rect, &cancelled).unwrap();
    let densities = engine.develop_negative_buffer_at(
        &pixels,
        w as usize,
        h as usize,
        pixel_um,
        sampling.origin(),
    );
    let print = engine.has_active_enlarger_diffusion().then(|| {
        engine
            .expose_and_diffuse_print_cancellable(
                &densities,
                [0, 0, w, h],
                [0, 0, w, h],
                [w, h],
                pixel_um,
                &cancelled,
            )
            .unwrap()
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

#[test]
fn rotated_hdr_fft_ols_and_disk_agree_with_reference() {
    let grid = rotated_hdr_input();
    let dims @ [w, h] = grid.info.dims;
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
    let export = Export::bind(&engine, grid).unwrap();
    let via_session = export
        .render(
            linear_target(),
            ExportResources {
                available_memory_bytes: 0,
                scratch_dir: dir.path(),
            },
            &cancelled,
            &|_| {},
        )
        .unwrap();
    assert!(
        via_session
            .as_raw()
            .iter()
            .zip(expected.as_flattened())
            .all(|(a, b)| (a - b).abs() < 1e-8)
    );
    let spatial = SpatialTilePlan::new(
        Input::bind(grid).unwrap().sampling(1),
        grid.info.pixel_um,
        &engine,
    );
    let full = FullFramePlan::new(
        spatial,
        &engine,
        engine
            .full_frame_diffusion_export_steps(dims, spatial.pixel_um, 256 << 20)
            .unwrap(),
    );
    let mut coupled =
        TiledPlan::new(spatial, &engine, [OLS_TILE_SIDE, h], false, &cancelled).unwrap();
    // At only 36 rows the fixture naturally fits direct FFT. Choose the real OLS
    // window plan for this private test, without exposing a strategy switch to callers.
    for job in &mut coupled.jobs {
        let mut window = DiffusionPlan::for_window(DiffusionSpec {
            settings: engine.active_enlarger_diffusion(),
            pixel_um: spatial.pixel_um,
            full_dims: dims,
            out_rect: plan::rect_args(job.scan_rect),
            mode: DiffusionMode::Exact,
            budget: DiffusionBudget::EXPORT_TILE,
        });
        window.use_ols_for_test();
        job.source = ScanSource::Windowed(window);
    }
    let disk = TiledPlan::new(
        spatial,
        &engine,
        [2 * SAMPLE_BLOCK_SIDE, h],
        true,
        &cancelled,
    )
    .unwrap();
    assert_eq!(coupled.jobs[1].finish.interior.x, 1536);
    assert_eq!(disk.jobs[1].finish.interior.x, 1024);
    for plan in [
        ExportPlan::FullFrame(spatial, full),
        ExportPlan::Tiled(spatial, coupled),
        ExportPlan::Tiled(spatial, disk),
    ] {
        let updates = Mutex::new(Vec::new());
        let actual = export
            .execute(linear_target(), plan, dir.path(), &cancelled, &|p| {
                updates.lock().unwrap().push(p)
            })
            .unwrap();
        assert_eq!(actual.dimensions(), (w, h));
        let max_err = actual
            .as_raw()
            .iter()
            .zip(expected.as_flattened())
            .map(|(a, b)| {
                assert!(a.is_finite() && b.is_finite());
                (a - b).abs()
            })
            .fold(0.0, f64::max);
        assert!(max_err < 1e-8, "max error {max_err:e}");
        assert_reports(&updates.into_inner().unwrap(), h, true);
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
    }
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
fn high_megapixel_spatial_tile_scratch_stays_within_export_budget() {
    use super::plan::{
        FULL_FRAME_SCRATCH_BUDGET_BYTES, TILE_SCRATCH_BUDGET_BYTES, full_frame_scratch_budget,
    };
    let cancelled = AtomicBool::new(false);

    const BUDGET: u64 = TILE_SCRATCH_BUDGET_BYTES;
    let cinebloom_warm = DiffusionFilterSettings {
        enabled: true,
        family: DiffusionFilterFamily::CineBloom,
        strength: 1.0,
        spatial_scale: 1.5,
        halo_warmth: 0.5,
    };
    let cinebloom_cool = DiffusionFilterSettings {
        halo_warmth: -0.4,
        ..cinebloom_warm
    };

    let configs = [
        SpatialSettings {
            camera_diffusion: cinebloom_warm,
            ..SpatialSettings::default()
        },
        SpatialSettings {
            enlarger_diffusion: cinebloom_cool,
            ..SpatialSettings::default()
        },
        SpatialSettings {
            camera_diffusion: cinebloom_warm,
            enlarger_diffusion: cinebloom_cool,
            grain_enabled: true,
            print_glare_enabled: true,
            ..SpatialSettings::default()
        },
    ];

    for spatial in configs {
        let engine = Engine::new(Settings {
            spatial,
            scanner: ScannerSettings {
                unsharp_enabled: true,
                unsharp_sigma: 1.8,
                unsharp_amount: 0.8,
                ..ScannerSettings::default()
            },
            ..Settings::default()
        })
        .unwrap();

        // 24 MP, 60 MP, and 100 MP exports use OLS-aligned tiles within the 256 MiB scratch budget.
        for [w, h] in [[6000, 4000], [9504, 6336], [11648, 8736]] {
            let pixel_um = 36_000.0 / f64::from(w);
            assert!(!engine.fits_single_pass_spatial_export([w, h], pixel_um, BUDGET));
            let plan = SpatialTilePlan::new(
                SampleGrid {
                    native_dims: [w, h],
                    origin: SpatialOrigin::default(),
                    stride: 1,
                },
                pixel_um,
                &engine,
            );
            let separate = plan.camera_pad > 0 && plan.enlarger_pad > 0;
            let tile_dims = plan
                .optical_export_tile_dims(&engine, separate, &cancelled)
                .unwrap();
            assert!(tile_dims[0] <= OLS_TILE_SIDE);
            assert!(tile_dims[1] <= OLS_TILE_HEIGHT);
            assert!(
                tile_dims
                    .into_iter()
                    .all(|dim| dim.is_multiple_of(SAMPLE_BLOCK_SIDE))
            );
            let (prepare, render) = plan
                .export_tile_scratch(&engine, tile_dims, separate, &cancelled)
                .unwrap();
            assert_eq!(prepare > 0, separate);
            assert!(
                prepare.max(render) <= BUDGET,
                "{w}x{h}, {tile_dims:?}: prepare={prepare}, render={render}, budget={BUDGET}"
            );
            println!("{w}x{h}, {tile_dims:?}: prepare={prepare}, render={render}");
        }
    }

    // A machine's live buffers reduce its available FFT budget. Known
    // headroom permits the 24 MP direct path. Low or unknown memory keeps the
    // same image on the bounded tile path.
    let dims = [6000, 4000];
    let engine = Engine::new(Settings {
        spatial: SpatialSettings {
            camera_diffusion: cinebloom_warm,
            enlarger_diffusion: cinebloom_cool,
            ..SpatialSettings::default()
        },
        ..Settings::default()
    })
    .unwrap();
    let gib = 1024_u64.pow(3);
    let info = grid_info(dims, 6.0);
    let grid = SampleGrid {
        native_dims: dims,
        origin: info.origin,
        stride: 1,
    };
    let output_bytes = u64::from(dims[0]) * u64::from(dims[1]) * 6;
    for (available, expect_full_frame) in [(0, false), (2 * gib, false), (8 * gib, true)] {
        let budget = full_frame_scratch_budget(available, info.resident_input_bytes + output_bytes);
        assert!(budget <= FULL_FRAME_SCRATCH_BUDGET_BYTES);
        assert_eq!(
            engine
                .full_frame_diffusion_export_steps(dims, 6.0, budget)
                .is_some(),
            expect_full_frame,
        );
        match ExportPlan::new(&engine, grid, info, available, output_bytes, &cancelled).unwrap() {
            ExportPlan::FullFrame(..) => assert!(expect_full_frame),
            ExportPlan::Tiled(_, tiled) => assert!(!expect_full_frame && tiled.separate),
            ExportPlan::Pointwise(_) => panic!("active spatial effects"),
        }
    }

    // The camera prepass owns the wider halo when both optical stages use scratch.
    let all_stages = Engine::new(Settings {
        spatial: SpatialSettings {
            camera_diffusion: cinebloom_warm,
            enlarger_diffusion: cinebloom_cool,
            halation_enabled: true,
            scatter_enabled: true,
            dir_diffusion_enabled: true,
            grain_enabled: true,
            print_glare_enabled: true,
            ..SpatialSettings::default()
        },
        ..Settings::default()
    })
    .unwrap();
    let plan = SpatialTilePlan::new(
        SampleGrid {
            native_dims: [6000, 4000],
            origin: SpatialOrigin::default(),
            stride: 1,
        },
        6.0,
        &all_stages,
    );
    let preferred = [OLS_TILE_SIDE, OLS_TILE_HEIGHT];
    let (preferred_prepare, _) = plan
        .export_tile_scratch(&all_stages, preferred, true, &cancelled)
        .unwrap();
    let tile_dims = plan
        .optical_export_tile_dims(&all_stages, true, &cancelled)
        .unwrap();
    let (prepare, render) = plan
        .export_tile_scratch(&all_stages, tile_dims, true, &cancelled)
        .unwrap();
    assert!(preferred_prepare > BUDGET);
    assert!(prepare < preferred_prepare);
    assert!(render <= BUDGET);
    assert!(prepare < 900 * 1024 * 1024, "prepare={prepare}");
    println!("6000x4000, all stages, {tile_dims:?}: prepare={prepare}, render={render}");

    let wide_iir = Engine::new(Settings {
        spatial: SpatialSettings {
            camera_diffusion: DiffusionFilterSettings::default(),
            enlarger_diffusion: DiffusionFilterSettings::default(),
            ..all_stages.spatial
        },
        ..Settings::default()
    })
    .unwrap();
    let ExportPlan::Tiled(spatial, bands) =
        ExportPlan::new(&wide_iir, grid, info, 0, output_bytes, &cancelled).unwrap()
    else {
        panic!("wide recursive film halos use tiled export");
    };
    assert!(spatial.local_pad() >= 256);
    assert!(!bands.separate);
    assert_eq!(bands.tile_dims, [6000, 1024]);

    // Moderate-resolution camera diffusion that fits in Direct 2D FFT uses a single untiled pass.
    let moderate = Engine::new(Settings {
        spatial: SpatialSettings {
            camera_diffusion: DiffusionFilterSettings {
                enabled: true,
                family: DiffusionFilterFamily::CineBloom,
                strength: 0.75,
                spatial_scale: 1.0,
                halo_warmth: 0.0,
            },
            ..SpatialSettings::default()
        },
        ..Settings::default()
    })
    .unwrap();
    assert!(moderate.fits_single_pass_spatial_export([2000, 1333], 18.0, BUDGET));
}

#[test]
fn pointwise_export_binds_transfer_and_quantization_and_reports_complete_rows() {
    let grid = preview_input();
    let engine = Engine::new(Settings::default()).unwrap();
    let export = Export::bind(&engine, grid).unwrap();
    let scratch = tempfile::tempdir().unwrap();
    let missing = scratch.path().join("pointwise-does-not-open-scratch");
    let resources = ExportResources {
        available_memory_bytes: 0,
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
fn bypass_and_direct_scan_ignore_inactive_optical_stages() {
    let grid = preview_input();
    let scratch = tempfile::tempdir().unwrap();
    let resources = ExportResources {
        available_memory_bytes: 8 << 30,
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
