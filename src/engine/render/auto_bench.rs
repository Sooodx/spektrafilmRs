//! Auto-routed spatial render pipeline benchmarks and routing regressions.
//!
//! All benchmarks execute through the public one-shot render requests
//! (`Frame`, `Overview`, `ViewportRegions`) with explicit fixed `memory_headroom`
//! so route selection is deterministic across hosts and never bypasses admission
//! via `execute_frame` or `StagedCameraPlan::for_test`.

use super::super::{
    CropRect, DisplayRgba, Engine, Frame, GridInfo, Overview, PixelGrid, PreviewCache,
    PreviewRegion, RenderContext, SpatialRender, SpatialTilePlan, ViewportRegions, memory,
    output_bytes,
    plan::{ExportPlan, OverviewFrame, ScanSource, TILE_SCRATCH_BUDGET_BYTES, TileAdmission},
};
use super::{Grid, bench_validate, grid_info, linear_target};
use crate::engine::{
    DiffusionFilterFamily, DiffusionFilterSettings, ScannerSettings, Settings, SpatialSettings,
    diffusion,
};
use image::{Rgb, Rgba};
use std::{
    hash::{DefaultHasher, Hash, Hasher},
    sync::atomic::AtomicBool,
    time::Instant,
};

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;
const BENCH_SEED: u64 = 17;

/// Small reproducible scene (`2560x1536`, 3.93 MP) whose full-frame USM finish
/// peak (270 MiB) exceeds the 256 MiB tile scratch ceiling, so `ExportPlan::new`
/// genuinely routes between `FullFrame`, `StagedCamera` (with in-place OLS),
/// and `Tiled` purely from fixed `memory_headroom`.
const SMALL_DIMS: [u32; 2] = [2560, 1536];
const SMALL_PIXEL_UM: f64 = 10.4;
const SMALL_OVERVIEW_MAX_SIDE: u32 = 768;
const SMALL_DETAIL_REGION: PreviewRegion = PreviewRegion {
    x: 256,
    y: 128,
    width: 640,
    height: 480,
    stride: 1,
};

const DEFAULT_CASES: [&str; 5] = ["overview", "detail", "export", "staged", "tiled"];

#[derive(Clone, Copy)]
enum FrameTier {
    High,
    Staged,
    Low,
}

#[derive(Clone, Copy)]
enum BenchCase {
    Overview {
        low_mem: bool,
    },
    Detail {
        low_mem: bool,
    },
    Frame {
        dims: [u32; 2],
        pixel_um: f64,
        tier: FrameTier,
    },
}

fn parse_case(name: &str) -> BenchCase {
    match name {
        "overview" => BenchCase::Overview { low_mem: false },
        "overview_lowmem" => BenchCase::Overview { low_mem: true },
        "detail" => BenchCase::Detail { low_mem: false },
        "detail_lowmem" => BenchCase::Detail { low_mem: true },
        "export" => BenchCase::Frame {
            dims: SMALL_DIMS,
            pixel_um: SMALL_PIXEL_UM,
            tier: FrameTier::High,
        },
        "staged" => BenchCase::Frame {
            dims: SMALL_DIMS,
            pixel_um: SMALL_PIXEL_UM,
            tier: FrameTier::Staged,
        },
        "tiled" => BenchCase::Frame {
            dims: SMALL_DIMS,
            pixel_um: SMALL_PIXEL_UM,
            tier: FrameTier::Low,
        },
        _ => parse_megapixel_case(name).unwrap_or_else(|| {
            panic!(
                "unknown AUTO_BENCH_CASE `{name}`; expected overview|detail|export|staged|tiled \
                 (or overview_lowmem|detail_lowmem|{{export,staged,tiled}}_{{24,45,60,100}}mp|all)"
            )
        }),
    }
}

fn parse_megapixel_case(name: &str) -> Option<BenchCase> {
    let (tier_str, mp_str) = name.split_once('_')?;
    let tier = match tier_str {
        "export" => FrameTier::High,
        "staged" => FrameTier::Staged,
        "tiled" => FrameTier::Low,
        _ => return None,
    };
    let dims = match mp_str {
        "24mp" => [6000, 4000],
        "45mp" => [8192, 5464],
        "60mp" => [9504, 6336],
        "100mp" => [11648, 8736],
        _ => return None,
    };
    let pixel_um = 36_000.0 / f64::from(dims[0]);
    Some(BenchCase::Frame {
        dims,
        pixel_um,
        tier,
    })
}

fn synth_pixel(x: u32, y: u32) -> [f64; 3] {
    let spike = if x == 512 && y == 256 {
        9.0
    } else if x % 257 == 19 && y % 193 == 11 {
        3.5
    } else {
        0.0
    };
    [
        0.08 + f64::from(x % 97) / 100.0 + spike,
        0.12 + f64::from(y % 61) / 100.0 + spike * 0.75,
        0.20 + f64::from((x ^ y) % 53) / 200.0 + spike * 0.5,
    ]
}

fn bench_grid(dims: [u32; 2], pixel_um: f64) -> Grid<impl Fn(u32, u32) -> [f64; 3] + Copy> {
    Grid {
        info: grid_info(dims, pixel_um),
        pixel: synth_pixel,
    }
}

fn bench_engine() -> Engine {
    Engine::new_with_seed(
        Settings {
            spatial: SpatialSettings {
                camera_diffusion: DiffusionFilterSettings {
                    enabled: true,
                    family: DiffusionFilterFamily::Glimmerglass,
                    strength: 0.75,
                    spatial_scale: 0.5,
                    halo_warmth: 0.0,
                },
                halation_enabled: true,
                scatter_enabled: true,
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
        BENCH_SEED,
    )
    .unwrap()
}

/// Exact `memory_headroom` that yields `target_scratch_budget` inside
/// `full_frame_scratch_budget` / `preview_scratch_budget`.
fn headroom_for_scratch(live_bytes: u64, target_scratch_budget: u64) -> u64 {
    live_bytes
        .saturating_add(target_scratch_budget)
        .saturating_mul(2)
}

fn frame_headroom(dims: [u32; 2], info: GridInfo, tier: FrameTier) -> u64 {
    let out_bytes = output_bytes::<Rgb<f64>>(dims[0], dims[1]).unwrap() as u64;
    let live = info.resident_input_bytes.saturating_add(out_bytes);
    match tier {
        FrameTier::High => headroom_for_scratch(live, 4 * GIB),
        FrameTier::Staged => {
            let raw_bytes = u64::from(dims[0]) * u64::from(dims[1]) * 24;
            let scratch = if dims == SMALL_DIMS {
                // FullFrame USM finish peak is 270 MiB, DirectFft needs ~79 MiB,
                // and in-place p=1 OLS needs ~57 MiB; 164 MiB (= raw 90 + 74)
                // rejects FullFrame and selects StagedCamera with in-place OLS.
                164 * MIB
            } else {
                // Large frames: hold full diffused raw buffer plus bounded
                // working headroom so StagedCamera is preferred over FullFrame.
                raw_bytes.saturating_add((raw_bytes / 2).max(768 * MIB))
            };
            headroom_for_scratch(live, scratch)
        }
        FrameTier::Low => 0,
    }
}

fn overview_headroom(info: GridInfo, max_side: u32, low_mem: bool) -> u64 {
    let [w, h] = info.dims;
    let (ow, oh) = CropRect::full(w, h).thumbnail_dimensions(max_side.clamp(1, w.max(h)));
    let out_bytes = output_bytes::<Rgba<u8>>(ow, oh).unwrap() as u64;
    let live = info.resident_input_bytes.saturating_add(out_bytes);
    let scratch = if low_mem {
        // Overview 768x461 full-frame USM finish peak is ~25 MiB; 20 MiB rejects
        // OverviewFrame::admit and exercises bounded tiled overview rendering.
        20 * MIB
    } else {
        TILE_SCRATCH_BUDGET_BYTES
    };
    headroom_for_scratch(live, scratch)
}

fn detail_headroom(info: GridInfo, region: PreviewRegion, low_mem: bool) -> u64 {
    let out_bytes = output_bytes::<Rgba<u8>>(region.width, region.height).unwrap() as u64;
    let live = info.resident_input_bytes.saturating_add(out_bytes);
    let scratch = if low_mem {
        // Bounded low-memory viewport budget (half of the 256 MiB preview ceiling).
        128 * MIB
    } else {
        TILE_SCRATCH_BUDGET_BYTES
    };
    headroom_for_scratch(live, scratch)
}

fn in_place_tag(plan: Option<super::super::InPlaceDiffusionPlan>) -> &'static str {
    match plan {
        None => "None",
        Some(p) if p.uses_ols() => "Ols",
        Some(_) => "DirectFft",
    }
}

fn window_tag(plan: super::super::WindowDiffusionPlan) -> &'static str {
    if plan.is_multiscale() {
        "Multiscale"
    } else if plan.uses_ols() {
        "Ols"
    } else {
        "DirectFft"
    }
}

fn scan_source_tag(source: &ScanSource) -> String {
    match source {
        ScanSource::Negative(neg) => match neg.camera {
            Some(cam) => format!("Negative({})", window_tag(cam)),
            None => "Negative(None)".to_string(),
        },
        ScanSource::Materialized(neg, enl) => format!(
            "Materialized(cam={},enl={})",
            neg.camera.map_or("None", window_tag),
            in_place_tag(Some(*enl))
        ),
        ScanSource::Windowed { window, .. } => format!("Windowed({})", window_tag(*window)),
        ScanSource::Scratch(window) => format!("Scratch({})", window_tag(*window)),
    }
}

fn describe_export_plan(plan: &ExportPlan) -> String {
    match plan {
        ExportPlan::Pointwise(_) => "Pointwise".to_string(),
        ExportPlan::FullFrame(_, full) => format!(
            "FullFrame(cam={},enl={})",
            in_place_tag(full.camera),
            in_place_tag(full.enlarger)
        ),
        ExportPlan::StagedCamera(_, staged) => format!(
            "StagedCamera(cam={},tile={}x{},n={})",
            in_place_tag(Some(staged.camera)),
            staged.tile_dims[0],
            staged.tile_dims[1],
            staged.tiles.len()
        ),
        ExportPlan::Tiled(_, tiled) => {
            let src = tiled
                .jobs
                .first()
                .map_or_else(|| "Empty".to_string(), |job| scan_source_tag(&job.source));
            format!(
                "Tiled(sep={},tile={}x{},n={},w={},src={src})",
                tiled.separate,
                tiled.tile_dims[0],
                tiled.tile_dims[1],
                tiled.jobs.len(),
                tiled.workers
            )
        }
    }
}

fn inspect_frame_plan<G: PixelGrid>(
    pipeline: &SpatialRender<G, &Engine>,
    headroom: u64,
    cancelled: &AtomicBool,
) -> ExportPlan {
    let info = pipeline.input.info;
    let [w, h] = info.dims;
    let bytes = output_bytes::<Rgb<f64>>(w, h).unwrap() as u64;
    ExportPlan::new(
        pipeline.engine,
        pipeline.input.sampling(1),
        info,
        || Some(headroom),
        bytes,
        cancelled,
    )
    .unwrap()
}

fn inspect_overview_route(
    engine: &Engine,
    info: GridInfo,
    max_side: u32,
    use_cache: bool,
    headroom: u64,
) -> ([u32; 2], String) {
    let [w, h] = info.dims;
    let native_side = w.max(h);
    let clamped = max_side.clamp(1, native_side);
    let (ow, oh) = CropRect::full(w, h).thumbnail_dimensions(clamped);
    let dims = [ow, oh];
    let side = f64::from(ow.max(oh));
    let pixel_um = info.pixel_um * (f64::from(native_side) / side);
    let scale = side / f64::from(native_side);
    let out_bytes = output_bytes::<Rgba<u8>>(ow, oh).unwrap() as u64;
    let budget =
        memory::preview_scratch_budget(Some(headroom), info.resident_input_bytes, out_bytes);
    let grid = super::super::SampleGrid {
        native_dims: dims,
        origin: info.origin,
        stride: 1,
    };
    let spatial = SpatialTilePlan::for_overview(grid, pixel_um, scale, engine);
    let thumb_bytes = if dims == info.dims {
        0
    } else {
        u64::from(ow) * u64::from(oh) * size_of::<[f32; 3]>() as u64
    };
    let cacheable = u64::from(ow) * u64::from(oh) <= 800 * 800;
    let route = if let Some(frame) =
        OverviewFrame::admit(spatial, engine, thumb_bytes, use_cache && cacheable, budget)
    {
        format!(
            "Overview(materialized,cam={},enl={})",
            in_place_tag(frame.camera),
            in_place_tag(frame.enlarger)
        )
    } else {
        format!(
            "Overview(bounded,budget_mib={:.1})",
            budget as f64 / MIB as f64
        )
    };
    (dims, route)
}

fn inspect_detail_route<G: PixelGrid>(
    pipeline: &SpatialRender<G, Option<&Engine>>,
    region: PreviewRegion,
    use_cache: bool,
    headroom: u64,
) -> String {
    let engine = pipeline.engine.expect("detail benchmark requires engine");
    let out_bytes = output_bytes::<Rgba<u8>>(region.width, region.height).unwrap() as u64;
    let budget = memory::preview_scratch_budget(
        Some(headroom),
        pipeline.input.info.resident_input_bytes,
        out_bytes,
    );
    let grid = pipeline.input.sampling(region.stride);
    let (gw, gh) = grid.dimensions();
    let x0 = region.x.clamp(0, i64::from(gw) - 1) as u32;
    let y0 = region.y.clamp(0, i64::from(gh) - 1) as u32;
    let x1 = region
        .x
        .saturating_add(i64::from(region.width.saturating_sub(1)))
        .clamp(0, i64::from(gw) - 1) as u32;
    let y1 = region
        .y
        .saturating_add(i64::from(region.height.saturating_sub(1)))
        .clamp(0, i64::from(gh) - 1) as u32;
    let interior = CropRect {
        x: x0,
        y: y0,
        width: x1 - x0 + 1,
        height: y1 - y0 + 1,
    };
    let plan = SpatialTilePlan::new_preview(grid, pipeline.input.info.pixel_um, engine, use_cache);
    let (job, _) = plan
        .tile_job(
            interior,
            engine,
            false,
            TileAdmission::Bounded {
                max_render_bytes: budget,
                may_share_negative: use_cache,
            },
        )
        .unwrap();
    format!(
        "ViewportDetail(src={},budget_mib={:.1})",
        scan_source_tag(&job.source),
        budget as f64 / MIB as f64
    )
}

struct CaseReport {
    case_name: String,
    elapsed_us: u128,
    hash: u64,
    mp_s: f64,
    route: String,
    dims: [u32; 2],
    headroom: u64,
    counters: diffusion::OlsCounters,
    err_suffix: String,
}

fn hash_rgba_u8(raw: &[u8]) -> u64 {
    let mut hasher = DefaultHasher::new();
    raw.hash(&mut hasher);
    hasher.finish()
}

fn hash_rgb_f64(raw: &[f64]) -> u64 {
    let mut hasher = DefaultHasher::new();
    for &value in raw {
        value.to_bits().hash(&mut hasher);
    }
    hasher.finish()
}

fn run_case(case_name: &str) -> CaseReport {
    let spec = parse_case(case_name);
    let engine = bench_engine();
    let cancel = AtomicBool::new(false);

    match spec {
        BenchCase::Overview { low_mem } => {
            let grid = bench_grid(SMALL_DIMS, SMALL_PIXEL_UM);
            let headroom = overview_headroom(grid.info, SMALL_OVERVIEW_MAX_SIDE, low_mem);
            let use_cache = !low_mem;
            let (out_dims, route) = inspect_overview_route(
                &engine,
                grid.info,
                SMALL_OVERVIEW_MAX_SIDE,
                use_cache,
                headroom,
            );
            let pipeline = SpatialRender::bind(Some(&engine), grid).unwrap();
            let cache = use_cache.then(PreviewCache::default);
            diffusion::reset_ols_counters();
            let start = Instant::now();
            let image = pipeline
                .render(
                    Overview {
                        max_side: SMALL_OVERVIEW_MAX_SIDE,
                        cache: cache.as_ref(),
                        color_space: None,
                        map: DisplayRgba,
                    },
                    RenderContext {
                        cancelled: &cancel,
                        memory_headroom: Some(headroom),
                    },
                )
                .unwrap();
            let elapsed = start.elapsed();
            let counters = diffusion::ols_counters();
            assert_eq!(image.dimensions(), (out_dims[0], out_dims[1]));
            let raw = image.as_raw();
            let hash = hash_rgba_u8(raw);
            let err_suffix = bench_validate(
                &format!("auto_{case_name}"),
                "rgba8",
                raw,
                out_dims[0] as usize * out_dims[1] as usize * 4,
            );
            let pixels = f64::from(out_dims[0]) * f64::from(out_dims[1]);
            CaseReport {
                case_name: case_name.to_string(),
                elapsed_us: elapsed.as_micros(),
                hash,
                mp_s: pixels / elapsed.as_secs_f64() / 1e6,
                route,
                dims: out_dims,
                headroom,
                counters,
                err_suffix,
            }
        }
        BenchCase::Detail { low_mem } => {
            let grid = bench_grid(SMALL_DIMS, SMALL_PIXEL_UM);
            let region = SMALL_DETAIL_REGION;
            let headroom = detail_headroom(grid.info, region, low_mem);
            let use_cache = !low_mem;
            let pipeline = SpatialRender::bind(Some(&engine), grid).unwrap();
            let route = inspect_detail_route(&pipeline, region, use_cache, headroom);
            let cache = use_cache.then(PreviewCache::default);
            diffusion::reset_ols_counters();
            let start = Instant::now();
            let mut images = pipeline
                .render(
                    ViewportRegions {
                        requests: std::slice::from_ref(&region),
                        cache: cache.as_ref(),
                    },
                    RenderContext {
                        cancelled: &cancel,
                        memory_headroom: Some(headroom),
                    },
                )
                .unwrap();
            let elapsed = start.elapsed();
            let counters = diffusion::ols_counters();
            let image = images.pop().unwrap();
            assert_eq!(image.dimensions(), (region.width, region.height));
            let raw = image.as_raw();
            let hash = hash_rgba_u8(raw);
            let err_suffix = bench_validate(
                &format!("auto_{case_name}"),
                "rgba8",
                raw,
                region.width as usize * region.height as usize * 4,
            );
            let pixels = f64::from(region.width) * f64::from(region.height);
            CaseReport {
                case_name: case_name.to_string(),
                elapsed_us: elapsed.as_micros(),
                hash,
                mp_s: pixels / elapsed.as_secs_f64() / 1e6,
                route,
                dims: [region.width, region.height],
                headroom,
                counters,
                err_suffix,
            }
        }
        BenchCase::Frame {
            dims,
            pixel_um,
            tier,
        } => {
            let grid = bench_grid(dims, pixel_um);
            let headroom = frame_headroom(dims, grid.info, tier);
            let pipeline = SpatialRender::bind(&engine, grid).unwrap();
            // Drop the inspection plan before the measured request allocates its own.
            let route = describe_export_plan(&inspect_frame_plan(&pipeline, headroom, &cancel));
            let dir = tempfile::tempdir().unwrap();
            diffusion::reset_ols_counters();
            let start = Instant::now();
            let image = pipeline
                .render(
                    Frame {
                        target: linear_target(),
                        scratch_dir: dir.path(),
                        report: &|_| {},
                    },
                    RenderContext {
                        cancelled: &cancel,
                        memory_headroom: Some(headroom),
                    },
                )
                .unwrap();
            let elapsed = start.elapsed();
            let counters = diffusion::ols_counters();
            assert_eq!(image.dimensions(), (dims[0], dims[1]));
            let raw = image.as_raw();
            let hash = hash_rgb_f64(raw);
            let err_suffix = bench_validate(
                &format!("auto_{case_name}"),
                "f64",
                raw,
                dims[0] as usize * dims[1] as usize * 3,
            );
            let pixels = f64::from(dims[0]) * f64::from(dims[1]);
            CaseReport {
                case_name: case_name.to_string(),
                elapsed_us: elapsed.as_micros(),
                hash,
                mp_s: pixels / elapsed.as_secs_f64() / 1e6,
                route,
                dims,
                headroom,
                counters,
                err_suffix,
            }
        }
    }
}

fn print_report(report: &CaseReport) {
    eprintln!(
        "{} us={} hash={:x} mp_s={:.3} route={} dims={}x{} headroom_mib={:.1} in_fft={} psf_fft={} inv_fft={}{}",
        report.case_name,
        report.elapsed_us,
        report.hash,
        report.mp_s,
        report.route,
        report.dims[0],
        report.dims[1],
        report.headroom as f64 / MIB as f64,
        report.counters.input_ffts,
        report.counters.psf_ffts,
        report.counters.inv_ffts,
        report.err_suffix,
    );
}

#[test]
#[ignore = "run separately with AUTO_BENCH_CASE=overview|detail|export|staged|tiled (optional: overview_lowmem|detail_lowmem|{export,staged,tiled}_{24,45,60,100}mp|all)"]
fn auto_render_benchmark() {
    let case_env = std::env::var("AUTO_BENCH_CASE").unwrap_or_else(|_| "all".to_string());
    if case_env == "all" {
        assert!(
            std::env::var_os("OLS_DUMP_PATH").is_none()
                && std::env::var_os("OLS_REF_PATH").is_none(),
            "select one AUTO_BENCH_CASE per reference file"
        );
    }
    let cases: Vec<&str> = if case_env == "all" {
        DEFAULT_CASES.to_vec()
    } else {
        vec![case_env.as_str()]
    };

    for case_name in cases {
        let report = run_case(case_name);
        print_report(&report);
    }
}

#[test]
fn auto_bench_routes_match_expected_plans_without_rendering_large_frames() {
    let engine = bench_engine();
    let cancel = AtomicBool::new(false);

    // Small benchmark frame routes strictly via fixed memory_headroom.
    let small_grid = bench_grid(SMALL_DIMS, SMALL_PIXEL_UM);
    let small_pipeline = SpatialRender::bind(&engine, small_grid).unwrap();

    let high = inspect_frame_plan(
        &small_pipeline,
        frame_headroom(SMALL_DIMS, small_grid.info, FrameTier::High),
        &cancel,
    );
    assert!(
        matches!(&high, ExportPlan::FullFrame(_, full) if full.camera.is_some_and(|c| !c.uses_ols())),
        "expected FullFrame(DirectFft), got {}",
        describe_export_plan(&high)
    );

    let staged = inspect_frame_plan(
        &small_pipeline,
        frame_headroom(SMALL_DIMS, small_grid.info, FrameTier::Staged),
        &cancel,
    );
    assert!(
        matches!(&staged, ExportPlan::StagedCamera(_, plan) if plan.camera.uses_ols()),
        "expected StagedCamera(Ols), got {}",
        describe_export_plan(&staged)
    );

    let tiled = inspect_frame_plan(
        &small_pipeline,
        frame_headroom(SMALL_DIMS, small_grid.info, FrameTier::Low),
        &cancel,
    );
    assert!(
        matches!(&tiled, ExportPlan::Tiled(_, plan) if !plan.separate && plan.jobs.len() > 1),
        "expected multi-tile Tiled, got {}",
        describe_export_plan(&tiled)
    );

    // Overview routes: generous headroom materializes; low headroom falls back to bounded tiles.
    let (ov_dims, ov_route) = inspect_overview_route(
        &engine,
        small_grid.info,
        SMALL_OVERVIEW_MAX_SIDE,
        true,
        overview_headroom(small_grid.info, SMALL_OVERVIEW_MAX_SIDE, false),
    );
    assert_eq!(ov_dims, [768, 461]);
    assert!(ov_route.starts_with("Overview(materialized,"), "{ov_route}");

    let (_, ov_low_route) = inspect_overview_route(
        &engine,
        small_grid.info,
        SMALL_OVERVIEW_MAX_SIDE,
        false,
        overview_headroom(small_grid.info, SMALL_OVERVIEW_MAX_SIDE, true),
    );
    assert!(
        ov_low_route.starts_with("Overview(bounded,"),
        "{ov_low_route}"
    );

    // Detail routes: both normal and low-memory budgets admit cleanly.
    let preview_pipeline = SpatialRender::bind(Some(&engine), small_grid).unwrap();
    let detail_route = inspect_detail_route(
        &preview_pipeline,
        SMALL_DETAIL_REGION,
        true,
        detail_headroom(small_grid.info, SMALL_DETAIL_REGION, false),
    );
    assert!(
        detail_route.contains("Negative(Multiscale)"),
        "{detail_route}"
    );
    let detail_low_route = inspect_detail_route(
        &preview_pipeline,
        SMALL_DETAIL_REGION,
        false,
        detail_headroom(small_grid.info, SMALL_DETAIL_REGION, true),
    );
    assert!(
        detail_low_route.contains("Negative(DirectFft)"),
        "{detail_low_route}"
    );

    // Optional 24/45/60/100MP cases: plan-only verification (no pixel allocation).
    for mp in [24, 45, 60, 100] {
        for tier_name in ["export", "staged", "tiled"] {
            let name = format!("{tier_name}_{mp}mp");
            let BenchCase::Frame {
                dims,
                pixel_um,
                tier,
            } = parse_case(&name)
            else {
                unreachable!();
            };
            let grid = bench_grid(dims, pixel_um);
            let pipeline = SpatialRender::bind(&engine, grid).unwrap();
            let plan =
                inspect_frame_plan(&pipeline, frame_headroom(dims, grid.info, tier), &cancel);
            let route = describe_export_plan(&plan);
            match tier {
                FrameTier::Low => assert!(matches!(plan, ExportPlan::Tiled(..)), "{name}: {route}"),
                FrameTier::High if mp <= 45 => {
                    assert!(matches!(plan, ExportPlan::FullFrame(..)), "{name}: {route}")
                }
                _ => assert!(
                    matches!(plan, ExportPlan::StagedCamera(..)),
                    "{name}: {route}"
                ),
            }
        }
    }
}

#[test]
fn auto_bench_public_requests_smoke() {
    let engine = bench_engine();
    let dims = [128, 96];
    let grid = bench_grid(dims, 120.0);
    let cancel = AtomicBool::new(false);
    let dir = tempfile::tempdir().unwrap();

    // Public Frame + render determinism.
    let frame_pipeline = SpatialRender::bind(&engine, grid).unwrap();
    let run_frame = || {
        frame_pipeline
            .render(
                Frame {
                    target: linear_target(),
                    scratch_dir: dir.path(),
                    report: &|_| {},
                },
                RenderContext {
                    cancelled: &cancel,
                    memory_headroom: Some(256 * MIB),
                },
            )
            .unwrap()
    };
    let frame_a = run_frame();
    let frame_b = run_frame();
    assert_eq!(frame_a.dimensions(), (dims[0], dims[1]));
    assert_eq!(
        hash_rgb_f64(frame_a.as_raw()),
        hash_rgb_f64(frame_b.as_raw())
    );

    // Public Overview + ViewportRegions + render.
    let preview_pipeline = SpatialRender::bind(Some(&engine), grid).unwrap();
    let cache = PreviewCache::default();
    let overview = preview_pipeline
        .render(
            Overview {
                max_side: 64,
                cache: Some(&cache),
                color_space: None,
                map: DisplayRgba,
            },
            RenderContext {
                cancelled: &cancel,
                memory_headroom: Some(256 * MIB),
            },
        )
        .unwrap();
    assert_eq!(overview.dimensions(), (64, 48));

    let region = PreviewRegion {
        x: 16,
        y: 12,
        width: 48,
        height: 36,
        stride: 1,
    };
    let mut regions = preview_pipeline
        .render(
            ViewportRegions {
                requests: std::slice::from_ref(&region),
                cache: Some(&cache),
            },
            RenderContext {
                cancelled: &cancel,
                memory_headroom: Some(256 * MIB),
            },
        )
        .unwrap();
    assert_eq!(regions.len(), 1);
    assert_eq!(regions.pop().unwrap().dimensions(), (48, 36));
}
