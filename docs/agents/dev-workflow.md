# Dev Workflow & Navigation

Practical build, test, benchmark, and navigation facts not obvious from `Cargo.toml` alone.

## Checks & Local Hooks

- Full CI-parity check: `.githooks/check.sh` (`cargo fmt --check`, `cargo clippy --locked --all-targets -- -D warnings`, `cargo test --locked`).
  - Pass `--offline` in no-network environments and `--fast` for format-only.
  - Enable hooks in a fresh clone: `git config core.hooksPath .githooks`.
- Targeted debug tests: `cargo test --offline --bin spektrafilm-desktop <module_path>`.

## Build Cost & Worktree Cache

- `[profile.release]` uses `lto = "thin"` and `codegen-units = 1` (~7–8 min full release build). Iterate with targeted debug tests first; build release only when measuring performance or verifying release-only benchmarks.
- Across linked git worktrees, reuse the main checkout's build cache via `CARGO_TARGET_DIR=<main-repo>/target` (or `--target-dir`) and avoid `cargo clean`.

## Benchmarks & Gitignored Paths

- `.gitignore` ignores `/docs/*` (except `docs/agents/*.md` and `docs/adr/*.md`) and `/scripts/`. Intentionally tracked benchmark docs require `git add -f`.
- All benchmark tests are `#[ignore]` and run one case per invocation with `--ignored --exact --nocapture` and fixed `RAYON_NUM_THREADS`:
  - `engine::render::tests::render_schedule_benchmark` (`RENDER_CASE=overview|detail|export`)
  - `engine::render::tests::ols_multipartition_benchmark` (`OLS_BENCH_CASE=...`)
  - `engine::render::tests::auto_bench::auto_render_benchmark` (`AUTO_BENCH_CASE=overview|detail|export|staged|tiled|all`; optional `*_lowmem` and `*{24,45,60,100}mp` never run by default)
  - `photo::tests::optical_diffusion_preview_timings`
- For paired Release comparisons of two prebuilt libtest binaries on Linux, check `scripts/bench_render.py --help` (local gitignored helper).

## Render & Preview Pipeline Map

Follow this trace order when diagnosing preview, export, or memory-admission issues:

1. **UI preview loop & tile geometry** (`TILE_SIDE = 256` → `258×258` with gutters): `src/ui/canvas.rs`, `src/ui/preview.rs`, `src/ui/preview_adapter.rs`
2. **Photo entry points & `PreviewCache` ownership**: `src/photo.rs`
3. **Spatial render pipeline seam & admission**: `src/engine/render.rs`, `src/engine/render/{plan,preview,overview,export,memory}.rs`
4. **Optical diffusion strategies** (`DirectFft` / `PartitionedOls` / `Multiscale`): `src/engine/diffusion.rs`, `src/engine/diffusion/{ols,multiscale,fft}.rs`

For new test or benchmark suites in large test files (`src/engine/render/tests.rs`, `src/photo/tests.rs`), prefer a sibling file wired via `#[path = "..."] mod ...;` (following `src/engine/render/auto_bench.rs`) to avoid edit collisions and oversized files.
