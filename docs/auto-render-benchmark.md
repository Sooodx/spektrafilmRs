# 空间渲染管线真实自动选路基准（`auto_render_benchmark`）

本文档说明 `src/engine/render/auto_bench.rs` 中真实自动选路基准测试的设计、运行方式、输出协议、集成接线位与已知局限。

## 设计原则

- **统一走公共一次性请求接缝（ADR 0001）**：所有案例均通过 `SpatialRender::render` 执行 `Frame`、`Overview`、`ViewportRegions` 请求，不直接调用 `execute_frame` 或 `StagedCameraPlan::for_test`，也不修改生产逻辑或公开接口。
- **固定内存余量，可跨机器复现**：每个案例通过 `RenderContext { memory_headroom: Some(...) }` 传入固定余量（`headroom = 2 * (resident_input_bytes + output_bytes + target_scratch_budget)`），消除宿主机实时可用内存对选路的扰动。
- **同参真实选路观测**：直接复用内部 `ExportPlan::new`、`OverviewFrame::admit` 与 `SpatialTilePlan::tile_job`，使用与实际渲染请求完全相同的引擎、网格、输出字节数与固定余量输出真实选路标签。
- **默认小图快测，不默认跑大图**：未设置 `AUTO_BENCH_CASE` 或设为 `all` 时，仅运行 5 个小图核心案例（`overview`、`detail`、`export`、`staged`、`tiled`）；24/45/60/100MP 案例仅在显式指定时运行。

## 场景与案例一览

所有小图案例共享同一固定种子（`seed = 17`）与同一合成场景（`2560×1536`，`pixel_um = 10.4`，开启 `Glimmerglass` 相机**光学扩散** + 光晕 + 乳剂散射 + 颗粒 + 印相眩光 + 反锐化掩模；未开启 `dir_diffusion_enabled`，因此 `export` / `staged` / `tiled` 三条路线无递归边界截断差异，便于跨路线数值比对）。

### 核心案例（`AUTO_BENCH_CASE=overview|detail|export|staged|tiled`，亦为 `all`/默认集）

| `AUTO_BENCH_CASE` | 请求类型 | 输出尺寸 | 输出类型 / 样本数 | 固定目标余量（scratch） | 真实自动选路 |
| --- | --- | --- | --- | --- | --- |
| `overview` | `Overview`（**缩放概览**） | `768×461` | `Rgba<u8>`（`1_416_192`） | `256 MiB` | `Overview(materialized,cam=DirectFft,enl=None)` |
| `detail` | `ViewportRegions`（**视口细节**） | `640×480` | `Rgba<u8>`（`1_228_800`） | `256 MiB`（带 `PreviewCache`） | `ViewportDetail(src=Negative(Multiscale),budget_mib=256.0)` |
| `export` | `Frame`（全帧导出） | `2560×1536` | `Rgb<f64>`（`11_796_480`） | `4 GiB` | `FullFrame(cam=DirectFft,enl=None)` |
| `staged` | `Frame`（全帧导出） | `2560×1536` | `Rgb<f64>`（`11_796_480`） | `164 MiB` | `StagedCamera(cam=Ols,tile=1024x512,n=9)` |
| `tiled` | `Frame`（低内存分块导出） | `2560×1536` | `Rgb<f64>`（`11_796_480`） | `0 MiB`（`headroom=0`） | `Tiled(sep=false,tile=1536x1024,n=4,w=1,src=Negative(DirectFft))` |

### 可选低内存预览案例

| `AUTO_BENCH_CASE` | 请求类型 | 输出尺寸 | 固定目标余量（scratch） | 真实自动选路 |
| --- | --- | --- | --- | --- |
| `overview_lowmem` | `Overview`（无缓存） | `768×461` | `20 MiB` | `Overview(bounded,budget_mib=20.0)` |
| `detail_lowmem` | `ViewportRegions`（无缓存） | `640×480` | `128 MiB` | `ViewportDetail(src=Negative(DirectFft),budget_mib=128.0)` |

### 可选高像素案例（仅显式指定，不默认执行）

支持 `{export,staged,tiled}_{24,45,60,100}mp`（`pixel_um = 36_000 / width`，输出为线性 sRGB `Rgb<f64>`，`w * h * 3` 个样本）：

- `24mp`（`6000×4000`，`72_000_000` 个 `f64`）：`export_24mp` → `FullFrame`，`staged_24mp` → `StagedCamera`，`tiled_24mp` → `Tiled`
- `45mp`（`8192×5464`，`134_283_264` 个 `f64`）：`export_45mp` → `FullFrame`，`staged_45mp` → `StagedCamera`，`tiled_45mp` → `Tiled`
- `60mp`（`9504×6336`，`180_652_032` 个 `f64`）：`export_60mp` / `staged_60mp` → `StagedCamera`（受生产 `FULL_FRAME_SCRATCH_BUDGET_BYTES = 4 GiB` 上限自然降级），`tiled_60mp` → `Tiled`
- `100mp`（`11648×8736`，`305_270_784` 个 `f64`）：`export_100mp` / `staged_100mp` → `StagedCamera`，`tiled_100mp` → `Tiled`

## 运行方式

### 1. 非忽略小型回归（路由规划 + 公共请求冒烟，无需大图渲染）

```bash
CARGO_TARGET_DIR=/home/siuux/SomeApp/spektrafilmRs/target \
  cargo test --offline --bin spektrafilm-desktop engine::render::tests::auto_bench::
```

### 2. 单案例执行 `auto_render_benchmark`

```bash
# 示例：固定 6 线程运行单个案例（Debug 定向验证）
RAYON_NUM_THREADS=6 AUTO_BENCH_CASE=staged \
  CARGO_TARGET_DIR=/home/siuux/SomeApp/spektrafilmRs/target \
  cargo test --offline --bin spektrafilm-desktop \
  engine::render::tests::auto_bench::auto_render_benchmark -- --ignored --exact --nocapture

# Release 测量（集成阶段执行）
RAYON_NUM_THREADS=6 AUTO_BENCH_CASE=export \
  cargo test --release --offline --bin spektrafilm-desktop \
  engine::render::tests::auto_bench::auto_render_benchmark -- --ignored --exact --nocapture
```

## 输出格式

每个案例向 `stderr` 输出单行指标：

```text
<case> us=<u128> hash=<hex> mp_s=<f64> route=<tag> dims=<w>x<h> headroom_mib=<f64> in_fft=<usize> psf_fft=<usize> inv_fft=<usize>
```

示例（Debug 实测输出）：

```text
overview us=2291132 hash=980dc1ba603620a0 mp_s=0.155 route=Overview(materialized,cam=DirectFft,enl=None) dims=768x461 headroom_mib=604.7 in_fft=0 psf_fft=0 inv_fft=0
detail us=5129233 hash=845b39f9a7fdd556 mp_s=0.060 route=ViewportDetail(src=Negative(Multiscale),budget_mib=256.0) dims=640x480 headroom_mib=604.3 in_fft=0 psf_fft=0 inv_fft=0
export us=26944485 hash=d64dc311928748ef mp_s=0.146 route=FullFrame(cam=DirectFft,enl=None) dims=2560x1536 headroom_mib=8462.0 in_fft=0 psf_fft=0 inv_fft=0
staged us=30911499 hash=c415ec66f85876df mp_s=0.127 route=StagedCamera(cam=Ols,tile=1024x512,n=9) dims=2560x1536 headroom_mib=598.0 in_fft=45 psf_fft=1 inv_fft=45
tiled us=31615816 hash=33d95e518705835e mp_s=0.124 route=Tiled(sep=false,tile=1536x1024,n=4,w=1,src=Negative(DirectFft)) dims=2560x1536 headroom_mib=0.0 in_fft=0 psf_fft=0 inv_fft=0
```

## 共享校验器集成接线位

本模块不重复实现文件读写校验，已在 `src/engine/render/auto_bench.rs` 中 `let elapsed = start.elapsed();` 之后保留三处统一接线位（`raw` 与 `err_suffix`）：

1. **`Overview` 分支（`src/engine/render/auto_bench.rs:479-484`）**：`raw: &[u8] = image.as_raw()`，`768×461` `Rgba<u8>`（`1_416_192` 字节）。
2. **`ViewportRegions` 分支（`src/engine/render/auto_bench.rs:523-528`）**：`raw: &[u8] = image.as_raw()`，`640×480` `Rgba<u8>`（`1_228_800` 字节）。
3. **`Frame` 分支（`src/engine/render/auto_bench.rs:570-576`）**：`raw: &[f64] = image.as_raw()`，线性 sRGB `Rgb<f64>`（`dims[0] * dims[1] * 3` 个样本；小图为 `2560×1536×3 = 11_796_480`）。

将共享校验器返回的误差后缀写入 `err_suffix` 即可自动拼到输出行末尾。

## 已知局限

- **FFT 计数范围**：`in_fft` / `psf_fft` / `inv_fft` 读取自 `diffusion::ols_counters()`（线程局部 OLS 计数器）。当自动选路走 `DirectFft` 或多尺度预览路径时计为 `0`；若未来有 `Tiled` 案例同时满足 `workers > 1` 且子瓦片走 OLS，线程局部计数器不会汇总 Rayon 工作线程计数（当前 `tiled` 与 `tiled_*mp` 均为 `w=1`）。
- **生产 4 GiB 上限**：60MP 与 100MP 的全帧完成阶段超过 `FULL_FRAME_SCRATCH_BUDGET_BYTES = 4 GiB`，`export_60mp` / `export_100mp` 会按真实生产策略自动落到 `StagedCamera`。
- **无双阶段落盘案例**：当前默认场景仅开启相机**光学扩散**以保证同场景下 `FullFrame` / `StagedCamera` / `Tiled` 三路同图可比；双光学阶段（相机 + 放大机）分离落盘路径仍由 `tests.rs` 既有请求回归覆盖。
