<p align="center">
  <img src="assets/spektrafilm-icon.png" alt="spektrafilmRs Logo" width="112" />
</p>

<h1 align="center">spektrafilmRs</h1>

**spektrafilmRs** 是一款基于真实厂商光谱数据与化学显影模型的开源桌面虚拟暗房，使用 **Rust** 与 **GPUI** 原生构建。

本项目独立实现了完整的端到端模拟摄影物理管线，成像数学模型、光谱校准数据与各阶段数值结果严格对齐 Andrea Volpato 的上游参考实现 [`spektrafilm`](https://github.com/andreavolpato/spektrafilm)（基准版本 `3bb2c2d`）。

---

## 核心特性

### 1. 端到端光谱暗房模拟
- **光谱上采样与胶片曝光**：采用 Hanatos 2025 光谱上采样与输入色域压缩，按每款胶片实测光谱感光度积分计算三层潜影曝光，支持相机曝光补偿（EV）与 **自动测光表**（界面提供中心加权／高光加权／全图平均 3 档常用测光，内核完整覆盖 7 种测光模式）。
- **化学显影与 DIR 偶合剂模型**：按负片与彩色反转片各自的密度特性曲线及层间／同层显影抑制偶合剂（DIR Couplers）矩阵生成 CMY 染料密度。
- **双输出路径（相纸印相 ／ 胶片直扫）**：
  - **相纸印相**：模拟 `TH-KG3` 放大机卤素光源穿过底片与黄／品红 CC 滤色头照射相纸，内置 `20 × 8` 组合中性滤色表与中灰自动曝光补偿；支持 **印相预闪（Preflash）** 与 **s023 三亚层相纸耦合伽马曲线形变／显影液耗竭**。
  - **胶片直扫**：针对彩色反转片与负片提供直接扫描路径，自动按材料参考观察光源（`D50` / `D55` / `K75P`）构建扫描矩阵。
- **扫描校准与输出色域映射**：支持扫描仪黑白点参考校正（自动维持中灰锚点）、**CAM16-UCS** 平滑色域与高光压缩，以及线性域 2D 高斯非锐化掩膜（USM）锐化。

### 2. 三阶段物理空间与质感效果
所有空间算子均按物理画幅尺度（`35mm` / `120` / `4×5` 或自定义毫米数）在原图坐标系下计算，预览、1∶1 局部细节与全尺寸导出无接缝对齐：
- **拍摄 · 乳剂**：
  - **镜头光学柔光滤镜**：精确 2D 实偶对称 FFT 卷积，内置 `Glimmerglass`、`Black Pro-Mist`、`Pro-Mist`、`CineBloom` 四大家族多尺度径向指数 PSF 与能量守恒暖外缘／冷内核光晕重分配；
  - **乳剂散射** 与 **多级背反射晕光**（区分强／弱防晕层与静帧／电影片基厚度）。
- **显影**：
  - **DIR 偶合剂空间扩散**（20 µm 高斯核 + 200 µm 指数长尾邻域效应）；
  - **胶片颗粒与三亚层染料云**（基于纯 Rust Philox4x32-10 坐标哈希随机引擎，跨图块与多线程逐比特确定性重现）。
- **印相**：
  - **放大机光学柔光滤镜**（作用于放大机线性曝光光强，高光向暗部晕染，与镜头柔光形成真实光学互补）；
  - **相纸表面眩光**（微表面反射模型）。

### 3. 专业输入、色彩管理与全尺寸导出
- **输入格式**：
  - **相机 RAW**：通过 LibRaw 支持 Bayer `DNG`、Canon `CR2`、Panasonic `RW2`，支持相机／日光／钨丝灯及自定义色温（`2500–10000 K`）与色调（`-100..+100`）白平衡；
  - **高动态与常规栅格图**：支持单层 `OpenEXR`（`f16` / `f32`，自动按 `chromaticities` 色适应转入工作空间）、8/16/32 位浮点 `TIFF`、`PNG`、`JPEG`；优先解析内嵌 RGB ICC，无配置图像支持手动指定 `sRGB`、`Linear sRGB` 或 `Linear ProPhoto RGB`。
- **导出格式与广色域**：
  - 格式：`TIFF 16位`、`TIFF 32位（线性浮点）`、`EXR 32位（ZIP16 无损线性）`、`JPEG`；
  - 输出色域：`sRGB`、`Display P3`、`Adobe RGB (1998)`、`Rec.2020`、`ProPhoto RGB`（自动内嵌对应 ICC 配置文件或 EXR 色度头）；
  - **EXIF 传递**：保留机型、镜头、曝光参数、时间与版权信息，并在导出时规范化重置 `Orientation = 1` 防止二次旋转。
- **显示器色彩管理**：支持加载 `.icc` / `.icm` 显示器校色文件，仅作用于画布显示通路，不影响底层模拟缓存与导出文件。

### 4. 非破坏性暗房工作流
- **构图与查看**：零拷贝 90° 无损旋转（左／右转 90°、180°）与多比例锁定裁切（自由、原比例、3∶2、4∶3、1∶1、16∶9 及横竖翻转）；画布支持适应窗口、1∶1 原像素流式／视口批量细节查看、滚轮定点缩放与原图对比。
- **历史、记录与预设**：
  - **128 步撤销／重做**：滑块拖拽自动合并为单步历史；
  - **单图编辑记录（`.spektrafilm.json`）**：完整保存原片路径（同目录优先相对路径，原片移动后支持交互式重新定位）、白平衡／输入解释、构图裁切、随机种子与全部暗房参数；
  - **跨图预设（`.spektrafilm-preset.json`）**：保存可复用的材料与暗房调色参数，支持按钮加载或直接拖入窗口应用。

---

## 内置胶片与印相材料目录

### 胶片（20 款）
| 类别 | 内置型号 |
| --- | --- |
| **彩色静帧负片（11 款）** | Kodak Portra 160 / Portra 400 / Portra 800 / Portra 800 (+1) / Portra 800 (+2) · Kodak Ektar 100 · Kodak Gold 200 · Kodak Ultramax 400 · Fujifilm Pro 400H · Fujifilm C200 · Fujifilm X-Tra 400 |
| **彩色电影负片（5 款）** | Kodak Vision3 50D / 250D / 200T / 500T · Kodak Verita 200D |
| **彩色反转正片（4 款）** | Fujifilm Provia 100F · Fujifilm Velvia 100 · Kodak Ektachrome 100 · Kodak Kodachrome 64 |

### 印相材料（8 款）
| 类别 | 内置型号 |
| --- | --- |
| **RA-4 彩色相纸（6 款）** | Kodak Portra Endura · Kodak Endura Premier · Kodak Supra Endura · Kodak Ektacolor Edge · Kodak Ultra Endura · Fujifilm Crystal Archive Type II |
| **电影拷贝正片（2 款）** | Kodak Vision 2383 · Kodak Vision Premier 2393 |

---

## 构建与运行

### 环境依赖
- **Rust 工具链**：Rust `1.85+`（Edition 2024）
- **C 编译与系统库**：C11 编译器、**LibRaw `0.22+`** 开发包，以及 GPUI 所需的平台图形／窗口开发库。

**Linux（以 Debian / Ubuntu 为例）**：
```bash
sudo apt install build-essential pkg-config libraw-dev \
  libwayland-dev libx11-xcb-dev libxkbcommon-x11-dev libvulkan-dev
```

**Windows（MSVC + vcpkg）**：
- 安装 Visual Studio C++ 生成工具（MSVC + Windows SDK）与 `vcpkg`；
- 通过 `vcpkg` 安装 LibRaw：`vcpkg install libraw:x64-windows`（并设置 `VCPKG_ROOT` 或 `LIBRAW_DIR` 环境变量）；
- 构建脚本 [src/photo/build.rs](src/photo/build.rs) 会自动发现 `LIBRAW_DIR` / `vcpkg` 中的头文件与 `raw_r.lib`（也可手动指定 `LIBRAW_INCLUDE_DIR`、`LIBRAW_LIB_DIR`、`LIBRAW_LIB_NAME`、`LIBRAW_STATIC`）。动态链接运行时请将 `raw_r.dll` 放在可执行文件同目录或 `PATH` 中。

设置 `LIBRAW_STATIC=1` 以静态链接 LibRaw。使用 `LIBRAW_DIR` 或 `vcpkg` 时，构建脚本会读取可用的 LibRaw `.pc` 文件。可通过 `LIBRAW_STATIC_LIBS=jpeg,lcms2,z,gomp` 补充依赖库，支持以逗号或空白分隔的库名，也支持 `-lfoo` 形式。

### 编译与启动
建议使用 `--release` 模式运行，以获得完整的多核并行与 SIMD 渲染性能：

```bash
# 编译并启动桌面暗房
cargo run --release --locked

# 启动时直接打开指定照片或单图编辑记录 (.spektrafilm.json)
cargo run --release --locked -- "/path/to/photo.dng"
cargo run --release --locked -- "/path/to/photo.spektrafilm.json"
```

也可以将照片、`.spektrafilm.json` 编辑记录或 `.spektrafilm-preset.json` 预设文件直接拖入已打开的应用窗口。

### 命令行批处理（无窗口模式）

```bash
cargo run --release --locked -- batch --help
cargo run --release --locked -- batch -r -p "film.spektrafilm-preset.json" -o "exports" "roll"
cargo run --release --locked -- batch -f exr -c display-p3 "photo.spektrafilm.json"
```

`batch` 可在没有图形会话的终端中运行（Windows 便携包同时提供无黑框双击入口 `spektrafilm-desktop.exe` 与同步终端入口 `spektrafilm.exe`，命令行批处理建议使用 `spektrafilm.exe batch ...`）。输入可为一张或多张照片、单图编辑记录或目录。目录扫描跳过隐藏项、预设和编辑记录，`-r` 递归扫描时在 `-o` 内保留相对子目录。默认导出 16 位 sRGB TIFF。未指定 `-o` 时，成片保存为同目录的 `原文件名-暗房.tiff`，指定 `-o` 时默认保留原文件名主干。用 `--suffix` 自定义后缀，用 `--overwrite` 允许替换已有成片。原片和本批已导出的成片始终受保护。

用 `-p` 将同一预设应用于多张照片，也可用 `--auto-exposure` 逐张测光。单图编辑记录使用记录内保存的完整配方，可指定格式、色域和输出目录。逐文件报告结果，全部成功时退出码为 `0`，有文件失败时为 `1`，用法、预设或空批次错误时为 `2`。

### 开发验证命令
```bash
cargo fmt --check
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
cargo build --release --locked
```

---

## 快捷键速查

| 快捷键 | 功能 |
| --- | --- |
| `Ctrl/Cmd + O` | 打开照片或 `.spektrafilm.json` 编辑记录 |
| `Ctrl/Cmd + S` | 全尺寸导出当前成片 |
| `Ctrl/Cmd + Z` | 撤销上一步编辑 |
| `Ctrl/Cmd + Shift + Z` / `Ctrl/Cmd + Y` | 重做下一步编辑 |
| `Space`（按住） | 临时切换查看原图，松开恢复成片 |
| `Ctrl/Cmd + 0` | 画布适应窗口 |
| `Ctrl/Cmd + 1` | 画布切换至 `1∶1` 原始像素比例 |
| `Ctrl/Cmd + +` / `Ctrl/Cmd + -` | 画布放大 ／ 缩小（亦支持鼠标滚轮定点缩放、拖拽平移） |
| `C` | 进入 ／ 退出裁切模式 |
| `Enter` / `Esc`（裁切模式下） | 应用裁切 ／ 取消裁切草稿 |
| **双击滑块轨道或数值** | 将该项参数一键复位为默认值 |
| `←` `↓` / `→` `↑` / `Home` / `End`（聚焦滑块时） | 按步长微调参数 ／ 跳至最小或最大值 |

---

## 目录结构

```text
src/
├── main.rs              # 桌面窗口与命令行入口分流
├── cli.rs               # 无窗口命令行参数解析与批量导出
├── engine.rs            # 光谱暗房主管线（胶片、放大机、直扫、校准与缓存键）
├── engine/
│   ├── calibration.rs   # 20 款胶片与 8 款印相材料的预校准光谱与 LUT 数据
│   ├── color_ref.rs     # 扫描仪黑白点参考校正与中灰曝光补偿
│   ├── diffusion.rs     # 镜头与放大机光学柔光滤镜（混合基数 2D R2C FFT + PSF 缓存）
│   ├── gamut.rs         # 5 种输出色域矩阵、CCTF 编码与 CAM16-UCS 色域压缩
│   ├── grain.rs         # 单层颗粒、3 亚层染料云与微结构采样
│   ├── metering.rs      # 测光模式与 7 种自动曝光测光算法
│   ├── morph.rs         # 相纸 s023 耦合伽马曲线形变与显影液耗竭求解
│   ├── rng.rs           # 坐标寻址确定性 Philox4x32-10 随机数生成器
│   └── spatial.rs       # 乳剂散射、多级晕光、DIR 偶合剂扩散与 USM 锐化（FIR + 并行 YVV）
├── photo.rs             # 图像导入、底片／细节多级缓存、视口批量渲染与原子导出
├── photo/
│   ├── raw.rs / libraw_bridge.c  # LibRaw 原生 RAW 解码与白平衡转换
│   ├── openexr.rs       # OpenEXR (f16/f32) 导入导出与色度适应
│   ├── display.rs       # 显示器 ICC 配置解析与画布 RGBA 色彩转换
│   └── exif.rs          # JPEG / TIFF / RAW EXIF 元数据读写与方向规范化
├── edit.rs              # 版本化单图编辑记录 (.spektrafilm.json) 与参数范围校验
├── edit/
│   ├── history.rs       # 128 步手势合并撤销／重做状态机
│   └── preset.rs        # 跨图预设 (.spektrafilm-preset.json) 读写与应用规则
└── ui/                  # GPUI 深色暗房界面（双 Tab 检查器、流式／批量画布、裁切器与异步加载队列）
```

---

## 致谢与许可证

- **物理模型与光谱校准致谢**：本项目的胶片／相纸物理模型、光谱数据与校准方法源自 Andrea Volpato 开发的 [`spektrafilm`](https://github.com/andreavolpato/spektrafilm)，并采用了 [hanatos](https://github.com/hanatos) 提出的 2025 光谱上采样方法。若在衍生项目、文章或作品中引用，请同时致谢上游 `spektrafilm` 项目。
- **开源许可证**：本项目遵循 **[GNU General Public License v3.0 only (GPL-3.0-only)](./LICENSE)** 开源发布。
