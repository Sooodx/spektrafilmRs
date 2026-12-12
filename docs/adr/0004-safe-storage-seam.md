# 安全存储以已解析写入目标为中心统一原子提交、原片保护与有界 JSON 读写

**安全存储**（`crate::storage`）收口跨模块分散的文件写入目标解析、原片防覆盖保护、输出认领冲突检测、同目录临时文件提交与有界 JSON 对象读写，消除 `batch → edit` 与 `contact_sheet → batch` 对底层文件原语的交叉借用。接口以不透明的已解析写入目标（`WriteTarget`：规范化父目录 + 严格校验的末级文件名，拒绝末尾 `/` 与 `/.`，且不规范化目标文件本身以保留覆盖无关符号链接目录项的语义）为核心，保证临时文件、图像导出 scratch 目录、保护检查与最终 `persist` 始终作用于同一目录项。底层 `same_file` 与 `FileIdentities` 隐藏为模块内部细节；单原片保护（编辑记录、预设与单图导出）在提交前执行实时文件身份复查，批量与接触印相使用 `ProtectedSources` 与完整封装的 `OutputClaims`（分离预认领 `claim`、已存在登记 `remember_existing` 与页间身份复查 `check_existing_identity`）。图像导出的取消状态机与 `ExportError` 映射仍保留在 `photo::encode::persist_export`，严格固定 `check_cancelled → encode → begin_commit → before_commit → persist` 顺序；`commit_file` 通过类型化 `CommitError` 仅将不覆盖模式下最终 `persist_noclobber` 的 `AlreadyExists` 映射为目标冲突。JSON 读写通过显式策略保留 `Pretty`/`Compact` 格式、`SymlinkPolicy::Follow`/`Reject`、尾随换行计入大小上限及调用方缺失文件/领域错误文案。UI 侧 `paths_match` 维持宽松路径匹配语义，不替换为基于 inode 的 `same_file`。

## Threat Model & Platform Limits

- 本模块面向常规本地文件系统误覆盖与并发导出冲突防护，不承诺对抗恶意并发篡改父目录的 TOCTOU 攻击（例如 `symlink_metadata` 到 `File::open` 之间或 `before_commit` 到 `persist` 之间被恶意替换）。
- `Durability::Sync` 仅保证临时文件本身 `sync_all()`，不同步父目录；`persist_noclobber` 在特定平台异常路径下受限于 `tempfile` 实现（并非在所有文件系统上均具备绝对原子性）。
- Unix 使用 `(dev, ino)` 身份快照与实时比较；Windows 依赖 `same-file` 重新打开路径比较身份（部分文件系统存在索引限制），且不通过全局小写化猜测不存在路径在大小写不敏感卷上的别名。

## Considered Options

- **直接搬迁现有裸函数（`same_file` / `FileIdentities` / `write_json`）到 `storage.rs`**：调用方仍需各自维护父目录规范化、文件名校验、`OutputClaims` 内部字段与提交顺序，容易继续漏掉单图导出的软链父目录或接触印相页间复查，故否决。
- **把 `EditRecord` / `EditPreset` / 单图导出统一切到初始化时快照的 `ProtectedSources`**：在初始化时原片缺失或随后被替换为新 inode 时会反向降低保护强度，故保留单原片实时身份复查，并与批量集合保护显式区分。
- **将 `ExportProgress` 取消状态机下沉进 `storage::commit_file`，或引入通用虚拟文件系统 trait**：前者把图像导出领域状态泄漏进底层存储，后者在本地文件场景下徒增抽象层（直接用 `tempfile::tempdir` + 可控回调即可完整测试），故否决。
