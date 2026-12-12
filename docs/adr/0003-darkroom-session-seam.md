# 暗房会话采用无 GPUI 的类型化状态机接缝并统一胶卷编辑真值

**暗房会话**（`DarkroomSession`）将活动照片文档态（`photo`、`photo_session`、`encoding`、`settings`、`effect_seed`、`rotation`、`crop`、`metered_ev`、`custom_white_balance`、`history`、`missing_edit`、`load_error`）、加载队列（`LoadQueue`）与纯数据胶卷会话态（`Roll`、`revision`、`active_index`、`frame_edits`、`baseline`、`deferred_switch`、`warning`）收口为单一无 GPUI 依赖的深模块，彻底剥离原先混杂在 `RollSession` 中的 GPUI `ScrollHandle`、`ThumbnailCache`、`filmstrip_open` 与 `MetadataLane`。对外提供类型化状态变更方法与统一副作用清单（`SessionEffects`），由暗房 UI 壳层在单一适配器入口集中消费（触发后台解码、调用**预览调度器** `reconcile_preview`、重置画布取景、滚动定位活动帧、持久化星标元数据）。`LoadQueue` 隐藏在**暗房会话**内部并显式注入 `Instant`，使 `DeferredSwitch`、防抖与重载流程可完全 `in-process` 确定性测试；同时由**暗房会话**统一提供 `is_frame_edited` 与 `per_frame_overrides` 作为单一真值，消除底片条角标与批量导出覆盖之间的分叉。

## Considered Options

- **单入口 `dispatch(SessionCommand)` 巨型枚举**：将 25+ 种参数各异的暗房编辑、历史、胶卷与加载操作塞入同一枚举会膨胀调用与模式匹配样板，且不如类型化方法直观，故否决。
- **让 `DarkroomSession<Img>` 泛型化以持有解码 `RenderImage`**：`LoadedPhoto` 本身已无任何 GPUI 类型，解码附带的默认原图只需在 `finish_load` 报告 `accepted_photo` 时由壳层直接转交**预览调度器**，无需给整个会话模块引入图像泛型，故否决。
- **保留 `Darkroom` 直接操作 `LoadQueue` 与 `RollSession.frame_edits`**：会继续维持 `Darkroom` ↔ `RollSession` ↔ `LoadQueue` 的循环握手与底片条/导出两处编辑态真值分叉，无法 `in-process` 验证 `DeferredSwitch`，故否决。
