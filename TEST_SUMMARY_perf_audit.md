# JumpBot 识别链路核验与加速验证说明（perf/audit-recognition）

## 基线与变更范围

本分支 `perf/audit-recognition` 基于冻结版 `v1.7.5`（`f19562ae13cc741276964c435c74124c0d1b895f`），在不改动 `config.json` 任何安全阈值的前提下，完成 7 个代码提交（`9f9384f` → `823e1a9`，共 16 个源码文件，+5,903 / -1,999 行）：

1. **缺陷修复与边界加固（`9f9384f`）**：
   - 修复 `regions.rs` `Mask::grow_with`/`erode_with` 大半径倍增与下溢边界；加固 `desktop/vision/src/lib.rs` `edge_medians`/`fit_vertex`、`vision.rs` `ClearOnDrop`/`find_dot_near`、`skin.rs` `split_lab_3ch`、`screen.rs` SIMD 包装与 `WorkPool`/`has_dark_center`/`ButtonTemplate::new`/`eval_exact_ncc`、`play.rs` 单锁 `Game::gate`/去重 `score()`/`hidden_piece_in_frames` 及桌面 UI `console.rs`/`native.rs`/`painting.rs` 边界问题。
2. **Masks + Regions + Vision 加速（`c9726ad`、`823e1a9`）**：
   - `masks_avx2.rs` 8 像素全背景快速跳过与条件 Hue 查表跳过；`masks.rs` 32 行动态工作窃取并行 `MaybeUninit<u8>` 写出与零拷贝上下描边清理；`regions.rs` 位图缓冲复用与 `grow_with` 有效行范围裁剪；`vision.rs` 单趟白点 ROI 扫描。
3. **金色皮肤 Canny、材质与纯 Rust 轮廓引擎（`1e999a6`、`3d51bd8`）**：
   - 16 像素 AVX2 灰度（与 OpenCV `COLOR_BGR2GRAY` 逐像素一致）、16 任务分带并行 Sobel + 无分支 16 像素 AVX2 NMS + 4 线程滞后阈值直写 `i8` 填充图；形态学单调性剪枝、AVX2 平面细节图与 `u16` 密度打包、动态并行 `sample_head` 确定性回放。
   - 新增纯 Rust 逐比特等价 `skin/contours.rs`（Suzuki-Abe 8 连通轮廓追踪 + OpenCV `LineIterator` 多边形填充），替换 `skin`/`material` 全部 OpenCV `find_contours`/`draw_contours` 调用。
4. **State / Button / HUD / 统一无锁线程池 / 实时帧复用（`c834d3f`、`74241a2`、`823e1a9`）**：
   - `has_dark_center` 16 像素 AVX2 向量化；`button()` 融合灰度+积分图、以 L1 分带前缀消除 Phase 1B、2 阶段连续行带 AVX2 部分点积级联（`PartialRowCascade`）替换 `GrayHaar`、`STRIP = 4` 动态工作窃取与双模板融合扫描；`ScreenText` SoA `u32` 8 路 AVX2 + `skin_title`/`new_record` 共享并集积分图；`score()` 全纯 Rust 零 FFI 流水线。
   - 64B 缓存行对齐单槽位无锁 `WorkPool` 在 `Screen`/`Vision`/`Masks`/`Skin` 间共享；`Capturer::capture_into` 与 `Frame::resized_for_recognition_into` 消除实时 `settle()` 与主循环的大块帧缓冲重复分配。

## 性能与等价性验证（`HEAD = 823e1a9`）

- **相对冻结版 `v1.7.5` 的 ABBA 基准对比（`examples/compare.exe --repeat 9`）**：
  - 17 张主回归夹具（`n = 306`）：中位数 **`7.1450 ms -> 4.9276 ms`（-31.0%）**，p95 **`9.6773 ms -> 7.3182 ms`（-24.4%）**，**`decisions_match: true`，`mismatches: []`**。
  - 3 张瓶盖阴影夹具（`n = 54`）：中位数 **`1.8555 ms -> 1.4620 ms`（-21.2%）**，p95 **`2.4296 ms -> 1.6797 ms`（-30.9%）**，**`decisions_match: true`，`mismatches: []`**。
- **全量 20 张夹具分阶段剖析（`jumpbot-profile --backend simd --repeat 9`）**：
  - **20 / 20 `mask_equal: true`**。
  - `hud_ms`（`score()`）降至 **`0.091–0.184 ms`**（相对 `0.41–0.54 ms` 提速 **3.5×–5×**）；`state_ms - button_ms` 降至 **`0.02–0.20 ms`**（下降 **80%–95%**）；P-core 热态 `button_ms` / `state_ms` 降至 **`1.26–1.89 ms`**。

## 静态检查、自动化测试与编码卫生

- 双特性 Clippy（`--workspace` 与 `--no-default-features`，`--all-targets --locked -- -D warnings`）：**0 警告通过**。
- 双特性 Release 测试：全工作区 **107/107 通过**（`jumpbot-desktop` 库 79/79 + 免沙箱 `platform::tests::ctrl_hotkey_and_no_input_fixture` 1/1、界面 15/15、`jumpbot-vision` 2/2、`jumpbot-dist` 3/3、`jumpbot-qa` 6/6 单元 + 1/1 验收）；`--no-default-features` 94/94 通过；连续 30 轮并发压测 **30/30 通过**。
- 全部修改与新增源码/文档保持 UTF-8 无 BOM 与纯 LF（`CR == 0`），`config.json` 零改动。
