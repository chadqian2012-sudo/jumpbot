# JumpBot v1.7.4 验证说明

## 版本整合与基线继承

`v1.7.4` 直接构建在 `v1.7.3`（`9e4d90bc`，完整保留 `v1.7.2` PR #19–#29 及 `v1.7.3` 识别/安全/界面加固）之上，在不改动 `config.json` 任何安全阈值的前提下，完成四项核心性能优化并将工作区各可执行文件、`jumpbot --version`、Windows 资源版本信息（`FileVersion` / `ProductVersion`）及安装程序元数据统一更新为 `1.7.4`：

1. **按钮模板匹配加速（`desktop/src/screen.rs`）**：将 `Screen::button()` 的全分辨率 2D FFT 替换为 2×2 单元 Rank-1 SVD 降维 FFT + AVX2 全分辨率 `u32` 积分图 + 4 路 AVX2 `f64` 粗剪枝 + 精确 `f64` 正交 Tree-Haar 级联（最高 128 小波，检查点 `[4, 8, 16, 32, 64, 96, 128]`）+ 16 行轮询条带并行调度，数学上与直接 NCC 等价。
2. **金色/皮肤识别提速（`desktop/src/skin.rs`、`desktop/src/skin/material.rs`、`desktop/src/regions.rs`）**：保持 OpenCV `COLOR_BGR2Lab` 与 `COLOR_BGR2GRAY` 原样不变；新增 SSSE3 3 通道解交织 `split_lab_3ch_ssse3`、AVX2 16 像素幅值快跳与并行融合 `finalize_or4_row_avx2`、纯 Rust 凸包/面积/周长/凸多边形点测（周长按 OpenCV `f32` 段长累加 `f64` 精确对齐）、`recover_heads` 与 `sampled` 多头按确定性顺序并行、以及 `material.rs` 字节包围盒预滤、`Mask` 边界溢出早退、3 行滚动高斯细节与 O(1) 滚动列和密度；`regions.rs` 的 `Mask::piece_with` / `grow_with` / `erode_with` 增加空掩膜早退。
3. **运动采样与去重截图描边（`desktop/src/screen.rs`、`desktop/src/vision.rs`、`desktop/src/runtime.rs`、`desktop/src/play.rs`）**：`motion_sample_into` 升级为纵向优先融合 AVX2 + 栈缓冲与边界行缓存；`CaptureRows::outline_cleaned` 与 `Vision::outline_frame` 复用缓冲避免对已清理描边的缩放帧重复检测和整帧克隆。
4. **落地已稳定帧复用（`desktop/src/play.rs`）**：新增 `Landing::settled` 与 `settled_aim_seed`，仅在 `settle()` 已通过连续稳定落地确认（`supported == true` 且 `result == "landed"`）时对落地帧补全目标并作为下一跳的首次观测 `previous_aim`；下一跳仍采集新鲜实时帧并执行 `aim.confirmed(previous_aim, cfg)` 双帧一致校验，不修改 `config.json` 安全阈值，跳过一次多余采集、`acquire_poll_ms`（40 ms）等待与整帧 `state + detect`。

## 性能与等价性验证

- **相对冻结版 `v1.7.3` 的 ABBA 基准对比（`examples/compare.exe --backend simd --repeat 9`）**：
  - 17 张主回归夹具（`n = 306`）：中位数 **`5.9345 ms -> 4.9222 ms`**（**-17.06%**，**1.21×**），p95 **`7.7145 ms -> 6.0863 ms`**（**-21.11%**，**1.27×**），`decisions_match: true`，`mismatches: []`。
  - 3 张瓶盖阴影夹具含 `wide-shadow.png`（`n = 54`）：中位数 **`2.0993 ms -> 1.9701 ms`**（**-6.15%**），p95 **`2.7522 ms -> 2.3491 ms`**（**-14.65%**），`decisions_match: true`，`mismatches: []`。
- **全量 20 张夹具分阶段剖析（`jumpbot-profile --backend simd --repeat 9`）**：
  - **20/20 `mask_equal: true`**。
  - 各阶段中位数（区间）：`button = 1.471 ms`（`1.261–2.701 ms`）、`state = 2.305 ms`（`1.959–3.621 ms`）、`detect = 4.948 ms`（`1.705–5.890 ms`）、`motion_sample = 0.510 ms`（`0.304–0.560 ms`）、`mask = 0.964 ms`（`0.894–1.098 ms`）、`hud = 0.480 ms`（`0.356–0.589 ms`）。
  - 整帧 `state + detect` 中位数 **`7.182 ms`**（全量 `4.236–8.517 ms`；5 张紫色/瓶盖夹具中位数 `4.638 ms`，15 张金色/皮肤夹具中位数 `7.285 ms`）。

## 静态检查与自动化测试范围

- 双特性 Clippy（`--workspace` 与 `--no-default-features`，`--all-targets --locked -- -D warnings`）：0 警告通过。
- 双特性 Release 测试（含桌面热键与无输入夹具 `platform::tests::ctrl_hotkey_and_no_input_fixture`，以及新增的四角/1-LSB 按钮、边界/宽幅运动采样、`settled_aim_seed` 单元测试）：库测试 71/71 通过、界面主测试 15/15 通过、`jumpbot-vision`（1/1）、`jumpbot-dist`（3/3）、`jumpbot-qa`（6/6 单元 + 1/1 验收）全部通过；`--no-default-features` 连续 30 轮并发压测 30/30 通过。
- `config.json` 零改动；全部修改与新增源码/文档保持 UTF-8 无 BOM 与纯 LF（`CR == 0`）。
- 打包后将通过 `jumpbot-dist --verify`（含 `JUMPBOT_TEST_GUI=1` 打包界面自动化）、Win32 日志/分割条交互脚本及全量 SHA-256 清单核验。
