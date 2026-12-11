# JumpBot v1.7.3 验证说明

## 版本整合与基线继承

`v1.7.3` 直接构建在 `v1.7.2`（`92515bc`，包含 PR #19–#29 的缩放窗口标定、遮挡悬浮窗识别、宽阴影瓶盖瞄准、单一中文离线安装程序及静默卸载快捷方式修复）之上，完整合入识别引擎加速、安全边界加固与控制台绘制/唤醒优化，并将工作区各可执行文件、`jumpbot --version`、Windows 资源版本信息（`FileVersion` / `ProductVersion`）及安装程序元数据统一更新为 `1.7.3`。

## 识别链路提速与等价性验证

- **纯 Rust AVX2 边缘与形态学链路**：`desktop/src/skin.rs` 采用纯 Rust AVX2 3×3 Sobel L1 + NMS + 滞后阈值 `canny_3x3_l1` 与 `LabView` 零拷贝通道视图；`desktop/src/skin/material.rs` 以位打包形态学/细节/积分图密度取代 OpenCV 临时矩阵；`desktop/vision/src/lib.rs` 结合纯色行跳过与 32 行并行 AVX2 Batcher 排序加速 `edge_medians`；`desktop/src/regions.rs` 与 `desktop/src/vision.rs` 引入零清零跨度链表 `blocks_spans_with` 与复用缓冲 `piece_with` / `stats_only_with`。
- **界面文本、按钮与运动采样加速**：`desktop/src/screen.rs` 将 `WorkPool` 升级为混合自旋等待、`cv2_threads` 默认设为 `1` 以避免与线程池嵌套竞争，`ButtonSpectra` 采用 AVX2 灰度转换与紧凑 `u32` 积分图，`ScreenText` 引入自适应 BGR Haar 级联，`motion_sample_into` 采用单遍 AVX2 双缓冲复用。
- **相对冻结版 `v1.7.2` 的 ABBA 基准对比（`--backend simd --repeat 9`）**：
  - 17 张主回归夹具（`n = 306`）：中位数 **`8.1283 ms -> 5.4553 ms`**（**-32.89%**，**1.49×**），p95 **`12.6618 ms -> 8.8350 ms`**（**-30.22%**），`decisions_match: true`，`mismatches: []`。
  - 3 张瓶盖阴影夹具含 `wide-shadow.png`（`n = 54`）：中位数 **`2.9091 ms -> 2.1380 ms`**（**-26.51%**，**1.36×**），p95 **`4.3964 ms -> 2.8217 ms`**（**-35.82%**），`decisions_match: true`，`mismatches: []`。
  - 全量 20 张夹具 `jumpbot-profile --backend simd --repeat 9`：**20/20 `mask_equal: true`**，各阶段中位数 `mask = 0.79 ms`、`detect = 5.16 ms`、`hud = 0.38 ms`、`button = 3.32 ms`、`state = 3.87 ms`、`motion_sample = 0.60 ms`。

## 安全、边界与界面加固

- **数值与缓冲区边界**：CUDA/OpenCL 掩膜上传增加 `checked_mul` / `checked_add` 与输入长度核验；`Config::validate` 校验 `top_bar_ratio` / `bottom_bar_ratio` 合法范围；`control.rs` 全部时间差改用 `saturating_duration_since`；`records.rs` 未知计数改用 `saturating_sub`；`platform.rs` 对 `GetWindowTextW`、`GetClassNameW` 返回值做非负上界钳制并在 `still_current` 增加 `IsWindow` 校验；`play.rs` 对 `hidden_piece_in_frames` 的缩放包围盒裁剪至画面边界并对 `mean_diff` 防零除；`vision.rs` 核验坐标非负后再转为 `usize`；`screen.rs` 的 `without_capture_outline` 校验非空有效帧。
- **控制台响应与绘制**：新增 `WorkerNotifier`（`WORKER_WAKE`）即时唤醒、延迟正中涟漪时长（`bullseye_at` / `visual_end`）、`GetWindowPlacement` 正常窗口尺寸持久化、`DwmSetWindowAttribute` 颜色去重、`LogTone` 预分类与 `LEDGER_WBUF` 零分配日志绘制、AVX2 2× 下采样（`downsample_2x_row_avx2`）及 `SelectObject` / `GetDC` / `CreatePen` 句柄防御。

## 静态检查与自动化测试范围

- 双特性 Clippy（`--workspace` 与 `--no-default-features`，`--all-targets --locked -- -D warnings`）：0 警告通过。
- 双特性 Release 测试（含桌面热键与无输入夹具 `ctrl_hotkey_and_no_input_fixture`）：库测试 68/68 通过、界面主测试 15/15 通过、`jumpbot-vision` / `jumpbot-dist` / `jumpbot-qa` 全部通过；`--no-default-features` 连续 30 轮并发压测 30/30 通过。
- 打包后将通过 `jumpbot-dist --verify`（含 `JUMPBOT_TEST_GUI=1` 打包界面自动化）、Win32 日志/分割条交互脚本及全量 SHA-256 清单核验。
