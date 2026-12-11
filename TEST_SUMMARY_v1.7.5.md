# JumpBot v1.7.5 验证说明

## 版本整合与基线继承

`v1.7.5` 基于 `v1.7.4`（`1ccbfa3a`）及其后续视觉优化提交 `4cf58859`（`perf/recognition-work`），整合 2026-12-02 至 2026-12-03 完成的底层视觉区域算法优化与桌面 Win32 界面交互/渲染升级，在不改动 `config.json` 任何安全阈值的前提下，将工作区各可执行文件、`jumpbot --version`、Windows 资源版本信息（`FileVersion = 1.7.5.0` / `ProductVersion = 1.7.5`）及安装程序元数据统一更新为 `1.7.5`：

1. **视觉连通域与闭孔填充优化（`desktop/src/regions.rs`，`4cf58859`）**：
   - `Mask::fill_holes_with` 改为通过 `self.invert()` 恢复前景并仅回填内部封闭孔洞片段，避免整块掩膜填满再清外部的冗余写入。
   - `Mask::connected_spans` 对延续连通片段直接继承首个上邻段根节点标签，仅在跨段桥接时执行并查集合并，减少 `parents` 扩张与冗余 `root()` 路径压缩。
2. **Win32 原生桌面控制台界面、交互与渲染升级（`desktop/src/main.rs`、`desktop/src/motion.rs`、`desktop/src/native.rs`、`desktop/src/painting.rs`）**：
   - **自绘后端下拉框与焦点规范**：推理后端选择升级为 `CBS_OWNERDRAWFIXED` / `ODT_COMBOBOX` 主题自绘下拉框（含展开态琥珀边框与翻转箭头）；所有可交互控件统一手型光标（`IDC_HAND`）；键盘焦点改为遵循 `UISF_HIDEFOCUS` 策略的琥珀斜切外框（`chamfered_outline`）替代系统虚线 `DrawFocusRect`。
   - **动画帧率、定时器与重绘节能**：在 240 Hz 高刷屏上将动画上限约束至 120 Hz；引入三态 `AnimateMode`（`Idle` / `Pulse` / `Active`），蓄力脉动期间按 20 ms 节拍运行而不占用 1 ms `HiResTimer`；`BackBuffer` / `DibSurface` 采用 512 px 量化容量增长，动画期间通过 `DiagramBuffer` 直绘快速路径减少二次 blit。
   - **窗口缩放与分割条流畅度**：`WM_SIZE` / 分割条拖拽新增 `fast_resize`（字号比例差阈值 `0.08` 才重建字体）与 `WM_TIMER` 2 落定精排（65/70 ms 落定并同步刷新缩放后的日志行高与水平滚动范围，松手 `end_drag` 立即恢复 2× 抗锯齿），`divider_dirty_pixels` 仅局部刷新分割条脏区；优化 `apply_log_extent`、自适应日志行距（大窗 +2 px、紧凑小窗 +1 px）并移除事件循环阻塞式 `RedrawWindow`。
   - **视觉细节与数字滚轮**：卡片边框统一为 1 px 锐利描边、复制反馈采用琥珀底色 `"已复制"`、滑块升级为同心斜切主题手柄、飞行轨迹升级为 7 点琥珀渐变与双环蓄力指示、`motion.rs` 优化 `is_countdown` 倒计时滚轮平滑度与非零初值起跳、精简启动日志格式。

## 性能与等价性验证

- **相对冻结版 `v1.7.4` 的 ABBA 基准对比（`examples/compare.exe --backend simd --repeat 9`）**：
  - 17 张主回归夹具（`n = 306`）：中位数 `3.1951 ms -> 3.2745 ms`（约 3.2 ms 量级波动范围内，其中高开销复杂夹具普遍下降 15%–27%），**`decisions_match: true`，`mismatches: []`**。
  - 3 张瓶盖阴影夹具含 `wide-shadow.png`（`n = 54`）：中位数 **`1.1757 ms -> 1.1287 ms`（-4.00%）**，p95 **`1.6837 ms -> 1.4370 ms`（-14.65%）**，**`decisions_match: true`，`mismatches: []`**。
- **全量 20 张夹具分阶段剖析（`jumpbot-profile --backend simd --repeat 9`）**：
  - **20/20 `mask_equal: true`**。
  - 各阶段中位数（区间）：`mask = 0.608 ms`（`0.456–0.870 ms`）、`detect = 3.485 ms`（`0.893–4.370 ms`）、`hud = 0.337 ms`（`0.268–0.403 ms`）、`button = 1.001 ms`（`0.729–1.555 ms`）、`state = 1.342 ms`（`1.106–1.938 ms`）、`motion_sample = 0.246 ms`（`0.221–0.291 ms`）。
  - 整帧 `state + detect` 中位数 **`4.698 ms`**（全量区间 `2.750–6.015 ms`）。

## 静态检查与自动化测试范围

- 双特性 Clippy（`--workspace` 与 `--no-default-features`，`--all-targets --locked -- -D warnings`）：**0 警告通过**。
- 双特性 Release 测试（含免沙箱实测桌面热键与无输入夹具 `platform::tests::ctrl_hotkey_and_no_input_fixture`）：库测试 **71/71** 通过、界面主测试 **15/15** 通过、`jumpbot-vision`（1/1）、`jumpbot-dist`（3/3）、`jumpbot-qa`（6/6 单元 + 1/1 验收）全部通过；`--no-default-features` 连续 30 轮并发压测 **30/30 通过**。
- `config.json` 零改动；全部修改与新增源码/文档保持 UTF-8 无 BOM 与纯 LF（`CR == 0`）。
- 打包后将通过 `jumpbot-dist --verify`（含 `JUMPBOT_TEST_GUI=1` 打包界面自动化）、Win32 日志/分割条交互脚本及全量 SHA-256 清单核验。
