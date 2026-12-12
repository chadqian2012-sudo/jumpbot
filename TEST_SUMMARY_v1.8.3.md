# JumpBot v1.8.3 验证记录

源码候选已在同一局的实拍画面上连续完成 500 跳。第 305 跳瞄准了无灰点的白色瓶盖，三种遮挡都让程序停在该跳。发布文件的核验结果见[本版发布说明](https://github.com/chadqian2012-sudo/jumpbot/releases/tag/v1.8.3)。

## 七类特殊方块共用一份识别参数

PR #52 把七类方块的识别参数编入程序。实跑、模拟和单图识别共用对下一块平台的判断。单图输出给出识别到的类型和预期奖励。

PR #53 补上了纯白药瓶盖的判断。顶面没有中心灰点时，程序核对完整的椭圆盖沿、盖下的瓶颈和同轴蓝标。前后画面中棋子与瓶盖一同小幅移动、相对位置稳定时，才确认落点。

## 原图第 305 跳瞄在白盖上，三种遮挡都让程序暂停

2026 年 10 月 9 日的同一局保存了 500 对起跳图和落地图。候选从第 1 跳到第 500 跳在同一进程内顺序读取全部 1000 张原图。每跳各产生一个明确瞄点和一次内存模拟按压，中途暂停和重复按压均为零。

以实拍原图左上角为原点，第 305 跳瞄点为 (155, 490.5)。逐行量出的白盖顶面中心约为 (154.76, 490.43)，两者相距约 0.25 像素。

三组对照均从第 1 跳开始，只替换第 305 跳的起跳图。分别遮住顶面、保留白色中心但挡住右沿、遮掉整盖但保留蓝色瓶身。三组都完成前 304 跳，在第 305 跳各重读 40 次后自行暂停，该跳按压意图均为零。前 304 跳的瞄点、按压时长、识别重试和落地计分均与冻结版逐跳一致。落地画面取自历史实拍，实机命中率需另行测量。

## 3359 张历史截图按各自的版本基准对照

- PR #52 将 3583 个存档路径按图片内容去重，得到 3359 张图。与 v1.8.2 相比，两版都在相同的 3241 张图上找到了落点。其中 35 张的瞄点和按压时长有变化。
- PR #53 将最终候选与此前的冻结版逐张重新启动对照。在同一批 3359 张图上，记录的单图识别输出全部一致。连续回放另外保留了相邻画面之间的识别状态。

## 本地 Windows 测试验证了两种构建

版本号调整前的源码候选在本地 Windows 上运行了两种构建。默认功能构建通过 202 项、跳过 5 项。纯 CPU 构建通过 201 项、跳过 3 项。两次均为零失败。GitHub 对该候选的分支检查和 PR 检查也已通过，工作流使用的是测试版本 `0.0.0-ci`。

完整版和轻量版各提供安装 EXE 和免安装 ZIP。可选组件安装 EXE 允许选择加速组件。下载后可按文件名核对 SHA-256。[发布文件校验清单](https://github.com/chadqian2012-sudo/jumpbot/releases/download/v1.8.3/SHA256SUMS.txt)

## 附录列出对应源码和验证记录

- [特殊方块参数库](https://github.com/chadqian2012-sudo/jumpbot/blob/aa5ca1a03c289409aa545bcc71160aa8b0558f6f/desktop/src/special_blocks/parameters.json) · [PR #52 的历史原图对照](https://github.com/chadqian2012-sudo/jumpbot/pull/52)
- 冻结基准为 `3ce3d265`，最终识别候选为 `256cce60`。[PR #53 的回放、遮挡与单图对照](https://github.com/chadqian2012-sudo/jumpbot/pull/53)
- [第 304 跳落地原图](https://github.com/chadqian2012-sudo/jumpbot/blob/256cce606bde19e26612171630299c73c3a1e9d9/tests/fixtures/bottle-shadow/unmarked-arriving.png) · [第 305 跳起跳原图](https://github.com/chadqian2012-sudo/jumpbot/blob/256cce606bde19e26612171630299c73c3a1e9d9/tests/fixtures/bottle-shadow/unmarked-settled.png)
- [Windows 分支检查](https://github.com/chadqian2012-sudo/jumpbot/actions/runs/48896894800) · [Windows PR 检查](https://github.com/chadqian2012-sudo/jumpbot/actions/runs/48896903244)
