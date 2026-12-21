use crate::motion::{
    anticipation_dip, ease_in_out_cubic, flight_tilt, landing_squash, safe_powf, spring_curve,
    tile_dip_curve,
};
use serde_json::Value;
use std::{
    collections::VecDeque,
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    pub along: f32,
    pub lift: f32,
    pub squash: f32,
    pub lean: f32,
    pub tilt: f32,
    pub tile_dip: f32,
    pub camera: f32,
    pub target_tile: i32,
    pub flight_progress: f32,
    pub landing_energy: f32,
}

impl Default for Pose {
    fn default() -> Self {
        Self {
            along: 0.0,
            lift: 0.0,
            squash: 0.0,
            lean: 0.0,
            tilt: 0.0,
            tile_dip: 0.0,
            camera: 0.0,
            target_tile: 1,
            flight_progress: 0.0,
            landing_energy: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Jump {
    pub started: Instant,
    from_pawn: f32,
    from_lift: f32,
    from_squash: f32,
    from_lean: f32,
    from_tilt: f32,
    from_dip: f32,
    from_cam: f32,
    pub to: i32,
    pub score_delta: i32,
    pub combo: u32,
    pub bullseye: bool,
    pub bullseye_at: Option<Instant>,
}

impl Jump {
    pub const FLIGHT_DURATION: Duration = Duration::from_millis(340);
    pub const TOTAL_DURATION: Duration = Duration::from_millis(800);
    pub const BULLSEYE_DURATION: Duration = Duration::from_millis(580);

    pub fn next(previous: Option<Self>, now: Instant) -> Self {
        match previous {
            None => Self {
                started: now,
                from_pawn: 0.0,
                from_lift: 0.0,
                from_squash: 0.0,
                from_lean: 0.0,
                from_tilt: 0.0,
                from_dip: 0.0,
                from_cam: 0.0,
                to: 1,
                score_delta: 0,
                combo: 0,
                bullseye: false,
                bullseye_at: None,
            },
            Some(prev) => {
                let p = prev.pose(now);
                Self {
                    started: now,
                    from_pawn: p.camera + p.along,
                    from_lift: p.lift,
                    from_squash: p.squash,
                    from_lean: p.lean,
                    from_tilt: p.tilt,
                    from_dip: p.tile_dip,
                    from_cam: p.camera,
                    to: prev.to + 1,
                    score_delta: 0,
                    combo: 0,
                    bullseye: false,
                    bullseye_at: None,
                }
            }
        }
    }

    #[cfg(test)]
    pub fn with_bullseye(mut self, bullseye: bool) -> Self {
        self.score_delta = if bullseye { 2 } else { 1 };
        self.combo = u32::from(bullseye);
        self.bullseye = bullseye;
        self.bullseye_at = bullseye.then_some(self.started + Self::FLIGHT_DURATION);
        self
    }

    pub fn flight_duration(self) -> Duration {
        Self::FLIGHT_DURATION
    }

    #[cfg(test)]
    pub fn duration(self) -> Duration {
        Self::TOTAL_DURATION
    }

    pub fn bullseye_ripple_start(self) -> Option<Instant> {
        let at = self.bullseye_at?;
        Some(at.max(self.started + Self::FLIGHT_DURATION))
    }

    pub fn visual_end(self) -> Instant {
        let base = self.started + Self::TOTAL_DURATION;
        self.bullseye_ripple_start()
            .map_or(base, |t| base.max(t + Self::BULLSEYE_DURATION))
    }

    pub fn rest(self) -> Pose {
        Pose {
            along: 0.0,
            lift: 0.0,
            squash: 0.0,
            lean: 0.0,
            tilt: 0.0,
            tile_dip: 0.0,
            camera: self.to as f32,
            target_tile: self.to + 1,
            flight_progress: 0.0,
            landing_energy: 0.0,
        }
    }

    pub fn pose(self, now: Instant) -> Pose {
        let elapsed = now.saturating_duration_since(self.started).as_secs_f32();
        let total = Self::TOTAL_DURATION.as_secs_f32();
        if elapsed >= total {
            return self.rest();
        }
        let flight_s = Self::FLIGHT_DURATION.as_secs_f32();
        let pan_s = total - flight_s;
        let f = (elapsed / flight_s).clamp(0.0, 1.0);
        let smooth = ease_in_out_cubic(f);
        let u = (1.0 - safe_powf((1.0 - smooth).max(0.0), 1.16)).clamp(0.0, 1.0);
        let air_f = safe_powf(f, 0.86);
        let air = 4.0 * air_f * (1.0 - air_f);
        let to_f = self.to as f32;
        let dist = (to_f - self.from_pawn).abs().min(1.5);
        let pawn_world = self.from_pawn + (to_f - self.from_pawn) * u;
        let lift = self.from_lift * (1.0 - u) + (0.32 - self.from_lift).max(0.0) * dist * air;

        // Pre-launch anticipation coil, athletic takeoff elongation, apex weightlessness,
        // pre-contact reach, and spring-damped touchdown compression & recovery.
        let post_s = (elapsed - flight_s).max(0.0);
        let flight_squash = if f < 1.0 {
            let antic = 0.14 * anticipation_dip(f);
            let launch_t = ((f - 0.06) / 0.44).clamp(0.0, 1.0);
            let launch = -0.26 * safe_powf((std::f32::consts::PI * launch_t).sin().max(0.0), 1.2);
            let pre_land = -0.10
                * (std::f32::consts::PI * ((f - 0.72) / 0.28).clamp(0.0, 1.0))
                    .sin()
                    .max(0.0);
            antic + launch + pre_land
        } else {
            0.0
        };
        let squash = self.from_squash * (1.0 - u) + flight_squash + landing_squash(post_s);

        // Subtle forward lean and rotational flight tilt on climb, leveling at apex,
        // and slight brace before touchdown.
        let flight_lean = if f < 1.0 {
            let climb = 0.24 * (std::f32::consts::PI * (f / 0.64).min(1.0)).sin().max(0.0);
            let brace = -0.09
                * (std::f32::consts::PI * ((f - 0.64) / 0.36).clamp(0.0, 1.0))
                    .sin()
                    .max(0.0);
            climb + brace
        } else {
            0.0
        };
        let lean = self.from_lean * (1.0 - u) + flight_lean;
        let tilt = self.from_tilt * (1.0 - u) + if f < 1.0 { flight_tilt(f) } else { 0.0 };

        // Tactile spring depression on the landed tile upon contact.
        let tile_dip = self.from_dip * (1.0 - u) + tile_dip_curve(post_s);

        // Critically-damped spring camera follow immediately upon landing so ground recedes monotonically.
        let base_cam = (self.to - 1) as f32;
        let camera = if elapsed < flight_s {
            self.from_cam + (base_cam - self.from_cam) * u
        } else {
            let norm = spring_curve(pan_s, 0.40, 1.0).max(1e-4);
            let ease = (spring_curve(post_s, 0.40, 1.0) / norm).clamp(0.0, 1.0);
            base_cam + ease
        };
        let target_tile = if elapsed < flight_s {
            self.to
        } else {
            self.to + 1
        };
        let landing_energy = if post_s > 0.0 {
            let decay = 1.0 - (post_s / 0.38).clamp(0.0, 1.0);
            (decay * decay).clamp(0.0, 1.0)
        } else {
            0.0
        };
        Pose {
            along: pawn_world - camera,
            lift,
            squash,
            lean,
            tilt,
            tile_dip,
            camera,
            target_tile,
            flight_progress: f,
            landing_energy,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Idle,
    Live,
    Selftest,
    Stopping,
}
pub struct Console {
    pub ready: bool,
    pub mode: Mode,
    pub phase: String,
    pub notice: String,
    pub status: Value,
    pub pending: Option<u64>,
    pub observed: Instant,
    pub logs: VecDeque<String>,
    pub log_sequence: u64,
    pub log_epoch: u64,
    pub landed: Option<Jump>,
}
impl Console {
    pub fn new(error: Option<String>) -> Self {
        Self {
            ready: error.is_none(),
            mode: Mode::Idle,
            phase: "idle".into(),
            notice: error.unwrap_or_default(),
            status: Value::Null,
            pending: None,
            observed: Instant::now(),
            logs: VecDeque::new(),
            log_sequence: 0,
            log_epoch: 0,
            landed: None,
        }
    }
    pub fn started(&mut self, test: bool) {
        let next_epoch = self.log_epoch.wrapping_add(1);
        *self = Self::new(None);
        self.log_epoch = next_epoch;
        self.phase = if test { "selftest" } else { "starting" }.into();
        self.mode = if test { Mode::Selftest } else { Mode::Live };
    }
    pub fn primary_enabled(&self) -> bool {
        match self.mode {
            Mode::Idle => self.ready,
            Mode::Live => {
                self.pending.is_none()
                    && self.status["hotkey_registered"] == true
                    && self.status["control_generation"].is_u64()
                    && !matches!(
                        self.phase.as_str(),
                        "starting" | "stopped" | "stopping" | "pausing" | "resuming"
                    )
            }
            _ => false,
        }
    }
    pub fn is_charging(&self) -> bool {
        self.mode == Mode::Live
            && (self.phase == "playing"
                || (self.phase == "acquiring" && self.status["game_state"] == "playing"))
    }
    pub fn primary_label(&self) -> &str {
        match (self.mode, self.phase.as_str()) {
            (Mode::Idle, _) => "启动脚本",
            (_, "paused") => "恢复运行",
            _ => "暂停运行",
        }
    }
    pub fn update(&mut self, s: Value) {
        self.observed = Instant::now();
        if self.pending != s["control_generation"].as_u64() {
            self.pending = None;
        }
        if s["hotkey_error"].as_str().is_some_and(|v| !v.is_empty())
            && s["hotkey_error"] != self.status["hotkey_error"]
        {
            self.notice = "暂停快捷键无法注册。请停止脚本，释放快捷键后再启动。".into();
        }
        if matches!(self.mode, Mode::Live | Mode::Stopping) {
            let phase = s["state"].as_str().unwrap_or("starting");
            if s["state"] != self.status["state"]
                || s["stop_reason"] != self.status["stop_reason"]
                || s["window"]["hwnd"] != self.status["window"]["hwnd"]
                || s["window"]["pid"] != self.status["window"]["pid"]
            {
                let message = match phase {
                    "waiting_window" | "capture_blocked" | "blocked_modal" | "result_pending"
                    | "unrecognized_dark" => s["stop_reason"].as_str().unwrap_or(""),
                    "paused" => "已暂停，可以切换窗口。",
                    "resuming" => "正在恢复，重新确认游戏画面。",
                    "countdown" => "已找到游戏窗口，准备开始。",
                    _ => "",
                };
                if !message.is_empty() {
                    let window = &s["window"];
                    if matches!(phase, "waiting_window" | "countdown" | "resuming")
                        && window.is_object()
                    {
                        if !window["hwnd"].is_null() {
                            self.log(format!(
                                "{message} 窗口 {}，进程 {}",
                                window["hwnd"], window["pid"]
                            ))
                        } else {
                            self.log(format!("{message} 进程 {}", window["pid"]))
                        }
                    } else {
                        self.log(message.to_owned())
                    }
                }
            }
            if s["mask_backend"] != self.status["mask_backend"] {
                if let Some(backend) = s["mask_backend"].as_str().filter(|b| *b != "pending") {
                    self.log(format!("本轮实际识别后端：{backend}"));
                }
            }
            if phase == "starting"
                || matches!(s["game_state"].as_str(), Some("game_over" | "start_page"))
            {
                self.landed = None;
            }
            if s["jump_uid"].is_string() && s["jump_uid"] != self.status["jump_uid"] {
                let prev_score = self.status["score"].as_i64();
                let next_score = s["score"].as_i64();
                let score = next_score.map_or_else(|| "待判定".to_owned(), |v| v.to_string());
                let result = match s["last_result"].as_str() {
                    Some("landed") => {
                        if let Some(j) = self.landed.as_mut() {
                            if let (Some(prev), Some(next)) = (prev_score, next_score) {
                                j.score_delta = (next - prev).clamp(0, i32::MAX as i64) as i32;
                            }
                            // Bonuses also change the score. Only the worker confirms a center hit.
                            if s["hits"].as_u64().unwrap_or_default()
                                > self.status["hits"].as_u64().unwrap_or_default()
                            {
                                j.combo = s["streak"].as_u64().unwrap_or_default() as u32;
                                j.bullseye = true;
                                j.bullseye_at = Some(self.observed);
                            }
                        }
                        "已落地"
                    }
                    Some("dead") => "本局结束",
                    _ => "落点待判定",
                };
                self.log(format!(
                    "第 {} 跳　{}　分数 {}　蓄力 {:.0} ms",
                    s["last_index"],
                    result,
                    score,
                    s["last_hold_ms"].as_f64().unwrap_or_default()
                ));
            }
            if self.mode == Mode::Live && phase != self.phase {
                if phase == "landing" {
                    self.landed = Some(Jump::next(self.landed, self.observed));
                }
                self.phase = phase.into();
            }
        }
        self.status = s;
    }
    pub fn log(&mut self, s: String) {
        if s.is_empty() || self.logs.back() == Some(&s) {
            return;
        }
        if self.logs.len() == 60 {
            self.logs.pop_front();
        }
        self.logs.push_back(s);
        self.log_sequence += 1;
    }
    pub fn elapsed(&self, now: Instant) -> Option<f64> {
        self.status["active_elapsed_s"].as_f64().map(|base| {
            base + if self.status["elapsed_running"] == true {
                now.saturating_duration_since(self.observed).as_secs_f64()
            } else {
                0.
            }
        })
    }
    pub fn exited(&mut self, test: bool, ok: bool, code: Option<i32>, stderr: Option<&str>) {
        self.mode = Mode::Idle;
        self.pending = None;
        if let Some(v) = self.elapsed(Instant::now()) {
            self.status["active_elapsed_s"] = v.into();
        }
        if self.status.is_object() {
            self.status["elapsed_running"] = false.into();
        }
        self.phase = if test { "idle" } else { "stopped" }.into();
        if test {
            self.notice = if ok {
                "CPU 无输入自检通过。"
            } else {
                "自检失败。请查看运行日志。"
            }
            .into();
        } else {
            let reason = self.status["stop_reason"]
                .as_str()
                .filter(|s| self.status["state"] == "stopped" && !s.is_empty());
            if let (true, Some(reason)) = (ok, reason) {
                self.notice.clear();
                self.log(reason.to_owned());
            } else {
                let code = code.map_or_else(|| "未知".into(), |n| n.to_string());
                self.notice = match (reason, stderr) {
                    (None, Some(line)) if !ok => {
                        format!("脚本退出（代码 {code}），最后一条错误输出：{line}")
                    }
                    _ => format!(
                        "脚本退出（代码 {code}）：{}",
                        reason.unwrap_or("未收到停止原因。")
                    ),
                };
                self.log(self.notice.clone());
            }
        }
    }
    pub fn labels(&self) -> (&str, &str) {
        match self.phase.as_str() {
            "idle" => ("待机", "启动后会等待你手动打开小游戏。"),
            "waiting_window" => (
                match self.status["game_state"].as_str() {
                    Some("waiting_focus") => "等待切回游戏",
                    Some("multiple_windows") => "请选择游戏窗口",
                    _ => "等待游戏窗口",
                },
                self.status["stop_reason"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .unwrap_or("请在微信里手动打开「跳一跳」。"),
            ),
            "countdown" => ("启动倒计时", "倒计时结束后开始识别画面。"),
            "resuming" => ("正在恢复", "正在重新确认游戏画面。"),
            "paused" => (
                "已暂停",
                self.status["landing_pause_reason"]
                    .as_str()
                    .unwrap_or("现在可以切换窗口。"),
            ),
            "pausing" => ("正在暂停", "正在等待当前按压结束。"),
            "playing" => ("运行中", "正在识别棋子与目标。"),
            "acquiring" => match self.status["game_state"].as_str() {
                Some("missing_piece") => ("未找到棋子", "已连接游戏，正在重新识别棋子。"),
                Some("missing_target") => ("未确认落点", "已找到棋子，正在确认下一块平台。"),
                Some("waiting_new_board") => ("等待新棋盘", "画面仍停在上一局，等待新棋盘出现。"),
                Some("start_page" | "game_over") => ("等待开局", "正在确认开始或重玩按钮。"),
                _ => ("正在识别", "正在核对棋子和落点。"),
            },
            "landing" => ("正在核对落点", "本次按压已释放，正在读取落点。"),
            "capture_blocked" => (
                "无法读取画面",
                self.status["stop_reason"]
                    .as_str()
                    .unwrap_or("请检查游戏窗口是否完整可见。"),
            ),
            "blocked_modal" => ("皮肤提示", "请在游戏中关闭获得新皮肤提示。"),
            "result_pending" => ("等待重玩按钮", "本局已结束，按钮出现后会继续。"),
            "unrecognized_dark" => (
                "正在核对暗色画面",
                "尚未确认可跳跃的目标，正在重新读取画面。",
            ),
            "dead" => ("本局结束", "正在处理游戏结束画面。"),
            "stopped" if self.mode == Mode::Idle && !self.notice.is_empty() => {
                ("已停止", &self.notice)
            }
            "stopped" => (
                "已停止",
                self.status["stop_reason"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .unwrap_or("可启动下一轮。"),
            ),
            "stopping" => ("正在停止", "等待脚本释放鼠标并退出。"),
            "selftest" => ("正在自检", "自检使用合成画面。"),
            _ => ("正在启动", "正在加载配置与识别后端。"),
        }
    }
    pub fn last_hold_ms(&self) -> Option<f64> {
        self.status["last_hold_ms"]
            .as_f64()
            .filter(|v| v.is_finite() && *v > 0.0)
    }

    pub fn last_dist_px(&self) -> Option<f64> {
        self.status["last_dist_px"]
            .as_f64()
            .filter(|v| v.is_finite() && *v > 0.0)
    }

    pub fn gain_k(&self) -> Option<f64> {
        self.status["k"]
            .as_f64()
            .filter(|v| v.is_finite() && *v > 0.0)
    }

    pub fn combo_streak(&self) -> u32 {
        match self.mode {
            Mode::Live => self.status["streak"].as_u64().unwrap_or_default() as u32,
            _ => 0,
        }
    }

    pub fn telemetry_summary(&self) -> Option<String> {
        if self.mode != Mode::Live {
            return None;
        }
        let hold = self.last_hold_ms();
        let dist = self.last_dist_px();
        let k = self.gain_k();
        if hold.is_none() && dist.is_none() && k.is_none() {
            return None;
        }
        let streak = self.combo_streak();
        Some(if let Some(hold) = hold {
            if streak >= 2 {
                format!("蓄力 {hold:.0} ms · 连击 ×{streak}")
            } else if let Some(k) = k {
                format!("蓄力 {hold:.0} ms · k {k:.2}")
            } else if let Some(dist) = dist {
                format!("蓄力 {hold:.0} ms · {dist:.0} px")
            } else {
                format!("蓄力 {hold:.0} ms")
            }
        } else if let Some(dist) = dist {
            if streak >= 2 {
                format!("距离 {dist:.0} px · 连击 ×{streak}")
            } else if let Some(k) = k {
                format!("距离 {dist:.0} px · k {k:.2}")
            } else {
                format!("距离 {dist:.0} px")
            }
        } else {
            let k = k?;
            if streak >= 2 {
                format!("k {k:.2} · 连击 ×{streak}")
            } else {
                format!("k {k:.2}")
            }
        })
    }

    pub fn window(&self) -> String {
        if self.phase == "paused" {
            return "已暂停采集".into();
        }
        if self.phase == "waiting_window" && self.status["game_state"] == "multiple_windows" {
            return "多个窗口待选择".into();
        }
        let w = &self.status["window"];
        let Some(title) = w["title"]
            .as_str()
            .filter(|_| !matches!(self.phase.as_str(), "starting" | "stopped"))
        else {
            return "窗口未连接".into();
        };
        if let Some([x, y, r, b]) = w["client"]
            .as_array()
            .map(|a| a.iter().filter_map(Value::as_i64).collect::<Vec<_>>())
            .as_deref()
        {
            format!("{title}  /  {} × {}", r - x, b - y)
        } else {
            title.into()
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoticeTone {
    Success,
    Alert,
    Info,
}

impl NoticeTone {
    pub fn classify(text: &str) -> Self {
        if text.contains("失败")
            || text.contains("缺少")
            || text.contains("退出")
            || text.contains("无法")
            || text.contains("断开")
            || text.contains("冲突")
        {
            Self::Alert
        } else if text.contains("通过") || text.contains("完成") || text.contains("已恢复") {
            Self::Success
        } else {
            Self::Info
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShortcutPair<'a> {
    pub key: &'a str,
    pub action: &'a str,
}

pub fn parse_shortcuts(text: &str) -> Vec<ShortcutPair<'_>> {
    text.split('/')
        .filter_map(|segment| {
            let trimmed = segment.trim();
            if trimmed.is_empty() {
                return None;
            }
            match trimmed.split_once(char::is_whitespace) {
                Some((key, action)) => Some(ShortcutPair {
                    key: key.trim(),
                    action: action.trim(),
                }),
                None => Some(ShortcutPair {
                    key: trimmed,
                    action: "",
                }),
            }
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LogicalRect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

impl LogicalRect {
    pub const fn new(x: i32, y: i32, w: i32, h: i32) -> Self {
        Self { x, y, w, h }
    }

    pub const fn right(self) -> i32 {
        self.x + self.w
    }

    pub const fn bottom(self) -> i32 {
        self.y + self.h
    }

    #[cfg(test)]
    pub const fn intersects(self, other: Self) -> bool {
        self.w > 0
            && self.h > 0
            && other.w > 0
            && other.h > 0
            && self.x < other.right()
            && self.right() > other.x
            && self.y < other.bottom()
            && self.bottom() > other.y
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetricsFooterLayout {
    pub rule_y: i32,
    pub backend_label: LogicalRect,
    pub backend_chip: LogicalRect,
    pub kernel_label: LogicalRect,
    pub kernel_chip: LogicalRect,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetricsBodyLayout {
    pub score_caption: LogicalRect,
    pub score_value: LogicalRect,
    pub rows_top: i32,
    pub row_step: i32,
    pub row_label_w: i32,
    pub row_value_x: i32,
    pub row_value_w: i32,
    pub footer: MetricsFooterLayout,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ControlsLayout {
    pub backend_label: LogicalRect,
    /// Uses Win32 `CBS_DROPDOWNLIST` dropdown extent (`h = 180`); collapsed box height matches `daemon_check.h`.
    pub backend_combo: LogicalRect,
    pub daemon_check: LogicalRect,
    pub primary_btn: LogicalRect,
    pub stop_btn: LogicalRect,
    pub check_btn: LogicalRect,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ActivityHeaderLayout {
    pub title: LogicalRect,
    pub subtitle: LogicalRect,
    pub copy_btn: LogicalRect,
    pub smaller_btn: LogicalRect,
    pub larger_btn: LogicalRect,
    pub rule_y: i32,
    pub ledger: LogicalRect,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StatusHeaderLayout {
    pub phase_badge: LogicalRect,
    pub phase_note: LogicalRect,
    pub diagram: LogicalRect,
    pub footer_rule_y: i32,
    pub countdown: LogicalRect,
    pub conn_dot: LogicalRect,
    pub window_label: LogicalRect,
    pub telemetry: LogicalRect,
    pub show_telemetry: bool,
}

pub fn metrics_footer_layout(
    right_x: i32,
    right_width: i32,
    right_split: i32,
) -> MetricsFooterLayout {
    let pad = 18;
    let inner_x = right_x + pad;
    let inner_r = right_x + right_width - pad;
    let usable = (inner_r - inner_x).max(160);
    let label_w = 54;
    let lbl_gap = 6;
    let col_gap = if usable >= 280 { 12 } else { 10 };
    let chips_w = (usable - 2 * label_w - 2 * lbl_gap - col_gap).max(72);

    // Favor the backend chip slightly on tight widths ("CPU SIMD" / "等待首帧") while
    // capping chip widths on wide panels and flush-anchoring the kernel chip to the right rail.
    let max_backend_w = (chips_w * 56 / 100).max(36);
    let max_kernel_w = (chips_w - max_backend_w).max(36);
    let backend_chip_w = max_backend_w.min(126);
    let kernel_chip_w = max_kernel_w.min(104);

    let rule_y = right_split - 50;
    let row_y = right_split - 43;
    let row_h = 24;

    let backend_label = LogicalRect::new(inner_x, row_y, label_w, row_h);
    let backend_chip =
        LogicalRect::new(backend_label.right() + lbl_gap, row_y, backend_chip_w, row_h);
    let kernel_chip_x =
        (inner_r - kernel_chip_w).max(backend_chip.right() + col_gap + label_w + lbl_gap);
    let kernel_label =
        LogicalRect::new(kernel_chip_x - lbl_gap - label_w, row_y, label_w, row_h);
    let kernel_chip = LogicalRect::new(kernel_chip_x, row_y, kernel_chip_w, row_h);

    MetricsFooterLayout {
        rule_y,
        backend_label,
        backend_chip,
        kernel_label,
        kernel_chip,
    }
}

pub fn metrics_body_layout(
    right_x: i32,
    right_width: i32,
    top: i32,
    right_split: i32,
) -> MetricsBodyLayout {
    let footer = metrics_footer_layout(right_x, right_width, right_split);
    let pad = 18;
    let inner_x = right_x + pad;
    let inner_r = right_x + right_width - pad;
    let inner_w = (inner_r - inner_x).max(120);

    let score_caption = LogicalRect::new(inner_x, top + 58, inner_w, 18);
    let score_y = score_caption.bottom() + 2;
    let avail = (footer.rule_y - score_y).max(128);
    let score_gap = if avail >= 220 {
        10
    } else if avail >= 165 {
        6
    } else {
        4
    };
    let score_h = (avail * 35 / 100)
        .clamp(54, 72)
        .min((avail - score_gap - 84).max(52));
    let score_value = LogicalRect::new(inner_x, score_y, inner_w, score_h);

    let rows_top = score_value.bottom() + score_gap;
    let row_step = ((footer.rule_y - rows_top) / 4).max(20);
    let row_gutter = 8;
    let row_label_w = ((inner_w - row_gutter) * 44 / 100).max(56);
    let row_value_x = inner_x + row_label_w + row_gutter;
    let row_value_w = (inner_r - row_value_x).max(60);

    MetricsBodyLayout {
        score_caption,
        score_value,
        rows_top,
        row_step,
        row_label_w,
        row_value_x,
        row_value_w,
        footer,
    }
}

pub fn controls_layout(left_width: i32, left_split: i32, window_h: i32) -> ControlsLayout {
    let body = left_split + 12;
    let card_bottom = window_h - 24;
    let card_h = (card_bottom - body).max(158);
    let extra = (card_h - 158).max(0);

    let top_pad = (extra / 4).min(16);
    let label_y = body + 56 + top_pad;
    let label_h = 15;
    let combo_y = label_y + label_h + if extra >= 20 { 3 } else { 2 };
    let row_h = if extra >= 12 { 34 } else { 32 };
    let row_gap = 8 + (extra / 4).min(16);
    let btn_h = (38 + (extra / 12).min(4)).min(42);
    let ideal_btn_y = combo_y + row_h + row_gap;
    let max_btn_y = (card_bottom - 7 - btn_h).max(combo_y + row_h + 6);
    let btn_y = ideal_btn_y.min(max_btn_y);

    let inner_x = 42;
    let inner_r = 24 + left_width - 18;
    let avail = (inner_r - inner_x).max(300);

    let combo_w = (left_width * 33 / 100).clamp(124, 186);
    let combo_gap = if left_width >= 440 { 16 } else { 14 };
    let daemon_x = inner_x + combo_w + combo_gap;
    let daemon_w = (inner_r - daemon_x).max(120);

    let btn_gap = 10;
    let secondary_w = ((avail - 2 * btn_gap) * 31 / 100).clamp(104, 154);
    let primary_w = (avail - 2 * btn_gap - 2 * secondary_w).max(100);

    ControlsLayout {
        backend_label: LogicalRect::new(inner_x, label_y, combo_w, label_h),
        backend_combo: LogicalRect::new(inner_x, combo_y, combo_w, 180),
        daemon_check: LogicalRect::new(daemon_x, combo_y, daemon_w, row_h),
        primary_btn: LogicalRect::new(inner_x, btn_y, primary_w, btn_h),
        stop_btn: LogicalRect::new(inner_x + primary_w + btn_gap, btn_y, secondary_w, btn_h),
        check_btn: LogicalRect::new(
            inner_x + primary_w + btn_gap + secondary_w + btn_gap,
            btn_y,
            secondary_w,
            btn_h,
        ),
    }
}

pub fn activity_header_layout(
    right_x: i32,
    right_width: i32,
    right_split: i32,
    window_h: i32,
) -> ActivityHeaderLayout {
    let card_y = right_split + 12;
    let card_r = right_x + right_width;
    let btn_y = card_y + 8;
    let btn_h = 26;
    let btn_gap = 6;

    let larger_w = 32;
    let smaller_w = 32;
    let copy_w = 50;

    let larger_btn = LogicalRect::new(card_r - 16 - larger_w, btn_y, larger_w, btn_h);
    let smaller_btn =
        LogicalRect::new(larger_btn.x - btn_gap - smaller_w, btn_y, smaller_w, btn_h);
    let copy_btn = LogicalRect::new(smaller_btn.x - btn_gap - copy_w, btn_y, copy_w, btn_h);

    let title = LogicalRect::new(right_x + 16, card_y + 7, 68, 28);
    let sub_x = title.right() + 6;
    let sub_w = (copy_btn.x - 8 - sub_x).max(20);
    let subtitle = LogicalRect::new(sub_x, card_y + 9, sub_w, 24);

    let rule_y = card_y + 41;
    let ledger_y = rule_y + 8;
    let ledger_bottom = window_h - 34;
    let ledger = LogicalRect::new(
        right_x + 16,
        ledger_y,
        (right_width - 32).max(40),
        (ledger_bottom - ledger_y).max(24),
    );

    ActivityHeaderLayout {
        title,
        subtitle,
        copy_btn,
        smaller_btn,
        larger_btn,
        rule_y,
        ledger,
    }
}

pub fn status_header_layout(left_width: i32, top: i32, left_split: i32) -> StatusHeaderLayout {
    let inner_x = 42;
    let inner_r = 24 + left_width - 18;
    let inner_w = (inner_r - inner_x).max(120);

    let badge_w = 148;
    let phase_badge = LogicalRect::new((inner_r - badge_w).max(inner_x), top + 14, badge_w, 30);
    let phase_note = LogicalRect::new(inner_x, top + 58, inner_w, 24);

    let footer_rule_y = left_split - 50;
    let footer_y = left_split - 44;
    let footer_h = 26;

    let diag_top = top + 88;
    let diag_bottom = footer_rule_y - 8;
    let diagram = LogicalRect::new(inner_x, diag_top, inner_w, (diag_bottom - diag_top).max(40));

    let conn_dot = LogicalRect::new(inner_x, footer_y, 14, footer_h);
    let win_x = conn_dot.right() + 6;
    let cd_w = 58;

    let show_telemetry = left_width >= 440;
    let (window_label, countdown, telemetry) = if show_telemetry {
        let tel_w = if left_width >= 540 { 164 } else { 148 };
        let telemetry = LogicalRect::new(inner_r - tel_w, footer_y, tel_w, footer_h);
        let countdown = LogicalRect::new(telemetry.x - 6 - cd_w, footer_y, cd_w, footer_h);
        let win_w = (countdown.x - 8 - win_x).max(40);
        (
            LogicalRect::new(win_x, footer_y, win_w, footer_h),
            countdown,
            telemetry,
        )
    } else {
        let countdown = LogicalRect::new(inner_r - cd_w, footer_y, cd_w, footer_h);
        let win_w = (countdown.x - 8 - win_x).max(40);
        (
            LogicalRect::new(win_x, footer_y, win_w, footer_h),
            countdown,
            LogicalRect::new(inner_r, footer_y, 0, footer_h),
        )
    };

    StatusHeaderLayout {
        phase_badge,
        phase_note,
        diagram,
        footer_rule_y,
        countdown,
        conn_dot,
        window_label,
        telemetry,
        show_telemetry,
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn waiting_for_focus_keeps_only_the_current_match() {
        let mut c = Console::new(None);
        c.started(false);
        let mut status = json!({"state":"waiting_window","game_state":"waiting_focus",
            "stop_reason":"请点游戏标题栏。","window":{"title":"跳一跳","pid":17,"hwnd":1,"client":[50,30,596,1072]}});
        c.update(status.clone());
        assert_eq!(c.labels().0, "等待切回游戏");
        assert_eq!(c.window(), "跳一跳  /  546 × 1042");
        status["window"]["hwnd"] = 2.into();
        c.update(status);
        assert!(c.logs.back().unwrap().contains("窗口 2，进程 17"));
        c.update(json!({"state":"waiting_window","game_state":"multiple_windows"}));
        assert_eq!(c.window(), "多个窗口待选择");
        c.update(json!({"state":"waiting_window"}));
        assert_eq!(c.window(), "窗口未连接");
    }

    #[test]
    fn forward_jump_recedes_ground_and_retargeting_preserves_the_pose() {
        let now = Instant::now();
        let first = Jump::next(None, now);
        let mid_flight = first.pose(now + first.flight_duration().mul_f32(0.5));
        assert!(mid_flight.lift > 0.2);
        assert!(mid_flight.along > 0.4 && mid_flight.along < 0.6);
        assert_eq!(mid_flight.camera, 0.0);

        // Immediately after touchdown, camera advances so ground recedes back toward 0.
        let mid_pan = first.pose(now + first.flight_duration() + Duration::from_millis(160));
        assert!(mid_pan.camera > 0.0 && mid_pan.camera < 1.0);
        assert!(mid_pan.along > 0.0 && mid_pan.along < 1.0);
        assert_eq!(mid_pan.target_tile, 2);

        let rested = first.pose(now + first.duration());
        assert_eq!(rested, first.rest());
        assert_eq!(rested.along, 0.0);
        assert_eq!(rested.camera, 1.0);

        // Next jump always advances forward (never backwards).
        let second = Jump::next(Some(first), now + first.duration()).with_bullseye(true);
        assert!(second.bullseye);
        assert_eq!(second.to, 2);
        let second_mid = second.pose(second.started + second.flight_duration().mul_f32(0.5));
        assert!(second_mid.along > 0.4 && second_mid.lift > 0.2);

        let mut c = Console::new(None);
        assert!(!c.is_charging());
        c.started(false);
        c.update(json!({"state":"acquiring","game_state":"missing_piece"}));
        assert_eq!(c.labels().0, "未找到棋子");
        c.update(json!({"state":"acquiring","game_state":"missing_target"}));
        assert_eq!(c.labels().0, "未确认落点");
        assert!(!c.is_charging());
        c.update(json!({"state":"paused","landing_pause_reason":"无法确认下一块平台"}));
        assert_eq!(c.labels().1, "无法确认下一块平台");
        assert_eq!(c.window(), "已暂停采集");
        c.update(json!({"state": "playing", "score": 2}));
        assert!(c.is_charging());
        c.update(json!({"state": "landing", "score": 2, "hits": 0}));
        assert!(!c.is_charging());
        c.update(json!({"state": "playing", "jump_uid": "j-1", "last_index": 1, "last_result": "landed", "last_hold_ms": 420.0, "score": 4, "hits": 1, "streak": 1}));
        assert!(c
            .landed
            .is_some_and(|j| j.bullseye && j.score_delta == 2 && j.combo == 1 && j.bullseye_at.is_some()));
        c.update(json!({"state": "landing", "score": 4, "hits": 1}));
        c.update(json!({"state": "playing", "jump_uid": "j-2", "last_index": 2, "last_result": "landed", "last_hold_ms": 460.0, "score": 8, "hits": 2, "streak": 2}));
        assert!(c
            .landed
            .is_some_and(|j| j.bullseye && j.score_delta == 4 && j.combo == 2));
        c.update(json!({"state": "playing", "jump_uid": "j-3", "last_index": 3, "last_result": "landed", "last_hold_ms": 410.0, "score": 9, "hits": 2, "streak": 0}));
        assert_eq!(c.combo_streak(), 0);

        // Verify expressive flight stretch, forward lean, and post-touchdown tile depression.
        let takeoff = first.pose(now + Duration::from_millis(80));
        assert!(takeoff.squash < -0.10, "expected launch stretch: {}", takeoff.squash);
        assert!(takeoff.lean > 0.10, "expected forward takeoff lean: {}", takeoff.lean);
        let impact = first.pose(now + first.flight_duration() + Duration::from_millis(48));
        assert!(impact.squash > 0.85, "expected landing squash peak: {}", impact.squash);
        assert!(impact.tile_dip > 0.85, "expected landing tile dip peak: {}", impact.tile_dip);

        // Delayed bullseye confirmation (>760ms after jump start) must still extend visual_end.
        let mut delayed = Jump::next(None, now);
        let late_confirm = now + Duration::from_millis(950);
        delayed.bullseye = true;
        delayed.bullseye_at = Some(late_confirm);
        assert_eq!(delayed.bullseye_ripple_start(), Some(late_confirm));
        assert_eq!(delayed.visual_end(), late_confirm + Jump::BULLSEYE_DURATION);

        for fraction in [0.25, 0.7] {
            let interrupt = now + first.duration().mul_f32(fraction);
            let turn = Jump::next(Some(first), interrupt);
            let before = first.pose(interrupt);
            let after = turn.pose(interrupt);
            assert_eq!(
                (
                    after.along,
                    after.lift,
                    after.squash,
                    after.lean,
                    after.tilt,
                    after.tile_dip,
                    after.camera
                ),
                (
                    before.along,
                    before.lift,
                    before.squash,
                    before.lean,
                    before.tilt,
                    before.tile_dip,
                    before.camera
                )
            );
            assert_eq!(after.target_tile, turn.to);
            assert_eq!(turn.pose(interrupt + turn.duration()), turn.rest());
        }
    }
    #[test]
    fn restart_and_bonus_feedback_follow_confirmed_hits() {
        let mut c = Console::new(None);
        c.started(false);
        c.update(json!({"state":"landing", "score":null, "hits":0}));
        c.update(json!({"state":"playing", "jump_uid":"new-1", "last_result":"landed",
            "score":2, "hits":1, "streak":1}));
        assert!(c.landed.is_some_and(|j| j.bullseye && j.combo == 1 && j.score_delta == 0));
        c.update(json!({"state":"acquiring", "game_state":"playing", "score":2, "hits":1}));
        assert!(c.landed.is_some());
        c.update(json!({"state":"acquiring", "game_state":"game_over", "score":null, "hits":1}));
        assert!(c.landed.is_none());
        c.update(json!({"state":"landing", "score":0, "hits":1}));
        c.update(json!({"state":"playing", "jump_uid":"new-2", "last_result":"landed",
            "score":2, "hits":2, "streak":1}));
        assert!(c.landed.is_some_and(|j| j.bullseye && j.combo == 1 && j.score_delta == 2));
        c.update(json!({"state":"landing", "score":2, "hits":2}));
        c.update(json!({"state":"playing", "jump_uid":"new-3", "last_result":"landed",
            "score":8, "hits":2, "streak":0}));
        assert!(c.landed.is_some_and(|j| !j.bullseye && j.score_delta == 6));
        assert_eq!(c.combo_streak(), 0);
    }

    #[test]
    fn generation_conflict_and_stop_gate_controls() {
        let mut s = Console::new(None);
        s.started(false);
        let mut status = json!({"state":"paused","hotkey_registered":false,"hotkey_error":"conflict","control_generation":3});
        s.update(status.clone());
        assert!(!s.primary_enabled());
        assert!(!s.notice.is_empty());
        status["hotkey_registered"] = true.into();
        status["hotkey_error"] = Value::Null;
        s.update(status.clone());
        assert!(s.primary_enabled());
        s.pending = Some(3);
        s.update(status.clone());
        assert!(!s.primary_enabled());
        status["control_generation"] = 4.into();
        status["state"] = "resuming".into();
        s.update(status.clone());
        assert!(!s.primary_enabled());
        status["state"] = "waiting_window".into();
        s.update(status.clone());
        assert!(s.primary_enabled());
        s.mode = Mode::Stopping;
        s.phase = "stopping".into();
        s.update(status);
        assert_eq!(s.phase, "stopping");
        assert!(!s.primary_enabled());
    }
    #[test]
    fn stop_drains_the_last_jump_before_logging_the_reason_once() {
        let mut s = Console::new(None);
        s.started(false);
        s.mode = Mode::Stopping;
        s.phase = "stopping".into();
        let mut packet = json!({"state":"playing","jump_uid":"round-3","last_index":3,
            "last_result":"landed","last_hold_ms":505.2,"score":12});
        s.update(packet.clone());
        assert_eq!(s.phase, "stopping");
        packet["state"] = "stopped".into();
        packet["stop_reason"] = "控制端要求停止".into();
        s.update(packet.clone());
        s.update(packet);
        s.exited(false, true, Some(0), None);
        assert_eq!(
            s.logs.into_iter().collect::<Vec<_>>(),
            ["第 3 跳　已落地　分数 12　蓄力 505 ms", "控制端要求停止"]
        );
    }

    #[test]
    fn abnormal_exit_prefers_the_terminal_reason_then_stderr() {
        for (state, reason, stderr, expected) in [
            (
                "stopped",
                "截图失败",
                Some("诊断信息"),
                "脚本退出（代码 7）：截图失败",
            ),
            (
                "capture_blocked",
                "暂时遮挡",
                Some("配置损坏"),
                "脚本退出（代码 7），最后一条错误输出：配置损坏",
            ),
            (
                "capture_blocked",
                "暂时遮挡",
                None,
                "脚本退出（代码 7）：未收到停止原因。",
            ),
        ] {
            let mut s = Console::new(None);
            s.started(false);
            s.update(json!({"state":state,"stop_reason":reason}));
            s.exited(false, false, Some(7), stderr);
            assert_eq!(s.logs.back().unwrap(), expected);
            assert_eq!(s.labels(), ("已停止", expected));
        }
    }
    #[test]
    fn elapsed_freezes_and_log_is_bounded() {
        let mut s = Console::new(None);
        s.started(false);
        s.update(json!({"state":"paused","active_elapsed_s":3.5,"elapsed_running":false}));
        assert_eq!(
            s.elapsed(s.observed + std::time::Duration::from_secs(8)),
            Some(3.5)
        );
        assert_eq!(
            s.logs.back().map(String::as_str),
            Some("已暂停，可以切换窗口。")
        );
        let before = s.log_sequence;
        for i in 0..75 {
            s.log(i.to_string());
            s.log(i.to_string());
        }
        assert_eq!((s.logs.len(), s.log_sequence), (60, before + 75));
        s.exited(false, true, Some(0), None);
        assert!(s.primary_enabled());
        let epoch_before = s.log_epoch;
        s.started(true);
        assert!(s.logs.is_empty());
        assert_eq!(s.log_sequence, 0);
        assert_eq!(s.log_epoch, epoch_before + 1);
        assert!(!s.primary_enabled());
    }

    #[test]
    fn telemetry_accessors_filter_non_positive_and_gate_on_live_mode() {
        let mut c = Console::new(None);
        assert_eq!(c.last_hold_ms(), None);
        assert_eq!(c.last_dist_px(), None);
        assert_eq!(c.gain_k(), None);
        assert_eq!(c.telemetry_summary(), None);

        // Non-live modes never expose footer telemetry even if status carries valid values.
        c.status = json!({"last_hold_ms": 540.0, "last_dist_px": 265.0, "k": 2.61});
        assert_eq!(c.last_hold_ms(), Some(540.0));
        assert_eq!(c.last_dist_px(), Some(265.0));
        assert_eq!(c.gain_k(), Some(2.61));
        assert_eq!(c.telemetry_summary(), None);

        c.started(true);
        c.update(json!({"state": "selftest", "last_hold_ms": 500.0, "last_dist_px": 200.0, "k": 2.5}));
        assert_eq!(c.telemetry_summary(), None);

        // Live mode: filter 0.0 (blind jump), negative, and non-numeric values.
        c.started(false);
        c.update(json!({
            "state": "playing",
            "last_hold_ms": 0.0,
            "last_dist_px": 0.0,
            "k": -1.2
        }));
        assert_eq!(c.last_hold_ms(), None);
        assert_eq!(c.last_dist_px(), None);
        assert_eq!(c.gain_k(), None);
        assert_eq!(c.telemetry_summary(), None);

        c.update(json!({
            "state": "playing",
            "last_hold_ms": "NaN",
            "last_dist_px": null,
            "k": "bad"
        }));
        assert_eq!(c.telemetry_summary(), None);

        // Even with combo_streak >= 2, no positive finite telemetry yields None.
        c.status["streak"] = json!(3);
        assert_eq!(c.telemetry_summary(), None);

        // Combo streak >= 2 takes priority alongside hold.
        c.update(json!({
            "state": "playing",
            "streak": 3,
            "last_hold_ms": 540.4,
            "last_dist_px": 210.0,
            "k": 2.61
        }));
        assert_eq!(
            c.telemetry_summary().as_deref(),
            Some("蓄力 540 ms · 连击 ×3")
        );

        // Without streak >= 2, hold pairs with gain k, then dist, then standalone.
        c.status["streak"] = json!(1);
        assert_eq!(
            c.telemetry_summary().as_deref(),
            Some("蓄力 540 ms · k 2.61")
        );
        c.update(json!({
            "state": "playing",
            "last_hold_ms": 540.0,
            "last_dist_px": 210.2,
            "k": 0.0
        }));
        assert_eq!(
            c.telemetry_summary().as_deref(),
            Some("蓄力 540 ms · 210 px")
        );

        // Fallback when hold is unavailable: dist then k.
        c.update(json!({
            "state": "playing",
            "last_hold_ms": 0.0,
            "last_dist_px": 210.2,
            "k": 2.61
        }));
        assert_eq!(
            c.telemetry_summary().as_deref(),
            Some("距离 210 px · k 2.61")
        );
        c.update(json!({
            "state": "playing",
            "last_hold_ms": 0.0,
            "last_dist_px": 0.0,
            "k": 2.61
        }));
        assert_eq!(c.telemetry_summary().as_deref(), Some("k 2.61"));

        // Stopping & exited modes suppress telemetry and clear streak.
        c.mode = Mode::Stopping;
        assert_eq!(c.telemetry_summary(), None);
        c.mode = Mode::Live;
        c.status["streak"] = json!(4);
        c.exited(false, true, Some(0), None);
        assert_eq!(c.combo_streak(), 0);
        assert_eq!(c.telemetry_summary(), None);
    }

    #[test]
    fn consecutive_jumps_strictly_advance_forward_without_regression() {
        let t0 = Instant::now();
        let mut prev: Option<Jump> = None;
        let mut last_to = 0;
        let mut prev_world_x = f32::NEG_INFINITY;
        let mut prev_camera = f32::NEG_INFINITY;
        for step in 0..5 {
            let start = t0 + Duration::from_millis(step * 260);
            let next = Jump::next(prev, start);
            assert_eq!(next.to, last_to + 1);
            let span = if step < 4 {
                Duration::from_millis(260)
            } else {
                Jump::TOTAL_DURATION
            };
            for i in 0..=16 {
                let p = next.pose(start + span.mul_f32(i as f32 / 16.0));
                let world_x = p.camera + p.along;
                assert!(
                    world_x + 1e-5 >= prev_world_x,
                    "pawn moved backward at step {step}, sample {i}: {prev_world_x} -> {world_x}"
                );
                assert!(
                    p.camera + 1e-5 >= prev_camera,
                    "camera regressed at step {step}, sample {i}: {prev_camera} -> {}",
                    p.camera
                );
                prev_world_x = world_x;
                prev_camera = p.camera;
            }
            last_to = next.to;
            prev = Some(next);
        }
        let final_jump = prev.unwrap();
        let rested = final_jump.pose(final_jump.started + Jump::TOTAL_DURATION);
        assert_eq!(rested, final_jump.rest());
        assert_eq!(rested.camera, final_jump.to as f32);
        assert_eq!(rested.along, 0.0);
    }

    #[test]
    fn jump_pose_choreography_fields_are_finite_and_bounded() {
        let t0 = Instant::now();
        let jump = Jump::next(None, t0);

        let rest = jump.rest();
        assert_eq!(rest.tilt, 0.0);
        assert_eq!(rest.flight_progress, 0.0);
        assert_eq!(rest.landing_energy, 0.0);

        // Pre-launch anticipation coil peaks positively inside the opening 12% of flight.
        let antic = jump.pose(t0 + Duration::from_millis(16));
        assert!(antic.squash > 0.0, "expected anticipation coil: {}", antic.squash);
        assert!(antic.flight_progress > 0.0 && antic.flight_progress < 0.12);
        assert_eq!(antic.landing_energy, 0.0);

        // Climbing tilt is non-zero in early flight and returns cleanly to zero at rest.
        let climb = jump.pose(t0 + Duration::from_millis(75));
        assert!(climb.tilt.is_finite() && climb.tilt != 0.0);

        // Post-touchdown landing_energy peaks right after impact and decays monotonically to 0.
        let hit_early = jump.pose(t0 + Jump::FLIGHT_DURATION + Duration::from_millis(20));
        let hit_mid = jump.pose(t0 + Jump::FLIGHT_DURATION + Duration::from_millis(180));
        let hit_done = jump.pose(t0 + Jump::FLIGHT_DURATION + Duration::from_millis(400));
        assert!(hit_early.landing_energy > 0.8 && hit_early.landing_energy <= 1.0);
        assert!(hit_mid.landing_energy > 0.0 && hit_mid.landing_energy < hit_early.landing_energy);
        assert_eq!(hit_done.landing_energy, 0.0);

        for ms in (0..=900).step_by(15) {
            let p = jump.pose(t0 + Duration::from_millis(ms));
            for v in [
                p.along,
                p.lift,
                p.squash,
                p.lean,
                p.tilt,
                p.tile_dip,
                p.camera,
                p.flight_progress,
                p.landing_energy,
            ] {
                assert!(v.is_finite(), "non-finite pose field at {ms}ms: {p:?}");
            }
            assert!((0.0..=1.0).contains(&p.flight_progress));
            assert!((0.0..=1.0).contains(&p.landing_energy));
        }
    }

    #[test]
    fn notice_tone_classifies_alert_success_and_info() {
        assert_eq!(
            NoticeTone::classify("缺少 jumpbot.exe，请保留完整软件目录。"),
            NoticeTone::Alert
        );
        assert_eq!(
            NoticeTone::classify("暂停快捷键无法注册。请停止脚本，释放快捷键后再启动。"),
            NoticeTone::Alert
        );
        assert_eq!(
            NoticeTone::classify("控制连接已断开，正在停止。"),
            NoticeTone::Alert
        );
        assert_eq!(
            NoticeTone::classify("自检失败。请查看运行日志。"),
            NoticeTone::Alert
        );
        assert_eq!(
            NoticeTone::classify("脚本退出（代码 7）：截图失败"),
            NoticeTone::Alert
        );
        assert_eq!(NoticeTone::classify("快捷键冲突"), NoticeTone::Alert);

        assert_eq!(NoticeTone::classify("CPU 无输入自检通过。"), NoticeTone::Success);
        assert_eq!(NoticeTone::classify("校准已完成。"), NoticeTone::Success);
        assert_eq!(NoticeTone::classify("已恢复自动运行。"), NoticeTone::Success);

        assert_eq!(NoticeTone::classify("正在等待游戏窗口…"), NoticeTone::Info);
        assert_eq!(NoticeTone::classify(""), NoticeTone::Info);
    }

    #[test]
    fn parse_shortcuts_handles_standard_custom_and_empty_inputs() {
        assert_eq!(
            parse_shortcuts("Alt+P 暂停  /  F8 停止"),
            vec![
                ShortcutPair {
                    key: "Alt+P",
                    action: "暂停"
                },
                ShortcutPair {
                    key: "F8",
                    action: "停止"
                },
            ]
        );
        assert_eq!(
            parse_shortcuts("Ctrl+Shift+P  暂停运行 / F10"),
            vec![
                ShortcutPair {
                    key: "Ctrl+Shift+P",
                    action: "暂停运行"
                },
                ShortcutPair {
                    key: "F10",
                    action: ""
                },
            ]
        );
        assert!(parse_shortcuts("   /  ").is_empty());
    }

    #[test]
    fn responsive_layouts_have_zero_overlap_across_sizes_notice_and_drag_extremes() {
        fn logical_dims(width: i32, height: i32, dpi: u32) -> (i32, i32) {
            let scale = (dpi as f32 / 96.0)
                .min(width as f32 / 860.0)
                .min(height as f32 / 640.0);
            (
                (width as f32 / scale).round() as i32,
                (height as f32 / scale).round() as i32,
            )
        }

        let cases = [
            (700, 550, 96),
            (720, 560, 96),
            (720, 560, 144),
            (860, 640, 96),
            (1040, 700, 96),
            (1200, 830, 96),
            (1200, 830, 120),
            (1440, 860, 96),
            (1440, 860, 192),
        ];

        for (pw, ph, dpi) in cases {
            let (w, h) = logical_dims(pw, ph, dpi);
            for top in [144, 178] {
                let col_lo = 32 + 380;
                let col_hi = w - 32 - 304;
                let col_def = (32 + ((w - 64) as f32 * 0.58).round() as i32).clamp(col_lo, col_hi);

                let lrow_lo = top + 210;
                let lrow_hi = h - 194;
                let lrow_def =
                    (top + ((h - 24 - top) as f32 * 0.66).round() as i32).clamp(lrow_lo, lrow_hi);

                let rrow_lo = top + 272;
                let rrow_hi = h - 154;
                let rrow_def =
                    (top + ((h - 24 - top) as f32 * 0.66).round() as i32).clamp(rrow_lo, rrow_hi);

                for col in [col_lo, col_def, col_hi] {
                    let left_w = col - 32;
                    let right_x = col + 8;
                    let right_w = w - right_x - 24;

                    for left_split in [lrow_lo, lrow_def, lrow_hi] {
                        // 1. RUN STATUS card invariants
                        let st = status_header_layout(left_w, top, left_split);
                        let status_card_r = 24 + left_w;
                        let status_card_b = left_split - 10;
                        assert!(st.phase_badge.w > 0 && st.phase_badge.h > 0);
                        assert!(st.phase_note.w > 0 && st.phase_note.h > 0);
                        assert!(st.diagram.w > 0 && st.diagram.h >= 40);
                        assert!(st.countdown.w > 0 && st.countdown.h > 0);
                        assert!(st.conn_dot.w > 0 && st.conn_dot.h > 0);
                        assert!(st.window_label.w >= 40 && st.window_label.h > 0);
                        assert!(st.phase_badge.bottom() < st.phase_note.y);
                        assert!(st.phase_note.bottom() < st.diagram.y);
                        assert!(st.diagram.bottom() < st.footer_rule_y);
                        assert!(st.footer_rule_y < st.countdown.y);
                        assert!(st.countdown.bottom() < status_card_b);
                        assert!(st.phase_badge.right() <= status_card_r);
                        assert!(st.window_label.right() <= status_card_r);

                        let footer_rects =
                            [st.conn_dot, st.window_label, st.countdown, st.telemetry];
                        for (i, &a) in footer_rects.iter().enumerate() {
                            for &b in &footer_rects[i + 1..] {
                                assert!(
                                    !a.intersects(b),
                                    "status footer overlap at {pw}x{ph} top={top} col={col}: {a:?} vs {b:?}"
                                );
                            }
                        }
                        assert_eq!(st.conn_dot.x, 42);
                        assert_eq!(st.conn_dot.right() + 6, st.window_label.x);
                        assert_eq!(st.countdown.w, 58);
                        assert!(st.window_label.right() + 8 <= st.countdown.x);
                        if st.show_telemetry {
                            assert!(st.telemetry.w >= 140 && st.telemetry.h > 0);
                            assert_eq!(st.countdown.right() + 6, st.telemetry.x);
                            assert!(st.telemetry.right() <= status_card_r);
                        } else {
                            assert_eq!(st.countdown.right(), status_card_r - 18);
                            assert_eq!(st.telemetry.w, 0);
                        }

                        // 2. CONTROLS card invariants
                        let ctrl = controls_layout(left_w, left_split, h);
                        let ctrl_card_b = h - 24;
                        let combo_visual = LogicalRect::new(
                            ctrl.backend_combo.x,
                            ctrl.backend_combo.y,
                            ctrl.backend_combo.w,
                            ctrl.daemon_check.h,
                        );
                        assert_eq!(ctrl.backend_combo.h, 180);
                        for r in [
                            ctrl.backend_label,
                            combo_visual,
                            ctrl.daemon_check,
                            ctrl.primary_btn,
                            ctrl.stop_btn,
                            ctrl.check_btn,
                        ] {
                            assert!(r.w > 0 && r.h > 0);
                            assert!(r.x >= 24 && r.right() <= 24 + left_w);
                            assert!(r.y >= left_split + 12 && r.bottom() <= ctrl_card_b);
                        }
                        let ctrl_rects = [
                            ctrl.backend_label,
                            combo_visual,
                            ctrl.daemon_check,
                            ctrl.primary_btn,
                            ctrl.stop_btn,
                            ctrl.check_btn,
                        ];
                        for (i, &a) in ctrl_rects.iter().enumerate() {
                            for &b in &ctrl_rects[i + 1..] {
                                assert!(
                                    !a.intersects(b),
                                    "controls overlap at {pw}x{ph} top={top} col={col} lsplit={left_split}: {a:?} vs {b:?}"
                                );
                            }
                        }
                    }

                    for right_split in [rrow_lo, rrow_def, rrow_hi] {
                        // 3. LIVE METRICS card invariants
                        let mb = metrics_body_layout(right_x, right_w, top, right_split);
                        let metrics_card_r = right_x + right_w;
                        let metrics_card_b = right_split - 10;
                        assert!(mb.score_caption.w > 0 && mb.score_caption.h > 0);
                        assert!(mb.score_value.w > 0 && (52..=72).contains(&mb.score_value.h));
                        assert!(mb.score_caption.bottom() < mb.score_value.y);
                        assert!(mb.score_value.bottom() < mb.rows_top);
                        assert!(mb.row_step >= 20);
                        assert!(mb.rows_top + 4 * mb.row_step <= mb.footer.rule_y);
                        assert!(right_x + 18 + mb.row_label_w < mb.row_value_x);
                        assert!(mb.row_value_x + mb.row_value_w <= metrics_card_r);

                        let f = mb.footer;
                        assert!(f.rule_y < f.backend_label.y);
                        assert!(f.backend_label.right() + 4 <= f.backend_chip.x);
                        assert!(f.backend_chip.right() + 8 <= f.kernel_label.x);
                        assert!(f.kernel_label.right() + 4 <= f.kernel_chip.x);
                        for r in [f.backend_label, f.backend_chip, f.kernel_label, f.kernel_chip] {
                            assert!(r.w > 0 && r.h > 0);
                            assert!(r.x >= right_x && r.right() <= metrics_card_r);
                            assert!(r.bottom() < metrics_card_b);
                        }
                        let foot_rects =
                            [f.backend_label, f.backend_chip, f.kernel_label, f.kernel_chip];
                        for (i, &a) in foot_rects.iter().enumerate() {
                            for &b in &foot_rects[i + 1..] {
                                assert!(!a.intersects(b));
                            }
                        }

                        // 4. ACTIVITY card invariants
                        let act = activity_header_layout(right_x, right_w, right_split, h);
                        let act_card_r = right_x + right_w;
                        let act_card_b = h - 24;
                        let act_rects = [
                            act.title,
                            act.subtitle,
                            act.copy_btn,
                            act.smaller_btn,
                            act.larger_btn,
                            act.ledger,
                        ];
                        for r in act_rects {
                            assert!(r.w > 0 && r.h > 0);
                            assert!(r.x >= right_x && r.right() <= act_card_r);
                            assert!(r.y >= right_split + 12 && r.bottom() <= act_card_b);
                        }
                        for (i, &a) in act_rects.iter().enumerate() {
                            for &b in &act_rects[i + 1..] {
                                assert!(
                                    !a.intersects(b),
                                    "activity overlap at {pw}x{ph} top={top} col={col} rsplit={right_split}: {a:?} vs {b:?}"
                                );
                            }
                        }
                        assert!(act.copy_btn.bottom() < act.rule_y);
                        assert!(act.rule_y < act.ledger.y);
                    }
                }
            }
        }
    }
}
