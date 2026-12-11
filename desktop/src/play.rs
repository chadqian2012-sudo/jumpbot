use crate::{
    asset_dir,
    closed_loop::{
        effective_jump_distance, measure_closed_loop, ClosedLoopResult, JumpDir, OnlineCalibrator,
    },
    control::Controls,
    diag_bundle::{
        export_diag_bundle, ClosedLoopDiag, DotCandidateDiag, JumpDiagReport, PieceDiag,
        TimingDiag, TopFaceDiag, WhiteBlockDiag,
    },
    landing,
    options::Options,
    platform::{CaptureMode, Overlay, PressOutcome, Window},
    records::{is_base_award, same_game_score, Records},
    residual_mlp::{build_features, ResidualAgent, ResidualFeatureInput},
    runtime::{annotated, JumpTiming},
    screen::{CaptureRows, Screen, ScreenState},
    vision::{
        axis_components, points_close, ripple_ring_score, Aim, Block, Detection, Piece,
        TargetDiagnostics, Vision,
    },
    Config, Frame, Result,
};
use serde_json::{json, Value};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

fn sec(s: f64) -> Duration {
    Duration::from_secs_f64(s)
}
fn ms(s: f64) -> Duration {
    sec(s / 1000.)
}
fn merge(data: &mut Value, parts: Value) {
    if let Value::Object(fields) = parts {
        data.as_object_mut().unwrap().extend(fields);
    }
}
fn monotonic_seconds() -> Option<f64> {
    // Python's Windows time.monotonic() uses this same cross-process clock.
    #[link(name = "kernel32")]
    extern "system" {
        fn QueryPerformanceCounter(out: *mut i64) -> i32;
        fn QueryPerformanceFrequency(out: *mut i64) -> i32;
    }
    static QPF: std::sync::OnceLock<i64> = std::sync::OnceLock::new();
    let freq = *QPF.get_or_init(|| {
        let mut f = 0i64;
        if unsafe { QueryPerformanceFrequency(&mut f) } != 0 && f > 0 {
            f
        } else {
            0
        }
    });
    if freq <= 0 {
        return None;
    }
    let mut count = 0i64;
    let ok = unsafe { QueryPerformanceCounter(&mut count) != 0 };
    ok.then(|| count as f64 / freq as f64)
}
fn publish_status(dir: &Path, status: &Value) -> std::io::Result<()> {
    fs::create_dir_all(dir)?;
    let mut file = tempfile::NamedTempFile::new_in(dir)?;
    serde_json::to_writer(&mut file, status)?;
    file.flush()?;
    file.persist(dir.join("status.json"))?;
    Ok(())
}
struct Game<'a> {
    o: &'a Options,
    c: &'a Config,
    ctl: Controls,
    screen: &'a Screen,
    vision: &'a mut Vision,
    capturer: crate::platform::Capturer,
    raw_scratch: Frame,
    clean_scratch: Frame,
    settle_scratch: Frame,
    confirm_frame_scratch: Frame,
    mode: CaptureMode,
    frame_period: Duration,
    round_start: Option<Duration>,
    status: Value,
}
fn copy_frame_into(src: &Frame, dst: &mut Frame) {
    dst.width = src.width;
    dst.height = src.height;
    dst.bgr.clear();
    dst.bgr.extend_from_slice(&src.bgr);
}
impl Game<'_> {
    fn report(&mut self, phase: &str, fields: Value) {
        merge(&mut self.status, fields);
        merge(&mut self.status, self.ctl.status(self.round_start, phase));
        self.status["mask_backend"] = json!(self.vision.backend());
        self.status["updated_at"] = json!(chrono::Local::now().timestamp_millis() as f64 / 1000.);
        self.status["updated_monotonic_s"] = json!(monotonic_seconds());
        if self.o.worker {
            let _ = writeln!(std::io::stdout().lock(), "@jumpbot {}", self.status);
        } else {
            let dir = asset_dir().join("debug");
            if let Err(e) = publish_status(&dir, &self.status) {
                eprintln!("无法写入状态文件: {e}")
            }
            let _ = writeln!(
                std::io::stdout().lock(),
                "{}  跳数 {}  分数 {}  命中率 {}  落地率 {}",
                self.status["state"],
                self.status["jumps"],
                self.status["score"],
                self.status["hit_rate"],
                self.status["landing_rate"]
            );
        }
    }
    fn gate(&mut self, initial: bool, timeout: Option<Duration>) -> Result<Option<(Window, u64)>> {
        self.vision.reset_prior();
        let mut wait = self.ctl.wait_clock();
        let mut countdown = None;
        let mut observed_window = None;
        loop {
            let (g, stopped, paused) = {
                let s = self.ctl.state();
                (s.generation, s.stopped, s.pause)
            };
            if stopped {
                return Ok(None);
            }
            if paused {
                self.ctl.acknowledge();
                self.report("paused", json!({"countdown_s":null,"window":null}));
                self.ctl.sleep(g, sec(1.));
                countdown = None;
                continue;
            }
            let now = self.ctl.wait_clock();
            let mut reason = "等待用户打开游戏窗口";
            let window = Window::find(self.c, (1, 1))?;
            let missing = window.is_none();
            if missing {
                observed_window = None;
            } else {
                wait = now;
            }
            let elapsed = now.saturating_sub(wait);
            if let Some(w) = window {
                let Ok(guard) = self.ctl.guard(g, false) else {
                    continue;
                };
                // Request focus on arrival or resume. Subsequent polls only observe the user.
                let id = (g, w.hwnd, w.pid);
                let arrived = observed_window.replace(id) != Some(id);
                let foreground =
                    self.o.background || w.is_foreground() || (arrived && w.activate().is_ok());
                drop(guard);
                if foreground {
                    let id = (g, w.hwnd, w.pid, w.client_rect);
                    let (old, start) = countdown.get_or_insert((id, Instant::now()));
                    if *old != id {
                        *old = id;
                        *start = Instant::now()
                    }
                    let left = sec(self.c.f("start_delay_s")).saturating_sub(start.elapsed());
                    self.report(if initial && g==0{"countdown"}else{"resuming"},json!({"window":{"pid":w.pid,"exe":w.exe,"title":w.title,"hwnd":w.hwnd,"client":w.client_rect},"countdown_s":left.as_secs_f64(),"stop_reason":""}));
                    if left.is_zero() {
                        if self.ctl.ready(g).is_ok() {
                            return Ok(Some((w, g)));
                        }
                        continue;
                    }
                    self.ctl.sleep(g, left.min(ms(100.)));
                    continue;
                }
                reason = "请将游戏窗口切到前台";
            }
            countdown = None;
            let timeout = timeout.filter(|_| missing);
            if timeout.is_some_and(|t| elapsed >= t) {
                if self.ctl.guard(g, false).is_err() {
                    continue;
                }
                return if !initial && self.o.daemon {
                    Ok(None)
                } else {
                    Err("等待游戏窗口超时".into())
                };
            }
            self.report("waiting_window",json!({"window":null,"countdown_s":null,"waited_s":elapsed.as_secs_f64(),"stop_reason":reason}));
            let poll = timeout.map_or(ms(200.), |t| ms(200.).min(t.saturating_sub(elapsed)));
            self.ctl.sleep(g, poll);
        }
    }
    fn recycle_frame(&mut self, frame: Frame) {
        if frame.bgr.capacity() > self.settle_scratch.bgr.capacity() {
            self.settle_scratch = frame;
        }
    }
    fn recognition_frame_into(
        &mut self,
        w: &Window,
        out: &mut Frame,
    ) -> Result<Option<CaptureRows>> {
        if !self.capturer.capture_into(w, self.mode, &mut self.raw_scratch)? {
            return Ok(None);
        }
        let (resized, rows) =
            self.raw_scratch
                .resized_for_recognition_into(self.c, &mut self.clean_scratch, out)?;
        if !resized {
            std::mem::swap(out, &mut self.raw_scratch);
        }
        Ok(Some(rows))
    }
    // Only consult the window's own pixels after repeated failed screen reads.
    // They can explain a missing pawn, but must never supply a jump target.
    fn hidden_piece_overlay(&mut self, w: &Window, since: Instant) -> Option<Overlay> {
        if self.mode != CaptureMode::Screen || !w.is_foreground() {
            return None;
        }
        let raw = self.capturer.reference_frame(w, since)?;
        // Read the desktop again after PrintWindow; the overlay may have moved.
        let visible = self.capturer.capture(w, CaptureMode::Screen).ok()??;
        let [wx, wy, _, _] = w.client_rect;
        self.vision.reset_prior();
        let owner = hidden_piece_in_frames(self.vision, self.c, &raw, &visible, |[l, t, r, b]| {
            w.overlap([wx + l, wy + t, wx + r, wy + b])
        });
        self.vision.reset_prior();
        let owner = owner?;
        (w.still_current().ok()? && w.is_foreground()).then_some(owner)
    }

    fn jump(&self, w: &Window, g: u64, duration: f64) -> Result<(PressOutcome, f64)> {
        let point = (self.c.at("press_point", 0), self.c.at("press_point", 1));
        let mut actual_hold_ms = 0.0;
        let outcome = w.jump_with(point, self.o.background, |p| {
            let (res, measured_ms) = self.press(w, g, p, duration)?;
            actual_hold_ms = measured_ms;
            Ok(res)
        })?;
        Ok((outcome, actual_hold_ms))
    }

    fn press(
        &self,
        w: &Window,
        g: u64,
        p: (f64, f64),
        duration: f64,
    ) -> Result<(PressOutcome, f64)> {
        if self.o.dry_run {
            return Err("只读检测模式已阻止按压".into());
        }
        let mut denied = false;
        match w.press_timed(p, ms(duration), self.o.background, || {
            self.ctl.guard(g, true).inspect_err(|_| denied = true)
        }) {
            Ok((PressOutcome::Suppressed, _)) => Err("无输入模式已阻止按压".into()),
            Err(_) if denied => Ok((PressOutcome::Suppressed, 0.0)),
            result => result,
        }
    }
    fn debug_dir(&self) -> PathBuf {
        self.o.out_dir.clone().unwrap_or_else(|| {
            asset_dir().join("debug").join(if self.o.dry_run {
                "dryrun"
            } else if self.o.jump_test {
                "jumponce"
            } else if self.o.probe && self.o.samples > 0 {
                "samples"
            } else {
                ""
            })
        })
    }
    fn ensure_artifact(&self, name: &str, frame: &Frame) -> Result<()> {
        let dir = self.debug_dir();
        fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        frame.write(&dir.join(name))
    }
    fn debug(&self, name: &str, f: &Frame) {
        if let Err(e) = self.ensure_artifact(name, f) {
            eprintln!("{e}")
        }
    }
    fn landing_readout(
        &mut self,
        f: &Frame,
        outline_cleaned: bool,
        previous: Option<i32>,
        sampled: Option<&mut Detection>,
    ) -> Result<LandingReadout> {
        let score = match self.screen.state(f, self.c)? {
            state if state.is_result() => return Ok(LandingReadout::Dead),
            ScreenState::Board => self.screen.score(f, self.c),
            ScreenState::UnknownDark => {
                let fresh;
                let detection = if let Some(d) = sampled {
                    self.vision.complete_target(f, d)?;
                    &*d
                } else {
                    fresh = self
                        .vision
                        .detect_with_outline_cleaned(f, outline_cleaned)?;
                    &fresh
                };
                let Some(score) = self.screen.dark_board_score(f, self.c, detection) else {
                    return Ok(LandingReadout::Unclear);
                };
                Some(score)
            }
            _ => return Ok(LandingReadout::Unclear),
        };
        Ok(LandingReadout::board(score, previous))
    }
    fn reread_landing(
        &mut self,
        w: &Window,
        frame: &mut Frame,
        previous: Option<i32>,
    ) -> Option<LandingReadout> {
        let readout = match self.recognition_frame_into(w, frame) {
            Ok(Some(rows)) => self
                .landing_readout(frame, rows.outline_cleaned(), previous, None)
                .unwrap_or(LandingReadout::Unclear),
            Err(_) if self.o.background || w.is_foreground() => LandingReadout::Unclear,
            Ok(None) | Err(_) => return None,
        };
        Some(readout)
    }
    fn settle(
        &mut self,
        w: &Window,
        g: u64,
        scores: &Records,
        before: &Frame,
        reference_deadline: Option<Instant>,
    ) -> Result<Option<Landing>> {
        let previous = scores.prev;
        let floor = scores.score_floor();
        let reference = before.motion_sample(self.c)?;
        let mut departed = false;
        let mut prev_sample = Vec::with_capacity(reference.len());
        let mut curr_sample = Vec::with_capacity(reference.len());
        let mut has_prev = false;
        let mut anchor = None;
        let mut stable = 0;
        let mut outcome = Landing::default();
        let start = Instant::now();
        let timeout = sec(self.c.f("settle_timeout_s"));
        let mut deadline = timeout.saturating_mul(2);
        if let Some(until) = reference_deadline {
            deadline = deadline
                .max(self.frame_period)
                .min(until.saturating_duration_since(start));
        }
        let mut last_score = None;
        while start.elapsed() < deadline {
            let retry = start.elapsed() >= timeout;
            if self.ctl.state().stopped {
                outcome.result = "stopped";
                return Ok(Some(outcome));
            }
            if self.ctl.generation() != g {
                if self.status["state"] != "pausing" {
                    self.report("pausing", json!({}))
                }
                if reference_deadline.is_some() || retry || !w.is_foreground() {
                    return Ok(Some(outcome));
                }
            }
            let mut frame = outcome
                .frame
                .take()
                .unwrap_or_else(|| std::mem::take(&mut self.settle_scratch));
            outcome.detect = None;
            let rows = match self.recognition_frame_into(w, &mut frame) {
                Ok(Some(rows)) => rows,
                Ok(None) => {
                    self.recycle_frame(frame);
                    return Ok(None);
                }
                Err(reason) => {
                    // A gap breaks consecutive-frame evidence. Only observe until the deadline.
                    self.recycle_frame(frame);
                    outcome.error = Some(reason);
                    has_prev = false;
                    anchor = None;
                    stable = 0;
                    last_score = None;
                    self.ctl.sleep(
                        self.ctl.generation(),
                        ms(200.).min(deadline.saturating_sub(start.elapsed())),
                    );
                    continue;
                }
            };
            outcome.error = None;
            let frame = outcome.frame.insert(frame);
            frame.motion_sample_into(self.c, &mut curr_sample)?;
            let mean_diff = |a: &[u8], b: &[u8]| {
                a.iter()
                    .zip(b)
                    .map(|(a, b)| a.abs_diff(*b) as u64)
                    .sum::<u64>() as f64
                    / a.len().max(1) as f64
            };
            departed =
                departed || mean_diff(&reference, &curr_sample) > self.c.f("settle_diff_threshold");
            let diff = if has_prev {
                mean_diff(&prev_sample, &curr_sample)
            } else {
                999.
            };
            std::mem::swap(&mut prev_sample, &mut curr_sample);
            has_prev = true;
            if departed && diff < self.c.f("settle_diff_threshold") {
                let d = self
                    .vision
                    .detect_piece_only_with_outline_cleaned(frame, rows.outline_cleaned())?;
                let p = d.piece.as_ref().map(|p| (p.x, p.y));
                let tol = self.c.f("settle_anchor_tol_px");
                let close = p.zip(anchor).is_some_and(|(a, b)| points_close(a, b, tol));
                stable = if close && landing::foot(frame, &d) {
                    stable + 1
                } else {
                    0
                };
                anchor = p;
                outcome.detect = Some(d);
            } else {
                anchor = None;
                stable = 0
            }
            let supported = stable >= self.c.i("settle_frames").max(1);
            if supported || retry {
                let t = Instant::now();
                let reading = self.landing_readout(
                    frame,
                    rows.outline_cleaned(),
                    floor,
                    outcome.detect.as_mut(),
                )?;
                (outcome.result, outcome.score) =
                    reading.verdict(supported, previous.filter(|_| departed), &mut last_score);
                outcome.settled = supported && outcome.result == "landed";
                outcome.score_ms += t.elapsed().as_secs_f64() * 1000.;
            }
            if outcome.result != "unknown" {
                break;
            }
            let poll = if retry {
                ms(100.)
            } else {
                ms(self.c.f("settle_poll_ms"))
            };
            self.ctl.sleep(
                self.ctl.generation(),
                poll.max(self.frame_period)
                    .min(deadline.saturating_sub(start.elapsed())),
            );
        }
        let t = Instant::now();
        if outcome.result == "landed" && previous.is_some() {
            let mut reread = Frame::default();
            for delay in [self.c.f("score_reread_first_ms"), 250., 250.] {
                if outcome.score.is_some() && outcome.score != previous {
                    break;
                }
                if self.ctl.guard(g, true).is_err() {
                    break;
                }
                self.ctl.sleep(g, ms(delay));
                if self.ctl.guard(g, true).is_err() {
                    break;
                }
                // The landing is already confirmed. A missing HUD sample cannot undo it.
                match self.reread_landing(w, &mut reread, floor) {
                    None => break,
                    Some(LandingReadout::Dead) => {
                        outcome.result = "dead";
                        outcome.settled = false;
                        outcome.score = None;
                        if let Some(old) = outcome.frame.replace(reread) {
                            self.recycle_frame(old);
                        }
                        outcome.detect = None;
                        break;
                    }
                    Some(LandingReadout::Board(Some(n))) => outcome.score = Some(n),
                    _ => {}
                }
            }
        }
        if outcome.result == "unknown" && !w.still_current()? {
            return Ok(None);
        }
        outcome.score_ms += t.elapsed().as_secs_f64() * 1000.;
        Ok(Some(outcome))
    }
}
enum LandingReadout {
    Board(Option<i32>),
    Dead,
    Unclear,
}
impl LandingReadout {
    fn board(raw: Option<i32>, previous: Option<i32>) -> Self {
        Self::Board(same_game_score(previous, raw))
    }

    fn verdict(
        self,
        supported: bool,
        takeoff_score: Option<i32>,
        last: &mut Option<i32>,
    ) -> (&'static str, Option<i32>) {
        match self {
            Self::Dead => ("dead", None),
            Self::Unclear => {
                *last = None;
                ("unknown", None)
            }
            Self::Board(score) => {
                let repeated_gain =
                    score == *last && takeoff_score.zip(score).is_some_and(|(old, n)| n > old);
                *last = score.filter(|_| takeoff_score.is_some());
                if supported || repeated_gain {
                    ("landed", score)
                } else {
                    ("unknown", None)
                }
            }
        }
    }
}
struct Landing {
    result: &'static str,
    settled: bool,
    error: Option<String>,
    score: Option<i32>,
    frame: Option<Frame>,
    detect: Option<Detection>,
    score_ms: f64,
}
impl Landing {
    // The deadline belongs to one in-flight PrintWindow call, across settle passes.
    fn wait_for_reference(
        &mut self,
        pending: bool,
        deadline: &mut Option<Instant>,
        now: Instant,
    ) -> bool {
        if !pending {
            return false;
        }
        let until = deadline.get_or_insert_with(|| now + Duration::from_secs(15));
        if now < *until {
            return true;
        }
        self.error = Some("等待本跳的窗口参考截图超过 15 秒".into());
        false
    }

    fn pause_reason(&self, stalled: i32) -> Option<&str> {
        match self.result {
            "unknown" => Some(
                self.error
                    .as_deref()
                    .unwrap_or("棋子和分数都未能确认本跳结果"),
            ),
            "landed" if stalled >= 3 => Some("连续三跳分数没有变化"),
            _ => None,
        }
    }

    fn next_blind_hold(
        &self,
        previous: Option<(f64, i64)>,
        aimed: bool,
        hold: f64,
    ) -> Option<(f64, i64)> {
        if self.result != "landed" || self.detect.as_ref().is_some_and(|d| d.ambiguous_target) {
            return None;
        }
        if aimed {
            Some((hold, 0))
        } else {
            previous.map(|(hold, used)| (hold, used + 1))
        }
    }

    fn after_input(observation: Result<Self>) -> Self {
        observation.unwrap_or_else(|reason| Self {
            error: Some(reason),
            ..Self::default()
        })
    }
}
impl Default for Landing {
    fn default() -> Self {
        Self {
            result: "unknown",
            settled: false,
            error: None,
            score: None,
            frame: None,
            detect: None,
            score_ms: 0.,
        }
    }
}

fn settled_aim_seed(
    vision: &mut Vision,
    landed: &mut Landing,
) -> Result<Option<crate::vision::Aim>> {
    if landed.result != "landed" || !landed.settled {
        return Ok(None);
    }
    let (Some(after), Some(detect)) = (landed.frame.as_ref(), landed.detect.as_mut()) else {
        return Ok(None);
    };
    if detect.piece.is_none() {
        return Ok(None);
    }
    if detect.target.is_none() && !detect.ambiguous_target {
        vision.complete_target(after, detect)?;
    }
    Ok(detect.aim())
}

fn occlusion_message(id: u32) -> String {
    format!("游戏画面持续无法识别人物，人物所在区域被悬浮窗遮挡（PID {id}），已停止")
}

fn hidden_piece_in_frames(
    vision: &mut Vision,
    cfg: &Config,
    game: &Frame,
    visible: &Frame,
    covering: impl FnOnce([i32; 4]) -> Option<Overlay>,
) -> Option<Overlay> {
    if !game.valid()
        || !visible.valid()
        || (game.width, game.height) != (visible.width, visible.height)
    {
        return None;
    }
    let (normalized, rows) = game.resized_for_recognition(cfg).ok()?;
    let reference = normalized.as_ref().unwrap_or(game);
    let mut detection = vision
        .detect_piece_only_with_outline_cleaned(reference, rows.outline_cleaned())
        .ok()?;
    crate::runtime::map_detection_to_capture(
        &mut detection,
        game.width as f64 / reference.width as f64,
        rows,
    );
    let [x, y, width, height] = detection.piece?.bbox;
    let owner = covering([x, y, x + width, y + height])?;
    let x0 = x.clamp(0, game.width as i32) as usize;
    let y0 = y.clamp(0, game.height as i32) as usize;
    let x1 = x.saturating_add(width).clamp(x0 as i32, game.width as i32) as usize;
    let y1 = y.saturating_add(height).clamp(y0 as i32, game.height as i32) as usize;
    let span = (x1 - x0) * 3;
    let changed = span > 0
        && (y0..y1).any(|row| {
            let lo = (row * game.width + x0) * 3;
            let roi = lo..lo + span;
            game.bgr[roi.clone()] != visible.bgr[roi]
        });
    if !changed {
        return None;
    }
    vision.reset_prior();
    let (normalized, vis_rows) = visible.resized_for_recognition(cfg).ok()?;
    vision
        .detect_piece_only_with_outline_cleaned(
            normalized.as_ref().unwrap_or(visible),
            vis_rows.outline_cleaned(),
        )
        .ok()?
        .piece
        .is_none()
        .then_some(owner)
}

fn same_window(a: &Window, b: &Window) -> bool {
    a.hwnd == b.hwnd && a.pid == b.pid && a.title == b.title && a.client_rect == b.client_rect
}
fn refresh_period() -> Duration {
    use windows_sys::Win32::Graphics::Dwm::{DwmGetCompositionTimingInfo, DWM_TIMING_INFO};
    let mut info = DWM_TIMING_INFO {
        cbSize: std::mem::size_of::<DWM_TIMING_INFO>() as u32,
        ..Default::default()
    };
    if unsafe { DwmGetCompositionTimingInfo(std::ptr::null_mut(), &mut info) } >= 0 {
        let rate = info.rateRefresh;
        if rate.uiNumerator > 0 && rate.uiDenominator > 0 {
            return sec(rate.uiDenominator as f64 / rate.uiNumerator as f64);
        }
    }
    ms(17.)
}
fn diagnostics(game: &mut Game<'_>) -> Result<()> {
    let o = game.o;
    let cfg = game.c;
    if o.probe && o.jump_test {
        return Err("探测与单次试跳不能同时使用".into());
    }
    if o.click_xy.is_some() && (!o.probe || o.jump_test || o.dry_run) {
        return Err("--click-xy 仅用于独立的 --probe".into());
    }
    let find = || Window::find(cfg, (1, 1))?.ok_or_else(|| "未找到游戏窗口".to_string());
    let g = game.ctl.generation();
    let mut w = find()?;
    let raw_frame = |w: &Window| {
        w.capture(game.mode)?
            .ok_or_else(|| "客户区已变化，取消本次诊断".to_string())
    };
    if !o.dry_run && !o.no_activate && !o.background {
        {
            let _guard = game.ctl.guard(g, true)?;
            w.activate()?
        }
        game.ctl.sleep(g, ms(400.));
        w = find()?;
    }
    if let Some(xy) = &o.click_xy {
        let (x, y) = xy.split_once(',').ok_or("click-xy 需要两个比例")?;
        drop(game.ctl.guard(g, true)?);
        let frame = raw_frame(&w)?.for_recognition(cfg)?;
        if frame.is_solid_color()
            || frame.has_dark_center(cfg)
            || matches!(
                game.screen.state(&frame, cfg)?,
                ScreenState::SkinModal | ScreenState::ResultPending
            )
        {
            return Err("当前画面不适合探测点击".into());
        }
        if game
            .press(
                &w,
                g,
                (
                    x.parse().map_err(|_| "x 无效")?,
                    y.parse().map_err(|_| "y 无效")?,
                ),
                60.,
            )?
            .0
            != PressOutcome::Sent
        {
            return Err("控制请求已取消探测点击".into());
        }
        game.ctl.sleep(g, ms(400.));
    }
    let jump = o.jump_test && !o.dry_run;
    let timing = JumpTiming::initial(cfg, o);
    let count = if jump {
        o.burst.max(1).checked_add(1).ok_or("连拍次数过大")?
    } else {
        o.samples.max(1)
    };
    for i in 0..count {
        drop(game.ctl.guard(g, true)?);
        let fresh = find()?;
        if !same_window(&w, &fresh) {
            game.vision.reset_prior()
        }
        w = fresh;
        let raw = raw_frame(&w)?;
        if o.dry_run || jump {
            let (mut f, f_rows) = raw.mapped_for_recognition(cfg)?;
            let mut d = game
                .vision
                .detect_with_outline_cleaned(&f, f_rows.outline_cleaned())?;
            let test_press = i == 0 && jump;
            if test_press {
                let first = d.aim();
                if first.is_none()
                    || !game
                        .screen
                        .state(&f, cfg)?
                        .playable(&f, cfg, game.screen, &d)
                {
                    return Err("画面未就绪，取消试跳".into());
                }
                game.ctl
                    .sleep(g, ms(cfg.f("acquire_poll_ms")).max(game.frame_period));
                drop(game.ctl.guard(g, true)?);
                let (next_f, next_rows) = raw_frame(&w)?.mapped_for_recognition(cfg)?;
                f = next_f;
                d = game
                    .vision
                    .detect_with_outline_cleaned(&f, next_rows.outline_cleaned())?;
                if !game
                    .screen
                    .state(&f, cfg)?
                    .playable(&f, cfg, game.screen, &d)
                    || !d.aim().is_some_and(|aim| aim.confirmed(first, cfg))
                {
                    return Err("无法确认新帧目标，取消试跳".into());
                }
            }
            let explicit_ms = (test_press && o.hold_ms > 0.).then_some(o.hold_ms);
            let row = timing.detection(&d, explicit_ms);
            if test_press {
                let duration = row["hold_ms"].as_f64().ok_or("无法确认棋子和目标")?;
                if game.jump(&w, g, duration)?.0 != PressOutcome::Sent {
                    return Err("控制请求已取消试跳".into());
                }
            }
            println!("{row}");
            let name = if !jump {
                format!("dry_{i:03}.png")
            } else if i == 0 {
                "before.png".into()
            } else {
                format!("after_{:02}.png", i - 1)
            };
            game.ensure_artifact(&name, &annotated(&f, &d))?;
        } else {
            let name = if o.samples == 0 {
                "probe.png".into()
            } else {
                format!("sample_{i:03}.png")
            };
            game.ensure_artifact(&name, &raw)?
        }
        if i + 1 < count {
            game.ctl.sleep(
                g,
                sec(if jump {
                    o.burst_interval
                } else {
                    o.sample_interval
                }),
            )
        }
    }
    Ok(())
}
enum End {
    Stopped,
    Finished(&'static str),
    WindowGone,
}

#[derive(Clone, Copy)]
struct ConfirmRecord {
    aim: Aim,
    score: Option<i32>,
    captured_at: Instant,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum ConfirmDecision {
    NeedMoreTime(Duration),
    NeedSecondFrame,
    ScoreChanged,
    VectorUnstable,
    WaitRipple(f64),
    Confirmed(f64),
}

#[allow(clippy::too_many_arguments)]
fn evaluate_confirm_gate(
    prev: Option<ConfirmRecord>,
    now: Instant,
    aim: Aim,
    curr_score: Option<i32>,
    require_some_score: bool,
    prev_frame: Option<&Frame>,
    curr_frame: &Frame,
    piece: &Piece,
    target: &Block,
    row_bg: &[u8],
    slope: f64,
    ripple_wait_start: Option<Instant>,
) -> ConfirmDecision {
    let Some(prev) = prev else {
        return ConfirmDecision::NeedSecondFrame;
    };
    let min_gap = Duration::from_millis(60);
    let elapsed = now.saturating_duration_since(prev.captured_at);
    if elapsed < min_gap {
        return ConfirmDecision::NeedMoreTime(min_gap - elapsed);
    }
    let score_ok = if require_some_score {
        prev.score.is_some() && curr_score == prev.score
    } else {
        curr_score == prev.score
    };
    if !score_ok {
        return ConfirmDecision::ScoreChanged;
    }
    if !aim.vector_stable(prev.aim, 1.0) {
        return ConfirmDecision::VectorUnstable;
    }
    let ripple = ripple_ring_score(prev_frame, curr_frame, piece, Some(target), row_bg, slope);
    if ripple > 0.18
        && ripple_wait_start
            .is_none_or(|start| now.saturating_duration_since(start) < Duration::from_millis(600))
    {
        return ConfirmDecision::WaitRipple(ripple);
    }
    ConfirmDecision::Confirmed(ripple)
}

enum DwellPoll {
    Score(Option<i32>),
    Dead(Frame),
    Stop,
}

#[allow(clippy::too_many_arguments)]
fn run_bonus_dwell(
    expected_bonus: Option<i32>,
    center_cap: i32,
    landed_result: &mut &'static str,
    landed_settled: &mut bool,
    landed_score: &mut Option<i32>,
    pre_score: Option<i32>,
    max_dwell: Duration,
    poll_interval: Duration,
    mut poll_fn: impl FnMut(Duration) -> DwellPoll,
) -> (Option<i32>, Option<Frame>) {
    let Some(bonus_pts) = expected_bonus.filter(|&b| b > 0) else {
        return (None, None);
    };
    if *landed_result != "landed" {
        return (None, None);
    }
    let mut base_score = None;
    let mut reading = landed_score.take();
    let mut previous_reading = None;
    let mut remaining = max_dwell;
    loop {
        if let Some(n) = same_game_score(pre_score, reading) {
            if let Some(takeoff) = pre_score {
                let gain = n - takeoff;
                if base_score.is_some_and(|base| n - base == bonus_pts) {
                    *landed_score = Some(n);
                    return (base_score, None);
                }
                if is_base_award(gain, center_cap) {
                    // The first OCR sample may be wrong. A later plausible base can replace it.
                    base_score = Some(n);
                    *landed_score = Some(n);
                } else if is_base_award(gain - bonus_pts, center_cap) {
                    *landed_score = Some(n);
                    return (None, None);
                } else if gain == 0 && base_score.is_none() {
                    *landed_score = Some(n);
                }
            } else if previous_reading == Some(n) {
                // Without a takeoff score an isolated OCR spike must not become the game score.
                *landed_score = Some(n);
            }
        }
        previous_reading = reading;
        let step = poll_interval.min(remaining);
        if step.is_zero() {
            break;
        }
        let started = Instant::now();
        match poll_fn(step) {
            DwellPoll::Stop => break,
            DwellPoll::Dead(dead_frame) => {
                *landed_result = "dead";
                *landed_settled = false;
                *landed_score = None;
                return (None, Some(dead_frame));
            }
            DwellPoll::Score(sample) => reading = sample,
        }
        remaining = remaining.saturating_sub(started.elapsed().max(step));
    }
    (base_score, None)
}

#[allow(clippy::too_many_arguments)]
fn build_diag_report(
    tag: &str,
    id: &str,
    jump_index: u64,
    result: &str,
    before_det: &Detection,
    before_diag: Option<&TargetDiagnostics>,
    closed_loop: Option<&ClosedLoopResult>,
    after_det: Option<&Detection>,
    ripple_score: f64,
    requested_hold_ms: f64,
    actual_hold_ms: f64,
    jitter_ms: f64,
) -> JumpDiagReport {
    let dot_candidates = before_diag
        .map(|dg| {
            dg.dot_candidates
                .iter()
                .map(|c| DotCandidateDiag {
                    cx: c.cx,
                    cy: c.cy,
                    bbox: c.bbox,
                    area: c.area,
                    aspect: c.aspect,
                    fill_rate: c.fill_rate,
                    outer_ring_dv: c.outer_ring_dv,
                    outer_ring_min_dc: c.outer_ring_min_dc,
                    midline_dy: c.midline_dy,
                    accepted: c.accepted,
                    reject_reason: c.reject_reason.map(str::to_owned),
                })
                .collect()
        })
        .unwrap_or_default();
    let white_block = before_diag.and_then(|dg| {
        dg.white_block.map(|wb| WhiteBlockDiag {
            is_white_block: wb.is_white_block,
            white_ratio: wb.white_ratio,
            median_bg_dist: wb.median_bg_dist,
        })
    });
    let top_face = before_det.target.as_ref().map(|t| TopFaceDiag {
        model: before_diag
            .map(|dg| dg.top_face_model)
            .filter(|m| !m.is_empty())
            .unwrap_or("diamond")
            .to_owned(),
        center_x: t.x,
        center_y: t.y,
        top_y: t.top_y,
        top_width: t.top_width,
        bbox: t.bbox,
        contour_pts: before_diag
            .map(|dg| dg.contour_pts.clone())
            .unwrap_or_default(),
    });
    let foot_bottom = |p: &Piece| {
        if p.bbox[3] > 0 {
            f64::from(p.bbox[1] + p.bbox[3])
        } else {
            p.y
        }
    };
    let piece = before_det.piece.as_ref().map(|p| PieceDiag {
        x: p.x,
        y: p.y,
        foot_bottom_y: foot_bottom(p),
        bbox: p.bbox,
        source: p.source.to_owned(),
    });
    let p1 = after_det.and_then(|d| d.piece.as_ref());
    let closed_loop_diag = closed_loop.map(|cl| {
        let (c1_x, c1_y) = before_det
            .target
            .as_ref()
            .map(|t0| (Some(t0.x + cl.cam_shift.0), Some(t0.y + cl.cam_shift.1)))
            .unwrap_or((None, None));
        ClosedLoopDiag {
            along_err_px: cl.along_err,
            cross_err_px: cl.cross_err,
            reg_trusted: cl.reg_trusted,
            method: cl.method.to_owned(),
            c1_x,
            c1_y,
            p1_x: p1.map(|p| p.x),
            p1_y: p1.map(|p| p.y),
            p1_foot_bottom_y: p1.map(foot_bottom),
        }
    });
    let notes = before_diag.and_then(|dg| dg.special_kind.map(|k| format!("{k:?}")));
    JumpDiagReport {
        tag: tag.to_owned(),
        id: id.to_owned(),
        jump_index,
        result: result.to_owned(),
        dot_candidates,
        white_block,
        top_face,
        piece,
        closed_loop: closed_loop_diag,
        ripple_score,
        timing: TimingDiag {
            requested_hold_ms,
            actual_hold_ms,
            jitter_ms,
        },
        notes,
    }
}

fn round(game: &mut Game<'_>, config_path: &Path, wait: f64) -> Result<End> {
    let cfg = game.c;
    let o = game.o;
    let ctl_key = cfg.s("pause_hotkey");
    game.round_start = None;
    let dir = o
        .log_dir
        .clone()
        .unwrap_or_else(|| asset_dir().join("logs"));
    let mut records = Records::new(dir.clone());
    game.status = records.fields();
    merge(
        &mut game.status,
        json!({"pid":std::process::id(),"started":chrono::Local::now().timestamp(),"pause_hotkey":ctl_key,"max_jumps":cfg.0["max_jumps"],"daemon":o.daemon,"config":config_path,"k":cfg.f("k"),"background_kernel":"rust"}),
    );
    game.report("starting", json!({}));
    let mut window = game.gate(true, (wait > 0.).then(|| sec(wait)))?;
    let active_start = game.ctl.clock();
    if window.is_some() {
        game.round_start = Some(active_start)
    }
    let runtime_limit = cfg.f("max_runtime_s");
    let remaining_runtime = |clock: Duration| {
        if runtime_limit > 0. {
            sec(runtime_limit).saturating_sub(clock.saturating_sub(active_start))
        } else {
            Duration::MAX
        }
    };
    let mut k = cfg.f("k");
    let base = k;
    let mut best_k = k;
    let mut longest = 0;
    let mut alive = 0;
    let mut death_streak = 0;
    let mut ema = 0.;
    let mut previous_confirm: Option<ConfirmRecord> = None;
    let mut ripple_wait_start: Option<Instant> = None;
    let mut calibrator = OnlineCalibrator::new(cfg.f("k"), cfg.f("b"));
    let mut residual_agent = ResidualAgent::default();
    let mut attempts = 0;
    let mut rejects = 0;
    let mut missing_under_overlay = None;
    // Only a measured jump that landed can supply a fallback duration.
    let mut blind: Option<(f64, i64)> = None;
    let adaptive = !o.calibrate && cfg.f("gamma") > 0.;
    let mut last_error = None;
    let mut acquisition = Instant::now();
    let mut pressed_button = None;
    let mut calibration = Vec::new();
    let mut band = 0;
    let mut band_ok = 0;
    let mut band_attempts = 0;
    let mut baseline = true;
    let mut score_window = None;
    let mut last_progress = game.ctl.clock();
    let mut warned = false;
    let limit = cfg.0["max_jumps"].as_u64().unwrap();
    let mut f = Frame::default();
    let end = loop {
        if game.ctl.state().stopped {
            break End::Stopped;
        }
        if limit != 0 && records.index >= limit && !game.ctl.state().pause {
            break End::Finished("达到最大跳跃次数");
        }
        let g = window
            .as_ref()
            .map_or_else(|| game.ctl.generation(), |(_, g)| *g);
        let interrupted = game.ctl.guard(g, true).is_err();
        let valid_current = if interrupted {
            false
        } else {
            match window.as_ref() {
                Some((w, _)) => w.still_current()? && (o.background || w.is_foreground()),
                None => false,
            }
        };
        if interrupted || !valid_current {
            missing_under_overlay = None;
            baseline = true;
            previous_confirm = None;
            ripple_wait_start = None;
            attempts = 0;
            rejects = 0;
            ema = 0.;
            last_error = None;
            let timeout = if interrupted {
                let t = cfg.f("startup_wait_s");
                (t > 0.).then(|| sec(t))
            } else {
                Some(sec(cfg.f("window_wait_s")))
            };
            window = game.gate(false, timeout)?;
            if window.is_none() && !game.ctl.state().stopped {
                break End::WindowGone;
            }
            acquisition = Instant::now();
            last_progress = game.ctl.clock();
            warned = false;
            continue;
        }
        // Taking the snapshot invalidates the plan unless this iteration explicitly keeps it.
        let (w, g) = window.take().unwrap();
        let clock = game.ctl.clock();
        if remaining_runtime(clock).is_zero() {
            break End::Finished("达到最长运行时间");
        }
        if !warned && clock.saturating_sub(last_progress) >= sec(90.) {
            eprintln!("已有 90 秒未完成一跳，请检查窗口");
            warned = true;
        }
        let rows = match game.recognition_frame_into(&w, &mut f) {
            Ok(Some(rows)) => rows,
            Ok(None) => continue,
            Err(reason) => {
                missing_under_overlay = None;
                game.report(
                    "capture_blocked",
                    json!({"game_state":"capture_blocked","stop_reason":reason}),
                );
                previous_confirm = None;
                ripple_wait_start = None;
                baseline = true;
                attempts = 0;
                game.vision.reset_prior();
                game.ctl.sleep(g, ms(250.));
                window = Some((w, g));
                continue;
            }
        };
        if game.ctl.guard(g, true).is_err() {
            window = Some((w, g));
            continue;
        }
        let session = (w.hwnd, w.pid, g);
        let state = game.screen.state(&f, cfg)?;
        if let ScreenState::Start(p) | ScreenState::Restart(p) = state {
            missing_under_overlay = None;
            previous_confirm = None;
            ripple_wait_start = None;
            baseline = true;
            game.vision.reset_prior();
            let dead = state.is_result();
            game.report(
                "acquiring",
                json!({"game_state":if dead{"game_over"}else{"start_page"},"stop_reason":""}),
            );
            let button = (session, dead);
            if pressed_button != Some(button) {
                match game
                    .press(&w, g, (p[0] / f.width as f64, rows.fraction(p[1])), 60.)?
                    .0
                {
                    PressOutcome::Sent => {
                        pressed_button = Some(button);
                        score_window = None;
                    }
                    PressOutcome::WindowChanged | PressOutcome::Suppressed => {
                        // Re-read the visible button. Only the outer loop can tell
                        // whether the game window or its foreground status changed.
                        game.ctl.sleep(g, ms(250.));
                        window = Some((w, g));
                        continue;
                    }
                }
            }
            attempts += 1;
            if attempts >= cfg.i("detect_retry_limit") {
                return Err("开始/重玩按钮持续未消失".into());
            }
            game.ctl.sleep(g, ms(1400.));
            window = Some((w, g));
            continue;
        }
        let detection = match state {
            ScreenState::Board | ScreenState::UnknownDark => {
                game.vision.set_streak(records.streak);
                Some(
                    game.vision
                        .detect_with_outline_cleaned(&f, rows.outline_cleaned())?,
                )
            }
            _ => None,
        };
        let overlay = detection
            .as_ref()
            .filter(|d| game.mode == CaptureMode::Screen && d.aim().is_none())
            .and_then(|_| w.overlap(w.client_rect));
        if let Some(overlay) = overlay {
            // An overlap alone cannot block a readable frame. Retry an unreadable
            // board without input, including the blind-jump fallback.
            if matches!(overlay, Overlay::Other(_))
                && detection.as_ref().is_some_and(|d| d.piece.is_none())
            {
                let (since, tries) = missing_under_overlay.get_or_insert((Instant::now(), 0_i64));
                let limit = cfg.i("detect_retry_limit");
                *tries = (*tries + 1).min(limit);
                if *tries >= limit {
                    if let Some(Overlay::Other(id)) = game.hidden_piece_overlay(&w, *since) {
                        if game.ctl.guard(g, true).is_ok() {
                            return Err(occlusion_message(id));
                        }
                    }
                    if !game.capturer.awaiting_reference(*since) {
                        missing_under_overlay = None;
                    }
                }
            } else {
                missing_under_overlay = None;
            }
            previous_confirm = None;
            ripple_wait_start = None;
            attempts = 0;
            rejects = 0;
            blind = None;
            baseline = true;
            game.vision.reset_prior();
            game.report(
                "acquiring",
                json!({"game_state":"acquiring","stop_reason":""}),
            );
            game.ctl.sleep(g, ms(300.));
            window = Some((w, g));
            continue;
        }
        missing_under_overlay = None;
        let mut dark_score = None;
        let detection = detection.filter(|d| match state {
            ScreenState::Board => true,
            ScreenState::UnknownDark => {
                dark_score = game.screen.dark_board_score(&f, cfg, d);
                dark_score.is_some()
            }
            _ => false,
        });
        let Some(d) = detection else {
            let (phase, reason) = match state {
                ScreenState::ResultPending => ("result_pending", "正在结算，等待重玩按钮出现。"),
                ScreenState::SkinModal => ("blocked_modal", "请在游戏中关闭获得新皮肤提示。"),
                _ => (
                    "unrecognized_dark",
                    "画面较暗，尚无法确认棋子与平台，等待重新识别。",
                ),
            };
            if state == ScreenState::UnknownDark && game.status["state"] != phase {
                game.debug("last_unrecognized_dark.png", &f);
            }
            game.report(phase, json!({"game_state":phase,"stop_reason":reason}));
            pressed_button = None;
            attempts = 0;
            previous_confirm = None;
            ripple_wait_start = None;
            baseline = true;
            game.vision.reset_prior();
            game.ctl.sleep(g, ms(300.));
            window = Some((w, g));
            continue;
        };
        pressed_button = None;
        if baseline {
            blind = None;
            let score = dark_score.or_else(|| game.screen.score(&f, cfg));
            if score_window.replace(session) == Some(session) {
                records.resync_same_game(score);
            } else {
                records.resync(score);
            }
            baseline = false
        }
        game.report("acquiring",json!({"piece_source":d.piece.as_ref().map(|p|p.source),"piece_shape_score":d.piece.as_ref().map(|p|p.shape_score),"game_state":"playing","stop_reason":"","score":records.prev}));
        let timing = JumpTiming::new(cfg, o, k, band, records.index);
        k = timing.k;
        let k_before = k;
        let pair = d.aim().zip(d.target.as_ref());
        let mut last_ripple_score = 0.0;
        let mut jump_meta: Option<(JumpDir, [f64; crate::residual_mlp::IN_DIM])> = None;
        let mut before_bonus = None;
        let mut before_diag = None;
        let (dist, axis, hold, bias) = if let Some((aim, t)) = pair {
            let piece = d.piece.as_ref().unwrap();
            let curr_score = dark_score.or_else(|| game.screen.score(&f, cfg));
            let prev_frame = game
                .confirm_frame_scratch
                .valid()
                .then_some(&game.confirm_frame_scratch);
            let now = Instant::now();
            match evaluate_confirm_gate(
                previous_confirm,
                now,
                aim,
                curr_score,
                state == ScreenState::Board,
                prev_frame,
                &f,
                piece,
                t,
                game.vision.masks.background_row_bgr(),
                cfg.f("axis_slope"),
                ripple_wait_start,
            ) {
                ConfirmDecision::NeedMoreTime(rem) => {
                    game.ctl.sleep(g, rem.max(ms(5.)));
                    window = Some((w, g));
                    continue;
                }
                ConfirmDecision::NeedSecondFrame => {
                    previous_confirm = Some(ConfirmRecord {
                        aim,
                        score: curr_score,
                        captured_at: now,
                    });
                    copy_frame_into(&f, &mut game.confirm_frame_scratch);
                    ripple_wait_start = None;
                    game.ctl
                        .sleep(g, ms(cfg.f("acquire_poll_ms")).max(game.frame_period));
                    window = Some((w, g));
                    continue;
                }
                ConfirmDecision::ScoreChanged | ConfirmDecision::VectorUnstable => {
                    attempts += 1;
                    if attempts >= cfg.i("detect_retry_limit") {
                        if game.mode != CaptureMode::Screen
                            || w.overlap(w.client_rect).is_none()
                        {
                            return Err("连续识别到的位置不稳定，已停止".into());
                        }
                        attempts = 0;
                    }
                    previous_confirm = Some(ConfirmRecord {
                        aim,
                        score: curr_score,
                        captured_at: now,
                    });
                    copy_frame_into(&f, &mut game.confirm_frame_scratch);
                    ripple_wait_start = None;
                    game.ctl
                        .sleep(g, ms(cfg.f("acquire_poll_ms")).max(game.frame_period));
                    window = Some((w, g));
                    continue;
                }
                ConfirmDecision::WaitRipple(_) => {
                    if ripple_wait_start.is_none() {
                        ripple_wait_start = Some(now);
                    }
                    previous_confirm = Some(ConfirmRecord {
                        aim,
                        score: curr_score,
                        captured_at: now,
                    });
                    copy_frame_into(&f, &mut game.confirm_frame_scratch);
                    game.ctl.sleep(g, ms(65.).max(game.frame_period));
                    window = Some((w, g));
                    continue;
                }
                ConfirmDecision::Confirmed(ripple_score) => {
                    last_ripple_score = ripple_score;
                    ripple_wait_start = None;
                }
            }
            attempts = 0;
            let (axis, along_dist, cross) =
                axis_components(t.x - aim.piece.0, t.y - aim.piece.1, cfg.f("axis_slope"));
            if along_dist <= 0.
                || along_dist < cfg.f("min_jump_dist_ratio") * f.width as f64 * 0.4
                || along_dist > cfg.f("max_jump_dist_ratio") * f.width as f64
                || cross / along_dist.abs().max(1.) > cfg.f("axis_max_cross_ratio") + 0.20
            {
                rejects += 1;
                if rejects >= cfg.i("detect_retry_limit") {
                    if game.mode != CaptureMode::Screen || w.overlap(w.client_rect).is_none() {
                        return Err(format!(
                            "沿轴距离或方向持续异常，已停止。本次距离 {along_dist:.1}px"
                        ));
                    }
                    rejects = 0;
                }
                previous_confirm = None;
                ripple_wait_start = None;
                game.ctl.sleep(g, ms(250.));
                window = Some((w, g));
                continue;
            }
            rejects = 0;
            let (d_eff, _along, cross_vec) =
                effective_jump_distance(aim.piece, aim.target, cfg.f("axis_slope"));
            let dir = JumpDir::from_points(aim.piece.0, aim.target.0);
            let (timed_dist, phys_hold) =
                if calibrator.params(dir).promoted && !o.calibrate && !o.bias_sweep {
                    (d_eff, calibrator.predict(dir, d_eff))
                } else {
                    timing.distance_and_hold(t, d_eff, ema)
                };
            let phys_hold_clamped = phys_hold.clamp(
                cfg.f("press_duration_min_ms"),
                cfg.f("press_duration_max_ms"),
            );
            before_bonus = game.vision.last_target_bonus();
            before_diag = game.vision.last_target_diag().cloned();
            let scale_x = (f.width as f64 / 553.0).max(1e-6);
            let scale_y = (f.height as f64 / 1050.0).max(1e-6);
            let feat_input = ResidualFeatureInput {
                d_eff,
                dir_right: dir == JumpDir::Right,
                top_width: t.top_width,
                bbox_w: f64::from(t.bbox[2]),
                bbox_h: f64::from(t.bbox[3]),
                scale_x,
                scale_y,
                cross_vec,
                white_bg_dist: before_diag
                    .as_ref()
                    .and_then(|dg| dg.white_block.as_ref())
                    .map_or(0.0, |wb| wb.median_bg_dist),
                is_ellipse: before_diag
                    .as_ref()
                    .is_some_and(|dg| dg.top_face_model == "ellipse"),
                shadow_stripped: before_diag.as_ref().is_some_and(|dg| dg.shadow_stripped),
            };
            let features = build_features(&feat_input);
            let res_ms = if !o.calibrate && !o.bias_sweep {
                residual_agent.predict_residual_ms(&features, phys_hold_clamped)
            } else {
                0.0
            };
            let hold = (phys_hold_clamped + res_ms).clamp(
                cfg.f("press_duration_min_ms"),
                cfg.f("press_duration_max_ms"),
            );
            jump_meta = Some((dir, features));
            (Some(timed_dist), axis, hold, timing.bias_pct)
        } else {
            previous_confirm = None;
            ripple_wait_start = None;
            if d.ambiguous_target {
                blind = None;
            }
            game.vision.reset_prior();
            attempts += 1;
            if attempts < cfg.i("detect_retry_limit") {
                game.ctl.sleep(g, ms(300.));
                window = Some((w, g));
                continue;
            }
            game.debug(
                &format!(
                    "fail_{}.png",
                    chrono::Local::now().format("%Y%m%d_%H%M%S_%f")
                ),
                &f,
            );
            if d.piece.is_none() && cfg.b("piece_skin_shape_enabled") {
                return Err("无法可靠识别人物或皮肤，已停止".into());
            }
            let Some((hold, _)) = blind.filter(|(_, n)| *n < cfg.i("blind_jump_limit")) else {
                return Err("识别重试次数已用尽".into());
            };
            attempts = 0;
            (
                None,
                (0., 0.),
                hold.clamp(
                    cfg.f("press_duration_min_ms"),
                    cfg.f("press_duration_max_ms"),
                ),
                0.,
            )
        };
        let acquire = acquisition.elapsed().as_secs_f64() * 1000.;
        if remaining_runtime(game.ctl.clock()).is_zero() {
            break End::Finished("达到最长运行时间");
        }
        let actual_hold_ms = match game.jump(&w, g, hold)? {
            (PressOutcome::Sent, measured_ms) => measured_ms,
            (PressOutcome::WindowChanged, _) => {
                // Reacquire the aim if a toolbar intercepted every press point.
                // Only an actual window/focus change needs the startup countdown.
                previous_confirm = None;
                ripple_wait_start = None;
                game.ctl.sleep(g, ms(250.));
                window = Some((w, g));
                continue;
            }
            (PressOutcome::Suppressed, _) => {
                window = Some((w, g));
                continue;
            }
        };
        let takeoff_score = previous_confirm.take().and_then(|frame| frame.score);
        if let Some(score) = takeoff_score {
            records.confirm_takeoff(score);
        }
        let jitter_ms = actual_hold_ms - hold;
        game.vision.reset_prior();
        ripple_wait_start = None;
        game.report(
            "landing",
            json!({
                "last_hold_ms": hold,
                "last_actual_hold_ms": actual_hold_ms,
                "last_jitter_ms": jitter_ms,
                "last_dist_px": dist,
            }),
        );
        let land_start = Instant::now();
        let mut observation = game.settle(&w, g, &records, &f, None);
        let mut hidden = None;
        let mut previous_cover = None;
        let mut reference_deadline = None;
        while let Ok(Some(landing)) = &mut observation {
            if landing.result != "unknown"
                || game.mode != CaptureMode::Screen
                || game.ctl.guard(g, true).is_err()
                || !w.is_foreground()
                || remaining_runtime(game.ctl.clock()).is_zero()
                || w.overlap(w.client_rect).is_none()
            {
                break;
            }
            match game.hidden_piece_overlay(&w, land_start) {
                Some(Overlay::Allowed) => {
                    previous_cover = None;
                    reference_deadline = None;
                }
                Some(Overlay::Other(id)) if previous_cover == Some(id) => {
                    let reason = occlusion_message(id);
                    landing.error = Some(reason.clone());
                    hidden = Some(reason);
                    break;
                }
                Some(Overlay::Other(id)) => {
                    previous_cover = Some(id);
                    reference_deadline = None;
                }
                None => {
                    if !landing.wait_for_reference(
                        game.capturer.awaiting_reference(land_start),
                        &mut reference_deadline,
                        Instant::now(),
                    ) {
                        break;
                    }
                }
            }
            if let Some(frame) = landing.frame.take() {
                game.recycle_frame(frame);
            }
            observation = game.settle(&w, g, &records, &f, reference_deadline);
        }
        let changed = matches!(observation, Ok(None));
        let mut landed = Landing::after_input(
            observation.and_then(|o| o.ok_or_else(|| "落地观测期间客户区已变化".to_string())),
        );
        if game.ctl.state().stopped && landed.result == "unknown" {
            landed.result = "stopped";
            landed.score = None;
        }
        let landing_ms = (land_start.elapsed().as_secs_f64() * 1000. - landed.score_ms).max(0.);
        let t = pair.map(|(_, t)| t);
        let closed_loop = if landed.result == "landed" {
            d.piece
                .as_ref()
                .zip(t)
                .zip(landed.frame.as_ref())
                .zip(landed.detect.as_ref())
                .and_then(|(((p0, t0), after), d1)| {
                    let p1 = d1.piece.as_ref()?;
                    Some(measure_closed_loop(
                        &f,
                        after,
                        p0,
                        t0,
                        p1,
                        d1,
                        game.vision.masks.background_row_bgr(),
                        cfg,
                    ))
                })
        } else {
            None
        };
        let score_floor = records.score_floor();
        let pre_score = same_game_score(score_floor, takeoff_score).or(records.prev);
        let expected_bonus = before_bonus.map(|b| b.points());
        let center_cap = cfg.i("score_bonus_cap") as i32;
        let dwell_started = expected_bonus
            .filter(|_| landed.result == "landed")
            .map(|points| (points, Instant::now()));
        let mut dwell_reread = Frame::default();
        let (intermediate_base_score, dead_dwell_frame) = run_bonus_dwell(
            expected_bonus,
            center_cap,
            &mut landed.result,
            &mut landed.settled,
            &mut landed.score,
            pre_score,
            ms(2800.).min(remaining_runtime(game.ctl.clock())),
            ms(150.),
            |step| {
                if game.ctl.guard(g, true).is_err() {
                    return DwellPoll::Stop;
                }
                game.ctl.sleep(g, step);
                if game.ctl.guard(g, true).is_err() {
                    return DwellPoll::Stop;
                }
                match game.reread_landing(&w, &mut dwell_reread, pre_score.or(score_floor)) {
                    Some(LandingReadout::Dead) => {
                        DwellPoll::Dead(std::mem::take(&mut dwell_reread))
                    }
                    Some(LandingReadout::Board(score)) => DwellPoll::Score(score),
                    Some(LandingReadout::Unclear) => DwellPoll::Score(None),
                    None => DwellPoll::Stop,
                }
            },
        );
        let bonus_wait = dwell_started.map(|(points, start)| (points, start.elapsed().as_millis()));
        let closed_loop = if let Some(dead_frame) = dead_dwell_frame {
            if let Some(old) = landed.frame.replace(dead_frame) {
                game.recycle_frame(old);
            }
            landed.detect = None;
            None
        } else {
            closed_loop
        };
        let err = if landed.result == "landed" {
            landed
                .frame
                .as_ref()
                .zip(landed.detect.as_ref())
                .zip(t)
                .and_then(|((after, d), t)| landing::error(&f, after, d, t, cfg, axis))
        } else {
            None
        };
        let dot_error = if let (Some((e, _, "mask")), Some(after), Some(piece)) = (
            err,
            landed.frame.as_ref(),
            landed.detect.as_ref().and_then(|d| d.piece.as_ref()),
        ) {
            if cfg.f("center_dot_max_offset_px") > 0. {
                match crate::vision::find_dot_near(
                    after,
                    piece.x - e * axis.0,
                    piece.y,
                    cfg.f("center_dot_landing_radius_px"),
                    cfg,
                ) {
                    Ok(dot) => dot.map(|(x, y, _)| (piece.x - x) * axis.0 + (piece.y - y) * axis.1),
                    Err(e) => {
                        eprintln!("落地白点读取失败: {e}");
                        None
                    }
                }
            } else {
                None
            }
        } else {
            None
        };
        if !o.calibrate && !o.bias_sweep {
            if let (Some(cl), Some((dir, features))) = (&closed_loop, jump_meta) {
                residual_agent.observe_landing(&mut calibrator, dir, cl, actual_hold_ms, features);
            }
        }
        if o.save_debug {
            game.debug(
                &format!("jump_{:04}_before.png", records.index + 1),
                &annotated(&f, &d),
            )
        }
        let previous_blind = blind.take();
        if landed.result == "landed" {
            alive += 1;
            death_streak = 0;
            if let (Some((e, width, _)), Some(dist)) = (err, dist) {
                if o.calibrate {
                    calibration.push((hold, dist + e, dist, k))
                }
                if adaptive && e.abs() < width * 0.35 {
                    ema = 0.55 * ema + 0.45 * e / dist.max(1.);
                    let step = cfg.f("max_step_ratio");
                    k = (k * (1. + (-cfg.f("gamma") * ema).clamp(-step, step)))
                        .clamp(base * cfg.f("min_k_ratio"), base * cfg.f("max_k_ratio"));
                }
            }
            if alive > longest {
                longest = alive;
                best_k = k
            }
        } else if landed.result == "dead" {
            alive = 0;
            death_streak += 1;
            if adaptive {
                let factor = if last_error.is_some_and(|e| e > 0.) {
                    0.97
                } else {
                    1.03
                };
                k = (k * factor).clamp(base * cfg.f("min_k_ratio"), base * cfg.f("max_k_ratio"));
                if death_streak >= 3 {
                    k = best_k;
                    death_streak = 0
                }
            }
        }
        let (outcome, applied_bonus) = records.judge_live(
            landed.result,
            landed.score,
            takeoff_score,
            intermediate_base_score,
            center_cap,
            expected_bonus,
        );
        let unresolved = outcome.result == "unknown" && game.ctl.guard(g, true).is_ok();
        if o.save_debug || outcome.result == "dead" || outcome.hit == Some(false) || unresolved {
            let id = chrono::Local::now().format("%Y%m%d_%H%M%S_%f").to_string();
            let tag = if outcome.hit == Some(false) {
                "miss"
            } else {
                outcome.result
            };
            game.debug(&format!("{tag}_{id}_before.png"), &f);
            if let Some(after) = &landed.frame {
                game.debug(&format!("{tag}_{id}_after.png"), after)
            }
            let diag_report = build_diag_report(
                tag,
                &id,
                records.index + 1,
                outcome.result,
                &d,
                before_diag.as_ref(),
                closed_loop.as_ref(),
                landed.detect.as_ref(),
                last_ripple_score,
                hold,
                actual_hold_ms,
                jitter_ms,
            );
            if let Err(e) = export_diag_bundle(
                &game.debug_dir(),
                tag,
                &id,
                &f,
                landed.frame.as_ref(),
                &diag_report,
            ) {
                eprintln!("{e}");
            }
        }
        last_error = err.map(|e| e.0);
        let time = game.ctl.status(game.round_start, "playing");
        let detail = landed
            .error
            .as_deref()
            .unwrap_or(if dist.is_none() { "盲跳" } else { "" });
        let bonus_detail = bonus_wait.map(|(points, waited)| {
            let space = if detail.is_empty() { "" } else { " " };
            format!("{detail}{space}特殊方块预期+{points} 等待{waited}ms")
        });
        records.emit_extended(
            outcome,
            k_before,
            k,
            dist,
            hold,
            err,
            t.is_some_and(|t| t.dot.is_some()),
            bias,
            game.vision.backend(),
            time["pause_total_s"].as_f64().unwrap(),
            time["active_elapsed_s"].as_f64().unwrap(),
            [
                acquire,
                landing_ms,
                landed.score_ms,
                acquisition.elapsed().as_secs_f64() * 1000.,
            ],
            cfg.f("center_hit_tolerance_px"),
            t,
            dot_error,
            bonus_detail.as_deref().unwrap_or(detail),
            Some(actual_hold_ms),
            Some(jitter_ms),
            closed_loop.as_ref().map(|c| c.along_err),
            closed_loop.as_ref().map(|c| c.cross_err),
            applied_bonus,
        )?;
        last_progress = game.ctl.clock();
        warned = false;
        let mut fields = records.fields();
        fields["score"] = json!(outcome.score);
        merge(
            &mut fields,
            json!({
                "last_index": records.index,
                "last_result": outcome.result,
                "k": k,
                "last_actual_hold_ms": actual_hold_ms,
                "last_jitter_ms": jitter_ms,
                "calibration_samples": calibration.len(),
                "calibration_band": o.calibrate.then_some(band + 1),
                "jump_uid": format!("{}-{}", records.run_uid, records.index),
            }),
        );
        game.report(
            if outcome.result == "dead" {
                "dead"
            } else {
                "playing"
            },
            fields,
        );
        if game.ctl.state().stopped {
            break End::Stopped;
        }
        if remaining_runtime(game.ctl.clock()).is_zero() && !game.ctl.state().pause {
            break End::Finished("达到最长运行时间");
        }
        if let Some(reason) = hidden {
            if game.ctl.guard(g, true).is_ok() {
                return Err(reason);
            }
        }
        let effective_stalled = if before_bonus.is_some() {
            0
        } else {
            records.stalled
        };
        if let Some(reason) = landed.pause_reason(effective_stalled) {
            if (!changed || w.same_instance_exists()) && game.ctl.pause_if_current(g, reason) {
                let _ = writeln!(
                    std::io::stdout().lock(),
                    "已暂停：{}。确认游戏画面后按 {} 恢复。",
                    reason.replace(['\r', '\n'], " "),
                    ctl_key
                );
                game.report("pausing", json!({}));
                window = Some((w, g));
                continue;
            }
        }
        if changed {
            continue;
        }
        acquisition = Instant::now();
        if o.calibrate {
            band_attempts += 1;
            if outcome.result == "landed" {
                band_ok += 1
            }
            if band_ok >= o.calib_per_band.max(1)
                || band_attempts >= o.calib_per_band.max(1).saturating_mul(3)
            {
                band += 1;
                band_ok = 0;
                band_attempts = 0;
                if band == o.calib_k_scales.len() {
                    break End::Finished("标定采样完成");
                }
            }
        }
        if outcome.result == "stopped" {
            break End::Stopped;
        }
        let mut seeded_confirm = false;
        if outcome.result == "landed"
            && (limit == 0 || records.index < limit)
            && game.ctl.guard(g, true).is_ok()
        {
            game.vision.set_streak(records.streak);
            if let Some(seed_aim) = settled_aim_seed(game.vision, &mut landed)? {
                previous_confirm = Some(ConfirmRecord {
                    aim: seed_aim,
                    score: landed.score,
                    captured_at: Instant::now(),
                });
                seeded_confirm = true;
            }
            // A piece-only landing can become ambiguous during target completion above.
            blind = landed.next_blind_hold(previous_blind, dist.is_some(), hold);
        }
        if let Some(used) = landed.frame.take() {
            if seeded_confirm {
                let old_scratch = std::mem::replace(&mut game.confirm_frame_scratch, used);
                game.recycle_frame(old_scratch);
            } else {
                game.recycle_frame(used);
            }
        }
        window = Some((w, g));
    };
    if o.calibrate {
        crate::calibration::finish(&calibration, cfg, config_path, &dir, o.persist_calibration)?
    }
    if o.persist_best_k && longest > 0 {
        crate::update_config(config_path, [("k", json!(best_k))])?
    }
    Ok(end)
}
pub(crate) fn run(
    o: &Options,
    cfg: &Config,
    screen: &Screen,
    vision: &mut Vision,
    path: &Path,
) -> Result<()> {
    let ctl = Controls::start(cfg.s("pause_hotkey"), o.worker)?;
    let mode = if o.capture == "printwindow" {
        CaptureMode::PrintWindow
    } else {
        CaptureMode::Screen
    };
    let mut game = Game {
        o,
        c: cfg,
        ctl,
        screen,
        vision,
        capturer: Default::default(),
        raw_scratch: Frame::default(),
        clean_scratch: Frame::default(),
        settle_scratch: Frame::default(),
        confirm_frame_scratch: Frame::default(),
        mode,
        frame_period: refresh_period(),
        round_start: None,
        status: json!({}),
    };
    if o.probe || o.dry_run || o.jump_test {
        return diagnostics(&mut game);
    }
    let mut rounds = 0;
    let mut wait = cfg.f("startup_wait_s");
    let outcome = loop {
        match round(&mut game, path, wait) {
            Ok(End::Stopped) => break Ok(game.ctl.state().stop_reason.unwrap_or("用户停止")),
            Ok(End::Finished(reason)) => {
                rounds += 1;
                if !o.daemon || (o.daemon_max_rounds > 0 && rounds >= o.daemon_max_rounds) {
                    break Ok(reason);
                }
            }
            Ok(End::WindowGone) => {}
            Err(e) => break Err(e),
        }
        if let Some(reason) = game.ctl.state().stop_reason {
            break Ok(reason);
        }
        wait = o.daemon_wait_s;
    };
    if game.ctl.state().stopped {
        game.report("stopping", json!({}))
    }
    game.report(
        "stopped",
        json!({"stop_reason":match &outcome{Ok(s)=>*s,Err(e)=>e.as_str()},"elapsed_running":false}),
    );
    outcome.map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pending_landing_reference_survives_multiple_observations_but_has_a_deadline() {
        let mut landing = Landing::default();
        let mut deadline = None;
        let start = Instant::now();
        let at = |millis| start + Duration::from_millis(millis);

        for elapsed in [0, 5200, 8000, 10400] {
            assert!(landing.wait_for_reference(true, &mut deadline, at(elapsed)));
            assert_eq!(deadline, Some(at(15000)));
        }
        // A completed read without evidence of a covered pawn ends observation.
        assert!(!landing.wait_for_reference(false, &mut deadline, at(10401)));
        assert!(landing.error.is_none());
        assert!(!landing.wait_for_reference(true, &mut deadline, at(15000)));
        assert_eq!(
            landing.pause_reason(0),
            Some("等待本跳的窗口参考截图超过 15 秒")
        );
    }

    #[test]
    fn overlay_requires_a_missing_visible_pawn_and_changed_pixels_under_the_cover() {
        let cfg = Config::default();
        let mut vision = Vision::new(&cfg, "cpu").unwrap();
        let game = Frame::read(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/fixtures/skin-gold-play.png"),
        )
        .unwrap();
        let piece = vision.detect_piece_only(&game).unwrap().piece.unwrap();
        let [x, y, w, h] = piece.bbox;
        let mut visible = game.clone();
        let mut check = |screen: &Frame, pid| {
            vision.reset_prior();
            hidden_piece_in_frames(&mut vision, &cfg, &game, screen, |bounds| {
                assert_eq!(bounds, [x, y, x + w, y + h]);
                pid
            })
        };
        assert_eq!(check(&visible, Some(Overlay::Other(7))), None); // transparent shared-screen overlay
        visible.bgr[(y as usize * game.width + x as usize) * 3] ^= 1;
        assert_eq!(check(&visible, Some(Overlay::Other(7))), None); // different pixels, pawn still recognizable
        for row in y - 8..y + h + 8 {
            let lo = (row as usize * game.width + (x - 8) as usize) * 3;
            visible.bgr[lo..lo + (w + 16) as usize * 3].fill(251);
        }
        assert_eq!(
            check(&visible, Some(Overlay::Allowed)),
            Some(Overlay::Allowed)
        );
        assert_eq!(check(&visible, None), None); // no external window over the missing pawn
        assert_eq!(
            check(&visible, Some(Overlay::Other(7))),
            Some(Overlay::Other(7))
        );
        assert_eq!(check(&game, Some(Overlay::Other(7))), None); // restored before final confirmation
    }
    #[test]
    fn stalled_and_unconfirmed_jumps_are_recorded_before_requesting_pause() -> Result<()> {
        let dir = tempfile::tempdir().unwrap();
        let mut r = Records::new(dir.path().into());
        r.resync(Some(10));
        let landed = Landing {
            result: "landed",
            score: Some(10),
            ..Landing::default()
        };
        let failed = Landing::after_input(Err("capture failed".into()));
        for (landing, expected) in [
            (&landed, None),
            (&landed, None),
            (&landed, Some("连续三跳分数没有变化")),
            (&failed, Some("capture failed")),
        ] {
            let o = r.judge(landing.result, landing.score, 32);
            r.emit(
                o,
                2.6,
                2.6,
                Some(30.),
                78.,
                None,
                false,
                0.,
                "cpu",
                0.,
                1.,
                [0.; 4],
                12.,
                None,
                None,
                landing.error.as_deref().unwrap_or(""),
            )?;
            assert_eq!(landing.pause_reason(r.stalled), expected);
            if r.index == 3 {
                assert_eq!(r.fields()["landed"], 3);
                r.resync(Some(0)); // Resume after the player starts a fresh game.
                assert_eq!(landed.pause_reason(r.stalled), None);
                assert_eq!(r.prev, Some(0));
            }
        }
        let mut reader = csv::Reader::from_path(&r.path).unwrap();
        let rows = reader
            .records()
            .collect::<std::result::Result<Vec<_>, _>>()
            .unwrap();
        assert_eq!(rows.len(), 4);
        assert_eq!((&rows[2][7], &rows[2][8]), ("landed", "10"));
        assert_eq!(&rows[3][7], "unknown");
        assert!(rows[3][9].contains("capture failed"));
        let stats = r.fields();
        assert_eq!(stats["landed"], 3);
        assert_eq!(stats["deaths"], 0);
        assert_eq!(stats["judged"], 0);
        assert_eq!(stats["unknown"], 4);
        Ok(())
    }
    #[test]
    fn delayed_points_on_the_takeoff_board_belong_to_the_previous_jump() {
        let mut records = Records::new(PathBuf::new());
        records.resync(Some(98));
        let (first, bonus) = records.judge_with_bonus("landed", Some(100), 32, Some(5));
        assert_eq!((first.hit, bonus), (Some(true), 0));
        records.confirm_takeoff(105); // The previous platform paid its +5 before this press.
        let mut last = None;
        for _ in 0..2 {
            let read = LandingReadout::board(Some(105), records.score_floor());
            assert_eq!(
                read.verdict(false, records.prev, &mut last),
                ("unknown", None)
            );
        }
        let (result, bonus) = records.judge_with_bonus("landed", Some(106), 32, Some(10));
        assert_eq!((result.hit, bonus, records.streak), (Some(false), 0, 0));

        records.confirm_takeoff(116);
        assert_eq!(records.judge("landed", Some(118), 32).hit, Some(true));
        assert_eq!(records.streak, 1);

        // A stable but unexplained HUD change cannot replace a good baseline.
        for reading in [121, 999, 8] {
            records.confirm_takeoff(reading);
            assert_eq!(records.prev, Some(118));
        }
        assert_eq!(records.judge("landed", Some(122), 32).hit, Some(true));
    }

    #[test]
    fn late_hud_requires_consecutive_gains_or_a_supported_landing() {
        let previous = Some(467);
        let mut last = None;
        for _ in 0..2 {
            assert_eq!(
                LandingReadout::board(Some(499), previous).verdict(false, None, &mut last),
                ("unknown", None)
            );
        }
        assert_eq!(
            LandingReadout::board(Some(499), previous).verdict(false, previous, &mut last),
            ("unknown", None)
        );
        let mut read = |raw, supported| {
            LandingReadout::board(raw, previous).verdict(supported, previous, &mut last)
        };
        for raw in [Some(8), Some(467), None, Some(499), Some(8), Some(499)] {
            assert_eq!(read(raw, false), ("unknown", None));
        }
        assert_eq!(read(Some(499), false), ("landed", Some(499)));
        assert_eq!(read(Some(8), true), ("landed", None));
        assert_eq!(
            LandingReadout::Unclear.verdict(true, previous, &mut last),
            ("unknown", None)
        );
        assert_eq!(
            LandingReadout::Dead.verdict(true, previous, &mut last),
            ("dead", None)
        );
        for _ in 0..2 {
            assert_eq!(
                LandingReadout::board(Some(8), None).verdict(false, None, &mut last),
                ("unknown", None)
            );
        }
    }
    #[test]
    fn moved_window_and_first_target_cannot_confirm_a_press() {
        let w = Window {
            hwnd: 1,
            pid: 2,
            title: "fixture".into(),
            exe: "test".into(),
            client_rect: [10, 10, 565, 1060],
        };
        let mut moved = w.clone();
        moved.client_rect[0] += 1;
        assert!(!same_window(&w, &moved));
        moved = w.clone();
        moved.pid += 1;
        assert!(!same_window(&w, &moved));
        use crate::vision::Aim;
        let cfg = Config(json!({"target_consistency_px":8.0,"settle_anchor_tol_px":3.0}));
        let frame = |piece, target| Aim { piece, target };
        let current = frame((40., 150.), (120., 100.));
        assert!(!current.confirmed(None, &cfg));
        assert!(!current.confirmed(Some(frame((40., 150.), (110., 100.))), &cfg));
        assert!(!current.confirmed(Some(frame((40., 156.), (120., 100.))), &cfg));
        assert!(current.confirmed(Some(frame((42., 149.), (113., 105.))), &cfg));
    }
    #[test]
    fn cli_dashboard_replaces_complete_json_on_stop() {
        let dir = tempfile::tempdir().unwrap();
        let started = json!({"pid":123,"state":"starting","jumps":0});
        publish_status(dir.path(), &started).unwrap();
        let stopped = json!({"pid":123,"state":"stopped","stop_reason":"fixture stop","control_generation":2,"jumps":1,"elapsed_running":false});
        publish_status(dir.path(), &stopped).unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&fs::read(dir.path().join("status.json")).unwrap())
                .unwrap(),
            stopped
        );
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[test]
    fn settled_aim_seed_reuses_only_settled_landings_and_preserves_two_frame_confirmation() {
        let cfg = Config::default();
        let mut vision = Vision::new(&cfg, "simd").unwrap();
        let frame = Frame::read(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/fixtures/skin-gold-play.png"),
        )
        .unwrap();
        let full = vision.detect(&frame).unwrap();
        let expected_aim = full.aim().expect("fixture has piece and target");

        // 1. Settled Board landing (piece-only detection) completes target and matches full detect.
        vision.reset_prior();
        let piece_only = vision.detect_piece_only(&frame).unwrap();
        assert!(piece_only.piece.is_some() && piece_only.target.is_none());
        let mut landed = Landing {
            result: "landed",
            settled: true,
            frame: Some(frame.clone()),
            detect: Some(piece_only),
            ..Landing::default()
        };
        let seed = settled_aim_seed(&mut vision, &mut landed).unwrap();
        assert_eq!(seed, Some(expected_aim));
        assert!(expected_aim.confirmed(seed, &cfg));
        let shifted = crate::vision::Aim {
            piece: expected_aim.piece,
            target: (expected_aim.target.0 + 12., expected_aim.target.1),
        };
        assert!(!shifted.confirmed(seed, &cfg));

        // 2. Already-completed detection (e.g. UnknownDark path) reuses target directly.
        let mut already_done = Landing {
            result: "landed",
            settled: true,
            frame: Some(frame.clone()),
            detect: Some(full.clone()),
            ..Landing::default()
        };
        assert_eq!(
            settled_aim_seed(&mut vision, &mut already_done).unwrap(),
            Some(expected_aim)
        );

        // 3. Unsettled timeout landing (repeated_gain) must not seed previous_aim.
        let mut unsettled = Landing {
            result: "landed",
            settled: false,
            frame: Some(frame.clone()),
            detect: Some(vision.detect_piece_only(&frame).unwrap()),
            ..Landing::default()
        };
        assert_eq!(settled_aim_seed(&mut vision, &mut unsettled).unwrap(), None);
        assert!(unsettled.detect.as_ref().unwrap().target.is_none());

        // 4. Dead or unknown results must never seed previous_aim.
        for bad_result in ["dead", "unknown", "stopped"] {
            let mut bad = Landing {
                result: bad_result,
                settled: true,
                frame: Some(frame.clone()),
                detect: Some(full.clone()),
                ..Landing::default()
            };
            assert_eq!(settled_aim_seed(&mut vision, &mut bad).unwrap(), None);
        }

        // 5. An ambiguous landing must neither seed the aim nor carry a hold into missing frames.
        let mut shadow_det = full.clone();
        shadow_det.target = None;
        shadow_det.ambiguous_target = true;
        let mut shadow_landed = Landing {
            result: "landed",
            settled: true,
            frame: Some(frame.clone()),
            detect: Some(shadow_det),
            ..Landing::default()
        };
        assert_eq!(
            settled_aim_seed(&mut vision, &mut shadow_landed).unwrap(),
            None
        );
        assert!(shadow_landed.detect.as_ref().unwrap().ambiguous_target);
        let previous = Some((450., 1));
        assert_eq!(shadow_landed.next_blind_hold(previous, true, 600.), None);
        assert_eq!(shadow_landed.next_blind_hold(previous, false, 450.), None);
        assert_eq!(landed.next_blind_hold(previous, true, 600.), Some((600., 0)));
        assert_eq!(landed.next_blind_hold(previous, false, 450.), Some((450., 2)));

        // A Board landing first sees only the piece. The covered bottle marker
        // makes target completion discover the ambiguity for the first time.
        let mut covered = Frame::read(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/fixtures/bottle-shadow/development.png"),
        )
        .unwrap();
        for y in 494..=508 {
            let start = (y * covered.width + 381) * 3;
            covered.bgr[start..start + 39 * 3].fill(255);
        }
        vision.reset_prior();
        landed.detect = Some(vision.detect_piece_only(&covered).unwrap());
        landed.frame = Some(covered);
        assert!(!landed.detect.as_ref().unwrap().ambiguous_target);
        assert_eq!(settled_aim_seed(&mut vision, &mut landed).unwrap(), None);
        assert!(landed.detect.as_ref().unwrap().ambiguous_target);
        assert_eq!(landed.next_blind_hold(previous, true, 600.), None);

        // 6. Missing piece must not seed previous_aim.
        let mut no_piece = full;
        no_piece.piece = None;
        let mut missing = Landing {
            result: "landed",
            settled: true,
            frame: Some(frame),
            detect: Some(no_piece),
            ..Landing::default()
        };
        assert_eq!(settled_aim_seed(&mut vision, &mut missing).unwrap(), None);
    }

    #[test]
    fn d1_two_frame_vector_stability_and_ripple_gate() {
        let (w, h) = (553usize, 1050usize);
        let bg = [180u8, 190, 200];
        let mut frame = Frame {
            width: w,
            height: h,
            bgr: Vec::with_capacity(w * h * 3),
        };
        for _ in 0..w * h {
            frame.bgr.extend_from_slice(&bg);
        }
        let row_bg = [bg[0], bg[1], bg[2]].repeat(h);
        let piece = Piece {
            x: 180.0,
            y: 620.0,
            bbox: [160, 520, 40, 114],
            area: 3000,
            tpl_score: 0.0,
            source: "skin-shape",
            shape_score: 0.9,
        };
        let target = Block {
            x: 380.0,
            y: 505.0,
            bbox: [320, 460, 120, 120],
            area: 9000,
            top_y: 460.0,
            top_width: 100.0,
            dot: None,
        };
        let aim = Aim {
            piece: (piece.x, piece.y),
            target: (target.x, target.y),
        };
        let t0 = Instant::now();
        let prev = ConfirmRecord {
            aim,
            score: Some(12),
            captured_at: t0,
        };

        // 1. First frame with no prior requests second frame.
        assert_eq!(
            evaluate_confirm_gate(
                None,
                t0,
                aim,
                Some(12),
                true,
                None,
                &frame,
                &piece,
                &target,
                &row_bg,
                0.5774,
                None,
            ),
            ConfirmDecision::NeedSecondFrame
        );

        // 2. < 60 ms elapsed requests more wait.
        assert!(matches!(
            evaluate_confirm_gate(
                Some(prev),
                t0 + Duration::from_millis(35),
                aim,
                Some(12),
                true,
                Some(&frame),
                &frame,
                &piece,
                &target,
                &row_bg,
                0.5774,
                None,
            ),
            ConfirmDecision::NeedMoreTime(_)
        ));

        // 3. Score change or vector drift > 1.0 px fails confirmation.
        assert_eq!(
            evaluate_confirm_gate(
                Some(prev),
                t0 + Duration::from_millis(65),
                aim,
                Some(14),
                true,
                Some(&frame),
                &frame,
                &piece,
                &target,
                &row_bg,
                0.5774,
                None,
            ),
            ConfirmDecision::ScoreChanged
        );
        let drifted = Aim {
            piece: aim.piece,
            target: (aim.target.0 + 1.5, aim.target.1),
        };
        assert_eq!(
            evaluate_confirm_gate(
                Some(prev),
                t0 + Duration::from_millis(65),
                drifted,
                Some(12),
                true,
                Some(&frame),
                &frame,
                &piece,
                &target,
                &row_bg,
                0.5774,
                None,
            ),
            ConfirmDecision::VectorUnstable
        );

        // 4. White expanding ripple ring delays confirmation until dissipated or 600 ms budget expires.
        let mut ripple_frame = frame.clone();
        let rx = 64.0f64;
        let ry = rx * 0.5774;
        for deg in 0..360 {
            let th = (deg as f64).to_radians();
            let x = (piece.x + rx * th.cos()).round() as isize;
            let y = (piece.y + ry * th.sin()).round() as isize;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let xx = x + dx;
                    let yy = y + dy;
                    if xx >= 0 && yy >= 0 && (xx as usize) < w && (yy as usize) < h {
                        let idx = (yy as usize * w + xx as usize) * 3;
                        ripple_frame.bgr[idx..idx + 3].copy_from_slice(&[246, 246, 246]);
                    }
                }
            }
        }
        assert!(matches!(
            evaluate_confirm_gate(
                Some(prev),
                t0 + Duration::from_millis(65),
                aim,
                Some(12),
                true,
                Some(&frame),
                &ripple_frame,
                &piece,
                &target,
                &row_bg,
                0.5774,
                Some(t0 + Duration::from_millis(65)),
            ),
            ConfirmDecision::WaitRipple(s) if s > 0.18
        ));
        // Bounded 600 ms wait budget eventually allows proceeding even if ripple persists.
        assert!(matches!(
            evaluate_confirm_gate(
                Some(prev),
                t0 + Duration::from_millis(700),
                aim,
                Some(12),
                true,
                Some(&frame),
                &ripple_frame,
                &piece,
                &target,
                &row_bg,
                0.5774,
                Some(t0 + Duration::from_millis(65)),
            ),
            ConfirmDecision::Confirmed(_)
        ));
        // Once ripple dissipates back to clean frame, confirms immediately.
        assert!(matches!(
            evaluate_confirm_gate(
                Some(prev),
                t0 + Duration::from_millis(65),
                aim,
                Some(12),
                true,
                Some(&frame),
                &frame,
                &piece,
                &target,
                &row_bg,
                0.5774,
                None,
            ),
            ConfirmDecision::Confirmed(s) if s <= 0.18
        ));
    }

    #[test]
    fn g2_conditional_bonus_dwell_exits_early_and_skips_ordinary_blocks() {
        // 1. Ordinary block (expected_bonus == None): 0 polls, 0 extra wait.
        let mut res = "landed";
        let mut settled = true;
        let mut score = Some(22);
        let mut polls = 0usize;
        let (mid, dead_f) = run_bonus_dwell(
            None,
            32,
            &mut res,
            &mut settled,
            &mut score,
            Some(20),
            Duration::from_millis(2800),
            ms(150.),
            |_| {
                polls += 1;
                DwellPoll::Score(Some(22))
            },
        );
        assert_eq!((mid, polls, res), (None, 0, "landed"));
        assert!(dead_f.is_none());

        // 2. Bonus block (+15): HUD first steps +2 (intermediate base = 22), then +15 -> 37; exits early!
        let mut bonus_score = Some(22);
        let mut bonus_polls = 0usize;
        let (mid_b, dead_b) = run_bonus_dwell(
            Some(15),
            32,
            &mut res,
            &mut settled,
            &mut bonus_score,
            Some(20),
            Duration::from_millis(2800),
            ms(150.),
            |_| {
                bonus_polls += 1;
                match bonus_polls {
                    1 | 2 => DwellPoll::Score(Some(22)),
                    3 => DwellPoll::Score(Some(37)),
                    _ => unreachable!("should exit early as soon as bonus posts"),
                }
            },
        );
        assert_eq!((mid_b, bonus_score, bonus_polls), (Some(22), Some(37), 3));
        assert!(dead_b.is_none());

        // 3. Bonus dwell transitions to dead if game over screen appears mid-dwell.
        let mut dead_res = "landed";
        let mut dead_settled = true;
        let mut dead_score = Some(22);
        let (_, dead_frame) = run_bonus_dwell(
            Some(30),
            32,
            &mut dead_res,
            &mut dead_settled,
            &mut dead_score,
            Some(20),
            Duration::from_millis(2800),
            ms(150.),
            |_| {
                DwellPoll::Dead(Frame {
                    width: 4,
                    height: 4,
                    bgr: vec![0; 48],
                })
            },
        );
        assert_eq!(dead_res, "dead");
        assert!(!dead_settled);
        assert_eq!(dead_score, None);
        assert!(dead_frame.is_some());

        // 4. High-streak WeChatPay (+5) with streak == 2 (next_center = 6 >= bonus + 1):
        // (i) landed_score = Some(106) at entry must NOT exit early; waits for Some(111).
        let mut wx_res = "landed";
        let mut wx_settled = true;
        let mut wx_score_i = Some(106);
        let mut wx_polls_i = 0usize;
        let (wx_mid_i, _) = run_bonus_dwell(
            Some(5),
            32,
            &mut wx_res,
            &mut wx_settled,
            &mut wx_score_i,
            Some(100),
            Duration::from_millis(2800),
            ms(150.),
            |_| {
                wx_polls_i += 1;
                match wx_polls_i {
                    1 => DwellPoll::Score(Some(106)),
                    2 => DwellPoll::Score(Some(111)),
                    _ => unreachable!("should exit early once +5 posts on top of +6"),
                }
            },
        );
        assert_eq!((wx_mid_i, wx_score_i, wx_polls_i), (Some(106), Some(111), 2));

        // (ii) landed_score = Some(100) at entry -> poll 1 Some(106) -> poll 2 Some(111).
        let mut wx_score_ii = Some(100);
        let mut wx_polls_ii = 0usize;
        let (wx_mid_ii, _) = run_bonus_dwell(
            Some(5),
            32,
            &mut wx_res,
            &mut wx_settled,
            &mut wx_score_ii,
            Some(100),
            Duration::from_millis(2800),
            ms(150.),
            |_| {
                wx_polls_ii += 1;
                match wx_polls_ii {
                    1 => DwellPoll::Score(Some(106)),
                    2 => DwellPoll::Score(Some(111)),
                    _ => unreachable!("should exit early once +5 posts after intermediate +6"),
                }
            },
        );
        assert_eq!((wx_mid_ii, wx_score_ii, wx_polls_ii), (Some(106), Some(111), 2));

        // A stale HUD read must not erase the +6 total; it can also be +1 with the +5 already paid.
        let mut wx_score_iii = Some(106);
        let mut wx_polls_iii = 0usize;
        let (wx_mid_iii, _) = run_bonus_dwell(
            Some(5),
            32,
            &mut wx_res,
            &mut wx_settled,
            &mut wx_score_iii,
            Some(100),
            Duration::from_millis(450),
            ms(150.),
            |_| {
                wx_polls_iii += 1;
                DwellPoll::Score(Some(100))
            },
        );
        assert_eq!((wx_mid_iii, wx_score_iii, wx_polls_iii), (Some(106), Some(106), 3));
    }

    #[test]
    fn bonus_dwell_waits_for_a_distinct_reward_after_a_combo_resync() {
        // +12 can be a base award even when the last observed streak was lost.
        // Relative to a 100-point takeoff, +12 followed by +10 settles at 122.
        let mut reading = Some(112);
        let mut polls = [Some(9000), None, Some(112), Some(122)].into_iter();
        let (base, _) = run_bonus_dwell(
            Some(10),
            32,
            &mut "landed",
            &mut true,
            &mut reading,
            Some(100),
            ms(2800.),
            ms(150.),
            |_| DwellPoll::Score(polls.next().unwrap()),
        );
        assert_eq!((base, reading, polls.len()), (Some(112), Some(122), 0));
    }

    #[test]
    fn bonus_dwell_distinguishes_a_paid_total_from_a_base_award() {
        // At a 32-point combo cap, +42 includes the cube reward even if both updates
        // appeared in the first captured frame. +12 could still be the base alone.
        let mut paid = Some(5242);
        let (mid, _) = run_bonus_dwell(
            Some(10),
            32,
            &mut "landed",
            &mut true,
            &mut paid,
            Some(5200),
            ms(2800.),
            ms(150.),
            |_| panic!("already paid"),
        );
        assert_eq!((mid, paid), (None, Some(5242)));

        let mut ambiguous = Some(112);
        let mut polls = 0;
        let (mid, _) = run_bonus_dwell(
            Some(10),
            32,
            &mut "landed",
            &mut true,
            &mut ambiguous,
            Some(100),
            ms(2800.),
            ms(150.),
            |_| {
                polls += 1;
                DwellPoll::Stop
            },
        );
        assert_eq!((mid, ambiguous, polls), (Some(112), Some(112), 1));
    }

    #[test]
    fn a_corrected_base_reading_can_still_confirm_the_reward() {
        for first in [101, 114] {
            let mut observed = Some(first);
            let mut samples = [102, 112].into_iter();
            let (mid, _) = run_bonus_dwell(
                Some(10),
                32,
                &mut "landed",
                &mut true,
                &mut observed,
                Some(100),
                ms(2800.),
                ms(150.),
                |_| DwellPoll::Score(samples.next()),
            );
            assert_eq!((mid, observed), (Some(102), Some(112)));
        }

        let mut observed = Some(102);
        let mut samples = [Some(9000), None, Some(112), Some(112)].into_iter();
        let (mid, _) = run_bonus_dwell(
            Some(10),
            32,
            &mut "landed",
            &mut true,
            &mut observed,
            None,
            ms(2800.),
            ms(150.),
            |_| samples.next().map_or(DwellPoll::Stop, DwellPoll::Score),
        );
        assert_eq!((mid, observed), (None, Some(112)));
    }

    #[test]
    fn bonus_dwell_includes_slow_frame_reads_in_the_wait_budget() {
        let mut polls = 0;
        let mut score = Some(1840);
        run_bonus_dwell(
            Some(10),
            32,
            &mut "landed",
            &mut true,
            &mut score,
            Some(1808),
            ms(20.),
            ms(5.),
            |_| {
                polls += 1;
                std::thread::sleep(ms(30.));
                DwellPoll::Score(Some(1840))
            },
        );
        assert_eq!(polls, 1);
        assert_eq!(score, Some(1840));
    }

    #[test]
    fn h2_diag_bundle_exports_raw_and_annotated_files() -> Result<()> {
        let dir = tempfile::tempdir().unwrap();
        let (w, h) = (160usize, 120usize);
        let before = Frame {
            width: w,
            height: h,
            bgr: vec![150u8; w * h * 3],
        };
        let after = Frame {
            width: w,
            height: h,
            bgr: vec![145u8; w * h * 3],
        };
        let before_det = Detection {
            piece: Some(Piece {
                x: 45.0,
                y: 80.0,
                bbox: [35, 50, 20, 44],
                area: 600,
                tpl_score: 0.85,
                source: "legacy",
                shape_score: 0.0,
            }),
            target: Some(Block {
                x: 110.0,
                y: 45.0,
                bbox: [85, 30, 50, 40],
                area: 1400,
                top_y: 30.0,
                top_width: 44.0,
                dot: None,
            }),
            ambiguous_target: false,
            piece_mask: vec![],
            block_mask: vec![],
        };
        let cl = ClosedLoopResult {
            d_target: 73.8,
            d_actual: 88.2,
            along_err: 14.4,
            cross_err: -1.8,
            cam_shift: (-30.0, 18.0),
            reg_trusted: true,
            method: "bg_ncc",
            confidence: 0.92,
        };
        let report = build_diag_report(
            "miss",
            "0007",
            7,
            "landed",
            &before_det,
            None,
            Some(&cl),
            Some(&before_det),
            0.09,
            195.0,
            195.15,
            0.15,
        );
        before.write(&dir.path().join("miss_0007_before.png"))?;
        after.write(&dir.path().join("miss_0007_after.png"))?;
        let paths = export_diag_bundle(
            dir.path(),
            "miss",
            "0007",
            &before,
            Some(&after),
            &report,
        )?;
        assert!(dir.path().join("miss_0007_before.png").is_file());
        assert!(dir.path().join("miss_0007_after.png").is_file());
        assert!(paths.before_png.is_file());
        assert!(paths.after_png.as_ref().unwrap().is_file());
        assert!(paths.json.is_file());
        let parsed: JumpDiagReport =
            serde_json::from_str(&fs::read_to_string(&paths.json).unwrap()).unwrap();
        assert_eq!(parsed.tag, "miss");
        assert!((parsed.timing.actual_hold_ms - 195.15).abs() < 1e-6);
        assert!((parsed.closed_loop.unwrap().along_err_px - 14.4).abs() < 1e-6);
        Ok(())
    }
}
