use crate::Result;
use chrono::Local;
use serde_json::{json, Value};
use std::{collections::VecDeque, fs, path::PathBuf};
#[derive(Clone, Copy)]
pub(crate) struct Outcome {
    pub result: &'static str,
    pub score: Option<i32>,
    pub hit: Option<bool>,
}
#[derive(Default)]
struct Counts {
    n: u64,
    land: u64,
    dead: u64,
    hits: u64,
    misses: u64,
}
impl Counts {
    fn add(&mut self, o: Outcome) {
        if o.result == "stopped" {
            return;
        }
        self.n += 1;
        self.land += u64::from(o.result == "landed");
        self.dead += u64::from(o.result == "dead");
        self.hits += u64::from(o.hit == Some(true));
        self.misses += u64::from(o.hit == Some(false))
    }
    fn fields(&self) -> Value {
        let judged = self.hits + self.misses;
        let rate = |a: u64, b: u64| (b != 0).then(|| 100. * a as f64 / b as f64);
        json!({"attempts":self.n,"landed":self.land,"deaths":self.dead,"hits":self.hits,"misses":self.misses,"unknown":self.n.saturating_sub(self.dead).saturating_sub(judged),"judged":judged,"hit_rate":rate(self.hits,judged),"landing_rate":rate(self.land,self.n),"judgement_coverage":rate(judged,self.n)})
    }
}
pub(crate) fn same_game_score(previous: Option<i32>, reading: Option<i32>) -> Option<i32> {
    reading.filter(|now| previous.is_none_or(|prev| *now >= prev))
}

pub(crate) fn is_base_award(points: i32, cap: i32) -> bool {
    points == 1 || ((2..=cap).contains(&points) && (points % 2 == 0 || points == cap))
}

struct PendingBonus {
    total: i32,
    streak: i32,
    row: Option<(Vec<String>, usize)>,
}

pub(crate) struct Records {
    pub path: PathBuf,
    pub run_uid: String,
    writer: Option<csv::Writer<std::fs::File>>,
    all: Counts,
    recent: VecDeque<Outcome>,
    pub index: u64,
    /// Baseline for one jump. A missing or late score update breaks the delta chain.
    pub prev: Option<i32>,
    /// Same-game lower bound, including across unreadable jumps.
    last_known_score: Option<i32>,
    /// Expected HUD total and combo if the last platform pays before the next press.
    delayed_bonus: Option<PendingBonus>,
    pub streak: i32,
    pub stalled: i32,
    best_streak: i32,
    best_score: Option<i32>,
}
impl Records {
    pub fn new(dir: PathBuf) -> Self {
        let run_uid = format!(
            "{}_{}",
            Local::now().format("%Y%m%d_%H%M%S_%9f"),
            std::process::id()
        );
        Self {
            path: dir.join(format!("run_{run_uid}.csv")),
            run_uid,
            best_streak: 0,
            best_score: None,
            writer: None,
            all: Counts::default(),
            recent: VecDeque::new(),
            index: 0,
            prev: None,
            last_known_score: None,
            delayed_bonus: None,
            streak: 0,
            stalled: 0,
        }
    }
    /// Start scoring a game whose score may be lower than the previous game's.
    pub fn resync(&mut self, score: Option<i32>) {
        self.last_known_score = None;
        self.resync_same_game(score);
    }
    pub fn resync_same_game(&mut self, reading: Option<i32>) {
        let score = same_game_score(self.last_known_score, reading);
        // Seeing the pre-gap value again does not recover a missing jump's score.
        self.prev = score.filter(|_| self.prev.is_some() || score != self.last_known_score);
        self.last_known_score = score.or(self.last_known_score);
        self.streak = 0;
        self.interrupt();
    }
    /// A capture gap breaks pending observations, not a confirmed run of hits.
    pub fn interrupt(&mut self) {
        self.take_pending_bonus();
        self.stalled = 0;
        if self.prev.is_none() {
            self.streak = 0;
        }
    }
    fn take_pending_bonus(&mut self) -> Option<PendingBonus> {
        let pending = self.delayed_bonus.take()?;
        // A +6/+16 with no verdict may have broken the streak. Only
        // confirmed payment below can carry that combo into the next jump.
        if pending.row.is_some() && self.recent.back().is_some_and(|last| last.hit.is_none()) {
            self.streak = 0;
        }
        Some(pending)
    }
    fn pending_capped_center(&self, cap: i32) -> bool {
        self.streak.saturating_mul(2) >= cap && self.delayed_bonus.is_some()
    }
    /// Only a sent jump can establish a new game after a resume. A higher
    /// takeoff while a payout is pending needs the landing to settle the streak.
    pub fn begin_jump(&mut self, score: Option<i32>, resumed: bool, cap: i32) {
        let advanced = score > self.score_floor() && !self.pending_capped_center(cap);
        if score != self.prev && (resumed || advanced) {
            self.resync(score);
        }
    }
    pub fn confirm_takeoff(&mut self, score: i32) -> Result<bool> {
        let Some(pending) = self.take_pending_bonus() else {
            return Ok(false);
        };
        if pending.total != score {
            // Keep the evidence of an uninterrupted center, never credit an
            // unmatched increase. A cancelled press must not move the score.
            if self.streak > 0
                && pending.streak == self.streak
                && self.prev.is_some_and(|prev| score > prev)
            {
                self.delayed_bonus = Some(pending);
            }
            return Ok(false);
        }
        if let Some((row, label_len)) = pending.row {
            let bonus = score - self.recent.back().unwrap().score.unwrap();
            let file = self
                .replace_last_row(row, label_len, score, bonus, pending.streak)
                .map_err(|e| format!("无法补记奖励：{e}"))?;
            self.writer = Some(Self::log_writer(file));
            let last = self.recent.back_mut().unwrap();
            last.score = Some(score);
            if last.hit.is_none() && pending.streak > 0 {
                last.hit = Some(true);
                self.all.hits += 1;
            }
        }
        self.prev = Some(score);
        self.last_known_score = Some(score);
        self.streak = pending.streak;
        self.update_bests(score);
        Ok(true)
    }

    fn update_bests(&mut self, score: i32) {
        self.best_score = Some(self.best_score.map_or(score, |old| old.max(score)));
        self.best_streak = self.best_streak.max(self.streak);
    }

    pub fn score_floor(&self) -> Option<i32> {
        // A takeoff adjustment applies to this press until a landing confirms the new floor.
        self.prev.or(self.last_known_score)
    }

    pub fn judge(&mut self, result: &'static str, score: Option<i32>, cap: i32) -> Outcome {
        self.judge_with_bonus(result, score, cap, None).0
    }
    pub(crate) fn judge_with_bonus(
        &mut self,
        result: &'static str,
        score: Option<i32>,
        cap: i32,
        expected_bonus: Option<i32>,
    ) -> (Outcome, i32) {
        self.judge_with_dwell(result, score, None, cap, expected_bonus)
    }
    /// Live takeoff is the HUD confirmed on two frames of the board being left.
    /// An intermediate equal to the final score represents only one observed increase.
    pub(crate) fn judge_live(
        &mut self,
        result: &'static str,
        score: Option<i32>,
        takeoff_score: Option<i32>,
        intermediate_base_score: Option<i32>,
        cap: i32,
        expected_bonus: Option<i32>,
    ) -> (Outcome, i32) {
        let floor = self.score_floor();
        let Some(start) = same_game_score(floor, takeoff_score) else {
            return self.judge_with_dwell(result, score, intermediate_base_score, cap, expected_bonus);
        };
        let continued = self.pending_capped_center(cap)
            && score.is_some_and(|now| now.saturating_sub(start) == cap);
        if self.prev != Some(start) && !continued {
            self.streak = 0;
        }
        if floor != Some(start) {
            self.stalled = 0;
        }
        self.prev = Some(start);
        self.last_known_score = Some(start);
        self.update_bests(start);

        if let (Some(now), Some(reward)) = (score, expected_bonus) {
            let gain = now.saturating_sub(start);
            let paid_base = gain.saturating_sub(reward);
            if result == "landed"
                && intermediate_base_score.is_none_or(|mid| mid == now)
                && reward > 0
                && is_base_award(gain, cap)
                && is_base_award(paid_base, cap)
            {
                let hit = (paid_base > 1).then_some(true);
                let next = self.streak.saturating_add(1);
                let next_center = next.saturating_mul(2).min(cap);
                // Both readings imply a center. Continue a known streak without guessing a bonus.
                if self.streak > 0 && hit.is_some() && [gain, paid_base].contains(&next_center) {
                    self.streak = next;
                }
                let streak_if_paid = if next_center == gain {
                    next
                } else {
                    gain / 2 + gain % 2
                };
                self.delayed_bonus = now.checked_add(reward).map(|total| PendingBonus {
                    total,
                    streak: streak_if_paid,
                    row: None,
                });
                self.record_landing_score(now, true);
                return (Outcome { result, score, hit }, 0);
            }
        }
        self.judge_with_dwell(result, score, intermediate_base_score, cap, expected_bonus)
    }

    pub(crate) fn judge_with_dwell(
        &mut self,
        result: &'static str,
        score: Option<i32>,
        intermediate_base_score: Option<i32>,
        cap: i32,
        expected_bonus: Option<i32>,
    ) -> (Outcome, i32) {
        const KNOWN_BONUSES: [i32; 4] = [30, 15, 10, 5];
        let floor = self.score_floor();
        let score = same_game_score(floor, score);
        let mut hit = None;
        let mut applied_bonus = 0;
        let pending = self.take_pending_bonus();
        if let ("landed", Some(now)) = (result, score) {
            let advanced = floor != Some(now);
            if advanced {
                if let Some(prev) = self.prev {
                    let delta = now - prev;
                    // A previous capped run is a candidate, not evidence for a payout.
                    // Only the base left after resolving this jump may extend it.
                    let next = pending
                        .filter(|p| delta > cap && p.streak.saturating_mul(2) >= cap)
                        .map_or(self.streak, |p| p.streak)
                        .saturating_add(1);
                    let next_center = next.saturating_mul(2).min(cap);
                    let follows = |base| base == next_center && base <= 200;
                    let inferred = |base| (4..=cap.min(200)).contains(&base) && base % 2 == 0;
                    let expected = expected_bonus.filter(|&b| b > 0);
                    // +6 can mean a third center, or a normal landing (+1) and a +5 reward.
                    let ambiguous_reward = delta == next_center
                        && expected == Some(delta - 1)
                        && intermediate_base_score != prev.checked_add(1);

                    if delta == 1 {
                        hit = Some(false);
                    } else if let Some(mid) = intermediate_base_score.filter(|_| !ambiguous_reward) {
                        let base = mid - prev;
                        let bonus_part = now - mid;
                        let bonus_matches = expected.map_or_else(
                            || KNOWN_BONUSES.contains(&bonus_part),
                            |b| bonus_part == b,
                        );
                        if (bonus_part == 0 || bonus_matches) && is_base_award(base, cap.min(200)) {
                            hit = Some(base != 1);
                            applied_bonus = bonus_part;
                        }
                    }

                    if hit.is_none() && !ambiguous_reward {
                        if let Some(b) = expected.filter(|&b| delta > b) {
                            let base = delta - b;
                            if base == 1 || follows(base) {
                                hit = Some(base != 1);
                                applied_bonus = b;
                            } else if follows(delta) {
                                hit = Some(true);
                            } else if inferred(base) {
                                hit = Some(true);
                                applied_bonus = b;
                            }
                        } else if follows(delta) || inferred(delta) {
                            hit = Some(true);
                        } else if expected.is_none() && (delta > cap || delta % 2 == 1) {
                            let mut matches = KNOWN_BONUSES.into_iter().filter(|&b| {
                                let base = delta - b;
                                base == 1 || base > 1 && follows(base)
                            });
                            if let (Some(b), None) = (matches.next(), matches.next()) {
                                hit = Some(delta - b != 1);
                                applied_bonus = b;
                            }
                        }
                    }
                    if let Some(center) = hit {
                        let base = delta - applied_bonus;
                        self.streak = if !center {
                            0
                        } else if base == next_center {
                            next
                        } else {
                            base / 2
                        };
                    }
                    if (hit.is_some() || ambiguous_reward) && applied_bonus == 0 {
                        let streak_if_paid =
                            self.streak.saturating_add(i32::from(ambiguous_reward));
                        self.delayed_bonus =
                            expected
                                .and_then(|bonus| now.checked_add(bonus))
                                .map(|total| PendingBonus {
                                    total,
                                    streak: streak_if_paid,
                                    row: None,
                                });
                    }
                } else {
                    self.streak = 0;
                }
            }
            self.record_landing_score(now, advanced);
        } else if result == "dead" {
            self.resync(None);
        } else {
            self.resync_same_game(None);
        }
        (Outcome { result, score, hit }, applied_bonus)
    }
    fn record_landing_score(&mut self, now: i32, advanced: bool) {
        self.stalled = if advanced { 0 } else { self.stalled + 1 };
        self.prev = advanced.then_some(now);
        self.last_known_score = Some(now);
        self.update_bests(now);
    }

    pub fn fields(&self) -> Value {
        let mut data = self.all.fields();
        let mut recent = Counts::default();
        for o in &self.recent {
            recent.add(*o)
        }
        data["recent100"] = recent.fields();
        data["jumps"] = json!(self.index);
        data["streak"] = json!(self.streak);
        data["best_streak"] = json!(self.best_streak);
        data["best_life_score"] = json!(self.best_score);
        data["csv"] = json!(self.path);
        data["run_uid"] = json!(self.run_uid);
        data
    }
    fn log_writer<W: std::io::Write>(file: W) -> csv::Writer<W> {
        csv::WriterBuilder::new()
            .terminator(csv::Terminator::CRLF)
            .from_writer(file)
    }
    fn replace_last_row(
        &mut self,
        mut row: Vec<String>,
        label_len: usize,
        score: i32,
        bonus: i32,
        streak: i32,
    ) -> std::io::Result<fs::File> {
        use std::io::{self, Read};
        // An observer can always read the flushed row. Only replace our exact last record.
        let mut log = fs::File::open(&self.path)?;
        let mut old = Self::log_writer(Vec::new());
        old.write_record(&row)?;
        old.flush()?;
        let mut next = tempfile::NamedTempFile::new_in(self.path.parent().unwrap())?;
        let offset = log
            .metadata()?
            .len()
            .saturating_sub(old.get_ref().len() as u64);
        io::copy(&mut log.by_ref().take(offset), &mut next)?;
        let mut tail = Vec::new();
        log.read_to_end(&mut tail)?;
        if &tail != old.get_ref() {
            return Err(io::Error::other("日志已被修改"));
        }
        drop(log);
        row[8] = score.to_string();
        row[28] = bonus.to_string();
        if streak > 0 {
            row[9].replace_range(..label_len, &format!("[center x{streak}]"));
            row[11] = "1".into();
        }
        let mut csv = Self::log_writer(&mut next);
        csv.write_record(row)?;
        csv.flush()?;
        drop(csv);
        // MoveFileEx cannot replace an open destination on Windows.
        self.writer = None;
        Ok(next.persist(&self.path)?)
    }
    pub(crate) fn open_log(&mut self, worker: bool) -> Result<&mut csv::Writer<fs::File>> {
        if self.writer.is_none() {
            use std::io::Write;
            let failure = |e| format!("无法写入跳跃日志 {}: {e}", self.path.display());
            fs::create_dir_all(self.path.parent().unwrap()).map_err(failure)?;
            let mut file = fs::File::create_new(&self.path).map_err(failure)?;
            file.write_all(b"\xef\xbb\xbf").map_err(failure)?;
            let mut writer = Self::log_writer(file);
            writer.write_record("index,timestamp,k_before,dist_px,hold_ms,k_after,error_px,result,score,note,achieved_px,center_hit,t_acquire_ms,t_landing_ms,t_score_ms,t_loop_ms,err_src,err_dot_px,aim_dot,bias_pct,mask_backend,pause_total_s,active_elapsed_s,pixel_center_hit,actual_hold_ms,jitter_ms,along_err_px,cross_err_px,bonus_delta".split(',')).map_err(|e| e.to_string())?;
            writer.flush().map_err(failure)?;
            self.writer = Some(writer);
            let announced = writeln!(std::io::stdout().lock(), "日志 {}", self.path.display());
            if worker {
                announced.map_err(|e| format!("控制台无法接收日志路径: {e}"))?;
            }
        }
        Ok(self.writer.as_mut().unwrap())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn emit(
        &mut self,
        o: Outcome,
        k: f64,
        after: f64,
        dist: Option<f64>,
        hold: f64,
        error: Option<(f64, f64, &str)>,
        dot: bool,
        bias: f64,
        backend: &str,
        pause: f64,
        active: f64,
        times: [f64; 4],
        tol: f64,
        target: Option<&crate::vision::Block>,
        dot_error: Option<f64>,
        detail: &str,
    ) -> Result<()> {
        self.emit_extended(
            o, k, after, dist, hold, error, dot, bias, backend, pause, active, times, tol, target,
            dot_error, detail, None, None, None, 0,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_extended(
        &mut self,
        o: Outcome,
        k: f64,
        after: f64,
        dist: Option<f64>,
        hold: f64,
        error: Option<(f64, f64, &str)>,
        dot: bool,
        bias: f64,
        backend: &str,
        pause: f64,
        active: f64,
        times: [f64; 4],
        tol: f64,
        target: Option<&crate::vision::Block>,
        dot_error: Option<f64>,
        detail: &str,
        actual_hold_ms: Option<f64>,
        jitter_ms: Option<f64>,
        cross_err_px: Option<f64>,
        bonus_delta: i32,
    ) -> Result<()> {
        let now = Local::now();
        let mut note = match o.hit {
            Some(true) => format!("[center x{}]", self.streak),
            Some(false) => "[miss]".into(),
            None => "不可判定".into(),
        };
        let label_len = note.len();
        if !detail.is_empty() {
            note.push(' ');
            note.push_str(detail)
        }
        if let Some(t) = target {
            let [x, y, w, h] = t.bbox;
            note.push_str(&format!(" tb={x},{y},{w},{h} tw={:.0}", t.top_width))
        }
        let err = error.map(|(along, _, _)| along);
        let fmt = |v: Option<f64>| {
            v.filter(|a| a.is_finite())
                .map(|a| format!("{a:.1}"))
                .unwrap_or_default()
        };
        let fmt2 = |v: Option<f64>| {
            v.filter(|a| a.is_finite())
                .map(|a| format!("{a:.2}"))
                .unwrap_or_default()
        };
        let row = [
            (self.index + 1).to_string(),
            now.format("%H:%M:%S").to_string(),
            format!("{k:.4}"),
            fmt(dist),
            format!("{hold:.0}"),
            format!("{after:.4}"),
            fmt(err),
            o.result.into(),
            o.score.map(|v| v.to_string()).unwrap_or_default(),
            note,
            fmt(error.map(|(_, achieved, _)| achieved)),
            o.hit.map(|b| u8::from(b).to_string()).unwrap_or_default(),
            format!("{:.0}", times[0]),
            format!("{:.0}", times[1]),
            format!("{:.0}", times[2]),
            format!("{:.0}", times[3]),
            error.map(|e| e.2).unwrap_or("").into(),
            fmt(dot_error),
            u8::from(dot).to_string(),
            bias.to_string(),
            backend.into(),
            pause.to_string(),
            active.to_string(),
            err.zip(cross_err_px)
                .map(|(along, cross)| u8::from(along.hypot(cross) < tol).to_string())
                .unwrap_or_default(),
            fmt2(actual_hold_ms),
            fmt2(jitter_ms),
            fmt(err),
            fmt(cross_err_px),
            bonus_delta.to_string(),
        ];
        let w = self.open_log(false)?;
        w.write_record(&row).map_err(|e| e.to_string())?;
        w.flush().map_err(|e| e.to_string())?;
        if let Some(pending) = &mut self.delayed_bonus {
            pending.row = Some((row.into(), label_len));
        }
        self.index += 1;
        self.all.add(o);
        self.recent.push_back(o);
        if self.recent.len() > 100 {
            self.recent.pop_front();
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn missing_hud_breaks_the_delta_chain() {
        let mut r = Records::new(PathBuf::new());
        r.resync(Some(10));
        assert_eq!(r.judge("landed", None, 32).hit, None);
        let late = r.judge("landed", Some(10), 32);
        assert_eq!((late.score, late.hit, r.prev), (Some(10), None, None));
        r.resync_same_game(Some(10));
        assert_eq!(r.prev, None);
        assert_eq!(r.judge("landed", Some(14), 32).hit, None);
        assert_eq!(r.judge("landed", Some(15), 32).hit, Some(false));
    }
    #[test]
    fn backward_score_is_unknown_and_breaks_the_delta_chain() {
        for (previous, result) in [(467, "landed"), (467, "unknown"), (1081, "unknown")] {
            let mut r = Records::new(PathBuf::new());
            r.resync(Some(previous - 2));
            assert_eq!(r.judge("landed", Some(previous), 32).hit, Some(true));

            let rejected = r.judge(result, Some(8), 32);
            assert_eq!(
                (rejected.result, rejected.score, rejected.hit),
                (result, None, None)
            );
            assert_eq!((r.prev, r.streak, r.stalled), (None, 0, 0));
            assert_eq!(r.best_score, Some(previous));
            assert_eq!(r.last_known_score, Some(previous));
            let repeated = r.judge("landed", Some(8), 32);
            assert_eq!((repeated.score, repeated.hit, r.prev), (None, None, None));

            assert_eq!(r.judge("landed", Some(previous + 2), 32).hit, None);
            assert_eq!(r.judge("landed", Some(previous + 3), 32).hit, Some(false));
            r.resync(Some(0));
            assert_eq!(r.judge("landed", Some(2), 32).hit, Some(true));
        }
    }
    #[test]
    fn same_game_resync_keeps_the_floor_until_a_new_game() {
        let mut r = Records::new(PathBuf::new());
        r.resync(Some(467));
        r.resync_same_game(None);
        r.resync_same_game(Some(8));
        assert_eq!((r.last_known_score, r.prev), (Some(467), None));
        r.resync_same_game(Some(469));
        assert_eq!(r.judge("landed", Some(470), 32).hit, Some(false));

        r.judge("dead", None, 32);
        assert_eq!((r.last_known_score, r.prev), (None, None));
        let first = r.judge("landed", Some(0), 32);
        assert_eq!((first.score, first.hit), (Some(0), None));
    }
    #[test]
    fn late_hud_delta_after_an_unchanged_read_is_not_one_jumps_bonus() {
        let mut r = Records::new(PathBuf::new());
        r.resync(Some(10));
        assert_eq!(r.judge("landed", Some(10), 32).hit, None);
        r.confirm_takeoff(10).unwrap();
        assert_eq!(r.judge("landed", Some(14), 32).hit, None);
        assert_eq!(r.judge("landed", Some(15), 32).hit, Some(false));

        // A missing landing cannot predict a delayed reward or restore the combo.
        r.resync(Some(98));
        r.judge_with_bonus("landed", Some(100), 32, Some(5));
        r.judge("landed", None, 32);
        r.confirm_takeoff(104).unwrap();
        let (outcome, bonus) = r.judge_with_bonus("landed", Some(110), 32, Some(5));
        assert_eq!((outcome.hit, bonus), (None, 0));
    }
    #[test]
    fn csv_roundtrips_geometry_and_bounded_stats() -> Result<()> {
        let dir = tempfile::tempdir().unwrap();
        let mut r = Records::new(dir.path().into());
        let t = crate::vision::Block {
            x: 1.,
            y: 2.,
            bbox: [79, 469, 122, 112],
            area: 200,
            top_y: 469.,
            top_width: 83.,
            dot: None,
        };
        assert!(!r.path.exists());
        let mut blocked = Records::new(dir.path().join("occupied"));
        fs::write(blocked.path.parent().unwrap(), b"keep").unwrap();
        assert!(blocked.open_log(true).is_err());
        assert_eq!(blocked.index, 0);
        r.open_log(true)?;
        assert!(fs::read(&r.path).unwrap().ends_with(b"bonus_delta\r\n"));
        for i in 0..102 {
            let result = match i {
                0 => "dead",
                101 => "stopped",
                _ => "landed",
            };
            let o = r.judge(result, Some(i), 32);
            r.emit(
                o,
                2.61,
                2.61,
                Some(355.2),
                927.,
                None,
                false,
                0.,
                "cpu",
                0.,
                1.,
                [0.; 4],
                12.,
                Some(&t),
                (i == 2).then_some(-3.12),
                "",
            )?;
        }
        let fields = r.fields();
        assert_eq!(fields["attempts"], 101);
        assert_eq!(fields["recent100"]["attempts"], 99);
        assert_eq!(fields["recent100"]["deaths"], 0);
        assert_eq!(fields["recent100"]["hits"], 0);
        let mut csv = csv::Reader::from_path(&r.path).unwrap();
        assert_eq!(
            csv.headers().unwrap().iter().collect::<Vec<_>>().join(","),
            "index,timestamp,k_before,dist_px,hold_ms,k_after,error_px,result,score,note,achieved_px,center_hit,t_acquire_ms,t_landing_ms,t_score_ms,t_loop_ms,err_src,err_dot_px,aim_dot,bias_pct,mask_backend,pause_total_s,active_elapsed_s,pixel_center_hit,actual_hold_ms,jitter_ms,along_err_px,cross_err_px,bonus_delta"
        );
        let row = csv.records().nth(2).unwrap().unwrap();
        assert_eq!(&row[4], "927");
        assert_eq!(&row[9], "[miss] tb=79,469,122,112 tw=83");
        assert_eq!(&row[11], "0");
        assert_eq!(&row[17], "-3.1");
        assert_eq!(&row[23], "");
        assert_eq!(&row[24], "");
        assert_eq!(&row[28], "0");
        Ok(())
    }
    #[test]
    fn hud_counts_follow_score_and_resync() {
        let mut r = Records::new(PathBuf::new());
        r.resync(Some(10));
        assert_eq!(r.judge("landed", Some(12), 32).hit, Some(true));
        assert_eq!(r.judge("landed", Some(13), 32).hit, Some(false));
        assert_eq!(r.judge("landed", Some(16), 32).hit, None);
        r.resync(Some(500));
        assert_eq!(r.judge("landed", Some(532), 32).hit, Some(true));
        assert_eq!(r.judge("unknown", None, 32).hit, None);
    }
    #[test]
    fn off_center_plus_bonus_resets_streak_and_reports_bonus() {
        for bonus in [5, 10, 15, 30] {
            let mut r = Records::new(PathBuf::new());
            r.resync(Some(100));
            assert_eq!(r.judge("landed", Some(102), 32).hit, Some(true));
            assert_eq!(r.judge("landed", Some(106), 32).hit, Some(true));
            assert_eq!(r.judge("landed", Some(112), 32).hit, Some(true));
            assert_eq!(r.streak, 3);

            let (o, applied) = r.judge_with_bonus("landed", Some(112 + 1 + bonus), 32, Some(bonus));
            assert_eq!(o.hit, Some(false));
            assert_eq!(r.streak, 0);
            assert_eq!(applied, bonus);
        }

        // Unpredicted off-center +10 / +30 also resets streak instead of becoming unknown.
        for bonus in [10, 30] {
            let mut r = Records::new(PathBuf::new());
            r.resync(Some(20));
            assert_eq!(r.judge("landed", Some(22), 32).hit, Some(true));
            assert_eq!(r.streak, 1);
            let (o, applied) = r.judge_with_bonus("landed", Some(22 + 1 + bonus), 32, None);
            assert_eq!(o.hit, Some(false));
            assert_eq!(r.streak, 0);
            assert_eq!(applied, bonus);
        }
    }
    #[test]
    fn center_plus_bonus_increments_streak_for_all_bonus_values() {
        for bonus in [5, 10, 15, 30] {
            let mut r = Records::new(PathBuf::new());
            r.resync(Some(50));
            let (o1, b1) = r.judge_with_bonus("landed", Some(50 + 2 + bonus), 32, Some(bonus));
            assert_eq!(o1.hit, Some(true));
            assert_eq!(r.streak, 1);
            assert_eq!(b1, bonus);

            let (o2, b2) = r.judge_with_bonus("landed", Some(50 + 2 + bonus + 4), 32, None);
            assert_eq!(o2.hit, Some(true));
            assert_eq!(r.streak, 2);
            assert_eq!(b2, 0);

            let (o3, b3) =
                r.judge_with_bonus("landed", Some(50 + 2 + bonus + 4 + 6 + bonus), 32, Some(bonus));
            assert_eq!(o3.hit, Some(true));
            assert_eq!(r.streak, 3);
            assert_eq!(b3, bonus);
        }
    }
    #[test]
    fn unpredicted_bonus_above_cap_does_not_drop_to_unknown() {
        for bonus in [5, 10, 15, 30] {
            let mut r = Records::new(PathBuf::new());
            r.resync(Some(100));
            let mut score = 100;
            for step in 1..=15 {
                score += (step * 2).min(32);
                assert_eq!(r.judge("landed", Some(score), 32).hit, Some(true));
            }
            assert_eq!(r.streak, 15);
            // Next center score is cap=32; unpredicted bonus pushes delta above 32.
            score += 32 + bonus;
            let (o, applied) = r.judge_with_bonus("landed", Some(score), 32, None);
            assert_eq!(o.hit, Some(true));
            assert_eq!(r.streak, 16);
            assert_eq!(applied, bonus);
        }
    }
    #[test]
    fn intermediate_dwell_score_disambiguates_bonus_from_streak() {
        // Case A: streak == 2 (next_center == 6), expected +5, miss (+1) then +5 -> total +6.
        let mut r_miss = Records::new(PathBuf::new());
        r_miss.resync(Some(90));
        assert_eq!(r_miss.judge("landed", Some(92), 32).hit, Some(true));
        assert_eq!(r_miss.judge("landed", Some(96), 32).hit, Some(true));
        assert_eq!(r_miss.streak, 2);
        let (o_miss, b_miss) =
            r_miss.judge_with_dwell("landed", Some(102), Some(97), 32, Some(5));
        assert_eq!(o_miss.hit, Some(false));
        assert_eq!(r_miss.streak, 0);
        assert_eq!(b_miss, 5);

        // Case B: streak == 2 (next_center == 6), expected +5, center (+6) then +5 -> total +11.
        let mut r_hit = Records::new(PathBuf::new());
        r_hit.resync(Some(90));
        assert_eq!(r_hit.judge("landed", Some(92), 32).hit, Some(true));
        assert_eq!(r_hit.judge("landed", Some(96), 32).hit, Some(true));
        assert_eq!(r_hit.streak, 2);
        let (o_hit, b_hit) = r_hit.judge_with_dwell("landed", Some(107), Some(102), 32, Some(5));
        assert_eq!(o_hit.hit, Some(true));
        assert_eq!(r_hit.streak, 3);
        assert_eq!(b_hit, 5);
    }
    #[test]
    fn intermediate_dwell_score_handles_bonus_post_and_timeout_when_next_center_exceeds_bonus() {
        let setup_streak_two = || {
            let mut r = Records::new(PathBuf::new());
            r.resync(Some(94));
            assert_eq!(r.judge("landed", Some(96), 32).hit, Some(true));
            assert_eq!(r.judge("landed", Some(100), 32).hit, Some(true));
            assert_eq!((r.prev, r.streak), (Some(100), 2));
            r
        };

        // 1) Center hit (+6) followed by +5 bonus -> +11 total.
        let mut r_post = setup_streak_two();
        let (o_post, b_post) = r_post.judge_with_dwell("landed", Some(111), Some(106), 32, Some(5));
        assert_eq!(o_post.hit, Some(true));
        assert_eq!(r_post.streak, 3);
        assert_eq!(b_post, 5);
        r_post.confirm_takeoff(116).unwrap();
        assert_eq!(r_post.prev, Some(111)); // The +5 was already recorded.

        // 2) A single +6 total cannot distinguish a center from a +1 landing with +5 paid.
        for mid in [None, Some(106)] {
            let mut r = setup_streak_two();
            let (outcome, bonus) = r.judge_with_dwell("landed", Some(106), mid, 32, Some(5));
            assert_eq!((outcome.hit, bonus), (None, 0));
            r.confirm_takeoff(111).unwrap();
            assert_eq!((r.prev, r.streak), (Some(111), 3));
            assert_eq!(r.fields()["best_life_score"], 111);
            assert_eq!(r.judge("landed", Some(112), 32).hit, Some(false));
            assert_eq!(r.fields()["best_streak"], 3);
        }

        // 3) Off-center (+1) with +5 bonus timing out -> mid=101, now=101.
        let mut r_miss = setup_streak_two();
        let (o_miss, b_miss) =
            r_miss.judge_with_dwell("landed", Some(101), Some(101), 32, Some(5));
        assert_eq!(o_miss.hit, Some(false));
        assert_eq!(r_miss.streak, 0);
        assert_eq!(b_miss, 0);
        r_miss.resync_same_game(Some(101));
        r_miss.confirm_takeoff(106).unwrap();
        assert_eq!(r_miss.prev, Some(101)); // Resume starts a new observation interval.
    }
    #[test]
    fn live_takeoff_owns_only_the_current_jump() {
        for previous in [None, Some(95)] {
            let mut r = Records::new(PathBuf::new());
            r.resync(previous);
            let (o, bonus) = r.judge_live("landed", Some(106), Some(100), Some(101), 32, Some(5));
            assert_eq!((o.score, o.hit, bonus), (Some(106), Some(false), 5));
            let (next, bonus) = r.judge_live("landed", Some(107), Some(106), None, 32, None);
            assert_eq!((next.hit, bonus), (Some(false), 0));
        }

        let mut r = Records::new(PathBuf::new());
        r.resync(Some(100));
        // The wait returns no score for an isolated OCR spike. A backward takeoff
        // must not lower the game floor; a subsequently confirmed landing can advance it.
        let (o, bonus) = r.judge_live("landed", None, Some(99), None, 32, Some(10));
        assert_eq!((o.score, o.hit, bonus, r.score_floor()), (None, None, 0, Some(100)));
        let (o, bonus) = r.judge_live("landed", Some(112), None, None, 32, Some(10));
        assert_eq!((o.score, o.hit, bonus), (Some(112), None, 0));
        let (o, _) = r.judge_live("landed", Some(113), Some(112), None, 32, None);
        assert_eq!((o.hit, r.fields()["best_life_score"].as_i64()), (Some(false), Some(113)));
        // An already confirmed ordinary landing keeps the offline/blind-jump contract.
        let (o, bonus) = r.judge_live("landed", Some(115), None, None, 32, None);
        assert_eq!((o.score, o.hit, bonus), (Some(115), Some(true), 0));
    }

    #[test]
    fn single_live_total_never_credits_an_unobserved_reward() {
        for (reward, single, hit, start, prior_streak) in [
            (10, 112, Some(true), 112, 0),
            (10, 112, Some(true), 122, 6),
            (5, 106, None, 106, 0),
            (5, 106, None, 111, 3),
        ] {
            let mut r = Records::new(PathBuf::new());
            let (o, bonus) =
                r.judge_live("landed", Some(single), Some(100), Some(single), 32, Some(reward));
            assert_eq!((o.score, o.hit, bonus), (Some(single), hit, 0));
            r.confirm_takeoff(start).unwrap();
            assert_eq!((r.prev, r.streak), (Some(start), prior_streak));
            let (next, bonus) = r.judge_live("landed", Some(start + 1), Some(start), None, 32, None);
            assert_eq!((next.score, next.hit, bonus), (Some(start + 1), Some(false), 0));
        }
    }

    #[test]
    fn a_certain_center_continues_the_streak_while_a_reward_is_pending() {
        for (prior, gain, reward, hit, streak, after_payment) in [
            (10, 22, 10, Some(true), 11, 11),
            (20, 32, 10, Some(true), 21, 21),
            (2, 16, 10, Some(true), 3, 8),
            (2, 6, 5, None, 2, 3),
        ] {
            let mut r = Records::new(PathBuf::new());
            r.resync(Some(1000));
            r.streak = prior;
            let now = Some(1000 + gain);
            let (o, bonus) = r.judge_live("landed", now, Some(1000), now, 32, Some(reward));
            assert_eq!((o.hit, bonus, r.streak), (hit, 0, streak));
            r.confirm_takeoff(1000 + gain + reward).unwrap();
            assert_eq!(r.streak, after_payment);
        }
    }

    #[test]
    fn an_unmatched_payout_cannot_erase_a_confirmed_capped_streak() {
        let pending = |prior, extra| {
            let mut r = Records::new(PathBuf::new());
            r.resync(Some(1000));
            r.streak = prior - 1;
            let base = Some(1032);
            let (previous, bonus) = r.judge_live("landed", base, Some(1000), base, 32, Some(5));
            assert_eq!((previous.hit, bonus, r.streak), (Some(true), 0, prior));
            let start = 1032 + extra;
            assert!(!r.confirm_takeoff(start).unwrap());
            assert_eq!(r.prev, base);
            (r, start)
        };
        for (prior, extra, gain, interrupted, expected) in [
            (67, 20, 32, false, 68),
            (45, 20, 32, false, 46),
            (98, 20, 32, false, 99),
            (28, 10, 32, false, 29),
            (28, 10, 1, false, 0),
            (28, 10, 2, false, 1),
            (28, 10, 32, true, 16),
        ] {
            let (mut r, start) = pending(prior, extra);
            if interrupted {
                // WindowChanged cancels the press, then the same window returns.
                r.interrupt();
                assert!(!r.confirm_takeoff(start).unwrap());
            }
            r.begin_jump(Some(start), false, 32);
            let (next, bonus) =
                r.judge_live("landed", Some(start + gain), Some(start), None, 32, None);
            assert_eq!((next.hit, bonus, r.streak), (Some(gain > 1), 0, expected));
            assert_eq!(r.fields()["best_streak"], prior.max(expected));
        }
        for (base, streak) in [(2, 1), (22, 11), (32, 68)] {
            for reward in [30, 15, 10, 5] {
                let (mut r, start) = pending(67, 20);
                let mid = Some(start + base);
                let end = start + base + reward;
                r.begin_jump(Some(start), false, 32);
                let (o, paid) =
                    r.judge_live("landed", Some(end), Some(start), mid, 32, Some(reward));
                assert_eq!((o.hit, paid, r.streak), (Some(true), reward, streak));
                assert!(!r.confirm_takeoff(end + reward).unwrap());

                let (mut r, start) = pending(67, 20);
                r.begin_jump(Some(start), false, 32);
                let (o, paid) = r.judge_live("landed", mid, Some(start), mid, 32, Some(reward));
                assert_eq!((o.hit, paid), (Some(true), 0));
                assert!(r.confirm_takeoff(end).unwrap());
                assert_eq!((r.prev, r.streak), (Some(end), streak));
            }
        }
        // A single increase may be a base score in its own right.
        for (gain, reward) in [(32, 30), (32, 10), (12, 10)] {
            for repeated in [false, true] {
                let (mut r, start) = pending(67, 20);
                let end = start + gain;
                let mid = repeated.then_some(end);
                r.begin_jump(Some(start), false, 32);
                let (o, paid) =
                    r.judge_live("landed", Some(end), Some(start), mid, 32, Some(reward));
                assert_eq!((o.hit, paid, r.prev), (Some(true), 0, Some(end)));
            }
        }
        for (mid, reward) in [(Some(1084), Some(5)), (None, Some(5)), (None, None)] {
            let (mut r, start) = pending(67, 20);
            r.begin_jump(Some(start), false, 32);
            let (o, bonus) = r.judge_live("landed", Some(1089), Some(start), mid, 32, reward);
            assert_eq!((o.hit, bonus, r.streak), (Some(true), 5, 68));
            assert!(!r.confirm_takeoff(1094).unwrap());
        }
        // The same total with a lower observed base must not extend the old run.
        let (mut r, start) = pending(67, 20);
        r.begin_jump(Some(start), false, 32);
        let (o, bonus) = r.judge_live("landed", Some(1089), Some(start), Some(1074), 32, Some(15));
        assert_eq!((o.hit, bonus, r.streak), (Some(true), 15, 11));
        let (mut r, start) = pending(67, 20);
        r.begin_jump(Some(start), false, 32);
        let (o, bonus) = r.judge_live("landed", Some(start + 52), Some(start), None, 32, None);
        assert_eq!((o.hit, bonus, r.streak), (None, 0, 0));
        let (mut r, start) = pending(67, 20);
        r.begin_jump(Some(start), false, 32);
        let base = Some(1084);
        let (o, bonus) = r.judge_live("landed", base, Some(start), base, 32, Some(5));
        assert_eq!((o.hit, bonus, r.streak), (Some(true), 0, 68));
        assert!(r.confirm_takeoff(1089).unwrap());
        assert_eq!((r.prev, r.streak), (Some(1089), 68));
        r.resync(Some(0));
        assert_eq!(r.judge("landed", Some(2), 32).hit, Some(true));
        assert_eq!(r.streak, 1);
    }
    #[test]
    fn live_two_stage_and_unique_totals_credit_the_reward_once() {
        for (mid, total, hit, streak) in [
            (Some(102), 112, true, 1),
            (Some(112), 122, true, 6),
            (Some(101), 111, false, 0),
            (None, 142, true, 16),
        ] {
            let mut r = Records::new(PathBuf::new());
            let (o, bonus) = r.judge_live("landed", Some(total), Some(100), mid, 32, Some(10));
            assert_eq!((o.hit, bonus, r.streak), (Some(hit), 10, streak));
            assert!(r.delayed_bonus.is_none());
        }
        // Static replay with no intermediate evidence keeps its existing interpretation.
        let mut r = Records::new(PathBuf::new());
        r.resync(Some(100));
        let (o, bonus) = r.judge_with_dwell("landed", Some(112), None, 32, Some(10));
        assert_eq!((o.hit, bonus), (Some(true), 10));
    }

    #[test]
    fn bonus_timeout_falls_back_to_next_center() {
        // next_center <= expected_bonus (2 <= 5, 6 <= 15)
        let mut r = Records::new(PathBuf::new());
        r.resync(Some(10));
        let (o1, b1) = r.judge_with_bonus("landed", Some(12), 32, Some(5));
        assert_eq!(o1.hit, Some(true));
        assert_eq!(r.streak, 1);
        assert_eq!(b1, 0);

        assert_eq!(r.judge("landed", Some(16), 32).hit, Some(true));
        assert_eq!(r.streak, 2);
        let (o2, b2) = r.judge_with_bonus("landed", Some(22), 32, Some(15));
        assert_eq!(o2.hit, Some(true));
        assert_eq!(r.streak, 3);
        assert_eq!(b2, 0);

        // next_center > expected_bonus (10 > 5, and 14 > 10 where 14 - 10 = 4 is even)
        assert_eq!(r.judge("landed", Some(30), 32).hit, Some(true));
        assert_eq!(r.streak, 4);
        let (o3, b3) = r.judge_with_bonus("landed", Some(40), 32, Some(5));
        assert_eq!(o3.hit, Some(true));
        assert_eq!(r.streak, 5);
        assert_eq!(b3, 0);

        assert_eq!(r.judge("landed", Some(52), 32).hit, Some(true));
        assert_eq!(r.streak, 6);
        let (o4, b4) = r.judge_with_bonus("landed", Some(66), 32, Some(10));
        assert_eq!(o4.hit, Some(true));
        assert_eq!(r.streak, 7);
        assert_eq!(b4, 0);
    }
    #[test]
    fn delayed_credit_updates_only_the_previous_row_and_both_hit_counts() -> Result<()> {
        let dir = tempfile::tempdir().unwrap();
        let mut r = Records::new(dir.path().to_owned());
        r.resync(Some(0));
        for (start, end, reward) in [(0, 2, None), (2, 6, None), (6, 12, Some(5)), (17, 18, None)] {
            assert_eq!(r.confirm_takeoff(start)?, start == 17);
            let (outcome, _) =
                r.judge_live("landed", Some(end), Some(start), Some(end), 32, reward);
            r.emit(
                outcome,
                2.61,
                2.61,
                None,
                0.,
                None,
                false,
                0.,
                "cpu",
                0.,
                0.,
                [0.; 4],
                12.,
                None,
                None,
                "verified, retained",
            )?;
        }
        assert!(!r.confirm_takeoff(17)?);
        let stats = r.fields();
        assert_eq!(stats["hits"], 3);
        assert_eq!(stats["recent100"]["hits"], 3);
        assert_eq!(stats["misses"], 1);
        assert_eq!(stats["unknown"], 0);
        assert_eq!(stats["best_streak"], 3);
        let rows = csv::Reader::from_path(&r.path)
            .unwrap()
            .records()
            .collect::<csv::Result<Vec<_>>>()
            .unwrap();
        assert_eq!(rows.len(), 4);
        assert_eq!(
            (&rows[2][8], &rows[2][9], &rows[2][11], &rows[2][28]),
            ("17", "[center x3] verified, retained", "1", "5")
        );
        assert_eq!((&rows[3][8], &rows[3][11], &rows[3][28]), ("18", "0", "0"));
        Ok(())
    }
    #[test]
    fn emit_extended_writes_telemetry_and_bonus_columns() -> Result<()> {
        let dir = tempfile::tempdir().unwrap();
        let mut r = Records::new(dir.path().into());
        r.resync(Some(10));
        let (o, bonus) = r.judge_with_bonus("landed", Some(27), 32, Some(15));
        assert_eq!(o.hit, Some(true));
        assert_eq!(bonus, 15);
        r.emit_extended(
            o,
            2.61,
            2.61,
            Some(200.0),
            522.0,
            Some((1.4, 201.4, "closed_loop")),
            true,
            0.0,
            "simd",
            0.0,
            2.5,
            [12.0, 18.0, 6.0, 40.0],
            12.0,
            None,
            None,
            "",
            Some(521.68),
            Some(-0.32),
            Some(-0.7),
            bonus,
        )?;
        let raw = fs::read(&r.path).unwrap();
        assert!(raw.starts_with(b"\xef\xbb\xbf"));
        assert!(raw.windows(2).any(|w| w == b"\r\n"));

        let mut csv = csv::Reader::from_path(&r.path).unwrap();
        let headers: Vec<String> = csv.headers().unwrap().iter().map(str::to_owned).collect();
        assert_eq!(headers.len(), 29);
        assert_eq!(
            &headers[24..],
            [
                "actual_hold_ms",
                "jitter_ms",
                "along_err_px",
                "cross_err_px",
                "bonus_delta"
            ]
        );
        let row = csv.records().next().unwrap().unwrap();
        assert_eq!(&row[9], "[center x1]");
        assert_eq!(&row[10], "201.4");
        assert_eq!(&row[11], "1");
        assert_eq!(&row[23], "1");
        assert_eq!(&row[24], "521.68");
        assert_eq!(&row[25], "-0.32");
        assert_eq!(&row[26], "1.4");
        assert_eq!(&row[27], "-0.7");
        assert_eq!(&row[28], "15");
        Ok(())
    }
}
