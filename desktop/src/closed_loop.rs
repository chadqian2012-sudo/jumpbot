use crate::{
    landing,
    regions::{Mask, Regions},
    screen::{band_range, WorkPool},
    vision::{axis_components, face_center, landing_marker, Block, Detection, Piece},
    Config, Frame,
};

#[derive(Clone, Debug)]
pub(crate) struct ClosedLoopResult {
    pub d_target: f64,
    pub d_actual: f64,
    pub along_err: f64,
    pub cross_err: f64,
    pub cam_shift: (f64, f64),
    pub reg_trusted: bool,
    pub method: &'static str,
    pub confidence: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum JumpDir {
    Left,
    Right,
}

impl JumpDir {
    pub(crate) fn from_points(p0_x: f64, t0_x: f64) -> Self {
        if t0_x < p0_x {
            Self::Left
        } else {
            Self::Right
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct DirParams {
    pub k: f64,
    pub b: f64,
    pub d_min: f64,
    pub d_max: f64,
    pub promoted: bool,
}

impl DirParams {
    fn uses_baseline(&self, d: f64) -> bool {
        self.promoted && (d <= self.d_min || d >= self.d_max)
    }

    pub(crate) fn unpromoted(base_k: f64, base_b: f64) -> Self {
        Self {
            k: base_k,
            b: base_b,
            d_min: 0.0,
            d_max: 0.0,
            promoted: false,
        }
    }
}

fn predict_charge_ms(
    params: &DirParams,
    d: f64,
    base_k: f64,
    base_b: f64,
    history: &[CalibSample],
) -> f64 {
    let base = base_k * d + base_b;
    if params.uses_baseline(d) {
        return base;
    }
    let mut hold = params.k * d + params.b;
    let residual = |s: &CalibSample| s.actual_hold_ms - (params.k * s.d_actual + params.b);
    if let [s] = history {
        // One landing supports only nearby distances and errors above the noise band.
        let deviation = residual(s);
        let cap = HUBER_DELTA_MS.min(0.4 * MIN_SPAN_PX * params.k);
        let excess = (deviation.abs() - HUBER_DELTA_MS).clamp(0., cap);
        let proximity = (1. - (s.d_actual - d).abs() / MIN_SPAN_PX).max(0.);
        hold += excess.copysign(deviation) * proximity;
    } else if !history.is_empty() {
        let (older, recent) = history.split_at(history.len() * 2 / 3);
        let limit = 2. * HUBER_DELTA_MS;
        let mut reach = 4.;
        let (mut lo, mut hi) = (history[0].d_actual, history[0].d_actual);
        let (step, bands) = if params.promoted {
            // Tile the measured range from end to end. A fit changing slope alone
            // must not move the observations into different bands.
            let span = params.d_max - params.d_min;
            let bands = (span * base_k / (4. * limit)).floor().max(1.);
            (span / bands, bands)
        } else {
            // Borrow from farther away only for a consistent error outside the noise band.
            let sign = residual(&history[0]).signum();
            for s in history {
                if sign * residual(s) < HUBER_DELTA_MS {
                    reach = 2.;
                }
                lo = lo.min(s.d_actual);
                hi = hi.max(s.d_actual);
            }
            (MIN_SPAN_PX, 0.)
        };
        let cap = limit.min(0.4 * step * params.k);
        let correction = |knot: f64| {
            let center = params.d_min + knot * step;
            // A fitted endpoint has neighbours on just one side.
            let scale = if !params.promoted {
                step / (hi - lo).clamp(step, reach * step)
            } else if knot == 0. || knot == bands {
                0.5
            } else {
                1.
            };
            let estimate = |group: &[CalibSample]| {
                let (mut sum, mut weight) = (0., if params.promoted { 0.25 } else { 1. });
                let mut total = 0.;
                for s in group {
                    let offset = ((s.d_actual - params.d_min) / step - knot).abs() * scale;
                    let err = residual(s).clamp(-cap, cap);
                    let w = if params.promoted {
                        (2. * (1. - offset)).clamp(0., 1.).powi(2)
                    } else {
                        total += err;
                        (1. - offset).max(0.).sqrt()
                    };
                    sum += w * err;
                    weight += w;
                }
                // The mean can affect both adjacent intervals. Keep them
                // inside the observed span and leave half the prior neutral.
                if (center - lo).min(hi - center) >= step {
                    sum += 0.5 * (total / group.len() as f64);
                }
                sum / weight
            };
            let a = estimate(older);
            let b = estimate(recent);
            let agreed = (a * b).max(0.).sqrt().copysign(a);
            // Only the part both periods support may undo a validated correction.
            let fitted = params.k * center + params.b - (base_k * center + base_b);
            if agreed * fitted < 0. {
                a.abs().min(b.abs()).copysign(a)
            } else {
                agreed
            }
        };
        let pos = (d - params.d_min) / step;
        let left = pos.floor();
        let a = correction(left);
        hold += a + (correction(left + 1.) - a) * pos.fract();
    }
    if !params.promoted {
        return hold;
    }
    // Meet the baseline at both ends without reversing the distance/hold ordering.
    let margin = (d - params.d_min).min(params.d_max - d) * (0.8 * base_k);
    hold.clamp(base - margin, base + margin)
}

const LATERAL_LIMIT_PX: f64 = 8.;

/// E2: Bounded 2D Euclidean lateral off-center takeoff compensation.
/// Returns `(d_eff, along, cross_vec)`.
pub(crate) fn effective_jump_distance(
    p0: (f64, f64),
    t0: (f64, f64),
    slope: f64,
) -> (f64, f64, f64) {
    let dx = t0.0 - p0.0;
    let dy = t0.1 - p0.1;
    let (u_hat, along, _) = axis_components(dx, dy, slope);
    let v_hat = (-u_hat.1, u_hat.0);
    let cross_vec = dx * v_hat.0 + dy * v_hat.1;
    let d_eff = if cross_vec.abs() > 1.5 {
        along.hypot(0.65 * cross_vec).min(along + LATERAL_LIMIT_PX)
    } else {
        along
    };
    (d_eff, along, cross_vec)
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct CalibSample {
    pub d_actual: f64,
    pub actual_hold_ms: f64,
    pub start_cross: f64,
    pub cross_err: f64,
    pub reg_trusted: bool,
}

impl ClosedLoopResult {
    pub(crate) fn sample(&self, actual_hold_ms: f64, start_cross: f64) -> CalibSample {
        CalibSample {
            d_actual: self.d_actual,
            actual_hold_ms,
            start_cross,
            cross_err: self.cross_err,
            reg_trusted: self.reg_trusted,
        }
    }
}

pub(crate) struct OnlineCalibrator {
    base_k: f64,
    base_b: f64,
    cross_ms_per_px: f64,
    pub(crate) local_timing: bool,
    directions: [DirectionFit; 2],
}

struct DirectionFit {
    params: DirParams,
    samples: Vec<CalibSample>,
    candidate: Option<DirParams>,
}

const MAX_CALIB_SAMPLES: usize = 256;
const MIN_PROMOTE_SAMPLES: usize = 12;
const MIN_SPAN_PX: f64 = 40.0;
const HUBER_DELTA_MS: f64 = 8.0;
const HUBER_ITERS: usize = 8;

impl OnlineCalibrator {
    pub(crate) fn new(base_k: f64, base_b: f64, slope: f64) -> Self {
        Self {
            base_k,
            base_b,
            cross_ms_per_px: (base_k * slope).clamp(0., 2. * HUBER_DELTA_MS / LATERAL_LIMIT_PX),
            local_timing: true,
            directions: std::array::from_fn(|_| DirectionFit {
                params: DirParams::unpromoted(base_k, base_b),
                samples: Vec::new(),
                candidate: None,
            }),
        }
    }

    fn estimate(&self, dir: JumpDir, d: f64, history: &[CalibSample]) -> f64 {
        let local = if self.local_timing { history } else { &[] };
        predict_charge_ms(self.params(dir), d, self.base_k, self.base_b, local)
    }

    pub(crate) fn params(&self, dir: JumpDir) -> &DirParams {
        &self.directions[dir as usize].params
    }

    pub(crate) fn samples(&self, dir: JumpDir) -> &[CalibSample] {
        &self.directions[dir as usize].samples
    }

    pub(crate) fn predict(&self, dir: JumpDir, d: f64) -> f64 {
        self.estimate(dir, d, self.samples(dir))
    }

    // Aim offsets affect the target only. Fit, validate and label measured travel
    // against the unadjusted prediction, even after changing the distance fit.
    pub(crate) fn predict_jump(&self, dir: JumpDir, d: f64, cross: f64) -> f64 {
        let hold = self.predict(dir, d);
        if !self.local_timing {
            return hold;
        }
        // Reserve one full offset so a single jump cannot enable lateral correction.
        let reserve = LATERAL_LIMIT_PX.powi(2);
        let (mut before, mut after) = (0., reserve);
        for sample in self.directions.iter().flat_map(|d| &d.samples) {
            before += sample.start_cross.abs().min(LATERAL_LIMIT_PX).powi(2);
            after += sample.cross_err.powi(2);
        }
        if before <= after {
            return hold;
        }
        // Convert the supported drop in squared error back to a distance fraction.
        let gain = ((before - after) * (before - reserve)).sqrt() / before;
        let signed = if dir == JumpDir::Left { cross } else { -cross };
        hold + self.cross_ms_per_px * signed.clamp(-LATERAL_LIMIT_PX, LATERAL_LIMIT_PX) * gain
    }

    pub(crate) fn admit_closed_loop(
        &mut self,
        dir: JumpDir,
        sample: CalibSample,
    ) -> Option<(f64, bool)> {
        if !sample_admitted(&sample) {
            return None;
        }
        // Use the takeoff history before the oldest jump leaves the rolling window.
        let previous = *self.params(dir);
        let expected = self.predict(dir, sample.d_actual);
        let buf = &mut self.directions[dir as usize].samples;
        if buf.len() == MAX_CALIB_SAMPLES {
            buf.remove(0);
        }
        buf.push(sample);
        self.try_promote(dir);
        if *self.params(dir) == previous {
            return Some((expected, false));
        }
        // Rebase the first residual of a new fit without training on its own landing.
        let (_, history) = self.samples(dir).split_last()?;
        Some((self.estimate(dir, sample.d_actual, history), true))
    }

    fn try_promote(&mut self, dir: JumpDir) -> bool {
        let state = &mut self.directions[dir as usize];
        let samples = &state.samples;
        let n = samples.len();
        if n < MIN_PROMOTE_SAMPLES {
            return false;
        }
        let (train, holdout) = samples.split_at(n * 2 / 3);

        // Until the sample window slides, a longer holdout can share the same fit.
        if n == MAX_CALIB_SAMPLES || train.len() != (n - 1) * 2 / 3 {
            state.candidate = fit_robust_line(train);
        }
        let Some(candidate) = state.candidate else {
            return false;
        };
        let cur_params = &mut state.params;
        if candidate == *cur_params
            || !(0.80 * self.base_k..=1.20 * self.base_k).contains(&candidate.k)
            || !(-120.0..=120.0).contains(&candidate.b)
        {
            return false;
        }

        let (mut current, mut proposed) = (0., 0.);
        let (mut outside, mut inside) = (0., 0.);
        for (i, s) in holdout.iter().enumerate() {
            let history = if self.local_timing {
                &samples[..train.len() + i]
            } else {
                &[]
            };
            let error = |params: &DirParams| {
                let ms = predict_charge_ms(params, s.d_actual, self.base_k, self.base_b, history);
                (s.actual_hold_ms - ms).powi(2)
            };
            let (old, new) = (error(cur_params), error(&candidate));
            current += old;
            proposed += new;
            if candidate.uses_baseline(s.d_actual) || cur_params.uses_baseline(s.d_actual) {
                outside += new - old;
            } else {
                // Gains at the ends must not hide larger misses inside the common range.
                let noise = HUBER_DELTA_MS.powi(2);
                inside += new.max(noise) - old.max(noise);
            }
        }
        let rmse_cur = (current / holdout.len() as f64).sqrt();
        let rmse_cand = (proposed / holdout.len() as f64).sqrt();
        if outside <= 0.
            && inside <= 0.
            && rmse_cur.is_finite()
            && rmse_cand <= 0.90 * rmse_cur
            && rmse_cur - rmse_cand >= 1.0
        {
            *cur_params = candidate;
            return true;
        }
        false
    }
}

pub(crate) fn sample_admitted(s: &CalibSample) -> bool {
    s.reg_trusted
        && s.d_actual.is_finite()
        && s.actual_hold_ms.is_finite()
        && s.start_cross.is_finite()
        && s.cross_err.is_finite()
        && s.cross_err.abs() < 15.0
        && s.d_actual > 20.0
        && s.actual_hold_ms > 20.0
}

fn median_f64(values: &mut [f64]) -> f64 {
    let n = values.len();
    let (lower, mid, _) = values.select_nth_unstable_by(n / 2, f64::total_cmp);
    if n % 2 == 1 {
        *mid
    } else {
        0.5 * (lower.iter().copied().max_by(f64::total_cmp).unwrap() + *mid)
    }
}

fn fit_robust_line(samples: &[CalibSample]) -> Option<DirParams> {
    let mut inliers: Vec<_> = samples
        .iter()
        .map(|s| (s.d_actual, s.actual_hold_ms))
        .collect();

    // Only admitted observations enter the fit. Check the span after excluding outliers.
    let n = inliers.len();
    let mut scratch = Vec::with_capacity(n * (n - 1) / 2);
    for (i, &(d, t)) in inliers.iter().enumerate() {
        for &(next_d, next_t) in &inliers[i + 1..] {
            let dd = next_d - d;
            if dd.abs() >= 5.0 {
                scratch.push((next_t - t) / dd);
            }
        }
    }
    if scratch.is_empty() {
        return None;
    }
    let mut k = median_f64(&mut scratch);
    scratch.clear();
    scratch.extend(inliers.iter().map(|&(d, t)| t - k * d));
    let mut b = median_f64(&mut scratch);
    let residual = |(d, t): (f64, f64)| t - (k * d + b);
    scratch.clear();
    scratch.extend(inliers.iter().copied().map(residual));
    let med_r = median_f64(&mut scratch);
    for r in &mut scratch {
        *r = (*r - med_r).abs();
    }
    let mad = 1.4826 * median_f64(&mut scratch);
    let gate = 3.0 * mad.max(4.0);
    inliers.retain(|&pt| (residual(pt) - med_r).abs() <= gate);
    if inliers.len() < 4 {
        return None;
    }
    let mut d_min_in = f64::INFINITY;
    let mut d_max_in = f64::NEG_INFINITY;
    for &(d, _) in &inliers {
        d_min_in = d_min_in.min(d);
        d_max_in = d_max_in.max(d);
    }
    if d_max_in - d_min_in < MIN_SPAN_PX {
        return None;
    }

    // Reuse the median workspace for the Huber weights.
    for iter in 0..HUBER_ITERS {
        let mut sw = 0.0;
        let mut sw_d = 0.0;
        let mut sw_t = 0.0;
        for (idx, &(d, t)) in inliers.iter().enumerate() {
            let w = if iter == 0 {
                1.0
            } else {
                let r = (t - (k * d + b)).abs();
                (HUBER_DELTA_MS / r.max(1e-9)).min(1.0)
            };
            scratch[idx] = w;
            sw += w;
            sw_d += w * d;
            sw_t += w * t;
        }
        if sw <= 1e-9 {
            return None;
        }
        let mean_d = sw_d / sw;
        let mean_t = sw_t / sw;
        let mut sdd = 0.0;
        let mut sdt = 0.0;
        for (&(d, t), &w) in inliers.iter().zip(&scratch) {
            let dd = d - mean_d;
            sdd += w * dd * dd;
            sdt += w * dd * (t - mean_t);
        }
        if sdd <= 1e-6 {
            return None;
        }
        k = sdt / sdd;
        b = mean_t - k * mean_d;
        if !k.is_finite() || !b.is_finite() {
            return None;
        }
    }

    Some(DirParams {
        k,
        b,
        d_min: d_min_in,
        d_max: d_max_in,
        promoted: true,
    })
}

fn decompose_error(
    target: &Block,
    d_target: f64,
    p1: &Piece,
    c1: (f64, f64),
    u_hat: (f64, f64),
    v_hat: (f64, f64),
) -> Option<(f64, f64, f64)> {
    let err_vec = (p1.x - c1.0, p1.y - c1.1);
    // A connected outline can span both platforms. The foot must still be
    // within the projected top, with the same margin as the old outline test.
    let half = 0.55 * target.top_width.min(f64::from(target.bbox[2]));
    if err_vec.0.abs() > half || err_vec.1.abs() * u_hat.0.abs() > half * u_hat.1.abs() {
        return None;
    }
    let along_err = err_vec.0 * u_hat.0 + err_vec.1 * u_hat.1;
    let cross_err = err_vec.0 * v_hat.0 + err_vec.1 * v_hat.1;
    let d_actual = d_target + along_err;
    (d_actual.is_finite() && d_actual > 0.).then_some((along_err, cross_err, d_actual))
}

/// E1: Camera-shift-compensated closed-loop displacement measurement.
pub(crate) fn measure_closed_loop(
    before: &Frame,
    after: &Frame,
    p0: &Piece,
    t0: &Block,
    p1: &Piece,
    d1: &Detection,
    cfg: &Config,
    pool: Option<&WorkPool>,
) -> ClosedLoopResult {
    let slope = cfg.f("axis_slope");
    let (u_hat, d_target, _) = axis_components(t0.x - p0.x, t0.y - p0.y, slope);
    let v_hat = (-u_hat.1, u_hat.0);

    let in_frame = |x, y| {
        (0.0..before.width as f64).contains(&x) && (0.0..before.height as f64).contains(&y)
    };
    if !before.valid()
        || !after.valid()
        || before.width != after.width
        || before.height != after.height
        || !in_frame(p0.x, p0.y)
        || !in_frame(t0.x, t0.y)
        || !in_frame(p1.x, p1.y)
    {
        return untrusted_result(d_target, 0.0, 0.0, (p1.x - t0.x, p1.y - t0.y));
    }

    // Register the scene before considering anything bright near the pawn.
    // The landing ripple often covers the marker and creates bright crescents.
    if let Some(res) =
        try_background_zncc(before, after, p0, t0, p1, d_target, u_hat, v_hat, cfg, pool)
    {
        return res;
    }

    if let Some(res) = try_dot_truth(after, t0, p1, d_target, u_hat, v_hat, cfg) {
        return res;
    }

    // Track the old target on uniform backgrounds.
    if let Some(res) = try_target_track(
        before, after, t0, p1, d1, d_target, u_hat, v_hat, cfg,
    ) {
        return res;
    }

    // Fallback: untrusted (NEVER admitted to OnlineCalibrator or TinyResidualMlp).
    let (along_err, cross_err) = landing::error(before, after, d1, t0, cfg, u_hat)
        .map(|(err, _, _)| (err, 0.0))
        .unwrap_or((0.0, 0.0));
    untrusted_result(d_target, along_err, cross_err, (p1.x - t0.x, p1.y - t0.y))
}

fn untrusted_result(
    d_target: f64,
    along_err: f64,
    cross_err: f64,
    cam_shift: (f64, f64),
) -> ClosedLoopResult {
    ClosedLoopResult {
        d_target,
        d_actual: d_target + along_err,
        along_err,
        cross_err,
        cam_shift,
        reg_trusted: false,
        method: "untrusted",
        confidence: 0.0,
    }
}

fn try_dot_truth(
    after: &Frame,
    t0: &Block,
    p1: &Piece,
    d_target: f64,
    u_hat: (f64, f64),
    v_hat: (f64, f64),
    cfg: &Config,
) -> Option<ClosedLoopResult> {
    let c1 = landing_marker(after, p1, cfg)?;
    let (along_err, cross_err, d_actual) = decompose_error(t0, d_target, p1, c1, u_hat, v_hat)?;
    if cross_err.abs() >= 20.0 {
        return None;
    }
    Some(ClosedLoopResult {
        d_target,
        d_actual,
        along_err,
        cross_err,
        cam_shift: (c1.0 - t0.x, c1.1 - t0.y),
        reg_trusted: true,
        method: "dot_truth",
        confidence: 1.0,
    })
}

fn gray(p: &[u8; 3]) -> f32 {
    0.114 * f32::from(p[0]) + 0.587 * f32::from(p[1]) + 0.299 * f32::from(p[2])
}

// The camera search uses offsets and target tracking uses absolute coordinates.
// Retain the first tied location and the extent of all its peers.
fn locate_peak<const LANES: usize>(
    x: isize,
    y: isize,
    radius: isize,
    min_score: f64,
    pool: Option<&WorkPool>,
    score: impl Fn(isize, isize) -> [f64; LANES] + Sync,
) -> Option<(f64, f64, f64)> {
    type Peak = (isize, isize, f64, [isize; 4]);
    let single = |i, j, z| (i, j, z, [i, i, j, j]);
    let separate = |[l, r, t, b]: [isize; 4]| r - l > 4 || b - t > 4;
    let merge = |a: Peak, b: Peak| {
        if b.2 > a.2 {
            b
        } else if b.2 == a.2 {
            let [l, r, t, d] = a.3;
            (a.0, a.1, a.2, [l.min(b.3[0]), r.max(b.3[1]), t.min(b.3[2]), d.max(b.3[3])])
        } else {
            a
        }
    };
    let fine = |cx: isize, cy: isize| {
        let mut best = single(cx, cy, -1.);
        for j in cy - 2..=cy + 2 {
            let values = if LANES >= 3 {
                let a = score(cx - 2, j);
                let b = score(cx - 1, j);
                [a[0], b[0], a[1], b[1], a[2]]
            } else {
                std::array::from_fn(|i| score(cx - 2 + i as isize, j)[0])
            };
            for (i, z) in (cx - 2..=cx + 2).zip(values) {
                best = merge(best, single(i, j, z));
            }
        }
        best
    };
    let search = |left: isize, right: isize, top: isize, rows: std::ops::Range<usize>, tied: Option<f64>| {
        let mut best = single(left, top, 0.);
        for row in rows {
            let j = top + 2 * row as isize;
            for i in (left..=right).step_by(2 * LANES) {
                for (k, z) in score(i, j).into_iter().enumerate() {
                    let col = i + 2 * k as isize;
                    if col > right {
                        break;
                    }
                    if let Some(value) = tied {
                        if z == value {
                            best = merge(best, fine(col, j));
                        }
                    } else if z >= best.2 {
                        best = merge(best, single(col, j, z));
                    }
                }
            }
        }
        best
    };
    let rows = radius as usize + 1;
    let scan = |band| search(x - radius, x + radius, y - radius, band, None);
    let (cx, cy, coarse, bounds) = if let Some(pool) = pool {
        let mut peaks = [single(x, y, 0.); 4];
        let n = pool.max_threads().min(peaks.len());
        pool.for_each_mut(&mut peaks[..n], |i, best| {
            *best = scan(band_range(i, n, rows));
        });
        peaks[1..n].iter().copied().fold(peaks[0], merge)
    } else {
        scan(0..rows)
    };
    if coarse < 0.50 {
        return None;
    }
    let (x, y, peak, bounds) = if bounds != [cx, cx, cy, cy] {
        // Unit correlation cannot improve. Otherwise revisit only the tied region.
        if coarse >= 1. && separate(bounds) {
            return None;
        }
        let [l, r, t, b] = bounds;
        search(l, r, t, 0..(b - t) as usize / 2 + 1, Some(coarse))
    } else {
        fine(cx, cy)
    };
    if peak < min_score || separate(bounds) {
        return None;
    }
    let score = |x, y| score(x, y)[0];
    let refine = |a: f64, b: f64| {
        let curvature = a - 2. * peak + b;
        if a > 0. && b > 0. && curvature < -1e-6 {
            (0.5 * (a - b) / curvature).clamp(-0.5, 0.5)
        } else {
            0.
        }
    };
    Some((
        x as f64 + refine(score(x - 1, y), score(x + 1, y)),
        y as f64 + refine(score(x, y - 1), score(x, y + 1)),
        peak,
    ))
}

#[derive(Clone, Copy)]
struct PatchCandidate {
    cx: usize,
    cy: usize,
    score: f64,
}

#[allow(clippy::too_many_arguments)]
fn try_background_zncc(
    before: &Frame,
    after: &Frame,
    p0: &Piece,
    t0: &Block,
    p1: &Piece,
    d_target: f64,
    u_hat: (f64, f64),
    v_hat: (f64, f64),
    cfg: &Config,
    pool: Option<&WorkPool>,
) -> Option<ClosedLoopResult> {
    const HALF: usize = 8; // 17x17 patch
    const SIDE: usize = 2 * HALF + 1;
    const PATCH_N: f64 = (SIDE * SIDE) as f64;
    const MAX_PATCHES: usize = 24;
    const SEARCH_RAD: isize = 56;
    const MIN_GRAD_ENERGY: f64 = 12.0;

    let (w, h) = (before.width, before.height);
    if w < 32 || h < 32 {
        return None;
    }

    // Only the patch footprint matters. Intersect it with the original
    // half-open exclusions instead of rasterizing and summing two masks.
    let top_bar = (cfg.f("top_bar_ratio") * h as f64).ceil() as isize;
    let bot_bar = (cfg.f("bottom_bar_ratio") * h as f64).ceil() as isize;
    let s_l = (cfg.at("score_roi", 0) * w as f64).floor() as isize;
    let s_t = (cfg.at("score_roi", 1) * h as f64).floor() as isize;
    let s_r = (cfg.at("score_roi", 2) * w as f64).ceil() as isize;
    let s_b = (cfg.at("score_roi", 3) * h as f64).ceil() as isize;
    let hud = |x: isize, y: isize| {
        let r = HALF as isize;
        y - r < top_bar
            || y + r >= h as isize - bot_bar.max(0)
            || (s_l < s_r
                && s_t < s_b
                && x + r >= s_l
                && x - r < s_r
                && y + r >= s_t
                && y - r < s_b)
    };
    let overlaps = |x: isize, y: isize, [l, t, width, height]: [i32; 4], margin: isize| {
        let r = HALF as isize + margin;
        width > 0
            && height > 0
            && x + r >= l as isize
            && x - r < l as isize + width as isize
            && y + r >= t as isize
            && y - r < t as isize + height as isize
    };

    // A shadow can join two platforms. Keep scenery beyond the landing face
    // available for registration, with the usual margin around the face.
    let mut footprint = t0.bbox;
    let half = (t0.top_width * 0.5).ceil() as i32;
    if half > 0 && half < footprint[2] / 2 {
        footprint[0] = t0.x.round() as i32 - half;
        footprint[2] = 2 * half;
    }
    // A landed pawn hides the face. The printed wall below it still moves
    // with the camera, and may carry the only visible corners on a long jump.
    let bottom = (t0.y + f64::from(half) * cfg.f("axis_slope")).ceil() as i32;
    if bottom > footprint[1] {
        footprint[3] = footprint[3].min(bottom - footprint[1]);
    }
    // Divide static region into a 6x8 spatial grid to distribute up to 24 patches.
    const GRID_X: usize = 6;
    const GRID_Y: usize = 8;
    let mut cell_lists = [const { Vec::<PatchCandidate>::new() }; GRID_X * GRID_Y];

    let x_lo = HALF + 1;
    let x_hi = w - HALF - 1;
    let y_lo = (top_bar.max(0) as usize).max(HALF + 1);
    let y_hi = h.saturating_sub(bot_bar.max(0) as usize).min(h - HALF - 1);
    let expected_cam_x = (p1.x - t0.x).round() as isize;
    let left = expected_cam_x.min(0).unsigned_abs();
    let right = w - expected_cam_x.max(0) as usize;
    // Keep the original grid phase and one gradient neighbour beyond each patch.
    let step = 3usize;
    let first = x_lo + left.next_multiple_of(step);
    let end = right.saturating_sub(x_lo);
    if first >= end || y_lo >= y_hi {
        return None;
    }

    let expected_cam_y = (p1.y - t0.y).round() as isize;
    // Keep just the Sobel stencil and the rows of one 17x17 patch.
    let pixels = before.bgr.as_chunks::<3>().0;
    let mut rows = vec![0f32; w * 3];
    let mut gradient = vec![[0f32; 3]; w * SIDE];
    let mut next_row = 0;
    for cy in (y_lo..y_hi).step_by(step) {
        if !(y_lo as isize..y_hi as isize).contains(&(cy as isize + expected_cam_y)) {
            continue;
        }
        for j in next_row.max(cy - HALF - 1)..=cy + HALF + 1 {
            // Four equal rows leave the gray ring unchanged and repeat the last stencil.
            if j > cy - HALF + 1
                && pixels[(j - 3) * w..j * w] == pixels[(j - 2) * w..(j + 1) * w]
            {
                let from = (j - 2) % SIDE * w;
                gradient.copy_within(from..from + w, (j - 1) % SIDE * w);
                continue;
            }
            let row = &mut rows[(j % 3) * w..][left..right];
            for (v, p) in row.iter_mut().zip(&pixels[j * w + left..]) {
                *v = gray(p);
            }
            if j <= cy - HALF {
                continue;
            }
            let y = j - 1;
            let a = &rows[((y - 1) % 3) * w..][..w];
            let b = &rows[(y % 3) * w..][..w];
            let c = &rows[((y + 1) % 3) * w..][..w];
            let row = &mut gradient[(y % SIDE) * w..][..w];
            for x in left + 1..right - 1 {
                let sx = -a[x - 1] + a[x + 1] - 2. * b[x - 1] + 2. * b[x + 1] - c[x - 1] + c[x + 1];
                let sy = -a[x - 1] - 2. * a[x] - a[x + 1] + c[x - 1] + 2. * c[x] + c[x + 1];
                row[x] = [sx, sy, b[x]];
            }
        }
        next_row = cy + HALF + 2;
        let gy_cell = (cy - y_lo) * GRID_Y / (y_hi - y_lo);
        for cx in (first..end).step_by(step) {
            let (x, y) = (cx as isize, cy as isize);
            if hud(x, y) || overlaps(x, y, p0.bbox, 12) || overlaps(x, y, footprint, 12) {
                continue;
            }
            // Fast 3x3 center texture precheck before full 17x17 structure tensor.
            let mut center_g2 = 0.0f32;
            for yy in (cy - 1)..=(cy + 1) {
                let row = &gradient[(yy % SIDE) * w + cx - 1..][..3];
                for &[gx, gy, _] in row {
                    center_g2 += gx * gx + gy * gy;
                }
            }
            // With zero horizontal gradient the weaker eigenvalue is zero.
            if center_g2 < 16.0
                || gradient.chunks_exact(w).all(|row| {
                    row[cx - HALF..=cx + HALF].iter().all(|g| g[0] == 0.)
                })
            {
                continue;
            }

            let (mut sxx, mut syy, mut sxy, mut sum_i, mut sum_i2) =
                (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for yy in (cy - HALF)..=(cy + HALF) {
                let row = &gradient[(yy % SIDE) * w + cx - HALF..][..SIDE];
                for &[gx, gy, value] in row {
                    let (gxv, gyv, iv) = (f64::from(gx), f64::from(gy), f64::from(value));
                    sxx += gxv * gxv;
                    syy += gyv * gyv;
                    sxy += gxv * gyv;
                    sum_i += iv;
                    sum_i2 += iv * iv;
                }
            }
            let var_i = sum_i2 / PATCH_N - (sum_i / PATCH_N).powi(2);
            let grad_energy = (sxx + syy) / PATCH_N;
            if grad_energy < MIN_GRAD_ENERGY || var_i < 4.0 {
                continue;
            }
            // A long edge can match almost perfectly at many offsets along
            // its length. Rank corners by their weaker gradient direction.
            let min_eig = 0.5 * ((sxx + syy) - (sxx - syy).hypot(2.0 * sxy)) / PATCH_N;
            if min_eig < 3.0 || min_eig < 0.04 * grad_energy {
                continue;
            }
            let gx_cell = (cx - x_lo) * GRID_X / (x_hi - x_lo);
            cell_lists[gy_cell * GRID_X + gx_cell].push(PatchCandidate {
                cx,
                cy,
                score: min_eig,
            });
        }
    }

    drop(gradient);
    for list in &mut cell_lists {
        list.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
    }

    // Take one candidate per cell per pass. Candidates from the same pass
    // can conflict with each other, so check again in descending score order.
    let available = |c: &PatchCandidate, chosen: &[PatchCandidate]| {
        chosen
            .iter()
            .all(|s| s.cx.abs_diff(c.cx) >= SIDE || s.cy.abs_diff(c.cy) >= SIDE)
    };
    let mut selected = Vec::with_capacity(MAX_PATCHES);
    let mut cells = cell_lists.each_ref().map(|list| list.iter());
    let mut candidates = Vec::with_capacity(cells.len());
    while selected.len() < MAX_PATCHES {
        for cell in &mut cells {
            if let Some(&candidate) = cell.find(|c| available(c, &selected)) {
                candidates.push(candidate);
            }
        }
        if candidates.is_empty() {
            break;
        }
        candidates.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
        for cand in candidates.drain(..) {
            if selected.len() == MAX_PATCHES {
                break;
            }
            if available(&cand, &selected) {
                selected.push(cand);
            }
        }
    }
    drop(cell_lists);

    if selected.len() < 4 {
        return None;
    }

    // Scan the landing image just once. The integral rows cover the full
    // search, its two-pixel refinement and the one-pixel peak neighbours.
    // Always integrate from row zero to preserve floating-point summation.
    const REACH: usize = SEARCH_RAD as usize + 2 + 1 + HALF;
    const WINDOW: usize = 2 * REACH + 2;
    let stride = w + 1;
    let landing = after.bgr.as_chunks::<3>().0;
    let mut sat = vec![[0f64; 2]; stride * WINDOW];
    const LANES: usize = 8;
    // Border positions in a batch may extend past a row. Their scores stay invalid.
    const PAD: usize = 2 * (LANES - 1);
    let mut gray_rows = vec![0f32; w * WINDOW + PAD * 2];
    let mut ready = 0;
    let mut order: Vec<_> = (0..selected.len()).collect();
    order.sort_unstable_by_key(|&i| selected[i].cy);
    let mut matches = Vec::with_capacity(selected.len());
    for i in order {
        let cand = selected[i];
        let mid = (cand.cy as isize + expected_cam_y) as usize;
        let stop = (mid + REACH + 1).min(h);
        for y in ready..stop {
            let last = y % WINDOW * stride;
            let current = (y + 1) % WINDOW * stride;
            let row = &mut gray_rows[PAD + y % WINDOW * w..][..w];
            let (mut sum, mut squares) = (0., 0.);
            for (x, pixel) in row.iter_mut().enumerate() {
                *pixel = gray(&landing[y * w + x]);
                let v = f64::from(*pixel);
                sum += v;
                squares += v * v;
                let [a, b] = sat[last + x + 1];
                sat[current + x + 1] = [a + sum, b + squares];
            }
        }
        ready = stop;

        let mut patch = [[0f64; SIDE]; SIDE];
        let mut sum = 0.;
        let mut squares = 0.;
        for (y, row) in patch.iter_mut().enumerate() {
            let start = (cand.cy - HALF + y) * w + cand.cx - HALF;
            for (v, p) in row.iter_mut().zip(&pixels[start..]) {
                *v = f64::from(gray(p));
                sum += *v;
                squares += *v * *v;
            }
        }
        let mean = sum / PATCH_N;
        let norm = 1. / (squares - sum * mean).sqrt();
        for v in patch.as_flattened_mut() {
            *v -= mean;
        }
        // Process offsets together without changing the order of any dot product.
        let score = |dx: isize, dy: isize| {
            let y = cand.cy as isize + dy;
            if y < HALF as isize || y as usize + HALF >= h {
                return [-1.; LANES];
            }
            let top = y as usize - HALF;
            let a = top % WINDOW * stride;
            let b = (top + SIDE) % WINDOW * stride;
            let start_x = cand.cx as isize + dx;
            let mut denom = [0.; LANES];
            for (k, weight) in denom.iter_mut().enumerate() {
                let x = start_x + (2 * k) as isize;
                if x < HALF as isize
                    || x as usize + HALF >= w
                    || hud(x, y)
                    || overlaps(x, y, p1.bbox, 8)
                {
                    continue;
                }
                let l = x as usize - HALF;
                let r = l + SIDE;
                let area = |j: usize| sat[b + r][j] + sat[a + l][j] - sat[a + r][j] - sat[b + l][j];
                let sum = area(0);
                let variance = area(1) - sum * sum / PATCH_N;
                if variance > 1e-3 {
                    *weight = variance.sqrt();
                }
            }
            if denom == [0.; LANES] {
                return [-1.; LANES];
            }
            // At least one patch fits, so the batch can overhang by at most PAD.
            let first = (start_x - HALF as isize + PAD as isize) as usize;
            let mut dot = [0.; LANES];
            for (j, row) in patch.iter().enumerate() {
                let start = (top + j) % WINDOW * w + first;
                let values = &gray_rows[start..][..SIDE + PAD];
                // Offsets are two pixels apart. Pair the columns in order, then add the odd tail.
                for i in 0..HALF {
                    for k in 0..LANES {
                        dot[k] += row[2 * i] * f64::from(values[2 * (i + k)]);
                        dot[k] += row[2 * i + 1] * f64::from(values[2 * (i + k) + 1]);
                    }
                }
                for k in 0..LANES {
                    dot[k] += row[SIDE - 1] * f64::from(values[SIDE - 1 + 2 * k]);
                }
            }
            std::array::from_fn(|k| {
                if denom[k] > 0. {
                    dot[k] * norm / denom[k]
                } else {
                    -1.
                }
            })
        };
        if let Some((dx, dy, z)) =
            locate_peak(expected_cam_x, expected_cam_y, SEARCH_RAD, 0.75, pool, score)
        {
            matches.push((i, dx, dy, z));
        }
    }

    if matches.len() < 4 {
        return None;
    }

    // Confidence uses the original selection order, even though rows were
    // evaluated top to bottom.
    matches.sort_unstable_by_key(|m| m.0);
    let center = |points: &[(usize, f64, f64, f64)]| {
        let mut dx = [0.; MAX_PATCHES];
        let mut dy = [0.; MAX_PATCHES];
        for (i, &(_, x, y, _)) in points.iter().enumerate() {
            dx[i] = x;
            dy[i] = y;
        }
        (
            median_f64(&mut dx[..points.len()]),
            median_f64(&mut dy[..points.len()]),
        )
    };
    let (med_dx, med_dy) = center(&matches);
    matches.retain(|&(_, x, y, _)| (x - med_dx).hypot(y - med_dy) <= 3.5);
    if matches.len() < 4 {
        return None;
    }
    let (cam_dx, cam_dy) = center(&matches);
    let mut residuals = [0.; MAX_PATCHES];
    for (v, &(_, x, y, _)) in residuals.iter_mut().zip(&matches) {
        *v = (x - cam_dx).hypot(y - cam_dy);
    }
    if 1.4826 * median_f64(&mut residuals[..matches.len()]) > 2.0 {
        return None;
    }
    let mean_zncc = matches.iter().map(|m| m.3).sum::<f64>() / matches.len() as f64;
    let c1 = (t0.x + cam_dx, t0.y + cam_dy);
    let (along_err, cross_err, d_actual) = decompose_error(t0, d_target, p1, c1, u_hat, v_hat)?;
    let confidence = (mean_zncc * (matches.len() as f64 / 10.0).min(1.0)).clamp(0.0, 1.0);
    Some(ClosedLoopResult {
        d_target,
        d_actual,
        along_err,
        cross_err,
        cam_shift: (cam_dx, cam_dy),
        reg_trusted: true,
        method: "bg_ncc",
        confidence,
    })
}

fn find_supporting_component(regions: &Regions, p1: &Piece, h: usize) -> Option<usize> {
    let w = regions.width;
    let foot_x = p1.x.round() as isize;
    let foot_y = if p1.bbox[3] > 0 {
        (p1.bbox[1] + p1.bbox[3]) as isize
    } else {
        p1.y.round() as isize
    };
    let mut counts: Vec<(i32, usize)> = Vec::new();
    for dy in [-4isize, 0, 4, 8, 12, 16, 20, 24] {
        let yy = foot_y + dy;
        if !(0..h as isize).contains(&yy) {
            continue;
        }
        for dx in [-8isize, -4, 0, 4, 8] {
            let xx = foot_x + dx;
            if !(0..w as isize).contains(&xx) {
                continue;
            }
            let lbl = regions.labels[yy as usize * w + xx as usize];
            if lbl > 0 {
                if let Some(entry) = counts.iter_mut().find(|(id, _)| *id == lbl) {
                    entry.1 += 1;
                } else {
                    counts.push((lbl, 1));
                }
            }
        }
    }
    counts
        .into_iter()
        .max_by_key(|&(_, c)| c)
        .map(|(id, _)| id as usize)
}

#[allow(clippy::too_many_arguments)]
fn try_target_track(
    before: &Frame,
    after: &Frame,
    t0: &Block,
    p1: &Piece,
    d1: &Detection,
    d_target: f64,
    u_hat: (f64, f64),
    v_hat: (f64, f64),
    cfg: &Config,
) -> Option<ClosedLoopResult> {
    let bw0 = f64::from(t0.bbox[2]);
    let tw0 = t0.top_width;
    let slope = cfg.f("axis_slope");

    // Path A: Foreground component in d1.block_mask supporting p1's foot.
    if d1.block_mask.len() == after.width * after.height && bw0 > 10.0 {
        let regions = Mask::from_pixels(&d1.block_mask, after.width, after.height).regions();
        if let Some(comp_id) = find_supporting_component(&regions, p1, after.height) {
            if let Some(&stats) = regions.stats.get(comp_id) {
                let bw1 = f64::from(stats[2]);
                if (bw1 - bw0).abs() <= 0.20 * bw0 {
                    if let Some((cx1, cy1, tw1)) = face_center(&regions, comp_id, stats, slope) {
                        let tw_ok = tw0 <= 10.0 || (tw1 - tw0).abs() <= 0.25 * tw0;
                        if tw_ok {
                            let c1 = (cx1, cy1);
                            if let Some((along_err, cross_err, d_actual)) =
                                decompose_error(t0, d_target, p1, c1, u_hat, v_hat)
                            {
                                return Some(ClosedLoopResult {
                                    d_target,
                                    d_actual,
                                    along_err,
                                    cross_err,
                                    cam_shift: (c1.0 - t0.x, c1.1 - t0.y),
                                    reg_trusted: true,
                                    method: "target_track",
                                    confidence: 0.85,
                                });
                            }
                        }
                    }
                }
            }
        }
    }

    // Path B: Local masked ZNCC of t0's unoccluded top-face ring/patch in `after` around `(p1.x, p1.y)`.
    let (w, h) = (before.width, before.height);
    let rx = (0.45 * tw0.max(bw0 * 0.6)).clamp(12.0, 48.0).round() as isize;
    let ry = (rx as f64 * slope).max(8.0).round() as isize;
    let tx0 = t0.x.round() as isize;
    let ty0 = t0.y.round() as isize;
    if tx0 - rx < 0 || tx0 + rx >= w as isize || ty0 - ry < 0 || ty0 + ry >= h as isize {
        return None;
    }

    let pixels = before.bgr.as_chunks::<3>().0;

    let mut tpl_pts: Vec<(isize, isize, f64)> = Vec::new();
    for oy in -ry..=ry {
        let yy = (ty0 + oy) as usize;
        for ox in -rx..=rx {
            let norm_r = ((ox as f64) / (rx as f64)).hypot((oy as f64) / (ry as f64));
            if norm_r > 1.05 {
                continue;
            }
            let xx = (tx0 + ox) as usize;
            tpl_pts.push((ox, oy, f64::from(gray(&pixels[yy * w + xx]))));
        }
    }
    if tpl_pts.len() < 40 {
        return None;
    }

    // Verify template has non-trivial texture/contrast (reject blank solid regions).
    let mean_all = tpl_pts.iter().map(|p| p.2).sum::<f64>() / tpl_pts.len() as f64;
    let var_all = tpl_pts
        .iter()
        .map(|p| (p.2 - mean_all).powi(2))
        .sum::<f64>()
        / tpl_pts.len() as f64;
    if var_all < 6.0 {
        return None;
    }

    let p1_box = [
        p1.bbox[0] as isize - 4,
        p1.bbox[1] as isize - 4,
        (p1.bbox[0] + p1.bbox[2]) as isize + 4,
        (p1.bbox[1] + p1.bbox[3]) as isize + 4,
    ];
    let has_p1_box = p1.bbox[2] > 0 && p1.bbox[3] > 0;

    // Only the rectangle actually searched can contribute to a match.
    let search_rad = (0.6 * bw0).clamp(16.0, 64.0).round() as isize;
    let base_cx = p1.x.round() as isize;
    let base_cy = p1.y.round() as isize;
    let reach = search_rad + 3;
    let x0 = (base_cx - reach - rx).max(0);
    let y0 = (base_cy - reach - ry).max(0);
    let x1 = (base_cx + reach + rx + 1).min(w as isize);
    let y1 = (base_cy + reach + ry + 1).min(h as isize);
    let pitch = (x1 - x0) as usize;
    let landed = after.bgr.as_chunks::<3>().0;
    let mut values = Vec::with_capacity(pitch * (y1 - y0) as usize);
    for y in y0..y1 {
        let start = y as usize * w + x0 as usize;
        values.extend(landed[start..start + pitch].iter().map(gray));
    }
    let value =
        |x: isize, y: isize| f64::from(values[(y - y0) as usize * pitch + (x - x0) as usize]);
    let eval_masked_zncc = |cx_a: isize, cy_a: isize| -> f64 {
        if cx_a - rx < 0 || cx_a + rx >= w as isize || cy_a - ry < 0 || cy_a + ry >= h as isize {
            return -1.0;
        }
        let (mut sum_a, mut sum_b, mut count) = (0.0f64, 0.0f64, 0usize);
        for &(ox, oy, va) in &tpl_pts {
            let xx = cx_a + ox;
            let yy = cy_a + oy;
            if has_p1_box
                && (p1_box[0]..p1_box[2]).contains(&xx)
                && (p1_box[1]..p1_box[3]).contains(&yy)
            {
                continue;
            }
            let vb = value(xx, yy);
            sum_a += va;
            sum_b += vb;
            count += 1;
        }
        if count < 40 {
            return -1.0;
        }
        let inv_n = 1.0 / count as f64;
        let ma = sum_a * inv_n;
        let mb = sum_b * inv_n;
        let (mut cov, mut va2, mut vb2) = (0.0f64, 0.0f64, 0.0f64);
        for &(ox, oy, va) in &tpl_pts {
            let xx = cx_a + ox;
            let yy = cy_a + oy;
            if has_p1_box
                && (p1_box[0]..p1_box[2]).contains(&xx)
                && (p1_box[1]..p1_box[3]).contains(&yy)
            {
                continue;
            }
            let da = va - ma;
            let db = value(xx, yy) - mb;
            cov += da * db;
            va2 += da * da;
            vb2 += db * db;
        }
        if va2 <= 1e-3 || vb2 <= 1e-3 {
            return -1.0;
        }
        cov / (va2 * vb2).sqrt()
    };

    let (x, y, best_fine_z) = locate_peak(base_cx, base_cy, search_rad, 0.72, None, |x, y| {
        [eval_masked_zncc(x, y)]
    })?;
    let c1 = (x, y);
    let cy = (c1.1.round() as isize).clamp(0, h as isize - 1) as usize;
    let bg = d1.row_bg.as_chunks::<3>().0.get(cy)?;
    let mut max_diff = 0u8;
    for &(ox, oy, _) in tpl_pts.iter().step_by(4) {
        let xx = c1.0.round() as isize + ox;
        let yy = c1.1.round() as isize + oy;
        if (0..w as isize).contains(&xx) && (0..h as isize).contains(&yy) {
            let p = landed[yy as usize * w + xx as usize];
            max_diff = max_diff.max(
                p[0].abs_diff(bg[0])
                    .max(p[1].abs_diff(bg[1]))
                    .max(p[2].abs_diff(bg[2])),
            );
        }
    }
    if max_diff < 10 {
        return None;
    }
    let (along_err, cross_err, d_actual) = decompose_error(t0, d_target, p1, c1, u_hat, v_hat)?;
    Some(ClosedLoopResult {
        d_target,
        d_actual,
        along_err,
        cross_err,
        cam_shift: (c1.0 - t0.x, c1.1 - t0.y),
        reg_trusted: true,
        method: "target_track",
        confidence: best_fine_z.clamp(0.0, 1.0),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blank_frame(w: usize, h: usize, bgr: [u8; 3]) -> Frame {
        let mut buf = Vec::with_capacity(w * h * 3);
        for _ in 0..(w * h) {
            buf.extend_from_slice(&bgr);
        }
        Frame {
            width: w,
            height: h,
            bgr: buf,
        }
    }

    fn set_px(f: &mut Frame, x: usize, y: usize, bgr: [u8; 3]) {
        let idx = (y * f.width + x) * 3;
        f.bgr[idx..idx + 3].copy_from_slice(&bgr);
    }

    fn draw_diamond_block(
        f: &mut Frame,
        cx: f64,
        cy: f64,
        half_w: f64,
        slope: f64,
        top_bgr: [u8; 3],
        side_bgr: [u8; 3],
        mask: &mut [u8],
    ) -> Block {
        let half_h = half_w * slope;
        let top_y = (cy - half_h).round() as usize;
        let bot_y = (cy + half_h + 45.0).round() as usize;
        let mut bx = f.width;
        let mut max_x = 0usize;
        let mut area = 0i32;

        for y in top_y..=bot_y.min(f.height - 1) {
            let yf = y as f64;
            let hw_top = if yf <= cy {
                ((yf - (cy - half_h)) / slope).clamp(0.0, half_w)
            } else if yf <= cy + half_h {
                ((cy + half_h - yf) / slope).clamp(0.0, half_w)
            } else {
                0.0
            };
            let xl = (cx - half_w).round().max(0.0) as usize;
            let xr = (cx + half_w).round().min((f.width - 1) as f64) as usize;
            for x in xl..=xr {
                let dx = (x as f64 - cx).abs();
                if yf <= cy + half_h && dx <= hw_top {
                    set_px(f, x, y, top_bgr);
                    mask[y * f.width + x] = 255;
                    bx = bx.min(x);
                    max_x = max_x.max(x);
                    area += 1;
                } else if yf > cy && (yf - (cy + half_h * (1.0 - dx / half_w))) <= 45.0 && dx <= half_w
                {
                    set_px(f, x, y, side_bgr);
                    mask[y * f.width + x] = 255;
                    bx = bx.min(x);
                    max_x = max_x.max(x);
                    area += 1;
                }
            }
        }
        let bw = (max_x - bx + 1) as i32;
        let bh = (bot_y.min(f.height - 1) - top_y + 1) as i32;
        Block {
            x: cx,
            y: cy,
            bbox: [bx as i32, top_y as i32, bw, bh],
            area,
            top_y: top_y as f64,
            top_width: 2.0 * half_w,
            dot: None,
        }
    }

    fn draw_white_dot(f: &mut Frame, cx: f64, cy: f64, rx: f64, ry: f64, bgr: [u8; 3]) {
        let x0 = (cx - rx - 1.0).max(0.0) as usize;
        let x1 = (cx + rx + 1.0).min((f.width - 1) as f64) as usize;
        let y0 = (cy - ry - 1.0).max(0.0) as usize;
        let y1 = (cy + ry + 1.0).min((f.height - 1) as f64) as usize;
        for y in y0..=y1 {
            for x in x0..=x1 {
                let d = ((x as f64 - cx) / rx).hypot((y as f64 - cy) / ry);
                if d <= 1.0 {
                    set_px(f, x, y, bgr);
                }
            }
        }
    }

    #[test]
    fn strategy1_dot_truth_has_no_38px_bias() {
        let cfg = Config::default();
        let (w, h) = (553, 1050);
        let before = blank_frame(w, h, [190, 210, 220]);
        let mut after = blank_frame(w, h, [190, 210, 220]);
        let mut mask1 = vec![0u8; w * h];
        let _b1 = draw_diamond_block(
            &mut after,
            180.0,
            620.0,
            60.0,
            cfg.f("axis_slope"),
            [70, 90, 110],
            [50, 70, 90],
            &mut mask1,
        );
        // White center dot at exact (180, 620)
        draw_white_dot(&mut after, 180.0, 620.0, 6.0, 3.5, [245, 245, 245]);

        let p0 = Piece {
            x: 160.0,
            y: 620.0,
            bbox: [145, 550, 30, 70],
            area: 1500,
            tpl_score: 0.9,
            source: "legacy",
            shape_score: 0.0,
        };
        let t0 = Block {
            x: 340.0,
            y: 516.0,
            bbox: [280, 480, 120, 90],
            area: 7000,
            top_y: 480.0,
            top_width: 120.0,
            dot: None,
        };
        // Pawn overshoots by +10 px along 30° right axis: u_hat = (0.8660254, -0.5)
        let (u_hat, _, _) = axis_components(t0.x - p0.x, t0.y - p0.y, cfg.f("axis_slope"));
        let p1 = Piece {
            x: 180.0 + 10.0 * u_hat.0,
            y: 620.0 + 10.0 * u_hat.1,
            bbox: [170, 540, 28, 70],
            area: 1500,
            tpl_score: 0.9,
            source: "legacy",
            shape_score: 0.0,
        };
        let d1 = Detection {
            piece: Some(p1.clone()),
            piece_mask: vec![0; w * h],
            block_mask: mask1,
            row_bg: vec![200u8; h * 3],
            ..Detection::default()
        };
        let res = measure_closed_loop(&before, &after, &p0, &t0, &p1, &d1, &cfg, None);
        assert!(res.reg_trusted);
        assert_eq!(res.method, "dot_truth");
        assert!((res.along_err - 10.0).abs() < 1.0, "along_err={}", res.along_err);
        assert!(res.cross_err.abs() < 1.0, "cross_err={}", res.cross_err);
        assert!((res.d_actual - (res.d_target + 10.0)).abs() < 1.0);

        let offset = Piece { y: p0.y + 60.0, ..p0 };
        let measured = measure_closed_loop(&before, &after, &offset, &t0, &p1, &d1, &cfg, None);
        let dx = p1.x - measured.cam_shift.0 - offset.x;
        let dy = p1.y - measured.cam_shift.1 - offset.y;
        assert!((measured.d_actual - (dx * u_hat.0 + dy * u_hat.1)).abs() < 1e-9);
        let resized = blank_frame(w - 1, h, [0; 3]);
        assert!(!measure_closed_loop(&resized, &after, &p0, &t0, &p1, &d1, &cfg, None).reg_trusted);
    }

    #[test]
    fn a_distinct_equal_peak_cannot_choose_the_camera_shift() {
        let score = |x: isize, y: isize| std::array::from_fn::<_, 8, _>(|lane| {
            match (x + 2 * lane as isize, y) {
                (24, -14) | (0, 0) => 1.,
                _ => 0.,
            }
        });
        let pool = WorkPool::new(3);
        for threads in [None, Some(&pool)] {
            assert!(locate_peak(0, 0, 56, 0.75, threads, score).is_none());
            // Two overlapping coarse neighborhoods can conceal distinct fine peaks.
            let odd = |x, y| [match (x, y) {
                (0, 0) | (4, 0) => 0.91,
                (-1, 0) | (5, 0) => 0.97,
                _ => 0.,
            }];
            assert!(locate_peak(0, 0, 56, 0.75, threads, odd).is_none());
        }
    }

    #[test]
    fn strategy2_bg_ncc_tracks_large_pan_centered_around_p1_minus_t0() {
        let cfg = Config::default();
        let (w, h) = (553, 1050);
        let mut before = blank_frame(w, h, [180, 200, 210]);
        let mut after = blank_frame(w, h, [180, 200, 210]);

        // Place rich textured background corners across static regions.
        // True camera pan is (-160, +104), so p1 - t0 is around (-154, +100), far larger than 56 px!
        let true_cam = (-160.0f64, 104.0f64);
        let corners = [
            (220usize, 320usize),
            (460, 340),
            (240, 760),
            (470, 740),
            (260, 380),
            (480, 560),
            (210, 660),
            (440, 820),
        ];
        let stamp_corner = |f: &mut Frame, cx: isize, cy: isize| {
            for dy in -6..=6 {
                for dx in -6..=6 {
                    let x = cx + dx;
                    let y = cy + dy;
                    if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h {
                        let val = if (dx >= 0) ^ (dy >= 0) { 60 } else { 230 };
                        set_px(f, x as usize, y as usize, [val, val, val]);
                    }
                }
            }
        };
        for &(cx, cy) in &corners {
            stamp_corner(&mut before, cx as isize, cy as isize);
            stamp_corner(
                &mut after,
                cx as isize + true_cam.0 as isize,
                cy as isize + true_cam.1 as isize,
            );
        }

        let p0 = Piece {
            x: 150.0,
            y: 620.0,
            bbox: [135, 550, 30, 70],
            area: 1500,
            tpl_score: 0.9,
            source: "legacy",
            shape_score: 0.0,
        };
        let t0 = Block {
            x: 340.0,
            y: 510.0,
            bbox: [280, 470, 120, 90],
            area: 7000,
            top_y: 470.0,
            top_width: 120.0,
            dot: None,
        };
        // True moved t0 center is (180, 614). Place p1 with (+7 px along, -3 px cross) error.
        let (u_hat, _, _) = axis_components(t0.x - p0.x, t0.y - p0.y, cfg.f("axis_slope"));
        let v_hat = (-u_hat.1, u_hat.0);
        let c1_true = (t0.x + true_cam.0, t0.y + true_cam.1);
        let p1 = Piece {
            x: c1_true.0 + 7.0 * u_hat.0 - 3.0 * v_hat.0,
            y: c1_true.1 + 7.0 * u_hat.1 - 3.0 * v_hat.1,
            bbox: [170, 540, 28, 70],
            area: 1500,
            tpl_score: 0.9,
            source: "legacy",
            shape_score: 0.0,
        };
        let d1 = Detection {
            piece: Some(p1.clone()),
            piece_mask: vec![0; w * h],
            block_mask: vec![0; w * h],
            row_bg: vec![200u8; h * 3],
            ..Detection::default()
        };
        let res = measure_closed_loop(&before, &after, &p0, &t0, &p1, &d1, &cfg, None);
        assert!(res.reg_trusted, "expected bg_ncc trusted, got {:?}", res);
        assert_eq!(res.method, "bg_ncc");
        let pool = WorkPool::new(3);
        let parallel = measure_closed_loop(&before, &after, &p0, &t0, &p1, &d1, &cfg, Some(&pool));
        assert_eq!(parallel.cam_shift, res.cam_shift);
        assert_eq!(parallel.confidence, res.confidence);
        assert!((res.cam_shift.0 - true_cam.0).abs() < 0.75);
        assert!((res.cam_shift.1 - true_cam.1).abs() < 0.75);
        assert!((res.along_err - 7.0).abs() < 0.75);
        assert!((res.cross_err - (-3.0)).abs() < 0.75);
    }

    #[test]
    fn strategy3_target_track_works_on_uniform_background() {
        let cfg = Config::default();
        let (w, h) = (553, 1050);
        let mut before = blank_frame(w, h, [185, 200, 210]);
        let mut after = blank_frame(w, h, [185, 200, 210]);
        let mut mask0 = vec![0u8; w * h];
        let mut mask1 = vec![0u8; w * h];

        let t0 = draw_diamond_block(
            &mut before,
            340.0,
            510.0,
            60.0,
            cfg.f("axis_slope"),
            [200, 120, 90],
            [150, 90, 65],
            &mut mask0,
        );
        let _b1 = draw_diamond_block(
            &mut after,
            180.0,
            614.0,
            60.0,
            cfg.f("axis_slope"),
            [200, 120, 90],
            [150, 90, 65],
            &mut mask1,
        );
        let p0 = Piece {
            x: 150.0,
            y: 620.0,
            bbox: [135, 550, 30, 70],
            area: 1500,
            tpl_score: 0.9,
            source: "legacy",
            shape_score: 0.0,
        };
        let (u_hat, _, _) = axis_components(t0.x - p0.x, t0.y - p0.y, cfg.f("axis_slope"));
        let p1 = Piece {
            x: 180.0 - 6.0 * u_hat.0,
            y: 614.0 - 6.0 * u_hat.1,
            bbox: [165, 540, 28, 70],
            area: 1500,
            tpl_score: 0.9,
            source: "legacy",
            shape_score: 0.0,
        };
        let d1 = Detection {
            piece: Some(p1.clone()),
            piece_mask: vec![0; w * h],
            block_mask: mask1,
            row_bg: vec![200u8; h * 3],
            ..Detection::default()
        };
        let res = measure_closed_loop(&before, &after, &p0, &t0, &p1, &d1, &cfg, None);
        assert!(res.reg_trusted);
        assert_eq!(res.method, "target_track");
        assert!((res.along_err - (-6.0)).abs() < 2.0, "along_err={}", res.along_err);

        // Two connected platforms can pass the outline check even when the
        // inferred landing is on the other platform, far outside the top.
        let joined = Block { top_width: 208., bbox: [0, 430, 457, 298], ..t0 };
        let other = (p1.x + 130., p1.y - 75.);
        let v_hat = (-u_hat.1, u_hat.0);
        assert!(decompose_error(&joined, 220., &p1, other, u_hat, v_hat).is_none());
    }

    #[test]
    fn untrusted_registration_is_rejected_and_never_admitted_to_calibrator() {
        let cfg = Config::default();
        let (w, h) = (320, 480);
        let before = blank_frame(w, h, [180, 180, 180]);
        let after = blank_frame(w, h, [180, 180, 180]);
        let p0 = Piece {
            x: 100.0,
            y: 300.0,
            bbox: [85, 240, 30, 60],
            area: 1200,
            tpl_score: 0.9,
            source: "legacy",
            shape_score: 0.0,
        };
        let t0 = Block {
            x: 220.0,
            y: 230.0,
            bbox: [180, 200, 80, 70],
            area: 4000,
            top_y: 200.0,
            top_width: 80.0,
            dot: None,
        };
        let p1 = Piece {
            x: 105.0,
            y: 298.0,
            bbox: [90, 238, 30, 60],
            area: 1200,
            tpl_score: 0.9,
            source: "legacy",
            shape_score: 0.0,
        };
        let d1 = Detection {
            piece: Some(p1.clone()),
            piece_mask: vec![0; w * h],
            block_mask: vec![0; w * h],
            row_bg: vec![180u8; h * 3],
            ..Detection::default()
        };
        let res = measure_closed_loop(&before, &after, &p0, &t0, &p1, &d1, &cfg, None);
        assert!(!res.reg_trusted);
        assert_eq!(res.method, "untrusted");

        let mut cal = OnlineCalibrator::new(2.61, 18.0, 0.5774);
        assert!(cal.admit_closed_loop(JumpDir::Right, res.sample(400.0, 0.)).is_none());
        assert!(cal.samples(JumpDir::Right).is_empty());
    }

    #[test]
    fn lateral_off_center_takeoff_compensation_is_bounded() {
        let slope = 0.5774;
        // Centered jump: |cross_vec| <= 1.5 -> d_eff == along
        let (d_eff, along, cross_vec) =
            effective_jump_distance((100.0, 500.0), (100.0 + 173.205, 400.0), slope);
        assert!(cross_vec.abs() < 1.5);
        assert!((d_eff - along).abs() < 1e-9);

        // Off-center jump: |cross_vec| = 20 -> d_eff = along.hypot(0.65 * 20).min(along + 8.0)
        let (u_hat, _, _) = axis_components(1.0, -slope, slope);
        let v_hat = (-u_hat.1, u_hat.0);
        let t0 = (100.0 + 200.0 * u_hat.0 + 20.0 * v_hat.0, 500.0 + 200.0 * u_hat.1 + 20.0 * v_hat.1);
        let (d_eff2, along2, cross2) = effective_jump_distance((100.0, 500.0), t0, slope);
        assert!((along2 - 200.0).abs() < 1e-6);
        assert!((cross2 - 20.0).abs() < 1e-6);
        let expected = 200.0f64.hypot(0.65 * 20.0).min(200.0 + 8.0);
        assert!((d_eff2 - expected).abs() < 1e-6);

        // Large lateral offset caps at along + 8.0
        let t0_far = (
            100.0 + 100.0 * u_hat.0 + 80.0 * v_hat.0,
            500.0 + 100.0 * u_hat.1 + 80.0 * v_hat.1,
        );
        let (d_eff3, along3, _) = effective_jump_distance((100.0, 500.0), t0_far, slope);
        assert!((d_eff3 - (along3 + 8.0)).abs() < 1e-6);
    }

    #[test]
    fn local_timing_needs_agreement_in_both_periods() {
        let mut cal = OnlineCalibrator::new(2.5, 0., 0.5774);
        let sample = |ms| CalibSample {
            start_cross: 0.,
            d_actual: 160.,
            actual_hold_ms: ms,
            cross_err: 0.,
            reg_trusted: true,
        };
        // A single landing cannot justify a turn correction. The second jump
        // must still be labelled from the history available at takeoff.
        let mut turns = OnlineCalibrator::new(2.5, 0., 0.5);
        let offset = CalibSample { start_cross: 8., ..sample(400.) };
        turns.admit_closed_loop(JumpDir::Left, offset);
        assert_eq!(turns.admit_closed_loop(JumpDir::Right, offset), Some((400., false)));
        assert_eq!(turns.predict_jump(JumpDir::Left, 160., 8.), 405.);
        assert_eq!(turns.predict_jump(JumpDir::Right, 160., 8.), 395.);
        turns.local_timing = false;
        assert_eq!(turns.predict_jump(JumpDir::Left, 160., 8.), 400.);
        turns.local_timing = true;
        // The target adjustment must not be learned again from a measured 160 px jump.
        let drift = CalibSample { cross_err: 12., ..offset };
        assert_eq!(turns.admit_closed_loop(JumpDir::Right, drift), Some((400., false)));
        assert_eq!(turns.predict_jump(JumpDir::Left, 160., 8.), 400.);

        // A lone large miss has limited reach. Later conflicting evidence cancels it.
        cal.admit_closed_loop(JumpDir::Left, sample(420.));
        assert_eq!(cal.predict(JumpDir::Left, 180.), 454.);
        assert_eq!(cal.predict(JumpDir::Left, 200.), 500.);
        for ms in [420., 380., 380.] {
            cal.admit_closed_loop(JumpDir::Left, sample(ms));
        }
        assert_eq!(cal.predict(JumpDir::Left, 160.), 400.);
        for ms in [420., 420., 420., 420.] {
            cal.admit_closed_loop(JumpDir::Right, sample(ms));
        }
        let adjusted = cal.predict(JumpDir::Right, 160.);
        assert!(400. < adjusted && adjusted < 416.);
        assert_eq!(cal.predict(JumpDir::Right, 200.), 500.);
        // Unequal evidence: 12 ms in the older part and 16/3 ms in the recent part.
        cal.admit_closed_loop(JumpDir::Right, sample(400.));
        assert_eq!(cal.predict(JumpDir::Right, 160.), 408.);
        cal.local_timing = false;
        assert_eq!(cal.predict(JumpDir::Right, 160.), 400.);

        // The fit adds 16 ms. Older observations would cancel most of it,
        // but the recent observation supports giving back just 4 ms.
        let fit = DirParams {
            k: 2.4,
            b: 16.,
            d_min: 100.,
            d_max: 220.,
            promoted: true,
        };
        let history = [sample(380.), sample(380.), sample(395.)];
        assert!((predict_charge_ms(&fit, 160., 2.4, 0., &history) - 396.).abs() < 1e-8);
        // Four 30 px intervals. Halfway to the next knot only 2 ms remain.
        assert!((predict_charge_ms(&fit, 145., 2.4, 0., &history) - 362.).abs() < 1e-8);

        // A perfect fitted line can still make the out-of-range jumps
        // worse than the existing local prediction. Validate actual timings.
        let mut prior = OnlineCalibrator::new(2., 0., 0.5774);
        for d in [100., 172., 100., 172., 100., 172., 100., 172., 208., 136., 208., 172., 208.] {
            prior.admit_closed_loop(JumpDir::Right, CalibSample { d_actual: d, ..sample(2. * d + 24.) });
        }
        assert!(!prior.params(JumpDir::Right).promoted);
        prior.local_timing = false;
        assert!(prior.try_promote(JumpDir::Right));
        let invalid = CalibSample { d_actual: f64::NAN, ..sample(400.) };
        assert!(prior.admit_closed_loop(JumpDir::Right, invalid).is_none());

        // Reject a lost local correction at either endpoint, and the reverse:
        // better endpoints hiding a larger miss at 180 px.
        for (bias, holdout) in [
            (52., [(120., 52.), (180., 52.), (180., 52.), (180., 52.)]),
            (52., [(240., 52.), (180., 52.), (180., 52.), (180., 52.)]),
            (42., [(180., 30.), (120., 18.), (240., 18.), (120., 18.)]),
        ] {
            let mut boundary = OnlineCalibrator::new(2.61, 18., 0.5774);
            let train = [120., 240.].into_iter().cycle().take(8).map(|d| (d, bias));
            for (d, b) in train.chain(holdout) {
                boundary.admit_closed_loop(JumpDir::Right, CalibSample { d_actual: d, ..sample(2.61 * d + b) });
            }
            assert!(!boundary.params(JumpDir::Right).promoted);
        }

        let mut sparse = OnlineCalibrator::new(2.5, 0., 0.5774);
        for d in [100., 340.] {
            sparse.admit_closed_loop(JumpDir::Left, CalibSample { d_actual: d, ..sample(2.5 * d + 16.) });
        }
        for d in [90., 100., 340., 350.] {
            assert_eq!(sparse.predict(JumpDir::Left, d), 2.5 * d);
        }

        // The first of the 256 observations supports this press, then expires.
        let mut full = OnlineCalibrator::new(2.61, 18., 0.5774);
        full.admit_closed_loop(JumpDir::Right, sample(446.04));
        for _ in 2..MAX_CALIB_SAMPLES {
            full.admit_closed_loop(JumpDir::Right, CalibSample { d_actual: 200., ..sample(540.) });
        }
        full.admit_closed_loop(JumpDir::Right, sample(446.04));
        let cl = ClosedLoopResult {
            d_target: 160., d_actual: 160., along_err: 0., cross_err: 0.,
            cam_shift: (0., 0.), reg_trusted: true, method: "bg_ncc", confidence: 1.,
        };
        let press = full.predict(JumpDir::Right, cl.d_actual);
        assert!((press - 440.82).abs() < 1e-8);
        assert_eq!(full.admit_closed_loop(JumpDir::Right, cl.sample(press, 0.)), Some((press, false)));
    }

    #[test]
    fn directional_split_keeps_left_and_right_independent() {
        assert_eq!(JumpDir::from_points(200.0, 120.0), JumpDir::Left);
        assert_eq!(JumpDir::from_points(200.0, 320.0), JumpDir::Right);

        let mut cal = OnlineCalibrator::new(2.61, 0.0, 0.5774);
        // Train Right to k=2.85, b=20.0; keep Left unpromoted.
        for i in 0..15 {
            let d = 140.0 + (i % 8) as f64 * 14.0;
            assert!(cal.admit_closed_loop(
                JumpDir::Right,
                CalibSample {
                    start_cross: 0.,
                    d_actual: d,
                    actual_hold_ms: 2.85 * d + 20.0,
                    cross_err: 1.0,
                    reg_trusted: true,
                },
            ).is_some());
        }
        assert!(cal.params(JumpDir::Right).promoted);
        assert!(!cal.params(JumpDir::Left).promoted);
        assert!((cal.predict(JumpDir::Right, 200.0) - (2.85 * 200.0 + 20.0)).abs() < 1e-6);
        assert!((cal.predict(JumpDir::Left, 200.0) - (2.61 * 200.0)).abs() < 1e-6);
    }

    #[test]
    fn fit_robust_line_rejects_3x_mad_outliers_with_huber_irls() {
        let mut samples = Vec::new();
        for i in 0..14 {
            let d = 120.0 + i as f64 * 15.0;
            let t = 2.75 * d + 12.0;
            samples.push(CalibSample {
                start_cross: 0.,
                d_actual: d,
                actual_hold_ms: t,
                cross_err: 0.5,
                reg_trusted: true,
            });
        }
        // Inject 2 massive outliers (+250 ms and -180 ms).
        samples[3].actual_hold_ms += 250.0;
        samples[9].actual_hold_ms -= 180.0;

        let DirParams { k, b, .. } = fit_robust_line(&samples).expect("fit should succeed");
        assert!((k - 2.75).abs() < 0.01, "k={k}");
        assert!((b - 12.0).abs() < 1.0, "b={b}");
    }

    #[test]
    fn chronological_holdout_promotion_gate_passes_and_rejects_and_checks_coverage() {
        let mut cal = OnlineCalibrator::new(2.61, 0.0, 0.5774);

        // A better extrapolated line gives no benefit when every holdout uses the baseline.
        for i in 0..15 {
            let d = 150.0 + i as f64 * 12.0;
            let jitter = if i % 2 == 0 { 0.4 } else { -0.4 };
            cal.admit_closed_loop(
                JumpDir::Left,
                CalibSample {
                    start_cross: 0.,
                    d_actual: d,
                    actual_hold_ms: 2.80 * d + 24.0 + jitter,
                    cross_err: 0.0,
                    reg_trusted: true,
                },
            );
        }
        assert!(!cal.params(JumpDir::Left).promoted);

        // Case 2: Clear systematic bias (+24 ms, k=2.80) -> PASS promotion.
        let mut cal2 = OnlineCalibrator::new(2.61, 0.0, 0.5774);
        for i in 0..15 {
            let d = 150.0 + (i % 8) as f64 * 12.0;
            cal2.admit_closed_loop(
                JumpDir::Right,
                CalibSample {
                    start_cross: 0.,
                    d_actual: d,
                    actual_hold_ms: 2.80 * d + 24.0,
                    cross_err: 2.0,
                    reg_trusted: true,
                },
            );
        }
        let p = cal2.params(JumpDir::Right);
        assert!(p.promoted);
        assert!((p.k - 2.80).abs() < 1e-4);
        assert!((p.b - 24.0).abs() < 1e-2);

        // Case 3: Out-of-coverage fallback returns baseline (base_k * d + base_b).
        // Training distances repeat within [150, 234].
        let inside = cal2.predict(JumpDir::Right, 200.0);
        assert!((inside - (2.80 * 200.0 + 24.0)).abs() < 1e-2);
        let below = cal2.predict(JumpDir::Right, 90.0);
        assert!((below - 2.61 * 90.0).abs() < 1e-6);
        let above = cal2.predict(JumpDir::Right, 340.0);
        assert!((above - 2.61 * 340.0).abs() < 1e-6);

        // Check both signs of a nonzero offset, including the exact endpoints.
        for b in [-24., 24.] {
            let predict = |d| predict_charge_ms(&DirParams { k: 2.61, b, ..*p }, d, 2.61, 0., &[]);
            for d in [p.d_min, p.d_max] {
                assert_eq!(predict(d), 2.61 * d);
                let span = predict(d + 0.01) - predict(d - 0.01);
                assert!(span > 0. && span < 0.1);
            }
        }

        // Case 4: Slope outside +-20% of base_k is rejected.
        let mut cal3 = OnlineCalibrator::new(2.61, 0.0, 0.5774);
        for i in 0..15 {
            let d = 150.0 + (i % 8) as f64 * 12.0;
            cal3.admit_closed_loop(
                JumpDir::Right,
                CalibSample {
                    start_cross: 0.,
                    d_actual: d,
                    actual_hold_ms: 3.50 * d, // > 1.20 * 2.61
                    cross_err: 0.0,
                    reg_trusted: true,
                },
            );
        }
        assert!(!cal3.params(JumpDir::Right).promoted);
    }
}
