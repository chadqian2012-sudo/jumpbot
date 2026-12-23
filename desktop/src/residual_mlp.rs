//! Pure-Rust 2-layer `tanh` residual MLP (R6 / F1).
//!
//! Zero third-party dependencies, `f64` arithmetic, stack-allocated forward buffers,
//! deterministic SplitMix64 Xavier initialization, online/incremental Adam + Huber
//! backpropagation, type-safe clean-truth source enforcement, and leak-free
//! chronological 2/3-train / 1/3-holdout promotion gate with feature-coverage fallback.

use crate::closed_loop::{ClosedLoopResult, JumpDir, OnlineCalibrator};

pub(crate) const IN_DIM: usize = 12;
pub(crate) const H1: usize = 28;
pub(crate) const H2: usize = 18;
pub(crate) const OUT_DIM: usize = 1;
pub(crate) const PARAM_COUNT: usize =
    IN_DIM * H1 + H1 + H1 * H2 + H2 + H2 * OUT_DIM + OUT_DIM;

pub(crate) const DEFAULT_SEED: u64 = 0x4A55_4D50_424F_5432;
pub(crate) const MAX_RESIDUAL_MS: f64 = 18.0;
pub(crate) const MAX_PHYSICS_FRAC: f64 = 0.05;
pub(crate) const MAX_TARGET_RESIDUAL_MS: f64 = 25.0;
pub(crate) const HUBER_DELTA_MS: f64 = 4.0;

pub(crate) const ADAM_LR: f64 = 1e-3;
pub(crate) const ADAM_BETA1: f64 = 0.9;
pub(crate) const ADAM_BETA2: f64 = 0.999;
pub(crate) const ADAM_EPS: f64 = 1e-8;
pub(crate) const L2_REG: f64 = 1e-4;

pub(crate) const MIN_PROMOTE_SAMPLES: usize = 15;
pub(crate) const PROMOTE_EPOCHS: usize = 4;
pub(crate) const PROMOTE_REL_RATIO: f64 = 0.90;
pub(crate) const PROMOTE_MIN_ABS_MS: f64 = 1.0;
pub(crate) const MAX_HISTORY: usize = 256;

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_signed_unit(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        let u = (bits as f64) * (1.0 / ((1u64 << 53) as f64));
        2.0 * u - 1.0
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ResidualFeatureInput {
    pub d_eff: f64,
    pub dir_right: bool,
    pub top_width: f64,
    pub bbox_w: f64,
    pub bbox_h: f64,
    pub scale_x: f64,
    pub scale_y: f64,
    pub cross_vec: f64,
    pub white_bg_dist: f64,
    pub is_ellipse: bool,
    pub shadow_stripped: bool,
}

#[inline]
fn clamp_finite(v: f64, lo: f64, hi: f64) -> f64 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        0.0
    }
}

pub(crate) fn build_features(input: &ResidualFeatureInput) -> [f64; IN_DIM] {
    let sx = if input.scale_x.is_finite() && input.scale_x > 1e-6 {
        input.scale_x
    } else {
        1.0
    };
    let sy = if input.scale_y.is_finite() && input.scale_y > 1e-6 {
        input.scale_y
    } else {
        1.0
    };
    let top_width_norm = input.top_width / sx;
    let bbox_w_norm = input.bbox_w / sx;
    let bbox_h_norm = input.bbox_h / sy;
    let bw_safe = if input.bbox_w.is_finite() {
        input.bbox_w.max(1.0)
    } else {
        1.0
    };

    [
        clamp_finite((input.d_eff - 260.0) / 140.0, -4.0, 4.0),
        if input.dir_right { 1.0 } else { -1.0 },
        clamp_finite((top_width_norm - 120.0) / 80.0, -4.0, 4.0),
        clamp_finite((bbox_w_norm - 160.0) / 100.0, -4.0, 4.0),
        clamp_finite((bbox_h_norm - 150.0) / 100.0, -4.0, 4.0),
        clamp_finite((input.top_width / bw_safe - 0.65) / 0.35, -4.0, 4.0),
        clamp_finite((input.bbox_h / bw_safe - 0.90) / 0.50, -4.0, 4.0),
        clamp_finite(input.cross_vec / 20.0, -4.0, 4.0),
        clamp_finite(input.white_bg_dist / 64.0, 0.0, 4.0),
        if input.is_ellipse { 1.0 } else { 0.0 },
        if input.shadow_stripped { 1.0 } else { 0.0 },
        1.0,
    ]
}

#[inline]
pub(crate) fn target_residual_ms(actual_hold_ms: f64, physics_hold_ms: f64) -> f64 {
    if actual_hold_ms.is_finite() && physics_hold_ms.is_finite() {
        (actual_hold_ms - physics_hold_ms).clamp(-MAX_TARGET_RESIDUAL_MS, MAX_TARGET_RESIDUAL_MS)
    } else {
        0.0
    }
}

/// Type-safe clean truth source: NO variant exists for legacy noisy `error_px`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CleanTruthSource {
    ClosedLoopE1,
    WhiteDotTruth,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct CleanResidualSample {
    pub features: [f64; IN_DIM],
    pub target_residual_ms: f64,
    physics_hold_ms: f64,
    pub source: CleanTruthSource,
}

impl CleanResidualSample {
    pub(crate) fn from_truth(
        features: [f64; IN_DIM],
        actual_hold_ms: f64,
        physics_hold_ms: f64,
        source: CleanTruthSource,
    ) -> Option<Self> {
        if !actual_hold_ms.is_finite()
            || !physics_hold_ms.is_finite()
            || actual_hold_ms <= 0.0
            || physics_hold_ms <= 0.0
            || features.iter().any(|v| !v.is_finite())
        {
            return None;
        }
        Some(Self {
            features,
            target_residual_ms: target_residual_ms(actual_hold_ms, physics_hold_ms),
            physics_hold_ms,
            source,
        })
    }
}

#[derive(Clone)]
struct LayerParams<const IN: usize, const OUT: usize> {
    w: [[f64; IN]; OUT],
    b: [f64; OUT],
    mw: [[f64; IN]; OUT],
    vw: [[f64; IN]; OUT],
    mb: [f64; OUT],
    vb: [f64; OUT],
}

impl<const IN: usize, const OUT: usize> LayerParams<IN, OUT> {
    fn xavier(rng: &mut SplitMix64) -> Self {
        let limit = (6.0 / (IN + OUT) as f64).sqrt();
        let mut w = [[0.0_f64; IN]; OUT];
        for row in &mut w {
            for cell in row.iter_mut() {
                *cell = rng.next_signed_unit() * limit;
            }
        }
        Self {
            w,
            b: [0.0_f64; OUT],
            mw: [[0.0_f64; IN]; OUT],
            vw: [[0.0_f64; IN]; OUT],
            mb: [0.0_f64; OUT],
            vb: [0.0_f64; OUT],
        }
    }

    #[inline]
    fn adam_update(
        param: &mut f64,
        m: &mut f64,
        v: &mut f64,
        grad: f64,
        inv_bc1: f64,
        inv_bc2: f64,
    ) {
        *m = ADAM_BETA1 * *m + (1.0 - ADAM_BETA1) * grad;
        *v = ADAM_BETA2 * *v + (1.0 - ADAM_BETA2) * grad * grad;
        let m_hat = *m * inv_bc1;
        let v_hat = *v * inv_bc2;
        *param -= ADAM_LR * m_hat / (v_hat.sqrt() + ADAM_EPS);
    }

    fn apply_adam(&mut self, gw: &[[f64; IN]; OUT], gb: &[f64; OUT], inv_bc1: f64, inv_bc2: f64) {
        for j in 0..OUT {
            Self::adam_update(
                &mut self.b[j],
                &mut self.mb[j],
                &mut self.vb[j],
                gb[j],
                inv_bc1,
                inv_bc2,
            );
            for i in 0..IN {
                Self::adam_update(
                    &mut self.w[j][i],
                    &mut self.mw[j][i],
                    &mut self.vw[j][i],
                    gw[j][i],
                    inv_bc1,
                    inv_bc2,
                );
            }
        }
    }
}

#[derive(Clone)]
pub(crate) struct TinyResidualMlp {
    l1: LayerParams<IN_DIM, H1>,
    l2: LayerParams<H1, H2>,
    l3: LayerParams<H2, OUT_DIM>,
    beta1_pow: f64,
    beta2_pow: f64,
    steps: u64,
}

struct Gradients {
    gw1: [[f64; IN_DIM]; H1],
    gb1: [f64; H1],
    gw2: [[f64; H1]; H2],
    gb2: [f64; H2],
    gw3: [[f64; H2]; OUT_DIM],
    gb3: [f64; OUT_DIM],
}

impl Default for TinyResidualMlp {
    fn default() -> Self {
        Self::new(DEFAULT_SEED)
    }
}

impl TinyResidualMlp {
    pub(crate) fn new(seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed);
        let l1 = LayerParams::xavier(&mut rng);
        let l2 = LayerParams::xavier(&mut rng);
        let l3 = LayerParams::xavier(&mut rng);
        Self {
            l1,
            l2,
            l3,
            beta1_pow: 1.0,
            beta2_pow: 1.0,
            steps: 0,
        }
    }

    pub(crate) const fn param_count() -> usize {
        PARAM_COUNT
    }

    /// Stack-allocated forward pass returning raw linear output before clamping.
    #[inline]
    pub(crate) fn forward_raw(&self, x: &[f64; IN_DIM]) -> f64 {
        let mut h1 = [0.0_f64; H1];
        for j in 0..H1 {
            let mut sum = self.l1.b[j];
            let row = &self.l1.w[j];
            for i in 0..IN_DIM {
                sum += row[i] * x[i];
            }
            h1[j] = sum.tanh();
        }

        let mut h2 = [0.0_f64; H2];
        for k in 0..H2 {
            let mut sum = self.l2.b[k];
            let row = &self.l2.w[k];
            for j in 0..H1 {
                sum += row[j] * h1[j];
            }
            h2[k] = sum.tanh();
        }

        let mut out = self.l3.b[0];
        let w3 = &self.l3.w[0];
        for k in 0..H2 {
            out += w3[k] * h2[k];
        }
        out
    }

    /// Zero-allocation inference clamped to `[-18.0, 18.0]` ms.
    #[inline]
    pub(crate) fn forward(&self, x: &[f64; IN_DIM]) -> f64 {
        let out = self.forward_raw(x);
        if out.is_finite() {
            out.clamp(-MAX_RESIDUAL_MS, MAX_RESIDUAL_MS)
        } else {
            0.0
        }
    }

    /// Zero-allocation inference clamped to both `[-18.0, 18.0]` ms and `±5%` of `physics_hold_ms`.
    #[inline]
    pub(crate) fn predict_clamped(&self, x: &[f64; IN_DIM], physics_hold_ms: f64) -> f64 {
        if !physics_hold_ms.is_finite() || physics_hold_ms <= 0.0 {
            return 0.0;
        }
        let max_abs = (MAX_PHYSICS_FRAC * physics_hold_ms).min(MAX_RESIDUAL_MS);
        self.forward(x).clamp(-max_abs, max_abs)
    }

    #[inline]
    fn huber_loss(err: f64) -> (f64, f64) {
        let abs_e = err.abs();
        if abs_e <= HUBER_DELTA_MS {
            (0.5 * err * err, err)
        } else {
            (
                HUBER_DELTA_MS * (abs_e - 0.5 * HUBER_DELTA_MS),
                HUBER_DELTA_MS * err.signum(),
            )
        }
    }

    fn loss_with_l2(&self, x: &[f64; IN_DIM], target_ms: f64) -> f64 {
        let pred = self.forward_raw(x);
        let (huber, _) = Self::huber_loss(pred - target_ms);
        let mut w_sq = 0.0;
        for row in &self.l1.w {
            for &w in row {
                w_sq += w * w;
            }
        }
        for row in &self.l2.w {
            for &w in row {
                w_sq += w * w;
            }
        }
        for &w in &self.l3.w[0] {
            w_sq += w * w;
        }
        huber + 0.5 * L2_REG * w_sq
    }

    fn compute_gradients(&self, x: &[f64; IN_DIM], target_ms: f64) -> (f64, Gradients) {
        let mut h1 = [0.0_f64; H1];
        for j in 0..H1 {
            let mut sum = self.l1.b[j];
            for i in 0..IN_DIM {
                sum += self.l1.w[j][i] * x[i];
            }
            h1[j] = sum.tanh();
        }

        let mut h2 = [0.0_f64; H2];
        for k in 0..H2 {
            let mut sum = self.l2.b[k];
            for j in 0..H1 {
                sum += self.l2.w[k][j] * h1[j];
            }
            h2[k] = sum.tanh();
        }

        let mut out = self.l3.b[0];
        for k in 0..H2 {
            out += self.l3.w[0][k] * h2[k];
        }

        let (huber, d_out) = Self::huber_loss(out - target_ms);

        let mut gw3 = [[0.0_f64; H2]; OUT_DIM];
        let gb3 = [d_out; OUT_DIM];
        let mut d_h2 = [0.0_f64; H2];
        for k in 0..H2 {
            let w = self.l3.w[0][k];
            gw3[0][k] = d_out * h2[k] + L2_REG * w;
            d_h2[k] = d_out * w;
        }

        let mut gw2 = [[0.0_f64; H1]; H2];
        let mut gb2 = [0.0_f64; H2];
        let mut d_h1 = [0.0_f64; H1];
        for k in 0..H2 {
            let d_z2 = d_h2[k] * (1.0 - h2[k] * h2[k]);
            gb2[k] = d_z2;
            for j in 0..H1 {
                let w = self.l2.w[k][j];
                gw2[k][j] = d_z2 * h1[j] + L2_REG * w;
                d_h1[j] += d_z2 * w;
            }
        }

        let mut gw1 = [[0.0_f64; IN_DIM]; H1];
        let mut gb1 = [0.0_f64; H1];
        for j in 0..H1 {
            let d_z1 = d_h1[j] * (1.0 - h1[j] * h1[j]);
            gb1[j] = d_z1;
            for i in 0..IN_DIM {
                gw1[j][i] = d_z1 * x[i] + L2_REG * self.l1.w[j][i];
            }
        }

        (
            huber,
            Gradients {
                gw1,
                gb1,
                gw2,
                gb2,
                gw3,
                gb3,
            },
        )
    }

    /// Perform one online Adam + Huber + L2 backpropagation step.
    pub(crate) fn train_step(&mut self, x: &[f64; IN_DIM], target_ms: f64) -> f64 {
        if !target_ms.is_finite() || x.iter().any(|v| !v.is_finite()) {
            return 0.0;
        }
        let target_clamped = target_ms.clamp(-MAX_TARGET_RESIDUAL_MS, MAX_TARGET_RESIDUAL_MS);
        let (loss, grads) = self.compute_gradients(x, target_clamped);
        self.steps += 1;
        self.beta1_pow *= ADAM_BETA1;
        self.beta2_pow *= ADAM_BETA2;
        let inv_bc1 = 1.0 / (1.0 - self.beta1_pow);
        let inv_bc2 = 1.0 / (1.0 - self.beta2_pow);

        self.l1.apply_adam(&grads.gw1, &grads.gb1, inv_bc1, inv_bc2);
        self.l2.apply_adam(&grads.gw2, &grads.gb2, inv_bc1, inv_bc2);
        self.l3.apply_adam(&grads.gw3, &grads.gb3, inv_bc1, inv_bc2);
        loss
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct PromotionOutcome {
    pub evaluated: bool,
    pub promoted: bool,
    pub sample_count: usize,
    pub train_count: usize,
    pub holdout_count: usize,
    pub rmse_active: f64,
    pub rmse_shadow: f64,
}

#[derive(Clone)]
pub(crate) struct ResidualAgent {
    active: Option<TinyResidualMlp>,
    shadow: TinyResidualMlp,
    history: Vec<CleanResidualSample>,
    feat_min: [f64; IN_DIM],
    feat_max: [f64; IN_DIM],
    seed: u64,
}

impl Default for ResidualAgent {
    fn default() -> Self {
        Self::new(DEFAULT_SEED)
    }
}

impl ResidualAgent {
    pub(crate) fn new(seed: u64) -> Self {
        Self {
            active: None,
            shadow: TinyResidualMlp::new(seed),
            history: Vec::new(),
            feat_min: [0.0; IN_DIM],
            feat_max: [0.0; IN_DIM],
            seed,
        }
    }

    pub(crate) fn is_promoted(&self) -> bool {
        self.active.is_some()
    }

    pub(crate) fn history_len(&self) -> usize {
        self.history.len()
    }

    pub(crate) fn coverage_bounds(&self) -> Option<([f64; IN_DIM], [f64; IN_DIM])> {
        self.is_promoted().then_some((self.feat_min, self.feat_max))
    }

    pub(crate) fn source_counts(&self) -> (usize, usize) {
        let mut e1 = 0usize;
        let mut dot = 0usize;
        for s in &self.history {
            match s.source {
                CleanTruthSource::ClosedLoopE1 => e1 += 1,
                CleanTruthSource::WhiteDotTruth => dot += 1,
            }
        }
        (e1, dot)
    }

    fn compute_coverage(samples: &[CleanResidualSample]) -> ([f64; IN_DIM], [f64; IN_DIM]) {
        let mut fmin = [f64::INFINITY; IN_DIM];
        let mut fmax = [f64::NEG_INFINITY; IN_DIM];
        for s in samples {
            for i in 0..IN_DIM {
                fmin[i] = fmin[i].min(s.features[i]);
                fmax[i] = fmax[i].max(s.features[i]);
            }
        }
        (fmin, fmax)
    }

    #[inline]
    fn in_coverage(features: &[f64; IN_DIM], fmin: &[f64; IN_DIM], fmax: &[f64; IN_DIM]) -> bool {
        for i in 0..IN_DIM {
            let v = features[i];
            if !v.is_finite() || v < fmin[i] - 1e-12 || v > fmax[i] + 1e-12 {
                return false;
            }
        }
        true
    }

    /// Record a clean truth sample (type-enforced `CleanResidualSample`).
    pub(crate) fn push_sample(&mut self, sample: CleanResidualSample) -> bool {
        if !sample.target_residual_ms.is_finite()
            || sample.features.iter().any(|v| !v.is_finite())
        {
            return false;
        }
        let mut sanitized = sample;
        sanitized.target_residual_ms = sanitized
            .target_residual_ms
            .clamp(-MAX_TARGET_RESIDUAL_MS, MAX_TARGET_RESIDUAL_MS);
        if self.history.len() >= MAX_HISTORY {
            self.history.remove(0);
        }
        self.history.push(sanitized);
        true
    }

    /// Leak-free chronological 2/3-train / 1/3-holdout promotion gate (E4).
    ///
    /// Trains from the same seed for 4 epochs on each distinct training prefix.
    /// Every new observation still contributes to the holdout RMSE on
    /// `&history[split..]`. Promotes `shadow -> active` only when `n >= 15`,
    /// `rmse_shadow <= 0.90 * rmse_active`, and `rmse_active - rmse_shadow >= 1.0`.
    pub(crate) fn evaluate_promotion(&mut self) -> PromotionOutcome {
        let n = self.history.len();
        if n < MIN_PROMOTE_SAMPLES {
            return PromotionOutcome {
                evaluated: false,
                promoted: false,
                sample_count: n,
                train_count: 0,
                holdout_count: 0,
                rmse_active: 0.0,
                rmse_shadow: 0.0,
            };
        }

        let split = (n * 2) / 3;
        let train = &self.history[..split];
        let holdout = &self.history[split..];

        // The prefix only grows until the window fills. An eviction changes it even at equal length.
        if n == MAX_HISTORY || self.shadow.steps != (split * PROMOTE_EPOCHS) as u64 {
            self.shadow = TinyResidualMlp::new(self.seed);
            for _ in 0..PROMOTE_EPOCHS {
                for s in train {
                    self.shadow.train_step(&s.features, s.target_residual_ms);
                }
            }
        }

        let (cand_min, cand_max) = Self::compute_coverage(train);

        let mut sse_active = 0.0;
        let mut sse_shadow = 0.0;
        for s in holdout {
            let pred_active = self.predict_residual_ms(&s.features, s.physics_hold_ms);
            let pred_shadow = if Self::in_coverage(&s.features, &cand_min, &cand_max) {
                self.shadow.predict_clamped(&s.features, s.physics_hold_ms)
            } else {
                0.0
            };

            let err_a = pred_active - s.target_residual_ms;
            let err_s = pred_shadow - s.target_residual_ms;
            sse_active += err_a * err_a;
            sse_shadow += err_s * err_s;
        }

        let m = holdout.len() as f64;
        let rmse_active = (sse_active / m).sqrt();
        let rmse_shadow = (sse_shadow / m).sqrt();

        let promoted = rmse_active > 0.0
            && rmse_shadow <= PROMOTE_REL_RATIO * rmse_active
            && (rmse_active - rmse_shadow) >= PROMOTE_MIN_ABS_MS;

        if promoted {
            self.active = Some(self.shadow.clone());
            self.feat_min = cand_min;
            self.feat_max = cand_max;
        }

        PromotionOutcome {
            evaluated: true,
            promoted,
            sample_count: n,
            train_count: train.len(),
            holdout_count: holdout.len(),
            rmse_active,
            rmse_shadow,
        }
    }

    pub(crate) fn observe_landing(
        &mut self,
        calibrator: &mut OnlineCalibrator,
        dir: JumpDir,
        cl: &ClosedLoopResult,
        actual_hold_ms: f64,
        start_cross: f64,
        features: [f64; IN_DIM],
    ) -> Option<PromotionOutcome> {
        let (physics_hold_ms, refitted) =
            calibrator.admit_closed_loop(dir, cl.sample(actual_hold_ms, start_cross))?;
        if refitted {
            *self = Self::new(self.seed);
        }
        let source = if cl.method == "dot_truth" {
            CleanTruthSource::WhiteDotTruth
        } else {
            CleanTruthSource::ClosedLoopE1
        };
        let sample = CleanResidualSample::from_truth(features, actual_hold_ms, physics_hold_ms, source)?;
        self.push_and_evaluate(sample)
    }

    pub(crate) fn push_and_evaluate(
        &mut self,
        sample: CleanResidualSample,
    ) -> Option<PromotionOutcome> {
        if !self.push_sample(sample) {
            return None;
        }
        Some(self.evaluate_promotion())
    }

    /// Predict residual adjustment in ms; returns `0.0` if unpromoted or outside
    /// active training feature coverage `[feat_min, feat_max]`.
    #[inline]
    pub(crate) fn predict_residual_ms(&self, features: &[f64; IN_DIM], physics_hold_ms: f64) -> f64 {
        let Some(model) = &self.active else {
            return 0.0;
        };
        if !Self::in_coverage(features, &self.feat_min, &self.feat_max) {
            return 0.0;
        }
        model.predict_clamped(features, physics_hold_ms)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hint::black_box;
    use std::time::Instant;

    #[test]
    fn parameter_count_is_exactly_905() {
        assert_eq!(TinyResidualMlp::param_count(), 905);
        assert_eq!(
            IN_DIM * H1 + H1 + H1 * H2 + H2 + H2 * OUT_DIM + OUT_DIM,
            905
        );
    }

    #[test]
    fn deterministic_splitmix64_xavier_init_and_bounds() {
        let a = TinyResidualMlp::new(DEFAULT_SEED);
        let b = TinyResidualMlp::new(DEFAULT_SEED);
        assert_eq!(a.l1.w, b.l1.w);
        assert_eq!(a.l2.w, b.l2.w);
        assert_eq!(a.l3.w, b.l3.w);

        let x = [0.25, 1.0, -0.5, 0.3, -0.2, 0.1, 0.4, -0.3, 0.8, 1.0, 0.0, 1.0];
        let out_a = a.forward(&x);
        let out_b = b.forward(&x);
        assert_eq!(out_a, out_b);
        assert!((-MAX_RESIDUAL_MS..=MAX_RESIDUAL_MS).contains(&out_a));

        let clamped_200 = a.predict_clamped(&x, 200.0);
        assert!(clamped_200.abs() <= 10.0 + 1e-12);
        assert_eq!(a.predict_clamped(&x, 0.0), 0.0);
        assert_eq!(a.predict_clamped(&x, f64::NAN), 0.0);
    }

    #[test]
    fn build_features_matches_spec_and_clamps() {
        let f = build_features(&ResidualFeatureInput {
            d_eff: 400.0,
            dir_right: true,
            top_width: 240.0,
            bbox_w: 320.0,
            bbox_h: 300.0,
            scale_x: 2.0,
            scale_y: 2.0,
            cross_vec: 10.0,
            white_bg_dist: 32.0,
            is_ellipse: true,
            shadow_stripped: false,
        });
        assert!((f[0] - 1.0).abs() < 1e-12);
        assert_eq!(f[1], 1.0);
        assert!((f[2] - 0.0).abs() < 1e-12);
        assert!((f[3] - 0.0).abs() < 1e-12);
        assert!((f[4] - 0.0).abs() < 1e-12);
        assert!((f[5] - ((240.0 / 320.0 - 0.65) / 0.35)).abs() < 1e-12);
        assert!((f[6] - ((300.0 / 320.0 - 0.90) / 0.50)).abs() < 1e-12);
        assert!((f[7] - 0.5).abs() < 1e-12);
        assert!((f[8] - 0.5).abs() < 1e-12);
        assert_eq!(f[9], 1.0);
        assert_eq!(f[10], 0.0);
        assert_eq!(f[11], 1.0);

        let extreme = build_features(&ResidualFeatureInput {
            d_eff: 9999.0,
            dir_right: false,
            top_width: 9999.0,
            bbox_w: 1.0,
            bbox_h: 9999.0,
            scale_x: 1.0,
            scale_y: 1.0,
            cross_vec: -999.0,
            white_bg_dist: -50.0,
            is_ellipse: false,
            shadow_stripped: true,
        });
        assert!(extreme.iter().all(|v| v.is_finite() && (-4.0..=4.0).contains(v)));
        assert_eq!(extreme[1], -1.0);
        assert_eq!(extreme[8], 0.0);
        assert_eq!(extreme[9], 0.0);
        assert_eq!(extreme[10], 1.0);
        assert_eq!(extreme[11], 1.0);

        assert_eq!(target_residual_ms(550.0, 500.0), 25.0);
        assert_eq!(target_residual_ms(450.0, 500.0), -25.0);
    }

    #[test]
    fn finite_difference_gradient_check_matches_backprop() {
        let net = TinyResidualMlp::new(DEFAULT_SEED);
        let x = [0.6, -1.0, 0.3, -0.4, 0.2, 0.15, -0.25, 0.5, 0.9, 1.0, 0.0, 1.0];
        let eps = 1e-6;

        // Test both Huber quadratic region (|err| < 4) and linear tail (|err| > 4).
        for target in [net.forward_raw(&x) + 1.5, net.forward_raw(&x) + 8.5] {
            let (_, grads) = net.compute_gradients(&x, target);
            let mut tmp = net.clone();

            for k in 0..H2 {
                let orig = tmp.l3.w[0][k];
                tmp.l3.w[0][k] = orig + eps;
                let lp = tmp.loss_with_l2(&x, target);
                tmp.l3.w[0][k] = orig - eps;
                let lm = tmp.loss_with_l2(&x, target);
                tmp.l3.w[0][k] = orig;
                let fd = (lp - lm) / (2.0 * eps);
                assert!((fd - grads.gw3[0][k]).abs() < 1e-6);
            }
            {
                let orig = tmp.l3.b[0];
                tmp.l3.b[0] = orig + eps;
                let lp = tmp.loss_with_l2(&x, target);
                tmp.l3.b[0] = orig - eps;
                let lm = tmp.loss_with_l2(&x, target);
                tmp.l3.b[0] = orig;
                assert!(((lp - lm) / (2.0 * eps) - grads.gb3[0]).abs() < 1e-6);
            }
            for k in 0..H2 {
                let orig_b = tmp.l2.b[k];
                tmp.l2.b[k] = orig_b + eps;
                let lp = tmp.loss_with_l2(&x, target);
                tmp.l2.b[k] = orig_b - eps;
                let lm = tmp.loss_with_l2(&x, target);
                tmp.l2.b[k] = orig_b;
                assert!(((lp - lm) / (2.0 * eps) - grads.gb2[k]).abs() < 1e-6);

                for j in 0..H1 {
                    let orig = tmp.l2.w[k][j];
                    tmp.l2.w[k][j] = orig + eps;
                    let lp = tmp.loss_with_l2(&x, target);
                    tmp.l2.w[k][j] = orig - eps;
                    let lm = tmp.loss_with_l2(&x, target);
                    tmp.l2.w[k][j] = orig;
                    assert!(((lp - lm) / (2.0 * eps) - grads.gw2[k][j]).abs() < 1e-6);
                }
            }
            for j in 0..H1 {
                let orig_b = tmp.l1.b[j];
                tmp.l1.b[j] = orig_b + eps;
                let lp = tmp.loss_with_l2(&x, target);
                tmp.l1.b[j] = orig_b - eps;
                let lm = tmp.loss_with_l2(&x, target);
                tmp.l1.b[j] = orig_b;
                assert!(((lp - lm) / (2.0 * eps) - grads.gb1[j]).abs() < 1e-6);

                for i in 0..IN_DIM {
                    let orig = tmp.l1.w[j][i];
                    tmp.l1.w[j][i] = orig + eps;
                    let lp = tmp.loss_with_l2(&x, target);
                    tmp.l1.w[j][i] = orig - eps;
                    let lm = tmp.loss_with_l2(&x, target);
                    tmp.l1.w[j][i] = orig;
                    assert!(((lp - lm) / (2.0 * eps) - grads.gw1[j][i]).abs() < 1e-6);
                }
            }
        }
    }

    #[test]
    fn inference_latency_is_under_0_005_ms() {
        let net = TinyResidualMlp::new(DEFAULT_SEED);
        let x = [0.2, 1.0, -0.3, 0.1, 0.0, 0.4, -0.2, 0.3, 0.7, 1.0, 0.0, 1.0];
        let iters = 10_000usize;
        let mut acc = 0.0_f64;
        // Warmup
        for _ in 0..256 {
            acc += net.forward(black_box(&x));
        }
        let t0 = Instant::now();
        for _ in 0..iters {
            acc += net.forward(black_box(&x));
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let per_call_ms = elapsed_ms / iters as f64;
        black_box(acc);
        assert!(
            per_call_ms < 0.005,
            "inference latency {per_call_ms:.6} ms/call exceeded 0.005 ms"
        );
    }

    #[test]
    fn clean_source_type_safety_and_sanitization() {
        let mut agent = ResidualAgent::default();
        let f = build_features(&ResidualFeatureInput {
            d_eff: 260.0,
            dir_right: true,
            top_width: 120.0,
            bbox_w: 160.0,
            bbox_h: 150.0,
            scale_x: 1.0,
            scale_y: 1.0,
            cross_vec: 0.0,
            white_bg_dist: 32.0,
            is_ellipse: false,
            shadow_stripped: false,
        });
        assert!(CleanResidualSample::from_truth(f, 0.0, 500.0, CleanTruthSource::ClosedLoopE1).is_none());
        assert!(CleanResidualSample::from_truth(f, 510.0, f64::NAN, CleanTruthSource::WhiteDotTruth).is_none());

        let s1 = CleanResidualSample::from_truth(f, 506.0, 500.0, CleanTruthSource::ClosedLoopE1)
            .expect("valid closed-loop truth");
        let s2 = CleanResidualSample::from_truth(f, 495.0, 500.0, CleanTruthSource::WhiteDotTruth)
            .expect("valid white-dot truth");
        assert!(agent.push_sample(s1));
        let pre_outcome = agent
            .push_and_evaluate(s2)
            .expect("valid sample should return PromotionOutcome");
        assert!(!pre_outcome.evaluated);
        assert!(!pre_outcome.promoted);
        assert_eq!(pre_outcome.sample_count, 2);
        assert_eq!(agent.history_len(), 2);
        assert_eq!(agent.source_counts(), (1, 1));
        assert!(agent.coverage_bounds().is_none());
        assert!(!agent.is_promoted());
        assert_eq!(agent.predict_residual_ms(&f, 500.0), 0.0);

        let mut short = ResidualAgent::default();
        for _ in 0..30 {
            short.push_sample(CleanResidualSample::from_truth(f, 28.0, 18.0, CleanTruthSource::ClosedLoopE1).unwrap());
        }
        let outcome = short.evaluate_promotion();
        // A 5% correction on 18 ms cannot deliver the required 1 ms improvement.
        assert!(outcome.evaluated && !outcome.promoted);
        assert!(outcome.rmse_active - outcome.rmse_shadow <= 0.9 + 1e-12);
    }

    #[test]
    fn observe_landing_rejects_bad_samples_and_resets_on_range_change() {
        let mut agent = ResidualAgent::default();
        let dir = JumpDir::Right;
        let mut calibrator = OnlineCalibrator::new(2.0, 0.0, 0.5774);
        let mut cl = ClosedLoopResult {
            d_target: 100.0, d_actual: 100.0, along_err: 0.0, cross_err: 15.0,
            cam_shift: (0.0, 0.0), reg_trusted: true, method: "dot_truth", confidence: 1.0,
        };
        let features = [0.0; IN_DIM];
        assert!(agent.observe_landing(&mut calibrator, dir, &cl, 224.0, 0., features).is_none());
        assert!(calibrator.samples(dir).is_empty());
        assert_eq!(agent.history_len(), 0);

        cl.cross_err = 0.0;
        // Recent jumps at 100 cannot correct 208 locally. The three 136 jumps
        // validate the first fit, then expanding its range makes 172 interior.
        for d in [172., 172., 172., 172., 100., 100., 100., 100., 208., 136., 136., 136., 208.] {
            cl.d_actual = d;
            agent.observe_landing(&mut calibrator, dir, &cl, 2.0 * d + 24.0, 0., features);
        }
        let previous = *calibrator.params(dir);
        assert!(previous.promoted);
        assert_eq!(previous.d_max, 172.0);
        assert_eq!(agent.source_counts(), (0, 2));

        cl.method = "target_track";
        cl.d_actual = 172.0;
        let first = agent.observe_landing(&mut calibrator, dir, &cl, 368.0, 0., features).unwrap();
        assert!(!first.evaluated);
        assert_eq!(first.sample_count, 1);
        assert_eq!(*calibrator.params(dir), crate::closed_loop::DirParams { d_max: 208.0, ..previous });
        assert_eq!(agent.source_counts(), (1, 0));
        assert_eq!(agent.history[0].target_residual_ms, 0.0);
    }

    #[test]
    fn holdout_promotion_passes_on_true_nonlinear_residual_and_rejects_noise() {
        let mut signal_agent = ResidualAgent::default();
        let mut noise_agent = ResidualAgent::default();
        let mut rng = SplitMix64::new(0x1234_5678_9ABC_DEF0);
        for i in 0..90 {
            // Train on either side of each distance, then validate at the midpoint.
            let offset = [-2.0, 2.0, 0.0][i / 30];
            let dir_right = i % 2 == 0;
            let is_ellipse = i % 3 == 0;
            let f = build_features(&ResidualFeatureInput {
                d_eff: 140.0 + (i % 30) as f64 * 8.0 + offset,
                dir_right,
                top_width: 115.0 + (i % 4) as f64 * 8.0,
                bbox_w: 160.0,
                bbox_h: 150.0,
                scale_x: 1.0,
                scale_y: 1.0,
                cross_vec: ((i % 5) as f64 - 2.0) * 4.0,
                white_bg_dist: 32.0,
                is_ellipse,
                shadow_stripped: false,
            });
            let true_res = 6.0 * f[0].tanh()
                + if dir_right { 3.5 } else { -2.5 }
                + if is_ellipse { 2.0 } else { -1.0 };
            let sample = CleanResidualSample {
                features: f,
                target_residual_ms: true_res,
                physics_hold_ms: 500.0,
                source: if dir_right {
                    CleanTruthSource::ClosedLoopE1
                } else {
                    CleanTruthSource::WhiteDotTruth
                },
            };
            assert!(signal_agent.push_sample(sample));
            assert!(noise_agent.push_sample(CleanResidualSample {
                target_residual_ms: rng.next_signed_unit() * 8.0,
                ..sample
            }));
        }
        // With identical training data, changing only holdout labels cannot affect the fit.
        let mut relabeled = signal_agent.clone();
        relabeled.history[60..].copy_from_slice(&noise_agent.history[60..]);
        relabeled.evaluate_promotion();
        let sig_outcome = signal_agent.evaluate_promotion();
        for s in &signal_agent.history[60..] {
            assert_eq!(
                signal_agent.shadow.forward_raw(&s.features),
                relabeled.shadow.forward_raw(&s.features),
                "holdout labels changed the fitted model"
            );
        }
        let noise_outcome = noise_agent.evaluate_promotion();
        for (agent, outcome) in [(&signal_agent, sig_outcome), (&noise_agent, noise_outcome)] {
            assert!(outcome.evaluated);
            assert_eq!(
                (outcome.sample_count, outcome.train_count, outcome.holdout_count),
                (90, 60, 30)
            );
            let (train, holdout) = agent.history.split_at(outcome.train_count);
            let (min, max) = ResidualAgent::compute_coverage(train);
            let mut sum_squared_error = 0.0;
            for s in holdout {
                assert!(
                    train.iter().all(|t| t.features != s.features),
                    "repeated holdout input: {:?}", s.features
                );
                assert!(
                    (0..IN_DIM).all(|j| (min[j]..=max[j]).contains(&s.features[j])),
                    "holdout outside training range: {:?}", s.features
                );
                let prediction = agent.shadow.predict_clamped(&s.features, s.physics_hold_ms);
                sum_squared_error += (prediction - s.target_residual_ms).powi(2);
            }
            let expected_rmse = (sum_squared_error / holdout.len() as f64).sqrt();
            assert!((outcome.rmse_shadow - expected_rmse).abs() < 1e-12, "{outcome:?}");
        }
        assert!(
            noise_outcome.rmse_active > PROMOTE_MIN_ABS_MS,
            "noise too small to test promotion: {noise_outcome:?}"
        );
        assert!(!noise_outcome.promoted, "noise must be rejected: {noise_outcome:?}");
        assert!(!noise_agent.is_promoted());
        assert!(
            sig_outcome.promoted,
            "true nonlinear residual should promote: {sig_outcome:?}"
        );
        assert!(sig_outcome.rmse_shadow <= 0.90 * sig_outcome.rmse_active);
        assert!(sig_outcome.rmse_active - sig_outcome.rmse_shadow >= 1.0);
        assert!(signal_agent.is_promoted());
        assert!(signal_agent.coverage_bounds().is_some());
        assert_eq!(signal_agent.source_counts(), (45, 45));

        // Out-of-coverage fallback must return exactly 0.0.
        let in_cov = build_features(&ResidualFeatureInput {
            d_eff: 260.0,
            dir_right: true,
            top_width: 120.0,
            bbox_w: 160.0,
            bbox_h: 150.0,
            scale_x: 1.0,
            scale_y: 1.0,
            cross_vec: 0.0,
            white_bg_dist: 32.0,
            is_ellipse: true,
            shadow_stripped: false,
        });
        assert_ne!(signal_agent.predict_residual_ms(&in_cov, 600.0), 0.0);

        let out_of_cov_distance = build_features(&ResidualFeatureInput {
            d_eff: 780.0, // far outside the training distances
            dir_right: true,
            top_width: 120.0,
            bbox_w: 160.0,
            bbox_h: 150.0,
            scale_x: 1.0,
            scale_y: 1.0,
            cross_vec: 0.0,
            white_bg_dist: 32.0,
            is_ellipse: true,
            shadow_stripped: false,
        });
        assert_eq!(
            signal_agent.predict_residual_ms(&out_of_cov_distance, 600.0),
            0.0
        );

        let out_of_cov_shadow = build_features(&ResidualFeatureInput {
            d_eff: 260.0,
            dir_right: true,
            top_width: 120.0,
            bbox_w: 160.0,
            bbox_h: 150.0,
            scale_x: 1.0,
            scale_y: 1.0,
            cross_vec: 0.0,
            white_bg_dist: 32.0,
            is_ellipse: true,
            shadow_stripped: true, // unseen in training
        });
        assert_eq!(
            signal_agent.predict_residual_ms(&out_of_cov_shadow, 600.0),
            0.0
        );
    }
}
