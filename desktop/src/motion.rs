//! Apple-inspired physical motion primitives: analytical damped springs,
//! guarded smooth curves, rubber-banding, and velocity-preserving LED rollers.
use std::f32::consts::{PI, TAU};

/// Finite-guarded power function that never returns `NaN` or infinity.
///
/// For `base <= 0.0`, returns `1.0` if `base == 0.0 && exp == 0.0`, else `0.0`.
pub fn safe_powf(base: f32, exp: f32) -> f32 {
    if !base.is_finite() || !exp.is_finite() {
        return 0.0;
    }
    if base <= 0.0 {
        return if base == 0.0 && exp == 0.0 { 1.0 } else { 0.0 };
    }
    let out = base.powf(exp);
    if out.is_finite() {
        out
    } else {
        0.0
    }
}

/// Finite-guarded Hermite smoothstep in `[0.0, 1.0]`.
///
/// Supports both ascending (`edge0 < edge1`) and descending (`edge0 > edge1`) edges.
pub fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if !edge0.is_finite() || !edge1.is_finite() || !x.is_finite() {
        return 0.0;
    }
    let span = edge1 - edge0;
    if !span.is_finite() || span.abs() <= 1e-12 {
        return if x < edge0 { 0.0 } else { 1.0 };
    }
    let raw = (x - edge0) / span;
    if !raw.is_finite() {
        return if (x >= edge0) == (span > 0.0) { 1.0 } else { 0.0 };
    }
    let t = raw.clamp(0.0, 1.0);
    (t * t * (3.0 - 2.0 * t)).clamp(0.0, 1.0)
}

/// Finite-guarded Ken Perlin quintic smootherstep in `[0.0, 1.0]` with zero
/// first and second derivatives at both boundaries.
///
/// Supports both ascending (`edge0 < edge1`) and descending (`edge0 > edge1`) edges.
pub fn smootherstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if !edge0.is_finite() || !edge1.is_finite() || !x.is_finite() {
        return 0.0;
    }
    let span = edge1 - edge0;
    if !span.is_finite() || span.abs() <= 1e-12 {
        return if x < edge0 { 0.0 } else { 1.0 };
    }
    let raw = (x - edge0) / span;
    if !raw.is_finite() {
        return if (x >= edge0) == (span > 0.0) { 1.0 } else { 0.0 };
    }
    let t = raw.clamp(0.0, 1.0);
    (t * t * t * (t * (t * 6.0 - 15.0) + 10.0)).clamp(0.0, 1.0)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spring {
    pub value: f32,
    pub velocity: f32,
    pub target: f32,
    omega: f32,
    zeta: f32,
}

impl Spring {
    pub fn new(value: f32, response_s: f32, damping_fraction: f32) -> Self {
        let value = if value.is_finite() { value } else { 0.0 };
        let response = if response_s.is_finite() {
            response_s.max(1e-4)
        } else {
            0.35
        };
        let zeta = if damping_fraction.is_finite() {
            damping_fraction.max(0.0)
        } else {
            1.0
        };
        Self {
            value,
            velocity: 0.0,
            target: value,
            omega: TAU / response,
            zeta,
        }
    }

    pub fn snappy(value: f32) -> Self {
        Self::new(value, 0.28, 0.88)
    }

    pub fn bouncy(value: f32) -> Self {
        Self::new(value, 0.38, 0.76)
    }

    pub fn smooth(value: f32) -> Self {
        Self::new(value, 0.38, 0.94)
    }

    pub fn roll(value: f32) -> Self {
        Self::new(value, 0.25, 0.99)
    }

    pub fn hover(value: f32) -> Self {
        Self::new(value, 0.18, 0.94)
    }

    pub fn press(value: f32) -> Self {
        Self::new(value, 0.16, 0.78)
    }

    pub fn elastic(value: f32) -> Self {
        Self::new(value, 0.28, 0.70)
    }

    pub fn pulse(value: f32) -> Self {
        Self::new(value, 0.34, 0.94)
    }

    pub fn reveal(value: f32) -> Self {
        Self::new(value, 0.36, 0.96)
    }

    pub fn pop(value: f32) -> Self {
        Self::new(value, 0.30, 0.72)
    }

    pub fn scroll(value: f32) -> Self {
        Self::new(value, 0.28, 0.96)
    }

    pub fn sheen(value: f32) -> Self {
        Self::new(value, 0.42, 0.98)
    }

    pub fn card(value: f32) -> Self {
        Self::new(value, 0.22, 0.94)
    }

    pub fn set_target(&mut self, target: f32) {
        if target.is_finite() {
            self.target = target;
        }
    }

    pub fn snap(&mut self, value: f32) {
        let v = if value.is_finite() { value } else { 0.0 };
        self.value = v;
        self.target = v;
        self.velocity = 0.0;
    }

    pub fn impulse(&mut self, delta_v: f32) {
        if delta_v.is_finite() {
            let next = self.velocity + delta_v;
            if next.is_finite() {
                self.velocity = next;
            }
        }
    }

    pub fn settled(&self) -> bool {
        // Pixel offsets lose precision with distance. Keep unit springs exact
        // while allowing subpixel rest at the far end of the ledger.
        let scale = self.target.abs().max(1.0).sqrt();
        self.velocity.abs() < 2e-3 * scale && (self.value - self.target).abs() < 1e-3 * scale
    }

    /// Exact closed-form analytical damped harmonic oscillator integration step.
    ///
    /// Unconditionally stable across arbitrary refresh rates (60Hz–240Hz+) and
    /// frame-drop spikes, clamping `dt` to `(0.0, 1.0 / 30.0]`.
    pub fn step(&mut self, dt: f32) {
        if !self.value.is_finite()
            || !self.velocity.is_finite()
            || !self.target.is_finite()
            || !self.omega.is_finite()
            || !self.zeta.is_finite()
        {
            let target = if self.target.is_finite() {
                self.target
            } else {
                0.0
            };
            self.snap(target);
            return;
        }
        if self.settled() {
            self.value = self.target;
            self.velocity = 0.0;
            return;
        }
        if !dt.is_finite() {
            if dt.is_sign_positive() && dt.is_infinite() {
                // Treat +inf elapsed time as a single clamped maximum frame step.
            } else {
                self.snap(self.target);
                return;
            }
        }
        if dt <= 0.0 {
            return;
        }

        let h = dt.clamp(0.0, 1.0 / 30.0) as f64;
        let omega = (self.omega as f64).max(1e-4);
        let zeta = (self.zeta as f64).max(0.0);
        let target = self.target as f64;
        let y0 = self.value as f64 - target;
        let v0 = self.velocity as f64;

        let (y, v) = if zeta < 1.0 - 1e-5 {
            let root = (1.0 - zeta * zeta).sqrt();
            let omega_d = omega * root;
            let decay = (-zeta * omega * h).exp();
            let (s, c) = (omega_d * h).sin_cos();
            let y = decay * (y0 * c + (v0 + zeta * omega * y0) / omega_d * s);
            let v = decay * (v0 * c - (omega * omega * y0 + zeta * omega * v0) / omega_d * s);
            (y, v)
        } else if zeta <= 1.0 + 1e-5 {
            let decay = (-omega * h).exp();
            let b = v0 + omega * y0;
            let y = decay * (y0 + b * h);
            let v = decay * (v0 - omega * b * h);
            (y, v)
        } else {
            let root = (zeta * zeta - 1.0).sqrt();
            let sum = zeta + root;
            let r1 = -omega / sum;
            let r2 = -omega * sum;
            let two_gamma = 2.0 * omega * root;
            let c1 = (v0 - r2 * y0) / two_gamma;
            let c2 = y0 - c1;
            let e1 = (r1 * h).exp();
            let e2 = (r2 * h).exp();
            let y = c1 * e1 + c2 * e2;
            let v = c1 * r1 * e1 + c2 * r2 * e2;
            (y, v)
        };

        let next_value = (target + y) as f32;
        let next_velocity = v as f32;
        if !next_value.is_finite() || !next_velocity.is_finite() {
            self.snap(self.target);
            return;
        }
        self.value = next_value;
        self.velocity = next_velocity;
        if self.settled() {
            self.value = self.target;
            self.velocity = 0.0;
        }
    }
}

/// Coupled 2D analytical spring for inertia-following studio lighting and spatial motion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spring2D {
    pub x: Spring,
    pub y: Spring,
}

impl Spring2D {
    pub fn new(x: f32, y: f32, response_s: f32, damping_fraction: f32) -> Self {
        Self {
            x: Spring::new(x, response_s, damping_fraction),
            y: Spring::new(y, response_s, damping_fraction),
        }
    }

    pub fn set_target(&mut self, tx: f32, ty: f32) {
        self.x.set_target(tx);
        self.y.set_target(ty);
    }

    pub fn snap(&mut self, x: f32, y: f32) {
        self.x.snap(x);
        self.y.snap(y);
    }

    pub fn step(&mut self, dt: f32) {
        self.x.step(dt);
        self.y.step(dt);
    }

    pub fn settled(&self) -> bool {
        self.x.settled() && self.y.settled()
    }

    pub fn value(&self) -> (f32, f32) {
        (self.x.value, self.y.value)
    }
}

/// Closed-form unit step response (`0 -> 1`) for an oscillator parameterized by `(response, zeta)`.
pub fn spring_curve(t_s: f32, response: f32, zeta: f32) -> f32 {
    if !t_s.is_finite() || !response.is_finite() || !zeta.is_finite() || t_s <= 0.0 {
        return 0.0;
    }
    let t = t_s as f64;
    let omega = (TAU as f64) / (response.max(1e-4) as f64);
    let zeta = (zeta.max(0.0)) as f64;
    let out = if zeta < 1.0 - 1e-5 {
        let root = (1.0 - zeta * zeta).sqrt();
        let omega_d = omega * root;
        let decay = (-zeta * omega * t).exp();
        let (s, c) = (omega_d * t).sin_cos();
        1.0 - decay * (c + (zeta / root) * s)
    } else if zeta <= 1.0 + 1e-5 {
        let decay = (-omega * t).exp();
        1.0 - decay * (1.0 + omega * t)
    } else {
        let root = (zeta * zeta - 1.0).sqrt();
        let sum = zeta + root;
        let r1 = -omega / sum;
        let r2 = -omega * sum;
        let e1 = (r1 * t).exp();
        let e2 = (r2 * t).exp();
        1.0 - (sum * e1 - e2 / sum) / (2.0 * root)
    };
    if out.is_finite() {
        out as f32
    } else {
        1.0
    }
}

/// Bounded monotonic rubber-band displacement matching iOS/macOS overscroll physics.
pub fn rubber_band(excess: f32, dim: f32) -> f32 {
    if !excess.is_finite() || !dim.is_finite() || excess == 0.0 || dim <= 0.0 {
        return 0.0;
    }
    (1.0 - 1.0 / (excess.abs() * 0.55 / dim + 1.0)) * dim * excess.signum()
}

/// Volume-preserving 3D squash/stretch scale factors `(scale_x, scale_y)` where
/// `scale_x * scale_x * scale_y ≈ 1.0` and `0.0` maps to exact `(1.0, 1.0)`.
pub fn volume_squash_scale(squash: f32) -> (f32, f32) {
    if !squash.is_finite() {
        return (1.0, 1.0);
    }
    let scale_y = (1.0 - 0.22 * squash).clamp(0.72, 1.28);
    (1.0 / scale_y.sqrt(), scale_y)
}

/// Spring-driven entrance curve for an upcoming platform rising gently from below,
/// returning `(elevation_offset, opacity)`.
///
/// Exact `(1.0, 0.0)` at `enter_p <= 0.0`, slight buoyant spring settle near `0.55`,
/// and exact `(0.0, 1.0)` at `enter_p >= 1.0`.
pub fn platform_rise_curve(enter_p: f32) -> (f32, f32) {
    if enter_p.is_nan() || enter_p <= 0.0 {
        return (1.0, 0.0);
    }
    if enter_p >= 1.0 {
        return (0.0, 1.0);
    }
    let raw_offset = 1.0 - spring_curve(enter_p * 0.48, 0.34, 0.76);
    let tail = 1.0 - smoothstep(0.90, 1.0, enter_p);
    let elevation_offset = (raw_offset * tail).clamp(-0.08, 1.0);
    let opacity = smootherstep(0.0, 0.52, enter_p);
    (elevation_offset, opacity)
}

/// Apple-style scroll overscroll rubber-banding around `[0.0, max_scroll]`.
///
/// Identity inside `[0.0, max_scroll]`, and smoothly damped via `rubber_band` with
/// `dim = (viewport_h * 0.14).clamp(12.0, 36.0)` beyond either boundary.
pub fn scroll_rubber_band(value: f32, max_scroll: f32, viewport_h: f32) -> f32 {
    if !value.is_finite() {
        return 0.0;
    }
    let max_s = if max_scroll.is_finite() {
        max_scroll.max(0.0)
    } else {
        0.0
    };
    let dim = if viewport_h.is_finite() {
        (viewport_h * 0.14).clamp(12.0, 36.0)
    } else {
        12.0
    };
    if value < 0.0 {
        rubber_band(value, dim)
    } else if value > max_s {
        max_s + rubber_band(value - max_s, dim)
    } else {
        value
    }
}

/// Micro pre-launch anticipation coil in `[0.0, 1.0]` over `f in (0.0, 0.12)`.
///
/// Peaking smoothly at `f = 0.048` (`1.0`) with zero slope at launch and zero first/second
/// derivatives at release (`f = 0.12`). Exact `0.0` for `f <= 0.0`, `f >= 0.12`, or non-finite.
pub fn anticipation_dip(f: f32) -> f32 {
    if !f.is_finite() || f <= 0.0 || f >= 0.12 {
        return 0.0;
    }
    let u = (f / 0.12).clamp(0.0, 1.0);
    let rem = 1.0 - u;
    // Normalized beta pulse u^2 * (1 - u)^3, maximum 0.4^2 * 0.6^3 = 0.03456 at u = 0.4.
    ((u * u * rem * rem * rem) / 0.03456).clamp(0.0, 1.0)
}

/// Expressive flight pitch angle (radians) over normalized flight progress `f in (0.0, 1.0)`.
///
/// Forward pitch climbs smoothly to `+0.26` rad around `f = 0.22`, levels through exact `0.0`
/// near apex (`f = 0.52`), and settles into a subtle `-0.12` rad pre-touchdown brace around
/// `f = 0.74`. Exact `0.0` for `f <= 0.0`, `f >= 1.0`, or non-finite.
pub fn flight_tilt(f: f32) -> f32 {
    if !f.is_finite() || f <= 0.0 || f >= 1.0 {
        return 0.0;
    }
    let raw = 1.62 * (PI * f).sin() * (0.52 - f) * (1.0 - 0.72 * f);
    if raw.is_finite() {
        raw.clamp(-0.35, 0.35)
    } else {
        0.0
    }
}

/// Ballistic flight elevation envelope in `[0.0, 1.0]` with subtle apex micro-hang.
///
/// Uses a slightly front-loaded rise (`f^0.90`) and softened crest (`parabola^0.90`) that
/// peaks at exact `1.0` near `f ≈ 0.463` and aligns smoothly with `flight_tilt` level-off.
/// Exact `0.0` for `f <= 0.0`, `f >= 1.0`, or non-finite inputs.
pub fn ballistic_lift(f: f32) -> f32 {
    if !f.is_finite() || f <= 0.0 || f >= 1.0 {
        return 0.0;
    }
    let air_f = safe_powf(f, 0.90);
    let parabola = (4.0 * air_f * (1.0 - air_f)).clamp(0.0, 1.0);
    safe_powf(parabola, 0.90).clamp(0.0, 1.0)
}

/// Post-touchdown flight ribbon retraction alpha in `[0.0, 1.0]`.
///
/// Returns `1.0` at `post_s <= 0.0`, decays smoothly via `(1 - t)^1.45` across `(0, duration_s)`,
/// and returns exact `0.0` for `post_s >= duration_s`, `duration_s <= 0.0`, or non-finite inputs.
pub fn ribbon_retract_alpha(post_s: f32, duration_s: f32) -> f32 {
    if !post_s.is_finite() || !duration_s.is_finite() || duration_s <= 0.0 || post_s >= duration_s {
        return 0.0;
    }
    if post_s <= 0.0 {
        return 1.0;
    }
    safe_powf(1.0 - post_s / duration_s, 1.45)
}

/// Studio cylindrical wall shading factors `(diffuse, specular)` in `[0.0, 1.0]` for
/// front-facing azimuth `theta in [-PI, 0.0]` (`-PI` = left rim, `-PI/2` = front, `0` = right rim).
///
/// Lit by an overhead-left key light near `-2.18` rad with a crisp brushed specular ridge
/// and a subtle right-side studio bounce. Finite-guarded (`(0.5, 0.0)` for non-finite inputs).
pub fn cylinder_shade_factor(theta: f32) -> (f32, f32) {
    if !theta.is_finite() {
        return (0.5, 0.0);
    }
    const KEY_ANGLE: f32 = -2.18;
    const SPEC_ANGLE: f32 = -2.10;
    let key_wrap = (0.5 + 0.5 * (theta - KEY_ANGLE).cos()).clamp(0.0, 1.0);
    let key_lobe = safe_powf(key_wrap, 1.65);
    let bounce_c = theta.cos().max(0.0);
    let bounce_c2 = bounce_c * bounce_c;
    let bounce = 0.12 * bounce_c2 * bounce_c2;
    let diffuse = (0.04 + 0.92 * key_lobe + bounce).clamp(0.0, 1.0);

    let spec_c = (theta - SPEC_ANGLE).cos().max(0.0);
    let spec_c2 = spec_c * spec_c;
    let spec_c4 = spec_c2 * spec_c2;
    let specular = (spec_c4 * spec_c4 * spec_c2).clamp(0.0, 1.0);
    (diffuse, specular)
}

/// Circular theme reveal wavefront curve returning `(radius_frac, rim_glow)` in `[0.0, 1.0]`.
///
/// Uses a critically damped ease-out expansion normalized to reach exact `1.0` at `duration_s`,
/// paired with a smooth bell-shaped luminous rim peaking at mid-sweep and returning to `0.0`.
pub fn reveal_wave(elapsed_s: f32, duration_s: f32) -> (f32, f32) {
    if !elapsed_s.is_finite() || !duration_s.is_finite() || duration_s <= 0.0 || elapsed_s <= 0.0 {
        return (0.0, 0.0);
    }
    if elapsed_s >= duration_s {
        return (1.0, 0.0);
    }
    let t = (elapsed_s / duration_s).clamp(0.0, 1.0);
    let end_norm = spring_curve(1.0, 1.0, 1.0).max(1e-6);
    let radius_frac = (spring_curve(t, 1.0, 1.0) / end_norm).clamp(0.0, 1.0);
    let s = (PI * t).sin();
    let rim_glow = (s * s).clamp(0.0, 1.0);
    (radius_frac, rim_glow)
}

/// Damped touchdown squash-and-rebound curve (`0 -> +1.0` peak around 47ms, slight `-0.22`
/// elastic rebound around 177ms, smoothly returning to exact `0.0` at 360ms).
pub fn landing_squash(post_s: f32) -> f32 {
    if !post_s.is_finite() || post_s <= 0.0 || post_s >= 0.36 {
        return 0.0;
    }
    let w = PI / 0.13;
    let d = 11.5_f32;
    let raw = (-d * post_s).exp() * (w * post_s).sin() / 0.528;
    let fade = 1.0 - smoothstep(0.24, 0.36, post_s);
    (raw * fade).clamp(-0.30, 1.05)
}

/// Tactile landing-tile spring depression (`0 -> +1.0` downward dip peaking around 50ms,
/// gentle `-0.14` elastic spring-back, settling cleanly to `0.0` at 380ms).
pub fn tile_dip_curve(post_s: f32) -> f32 {
    if !post_s.is_finite() || post_s <= 0.0 || post_s >= 0.38 {
        return 0.0;
    }
    let w = PI / 0.155;
    let d = 12.5_f32;
    let raw = (-d * post_s).exp() * (w * post_s).sin() / 0.455;
    let fade = 1.0 - smoothstep(0.26, 0.38, post_s);
    (raw * fade).clamp(-0.18, 1.05)
}

/// Finite-guarded cubic ease-out in `[0.0, 1.0]` (`0.0` for non-finite inputs).
pub fn ease_out_cubic(t: f32) -> f32 {
    if !t.is_finite() {
        return 0.0;
    }
    let u = t.clamp(0.0, 1.0);
    1.0 - (1.0 - u).powi(3)
}

/// Finite-guarded symmetric cubic ease-in-out in `[0.0, 1.0]` (`0.0` for non-finite inputs).
pub fn ease_in_out_cubic(t: f32) -> f32 {
    if !t.is_finite() {
        return 0.0;
    }
    let u = t.clamp(0.0, 1.0);
    if u < 0.5 {
        4.0 * u * u * u
    } else {
        1.0 - 4.0 * (1.0 - u).powi(3)
    }
}

/// Smooth charging compression coil factor (`0.0` for non-finite/non-positive hold,
/// saturating cleanly toward `1.0` via `1.0 - exp(-hold_s * 1.9)`).
pub fn charge_coil(hold_s: f32) -> f32 {
    if !hold_s.is_finite() || hold_s <= 0.0 {
        return 0.0;
    }
    (1.0 - (-hold_s * 1.9).exp()).clamp(0.0, 1.0)
}

/// Smooth periodic breathing wave in `[0.0, 1.0]` (`1.0` when `period_s <= 0.0` or non-finite).
pub fn breath_wave(elapsed_s: f32, period_s: f32) -> f32 {
    if !elapsed_s.is_finite() || !period_s.is_finite() || period_s <= 0.0 {
        return 1.0;
    }
    let phase = TAU * (elapsed_s / period_s);
    if !phase.is_finite() {
        return 1.0;
    }
    (0.5 - 0.5 * phase.cos()).clamp(0.0, 1.0)
}

/// Expanding touchdown shockwave curve returning `(radius_ease, alpha)` in `[0.0, 1.0]`.
pub fn impact_ring_curve(post_s: f32, duration_s: f32) -> (f32, f32) {
    if !post_s.is_finite()
        || !duration_s.is_finite()
        || duration_s <= 0.0
        || post_s <= 0.0
        || post_s >= duration_s
    {
        return (0.0, 0.0);
    }
    let t = (post_s / duration_s).clamp(0.0, 1.0);
    let radius_ease = ease_out_cubic(t);
    let alpha = ((1.0 - t) * (1.0 - t)).clamp(0.0, 1.0);
    (radius_ease, alpha)
}

/// Crisp quintic crossfade opacity pair `(outgoing_alpha, incoming_alpha)` in `[0.0, 1.0]`
/// for a rolling odometer digit slot at fractional progress `frac in [0.0, 1.0]`.
///
/// The outgoing digit fades cleanly over `[0.14, 0.56]` while the incoming digit enters
/// smoothly over `[0.18, 0.66]`, keeping continuous legibility across the midpoint with zero
/// ghosted blink trough and crisp separation (`outgoing < 0.05`, `incoming > 0.75` at `0.5`).
/// Returns `(1.0, 0.0)` for `frac <= 0.0` or non-finite inputs, and `(0.0, 1.0)` for `frac >= 1.0`.
pub fn roller_handoff_alpha(frac: f32) -> (f32, f32) {
    (
        1.0 - smootherstep(0.14, 0.56, frac),
        smootherstep(0.18, 0.66, frac),
    )
}

/// Outgoing and incoming primary labels use staggered fades.
pub fn button_label_crossfade(t: f32) -> (f32, f32) {
    (
        1.0 - smootherstep(0.08, 0.50, t),
        smootherstep(0.30, 0.88, t),
    )
}

/// Unified tactile optical elevation offset in physical pixels for interactive controls.
///
/// Lifts smoothly up to `+1.0 * scale` on hover, compresses downward to `-0.35 * scale` on press,
/// and returns exact `0.0` at rest (`hover == 0, press == 0`), for `scale <= 0.0`, or for any
/// non-finite input.
pub fn hover_lift_px(hover: f32, press: f32, scale: f32) -> f32 {
    if !hover.is_finite() || !press.is_finite() || !scale.is_finite() || scale <= 0.0 {
        return 0.0;
    }
    let h = hover.clamp(0.0, 1.0);
    let p = press.clamp(0.0, 1.0);
    (h * (1.0 - p) - 0.35 * p) * scale.clamp(0.5, 3.0)
}

#[derive(Clone, Debug, PartialEq)]
pub enum Slot {
    Digit(Spring),
    Static(char),
}

#[derive(Clone, Debug, Default)]
pub struct Roller {
    pub slots: Vec<Slot>,
    last_text: String,
    last_numeric: Option<f64>,
}

fn parse_numeric(text: &str) -> Option<f64> {
    let mut buf = String::with_capacity(text.len());
    for c in text.chars() {
        if c.is_ascii_digit() || c == '.' {
            buf.push(c);
        }
    }
    if buf.is_empty() {
        None
    } else {
        buf.parse::<f64>().ok()
    }
}

impl Roller {
    pub fn set(&mut self, text: &str, animate: bool) {
        if self.last_text == text && !self.slots.is_empty() {
            if !animate {
                self.snap();
            }
            return;
        }
        let next_numeric = parse_numeric(text);
        let snap_mode = !animate
            || self.slots.is_empty()
            || text == "—"
            || self.last_text == "—"
            || self.last_text.is_empty();

        let chars: Vec<char> = text.chars().collect();
        if snap_mode {
            self.slots = chars
                .into_iter()
                .map(|c| match c.to_digit(10) {
                    Some(d) => Slot::Digit(Spring::roll(d as f32)),
                    None => Slot::Static(c),
                })
                .collect();
            self.last_text = text.to_owned();
            self.last_numeric = next_numeric;
            return;
        }

        let is_rate = text.ends_with('%');
        let is_countdown = text.ends_with(" s");
        let decreasing = match (self.last_numeric, next_numeric) {
            (Some(prev), Some(next)) => next < prev,
            _ => false,
        };

        let old_len = self.slots.len();
        let new_len = chars.len();
        let mut next_slots = Vec::with_capacity(new_len);
        for (i, &c) in chars.iter().enumerate() {
            let from_right = new_len - 1 - i;
            let old_slot = old_len
                .checked_sub(1 + from_right)
                .and_then(|idx| self.slots.get(idx));
            match c.to_digit(10) {
                Some(d) => {
                    let new_d = d as i32;
                    if let Some(Slot::Digit(prev_spring)) = old_slot {
                        let mut spring = *prev_spring;
                        if spring.value.abs() > 1000.0 && spring.target.abs() > 1000.0 {
                            let shift = (spring.value / 10.0).trunc() * 10.0;
                            spring.value -= shift;
                            spring.target -= shift;
                        }
                        let old_d = (spring.target.round() as i32).rem_euclid(10);
                        if new_d != old_d {
                            let back_step = (old_d - new_d).rem_euclid(10);
                            let target = if is_rate || (is_countdown && back_step > 5) {
                                let shortest = (new_d - old_d + 4).rem_euclid(10) - 4;
                                spring.target + shortest as f32
                            } else if decreasing {
                                spring.target - back_step as f32
                            } else {
                                spring.target + (new_d - old_d).rem_euclid(10) as f32
                            };
                            spring.set_target(target);
                        }
                        next_slots.push(Slot::Digit(spring));
                    } else {
                        let start = (new_d - 1).max(0) as f32;
                        let mut spring = Spring::roll(start);
                        if new_d as f32 != start {
                            spring.set_target(new_d as f32);
                        }
                        next_slots.push(Slot::Digit(spring));
                    }
                }
                None => next_slots.push(Slot::Static(c)),
            }
        }
        self.slots = next_slots;
        self.last_text = text.to_owned();
        self.last_numeric = next_numeric;
    }

    pub fn snap(&mut self) {
        for slot in &mut self.slots {
            if let Slot::Digit(s) = slot {
                let d = s.target.round().rem_euclid(10.0);
                s.snap(d);
            }
        }
    }

    pub fn step(&mut self, dt: f32) {
        for slot in &mut self.slots {
            if let Slot::Digit(s) = slot {
                s.step(dt);
                if s.settled() {
                    let d = s.target.round().rem_euclid(10.0);
                    s.snap(d);
                }
            }
        }
    }

    pub fn active(&self) -> bool {
        self.slots
            .iter()
            .any(|slot| matches!(slot, Slot::Digit(s) if !s.settled()))
    }

    /// Normalized `[0.0, 1.0]` rolling speed energy across active digit slots for subtle
    /// specular/amber sheen during odometer spins. Exact `0.0` at rest.
    pub fn velocity_energy(&self) -> f32 {
        let mut max_v = 0.0_f32;
        for slot in &self.slots {
            if let Slot::Digit(s) = slot {
                if !s.settled() && s.velocity.is_finite() {
                    max_v = max_v.max(s.velocity.abs());
                }
            }
        }
        if max_v <= 0.0 {
            0.0
        } else {
            (1.0 - (-max_v / 7.5).exp()).clamp(0.0, 1.0)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spring_converges_and_respects_damping_and_velocity() {
        let mut underdamped = Spring::new(0.0, 0.35, 0.65);
        underdamped.set_target(1.0);
        let mut max_val = 0.0_f32;
        for _ in 0..120 {
            underdamped.step(1.0 / 60.0);
            max_val = max_val.max(underdamped.value);
        }
        assert!(max_val > 1.0, "underdamped spring should overshoot: {max_val}");
        assert!(underdamped.settled());
        assert_eq!(underdamped.value, 1.0);
        assert_eq!(underdamped.velocity, 0.0);

        let mut critical = Spring::new(0.0, 0.35, 1.0);
        critical.set_target(1.0);
        let mut crit_max = 0.0_f32;
        for _ in 0..120 {
            critical.step(1.0 / 60.0);
            crit_max = crit_max.max(critical.value);
        }
        assert!(
            crit_max <= 1.0001,
            "critically damped should not overshoot: {crit_max}"
        );
        assert!(critical.settled());
        assert_eq!(critical.value, 1.0);

        let mut overdamped = Spring::new(0.0, 0.35, 1.6);
        overdamped.set_target(1.0);
        let mut over_max = 0.0_f32;
        let mut prev = 0.0_f32;
        for _ in 0..240 {
            overdamped.step(1.0 / 60.0);
            assert!(
                overdamped.value + 1e-6 >= prev,
                "overdamped spring must be monotonic"
            );
            prev = overdamped.value;
            over_max = over_max.max(overdamped.value);
        }
        assert!(over_max <= 1.0001, "overdamped should not overshoot: {over_max}");
        assert!(overdamped.settled());
        assert_eq!(overdamped.value, 1.0);

        let mut interrupted = Spring::snappy(0.0);
        interrupted.set_target(10.0);
        for _ in 0..5 {
            interrupted.step(1.0 / 60.0);
        }
        let v_before = interrupted.velocity;
        assert!(v_before > 0.0);
        interrupted.set_target(2.0);
        assert_eq!(interrupted.velocity, v_before);
    }

    #[test]
    fn analytical_spring_is_dt_invariant_and_matches_closed_form_curve() {
        for zeta in [0.65_f32, 0.999995, 1.0, 1.000005, 1.5] {
            let mut s60 = Spring::new(0.0, 0.36, zeta);
            let mut s120 = Spring::new(0.0, 0.36, zeta);
            let mut s240 = Spring::new(0.0, 0.36, zeta);
            s60.set_target(1.0);
            s120.set_target(1.0);
            s240.set_target(1.0);

            for frame in 1..=20 {
                s60.step(1.0 / 60.0);
                for _ in 0..2 {
                    s120.step(1.0 / 120.0);
                }
                for _ in 0..4 {
                    s240.step(1.0 / 240.0);
                }
                let t = frame as f32 / 60.0;
                let exact = spring_curve(t, 0.36, zeta);
                assert!(
                    (s60.value - s120.value).abs() < 1e-4,
                    "zeta={zeta} frame={frame}: s60={} s120={}",
                    s60.value,
                    s120.value
                );
                assert!(
                    (s60.value - s240.value).abs() < 1e-4,
                    "zeta={zeta} frame={frame}: s60={} s240={}",
                    s60.value,
                    s240.value
                );
                assert!(
                    (s60.value - exact).abs() < 1e-4,
                    "zeta={zeta} frame={frame}: s60={} exact={exact}",
                    s60.value
                );
            }
        }
    }

    #[test]
    fn spring_impulse_presets_and_extreme_dt_are_finite_and_settle() {
        let presets = [
            Spring::snappy(0.0),
            Spring::bouncy(0.0),
            Spring::smooth(0.0),
            Spring::roll(0.0),
            Spring::hover(0.0),
            Spring::press(0.0),
            Spring::elastic(0.0),
            Spring::pulse(0.0),
            Spring::reveal(0.0),
            Spring::pop(0.0),
            Spring::scroll(0.0),
            Spring::sheen(0.0),
            Spring::card(0.0),
        ];
        for mut sp in presets {
            sp.set_target(1.0);
            for _ in 0..180 {
                sp.step(1.0 / 60.0);
                assert!(sp.value.is_finite() && sp.velocity.is_finite());
            }
            assert!(sp.settled(), "preset failed to settle: {sp:?}");
            assert_eq!(sp.value, 1.0);
            assert_eq!(sp.velocity, 0.0);
        }

        // Pop impulse kicks a settled spring into motion and settles cleanly back to rest.
        let mut badge = Spring::pop(1.0);
        assert!(badge.settled());
        badge.impulse(3.8);
        assert!(!badge.settled());
        let mut peak = 1.0_f32;
        for _ in 0..120 {
            badge.step(1.0 / 60.0);
            peak = peak.max(badge.value);
        }
        assert!(peak > 1.05, "impulse should cause upward pop: {peak}");
        assert!(badge.settled());
        assert_eq!(badge.value, 1.0);
        assert_eq!(badge.velocity, 0.0);

        // Non-finite inputs and extreme dt / stiffness stay finite and never explode.
        let mut stiff = Spring::new(0.0, 1e-4, 0.5);
        stiff.set_target(1.0);
        for dt in [0.0, -0.5, 1.0 / 1000.0, 1.0 / 30.0, 5.0, f32::INFINITY] {
            stiff.step(dt);
            assert!(stiff.value.is_finite() && stiff.velocity.is_finite());
        }
        let mut nan_dt = Spring::snappy(0.0);
        nan_dt.set_target(1.0);
        nan_dt.step(f32::NAN);
        assert!(nan_dt.settled() && nan_dt.value == 1.0 && nan_dt.velocity == 0.0);

        let mut bad_state = Spring::snappy(0.0);
        bad_state.value = f32::NAN;
        assert!(!bad_state.settled());
        bad_state.step(1.0 / 60.0);
        assert!(bad_state.settled() && bad_state.value == 0.0 && bad_state.velocity == 0.0);

        let mut guarded = Spring::new(f32::NAN, f32::NAN, f32::NEG_INFINITY);
        guarded.set_target(f32::INFINITY);
        guarded.impulse(f32::NAN);
        assert!(guarded.settled() && guarded.value == 0.0 && guarded.velocity == 0.0);
    }

    #[test]
    fn spring2d_tracks_interrupts_and_settles() {
        let mut spot = Spring2D::new(0.23, 0.72, 0.34, 0.90);
        assert!(spot.settled());
        assert_eq!(spot.value(), (0.23, 0.72));

        spot.set_target(0.75, 0.40);
        assert!(!spot.settled());
        for _ in 0..8 {
            spot.step(1.0 / 120.0);
        }
        let vx = spot.x.velocity;
        let vy = spot.y.velocity;
        assert!(vx > 0.0 && vy < 0.0);

        // Interrupt mid-flight: velocity must be preserved on both axes.
        spot.set_target(0.23, 0.72);
        assert_eq!(spot.x.velocity, vx);
        assert_eq!(spot.y.velocity, vy);

        for _ in 0..180 {
            spot.step(1.0 / 60.0);
        }
        assert!(spot.settled());
        assert_eq!(spot.value(), (0.23, 0.72));

        spot.snap(0.5, 0.5);
        assert!(spot.settled());
        assert_eq!(spot.value(), (0.5, 0.5));
    }

    #[test]
    fn safe_powf_and_smooth_steps_handle_all_boundaries() {
        assert_eq!(safe_powf(0.0, 0.0), 1.0);
        assert_eq!(safe_powf(-0.0, 0.0), 1.0);
        assert_eq!(safe_powf(0.0, 2.0), 0.0);
        assert_eq!(safe_powf(0.0, -1.0), 0.0);
        assert_eq!(safe_powf(-0.5, 1.16), 0.0);
        assert_eq!(safe_powf(-2.0, 0.5), 0.0);
        assert_eq!(safe_powf(f32::NAN, 2.0), 0.0);
        assert_eq!(safe_powf(2.0, f32::NAN), 0.0);
        assert_eq!(safe_powf(2.0, f32::INFINITY), 0.0);
        assert_eq!(safe_powf(1e30, 10.0), 0.0);
        assert!((safe_powf(0.25, 0.5) - 0.5).abs() < 1e-6);

        assert_eq!(smoothstep(0.0, 1.0, -0.5), 0.0);
        assert_eq!(smoothstep(0.0, 1.0, 0.0), 0.0);
        assert!((smoothstep(0.0, 1.0, 0.5) - 0.5).abs() < 1e-6);
        assert_eq!(smoothstep(0.0, 1.0, 1.0), 1.0);
        assert_eq!(smoothstep(0.0, 1.0, 1.5), 1.0);
        assert_eq!(smoothstep(1.0, 0.0, 1.0), 0.0);
        assert_eq!(smoothstep(1.0, 0.0, 0.0), 1.0);
        assert!((smoothstep(1.0, 0.0, 0.5) - 0.5).abs() < 1e-6);
        assert_eq!(smoothstep(0.5, 0.5, 0.4), 0.0);
        assert_eq!(smoothstep(0.5, 0.5, 0.5), 1.0);
        assert_eq!(smoothstep(f32::NAN, 1.0, 0.5), 0.0);
        assert_eq!(smoothstep(0.0, f32::INFINITY, 0.5), 0.0);

        assert_eq!(smootherstep(0.0, 1.0, -0.2), 0.0);
        assert_eq!(smootherstep(0.0, 1.0, 0.0), 0.0);
        assert!((smootherstep(0.0, 1.0, 0.5) - 0.5).abs() < 1e-6);
        assert_eq!(smootherstep(0.0, 1.0, 1.0), 1.0);
        assert_eq!(smootherstep(0.0, 1.0, 1.2), 1.0);
        assert_eq!(smootherstep(100.0, 68.0, 100.0), 0.0);
        assert_eq!(smootherstep(100.0, 68.0, 68.0), 1.0);
        assert!((smootherstep(100.0, 68.0, 84.0) - 0.5).abs() < 1e-6);
        assert_eq!(smootherstep(0.0, 1.0, f32::NAN), 0.0);
    }

    #[test]
    fn anticipation_flight_tilt_and_reveal_wave_match_choreography() {
        // anticipation_dip: exact 0 outside (0, 0.12), peaks at 1.0 around 0.048.
        assert_eq!(anticipation_dip(-0.1), 0.0);
        assert_eq!(anticipation_dip(0.0), 0.0);
        assert_eq!(anticipation_dip(0.12), 0.0);
        assert_eq!(anticipation_dip(0.5), 0.0);
        assert_eq!(anticipation_dip(f32::NAN), 0.0);
        let peak_ant = anticipation_dip(0.048);
        assert!((peak_ant - 1.0).abs() < 1e-4, "peak_ant={peak_ant}");
        for i in 1..12 {
            let v = anticipation_dip(i as f32 * 0.01);
            assert!(v > 0.0 && v <= 1.0);
        }

        // flight_tilt: exact 0 at <=0, 0.52, >=1; positive climb, negative brace.
        assert_eq!(flight_tilt(-0.1), 0.0);
        assert_eq!(flight_tilt(0.0), 0.0);
        assert_eq!(flight_tilt(1.0), 0.0);
        assert_eq!(flight_tilt(1.5), 0.0);
        assert_eq!(flight_tilt(f32::NAN), 0.0);
        assert!(flight_tilt(0.52).abs() < 1e-6);
        let climb = flight_tilt(0.22);
        let brace = flight_tilt(0.75);
        assert!(climb > 0.20 && climb < 0.30, "climb={climb}");
        assert!(brace < -0.08 && brace > -0.18, "brace={brace}");

        // reveal_wave: monotonic critically-damped radius 0->1, bell rim_glow 0->1->0.
        assert_eq!(reveal_wave(0.0, 0.38), (0.0, 0.0));
        assert_eq!(reveal_wave(-0.1, 0.38), (0.0, 0.0));
        assert_eq!(reveal_wave(0.38, 0.38), (1.0, 0.0));
        assert_eq!(reveal_wave(0.80, 0.38), (1.0, 0.0));
        assert_eq!(reveal_wave(0.1, 0.0), (0.0, 0.0));
        assert_eq!(reveal_wave(f32::NAN, 0.38), (0.0, 0.0));
        let mut prev_r = 0.0_f32;
        for i in 1..=20 {
            let t = 0.38 * (i as f32 / 20.0);
            let (r, glow) = reveal_wave(t, 0.38);
            assert!(r >= prev_r && r <= 1.0, "non-monotonic radius at i={i}: {prev_r} -> {r}");
            assert!((0.0..=1.0).contains(&glow));
            prev_r = r;
        }
        let (mid_r, mid_glow) = reveal_wave(0.19, 0.38);
        assert!(mid_r > 0.70 && mid_r < 0.92, "mid_r={mid_r}");
        assert!((mid_glow - 1.0).abs() < 1e-5, "mid_glow={mid_glow}");
    }

    #[test]
    fn rubber_band_is_odd_monotonic_and_bounded() {
        let dim = 48.0;
        let mut prev = 0.0;
        for x in [1.0, 10.0, 50.0, 200.0, 1000.0] {
            let y = rubber_band(x, dim);
            assert!(y > prev && y < dim, "rubber_band({x}) = {y}");
            assert!((rubber_band(-x, dim) + y).abs() < 1e-6);
            prev = y;
        }
        assert_eq!(rubber_band(0.0, dim), 0.0);
        assert_eq!(rubber_band(f32::NAN, dim), 0.0);
        assert_eq!(rubber_band(10.0, f32::INFINITY), 0.0);
    }

    #[test]
    fn v2_presets_settle_cleanly_with_expected_damping_feel() {
        // Tuned press (0.16, 0.78) has crisp subtle tactile rebound and settles well within budget.
        let mut press = Spring::press(0.0);
        press.set_target(1.0);
        let mut press_max = 0.0_f32;
        for _ in 0..60 {
            press.step(1.0 / 60.0);
            press_max = press_max.max(press.value);
        }
        assert!(press_max > 1.005 && press_max < 1.06, "press_max={press_max}");
        assert!(press.settled());
        assert_eq!(press.value, 1.0);
        assert_eq!(press.velocity, 0.0);

        // Scroll, sheen, and card are high-damping smooth glides that settle cleanly to exact rest.
        for (name, mut sp) in [
            ("scroll", Spring::scroll(0.0)),
            ("sheen", Spring::sheen(0.0)),
            ("card", Spring::card(0.0)),
        ] {
            sp.set_target(1.0);
            let mut max_v = 0.0_f32;
            for _ in 0..120 {
                sp.step(1.0 / 60.0);
                assert!(sp.value.is_finite() && sp.velocity.is_finite());
                max_v = max_v.max(sp.value);
            }
            assert!(max_v <= 1.005, "{name} should not visibly overshoot: {max_v}");
            assert!(sp.settled(), "{name} failed to settle: {sp:?}");
            assert_eq!(sp.value, 1.0);
            assert_eq!(sp.velocity, 0.0);
        }

        // Inertial wheel scroll with velocity impulse glides smoothly and settles cleanly.
        let mut wheel = Spring::scroll(120.0);
        wheel.set_target(240.0);
        wheel.impulse(180.0);
        assert!(!wheel.settled());
        for _ in 0..180 {
            wheel.step(1.0 / 60.0);
            assert!(wheel.value.is_finite() && wheel.velocity.is_finite());
        }
        assert!(wheel.settled());
        assert_eq!(wheel.value, 240.0);
        assert_eq!(wheel.velocity, 0.0);

        // Rounding at long scroll offsets must not keep the idle window awake.
        for hz in [144, 240, 360] {
            let mut wheel = Spring::scroll(2762.);
            wheel.set_target(2512.4);
            wheel.impulse(-249.6 * 1.6);
            for _ in 0..hz * 2 {
                wheel.step(1. / hz as f32);
            }
            assert_eq!(wheel.value, wheel.target);
            assert_eq!(wheel.velocity, 0.);
        }
    }

    #[test]
    fn volume_squash_scale_preserves_volume_and_guards_boundaries() {
        assert_eq!(volume_squash_scale(0.0), (1.0, 1.0));
        assert_eq!(volume_squash_scale(-0.0), (1.0, 1.0));
        assert_eq!(volume_squash_scale(f32::NAN), (1.0, 1.0));
        assert_eq!(volume_squash_scale(f32::INFINITY), (1.0, 1.0));
        assert_eq!(volume_squash_scale(f32::NEG_INFINITY), (1.0, 1.0));

        // Positive squash compresses Y and widens X while preserving sx^2 * sy ≈ 1.
        let (sx_sq, sy_sq) = volume_squash_scale(0.8);
        assert!(sy_sq < 1.0 && sx_sq > 1.0);
        assert!((sx_sq * sx_sq * sy_sq - 1.0).abs() < 1e-5);

        // Negative squash stretches Y and narrows X while preserving sx^2 * sy ≈ 1.
        let (sx_st, sy_st) = volume_squash_scale(-0.35);
        assert!(sy_st > 1.0 && sx_st < 1.0);
        assert!((sx_st * sx_st * sy_st - 1.0).abs() < 1e-5);

        // Extreme inputs stay strictly within clamped bounds and remain finite.
        for s in [-100.0_f32, -2.0, -0.5, 0.5, 1.0, 2.0, 100.0] {
            let (sx, sy) = volume_squash_scale(s);
            assert!((0.86..=1.22).contains(&sx), "sx out of bounds for {s}: {sx}");
            assert!((0.72..=1.28).contains(&sy), "sy out of bounds for {s}: {sy}");
            assert!((sx * sx * sy - 1.0).abs() < 1e-4, "volume drift for {s}: sx={sx} sy={sy}");
        }
    }

    #[test]
    fn platform_rise_curve_rises_buoyantly_from_below_and_settles_exact() {
        assert_eq!(platform_rise_curve(-0.2), (1.0, 0.0));
        assert_eq!(platform_rise_curve(0.0), (1.0, 0.0));
        assert_eq!(platform_rise_curve(1.0), (0.0, 1.0));
        assert_eq!(platform_rise_curve(1.5), (0.0, 1.0));
        assert_eq!(platform_rise_curve(f32::NAN), (1.0, 0.0));
        assert_eq!(platform_rise_curve(f32::NEG_INFINITY), (1.0, 0.0));
        assert_eq!(platform_rise_curve(f32::INFINITY), (0.0, 1.0));

        let mut min_offset = 1.0_f32;
        let mut prev_opacity = 0.0_f32;
        for i in 1..100 {
            let p = i as f32 / 100.0;
            let (offset, opacity) = platform_rise_curve(p);
            assert!(offset.is_finite() && opacity.is_finite());
            assert!(
                (-0.08..=1.0).contains(&offset),
                "offset out of range at p={p}: {offset}"
            );
            assert!(
                opacity >= prev_opacity - 1e-6 && opacity <= 1.0,
                "opacity not monotonic at p={p}: {prev_opacity} -> {opacity}"
            );
            min_offset = min_offset.min(offset);
            prev_opacity = opacity;
        }
        // Underdamped zeta=0.76 produces a gentle buoyant overshoot (< 0) before settling at 0.
        assert!(
            min_offset < -0.01 && min_offset > -0.06,
            "expected gentle buoyant settle: {min_offset}"
        );
        // Fully opaque once past 0.52.
        assert_eq!(platform_rise_curve(0.52).1, 1.0);
    }

    #[test]
    fn scroll_rubber_band_is_identity_inside_bounds_and_damped_outside() {
        let max_scroll = 240.0;
        let viewport_h = 200.0; // dim = 28.0
        let dim = 28.0;

        for v in [0.0_f32, 12.5, 120.0, 239.9, 240.0] {
            assert_eq!(scroll_rubber_band(v, max_scroll, viewport_h), v);
        }

        // Overscroll past top (< 0) is strictly bounded in (-dim, 0) and monotonic.
        let mut prev_neg = 0.0_f32;
        for v in [-5.0_f32, -25.0, -100.0, -1000.0] {
            let y = scroll_rubber_band(v, max_scroll, viewport_h);
            assert!(y < prev_neg && y > -dim, "top overscroll({v}) = {y}");
            prev_neg = y;
        }

        // Overscroll past bottom (> max_scroll) is strictly bounded in (max_scroll, max_scroll + dim).
        let mut prev_pos = max_scroll;
        for excess in [5.0_f32, 25.0, 100.0, 1000.0] {
            let y = scroll_rubber_band(max_scroll + excess, max_scroll, viewport_h);
            assert!(
                y > prev_pos && y < max_scroll + dim,
                "bottom overscroll(+{excess}) = {y}"
            );
            prev_pos = y;
        }

        // Viewport dim clamps to [12.0, 36.0].
        assert!(scroll_rubber_band(-10_000.0, 100.0, 10.0) > -12.0);
        assert!(scroll_rubber_band(-10_000.0, 100.0, 1000.0) > -36.0);
        assert!(scroll_rubber_band(-10_000.0, 100.0, 1000.0) < -30.0);

        // Non-scrollable list (max_scroll == 0) still rubber-bands symmetrically around 0.
        let pos = scroll_rubber_band(40.0, 0.0, 200.0);
        let neg = scroll_rubber_band(-40.0, 0.0, 200.0);
        assert!(pos > 0.0 && pos < dim);
        assert!((pos + neg).abs() < 1e-6);

        // Non-finite guards.
        assert_eq!(scroll_rubber_band(f32::NAN, max_scroll, viewport_h), 0.0);
        assert_eq!(scroll_rubber_band(f32::INFINITY, max_scroll, viewport_h), 0.0);
        assert!(scroll_rubber_band(50.0, f32::NAN, viewport_h).is_finite());
        assert!(scroll_rubber_band(-50.0, max_scroll, f32::NAN).is_finite());
    }

    #[test]
    fn roller_rolls_odometer_from_nine_to_ten_with_velocity_energy() {
        let mut roller = Roller::default();
        assert_eq!(roller.velocity_energy(), 0.0);
        roller.set("9", false);
        assert!(!roller.active());
        assert_eq!(roller.velocity_energy(), 0.0);

        roller.set("10", true);
        assert!(roller.active());
        assert_eq!(roller.slots.len(), 2);
        match (&roller.slots[0], &roller.slots[1]) {
            (Slot::Digit(tens), Slot::Digit(ones)) => {
                assert_eq!(tens.value, 0.0);
                assert_eq!(tens.target, 1.0);
                assert_eq!(ones.value, 9.0);
                assert_eq!(ones.target, 10.0);
            }
            other => panic!("unexpected slots: {other:?}"),
        }

        let mut max_energy = 0.0_f32;
        for _ in 0..120 {
            roller.step(1.0 / 60.0);
            let e = roller.velocity_energy();
            assert!((0.0..=1.0).contains(&e));
            max_energy = max_energy.max(e);
        }
        assert!(max_energy > 0.5, "expected noticeable spin energy: {max_energy}");
        assert!(!roller.active());
        assert_eq!(roller.velocity_energy(), 0.0);
        let displayed: String = roller
            .slots
            .iter()
            .map(|slot| match slot {
                Slot::Digit(s) => {
                    char::from_digit((s.value.floor() as i32).rem_euclid(10) as u32, 10).unwrap()
                }
                Slot::Static(c) => *c,
            })
            .collect();
        assert_eq!(displayed, "10");
    }

    #[test]
    fn roller_rate_takes_shortest_path_without_overshoot_and_preserves_velocity() {
        let mut roller = Roller::default();
        roller.set("90.9%", false);
        roller.set("91.7%", true);
        match &roller.slots[3] {
            Slot::Digit(tenths) => {
                assert_eq!(tenths.target, 7.0, "9 -> 7 should roll backward by 2");
            }
            other => panic!("expected tenths digit, got {other:?}"),
        }
        let mut min_val = 9.0_f32;
        for _ in 0..120 {
            roller.step(1.0 / 60.0);
            if let Slot::Digit(tenths) = &roller.slots[3] {
                min_val = min_val.min(tenths.value);
            }
        }
        assert!(
            min_val >= 6.999,
            "roller should not noticeably overshoot: {min_val}"
        );
        assert!(!roller.active());
        assert_eq!(roller.velocity_energy(), 0.0);

        // Mid-roll interrupt preserves slot velocity cleanly.
        roller.set("95.0%", true);
        for _ in 0..3 {
            roller.step(1.0 / 60.0);
        }
        let v_before = match &roller.slots[1] {
            Slot::Digit(ones) => ones.velocity,
            other => panic!("expected ones digit, got {other:?}"),
        };
        assert!(v_before > 0.0);
        roller.set("93.0%", true);
        let v_after = match &roller.slots[1] {
            Slot::Digit(ones) => ones.velocity,
            other => panic!("expected ones digit, got {other:?}"),
        };
        assert_eq!(v_after, v_before);
        for _ in 0..120 {
            roller.step(1.0 / 60.0);
        }
        assert!(!roller.active());
        assert_eq!(roller.velocity_energy(), 0.0);
    }

    #[test]
    fn roller_respects_reduced_motion_and_handles_countdown_elapsed_and_rapid_wrap() {
        let mut roller = Roller::default();
        roller.set("—", true);
        assert!(!roller.active());
        assert_eq!(roller.velocity_energy(), 0.0);

        // Reduced motion (animate = false) snaps immediately with zero residual activity.
        roller.set("42", false);
        assert!(!roller.active());
        assert_eq!(roller.velocity_energy(), 0.0);
        roller.set("128", false);
        assert!(!roller.active());
        assert_eq!(roller.velocity_energy(), 0.0);

        // Countdown and HH:MM:SS elapsed transitions settle cleanly.
        let mut cd = Roller::default();
        cd.set("3.0 s", false);
        cd.set("2.9 s", true);
        assert!(cd.active());
        for _ in 0..120 {
            cd.step(1.0 / 60.0);
        }
        assert!(!cd.active());
        assert_eq!(cd.velocity_energy(), 0.0);

        let mut clock = Roller::default();
        clock.set("00:00:59", false);
        clock.set("00:01:00", true);
        assert!(clock.active());
        for _ in 0..120 {
            clock.step(1.0 / 60.0);
        }
        assert!(!clock.active());
        assert_eq!(clock.velocity_energy(), 0.0);

        // Rapid continuous increments exceeding 1000 wrap cleanly without losing precision.
        let mut rapid = Roller::default();
        rapid.set("0", false);
        for n in 1..=1205 {
            rapid.set(&n.to_string(), true);
            rapid.step(1.0 / 240.0);
        }
        for _ in 0..180 {
            rapid.step(1.0 / 60.0);
        }
        assert!(!rapid.active());
        assert_eq!(rapid.velocity_energy(), 0.0);
        let displayed: String = rapid
            .slots
            .iter()
            .map(|slot| match slot {
                Slot::Digit(s) => {
                    char::from_digit((s.value.round() as i32).rem_euclid(10) as u32, 10).unwrap()
                }
                Slot::Static(c) => *c,
            })
            .collect();
        assert_eq!(displayed, "1205");
    }

    #[test]
    fn spring_curve_starts_at_zero_and_settles_near_one() {
        assert_eq!(spring_curve(0.0, 0.45, 0.78), 0.0);
        assert_eq!(spring_curve(f32::NAN, 0.45, 0.78), 0.0);
        assert_eq!(spring_curve(0.5, f32::NAN, 0.78), 0.0);
        let settled = spring_curve(5.0, 0.45, 0.78);
        assert!((settled - 1.0).abs() < 1e-4, "settled={settled}");
        let over_settled = spring_curve(5.0, 0.45, 1.5);
        assert!((over_settled - 1.0).abs() < 1e-4, "over_settled={over_settled}");
    }

    #[test]
    fn landing_squash_and_tile_dip_peak_rebound_and_settle() {
        assert_eq!(landing_squash(0.0), 0.0);
        assert_eq!(landing_squash(0.36), 0.0);
        assert_eq!(landing_squash(f32::NAN), 0.0);
        let peak_sq = landing_squash(0.047);
        let rebound_sq = landing_squash(0.175);
        assert!(peak_sq > 0.92 && peak_sq <= 1.05, "peak_sq={peak_sq}");
        assert!(rebound_sq < -0.10, "rebound_sq={rebound_sq}");

        assert_eq!(tile_dip_curve(0.0), 0.0);
        assert_eq!(tile_dip_curve(0.38), 0.0);
        assert_eq!(tile_dip_curve(f32::NAN), 0.0);
        let peak_dip = tile_dip_curve(0.050);
        let rebound_dip = tile_dip_curve(0.205);
        assert!(peak_dip > 0.92 && peak_dip <= 1.05, "peak_dip={peak_dip}");
        assert!(rebound_dip < -0.05, "rebound_dip={rebound_dip}");
    }

    #[test]
    fn cubic_easings_are_bounded_monotonic_and_finite_guarded() {
        assert_eq!(ease_out_cubic(0.0), 0.0);
        assert_eq!(ease_out_cubic(1.0), 1.0);
        assert_eq!(ease_out_cubic(-1.0), 0.0);
        assert_eq!(ease_out_cubic(2.0), 1.0);
        assert_eq!(ease_out_cubic(f32::NAN), 0.0);
        assert_eq!(ease_out_cubic(f32::INFINITY), 0.0);
        assert_eq!(ease_out_cubic(f32::NEG_INFINITY), 0.0);
        assert!((ease_out_cubic(0.5) - 0.875).abs() < 1e-6);

        assert_eq!(ease_in_out_cubic(0.0), 0.0);
        assert_eq!(ease_in_out_cubic(0.5), 0.5);
        assert_eq!(ease_in_out_cubic(1.0), 1.0);
        assert_eq!(ease_in_out_cubic(-0.5), 0.0);
        assert_eq!(ease_in_out_cubic(1.5), 1.0);
        assert_eq!(ease_in_out_cubic(f32::NAN), 0.0);
        assert_eq!(ease_in_out_cubic(f32::INFINITY), 0.0);
        assert_eq!(ease_in_out_cubic(f32::NEG_INFINITY), 0.0);

        let mut prev_out = 0.0;
        let mut prev_in_out = 0.0;
        for i in 0..=20 {
            let t = i as f32 / 20.0;
            let o = ease_out_cubic(t);
            let io = ease_in_out_cubic(t);
            assert!(o >= prev_out && o <= 1.0);
            assert!(io >= prev_in_out && io <= 1.0);
            prev_out = o;
            prev_in_out = io;
        }
    }

    #[test]
    fn charge_coil_saturates_monotonically_and_guards_invalid_inputs() {
        assert_eq!(charge_coil(0.0), 0.0);
        assert_eq!(charge_coil(-0.25), 0.0);
        assert_eq!(charge_coil(f32::NAN), 0.0);
        assert_eq!(charge_coil(f32::INFINITY), 0.0);
        assert_eq!(charge_coil(f32::NEG_INFINITY), 0.0);

        let mut prev = 0.0;
        for hold in [0.1, 0.25, 0.5, 1.0, 2.0, 5.0] {
            let v = charge_coil(hold);
            assert!(v > prev && v <= 1.0, "charge_coil({hold}) = {v}");
            prev = v;
        }
        assert!((charge_coil(0.5) - (1.0 - (-0.95_f32).exp())).abs() < 1e-6);
    }

    #[test]
    fn breath_wave_oscillates_in_unit_interval_and_guards_bad_inputs() {
        assert_eq!(breath_wave(0.0, 2.0), 0.0);
        assert!((breath_wave(1.0, 2.0) - 1.0).abs() < 1e-6);
        assert!(breath_wave(2.0, 2.0).abs() < 1e-6);
        assert!((breath_wave(0.5, 2.0) - 0.5).abs() < 1e-6);

        assert_eq!(breath_wave(0.5, 0.0), 1.0);
        assert_eq!(breath_wave(0.5, -1.5), 1.0);
        assert_eq!(breath_wave(f32::NAN, 2.0), 1.0);
        assert_eq!(breath_wave(1.0, f32::NAN), 1.0);
        assert_eq!(breath_wave(f32::INFINITY, 2.0), 1.0);
        assert_eq!(breath_wave(1.0, f32::INFINITY), 1.0);
        assert_eq!(breath_wave(f32::MAX, 1e-30), 1.0);
    }

    #[test]
    fn impact_ring_curve_expands_fades_and_guards_boundaries() {
        assert_eq!(impact_ring_curve(0.0, 0.5), (0.0, 0.0));
        assert_eq!(impact_ring_curve(-0.1, 0.5), (0.0, 0.0));
        assert_eq!(impact_ring_curve(0.5, 0.5), (0.0, 0.0));
        assert_eq!(impact_ring_curve(0.8, 0.5), (0.0, 0.0));
        assert_eq!(impact_ring_curve(0.2, 0.0), (0.0, 0.0));
        assert_eq!(impact_ring_curve(0.2, -0.5), (0.0, 0.0));
        assert_eq!(impact_ring_curve(f32::NAN, 0.5), (0.0, 0.0));
        assert_eq!(impact_ring_curve(0.2, f32::NAN), (0.0, 0.0));
        assert_eq!(impact_ring_curve(f32::INFINITY, 0.5), (0.0, 0.0));
        assert_eq!(impact_ring_curve(0.2, f32::INFINITY), (0.0, 0.0));

        let (r1, a1) = impact_ring_curve(0.1, 0.5);
        let (r2, a2) = impact_ring_curve(0.25, 0.5);
        let (r3, a3) = impact_ring_curve(0.45, 0.5);
        assert!(r1 > 0.0 && r1 < r2 && r2 < r3 && r3 <= 1.0);
        assert!(a1 <= 1.0 && a1 > a2 && a2 > a3 && a3 > 0.0);
    }

    #[test]
    fn ballistic_lift_and_ribbon_retract_alpha_match_stage_v3_contract() {
        // ballistic_lift: exact 0 outside (0, 1), unimodal peak at 1.0 near f ≈ 0.463.
        assert_eq!(ballistic_lift(-0.2), 0.0);
        assert_eq!(ballistic_lift(0.0), 0.0);
        assert_eq!(ballistic_lift(1.0), 0.0);
        assert_eq!(ballistic_lift(1.5), 0.0);
        assert_eq!(ballistic_lift(f32::NAN), 0.0);
        assert_eq!(ballistic_lift(f32::INFINITY), 0.0);
        assert_eq!(ballistic_lift(f32::NEG_INFINITY), 0.0);

        let peak_f = safe_powf(0.5, 1.0 / 0.90);
        let peak = ballistic_lift(peak_f);
        assert!((peak - 1.0).abs() < 1e-5, "peak={peak} at f={peak_f}");
        assert!(ballistic_lift(0.5) > 0.99, "apex hang at 0.5 should stay near 1.0");

        let mut prev = 0.0_f32;
        for i in 1..46 {
            let v = ballistic_lift(i as f32 / 100.0);
            assert!(v > prev && v <= 1.0, "climb not monotonic at {i}: {prev} -> {v}");
            prev = v;
        }
        let mut prev_desc = 1.0_f32;
        for i in 47..100 {
            let v = ballistic_lift(i as f32 / 100.0);
            assert!(v < prev_desc && v > 0.0, "descent not monotonic at {i}: {prev_desc} -> {v}");
            prev_desc = v;
        }

        // ribbon_retract_alpha: 1.0 at <=0, smooth (1 - t)^1.45 decay across (0, dur), 0.0 at >=dur.
        assert_eq!(ribbon_retract_alpha(0.0, 0.16), 1.0);
        assert_eq!(ribbon_retract_alpha(-0.05, 0.16), 1.0);
        assert_eq!(ribbon_retract_alpha(0.16, 0.16), 0.0);
        assert_eq!(ribbon_retract_alpha(0.30, 0.16), 0.0);
        assert_eq!(ribbon_retract_alpha(0.05, 0.0), 0.0);
        assert_eq!(ribbon_retract_alpha(0.05, -0.16), 0.0);
        assert_eq!(ribbon_retract_alpha(f32::NAN, 0.16), 0.0);
        assert_eq!(ribbon_retract_alpha(0.05, f32::NAN), 0.0);
        assert_eq!(ribbon_retract_alpha(f32::INFINITY, 0.16), 0.0);
        assert_eq!(ribbon_retract_alpha(f32::NEG_INFINITY, 0.16), 0.0);
        assert_eq!(ribbon_retract_alpha(0.05, f32::INFINITY), 0.0);

        let expected_mid = safe_powf(0.5, 1.45);
        assert!((ribbon_retract_alpha(0.08, 0.16) - expected_mid).abs() < 1e-6);
        assert!(ribbon_retract_alpha(0.06, 0.16) > 0.45);
        let mut prev_a = 1.0_f32;
        for i in 1..16 {
            let a = ribbon_retract_alpha(i as f32 * 0.01, 0.16);
            assert!(a < prev_a && a > 0.0, "alpha not strictly decreasing at {i}: {prev_a} -> {a}");
            prev_a = a;
        }
    }

    #[test]
    fn spring_settled_scales_for_long_scroll_and_guards_non_finite() {
        // Long scroll target scales tolerance by sqrt(target) for subpixel rest without jitter.
        let mut far = Spring::scroll(2500.0);
        far.value = 2500.02; // 0.02px < 1e-3 * sqrt(2500) = 0.05px
        far.velocity = 0.05; // 0.05px/s < 2e-3 * sqrt(2500) = 0.10px/s
        assert!(far.settled());

        // Unit spring keeps strict 1e-3 / 2e-3 rest threshold.
        let mut unit = Spring::snappy(1.0);
        unit.value = 1.002;
        assert!(!unit.settled());

        // Explicit finite guards on value, velocity, and target.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut s1 = Spring::snappy(0.0);
            s1.value = bad;
            assert!(!s1.settled());

            let mut s2 = Spring::snappy(0.0);
            s2.velocity = bad;
            assert!(!s2.settled());

            let mut s3 = Spring::snappy(0.0);
            s3.target = bad;
            assert!(!s3.settled());
        }
    }

    #[test]
    fn cylinder_shade_factor_has_key_peak_specular_ridge_and_right_bounce() {
        assert_eq!(cylinder_shade_factor(f32::NAN), (0.5, 0.0));
        assert_eq!(cylinder_shade_factor(f32::INFINITY), (0.5, 0.0));
        assert_eq!(cylinder_shade_factor(f32::NEG_INFINITY), (0.5, 0.0));

        for i in 0..=32 {
            let theta = -PI + PI * (i as f32 / 32.0);
            let (diff, spec) = cylinder_shade_factor(theta);
            assert!(diff.is_finite() && (0.0..=1.0).contains(&diff));
            assert!(spec.is_finite() && (0.0..=1.0).contains(&spec));
        }

        let (diff_left, spec_left) = cylinder_shade_factor(-PI);
        let (diff_key, spec_key) = cylinder_shade_factor(-2.18);
        let (diff_center, spec_center) = cylinder_shade_factor(-PI * 0.5);
        let (diff_right, spec_right) = cylinder_shade_factor(-0.22);
        let (diff_far_right, _) = cylinder_shade_factor(0.0);

        // Key zone is brightest diffuse and strong specular; falls off across front to right shadow.
        assert!(diff_key > diff_left && diff_key > diff_center && diff_center > diff_right);
        assert!(diff_key > 0.90, "diff_key={diff_key}");
        assert!(spec_key > 0.90, "spec_key={spec_key}");
        assert!(spec_key > spec_left && spec_key > spec_center);
        assert!(spec_right < 0.01, "shadow side should have no key specular: {spec_right}");
        // Right bounce lifts far right above deep shadow floor (0.04 + 0.073 ≈ 0.113 -> >0.20).
        assert!(diff_far_right > 0.20 && diff_far_right < 0.35, "diff_far_right={diff_far_right}");
    }

    #[test]
    fn roller_handoff_alpha_separates_cleanly_at_midpoint_and_guards_boundaries() {
        assert_eq!(roller_handoff_alpha(-0.5), (1.0, 0.0));
        assert_eq!(roller_handoff_alpha(0.0), (1.0, 0.0));
        assert_eq!(roller_handoff_alpha(1.0), (0.0, 1.0));
        assert_eq!(roller_handoff_alpha(1.5), (0.0, 1.0));
        assert_eq!(roller_handoff_alpha(f32::NAN), (1.0, 0.0));
        assert_eq!(roller_handoff_alpha(f32::INFINITY), (1.0, 0.0));
        assert_eq!(roller_handoff_alpha(f32::NEG_INFINITY), (1.0, 0.0));

        // Zero ghosted blink trough at frac=0.40 and crisp separation at midpoint frac=0.50.
        let (out_40, in_40) = roller_handoff_alpha(0.40);
        assert!(out_40 > 0.25 && in_40 > 0.38, "out_40={out_40} in_40={in_40}");
        let (out_mid, in_mid) = roller_handoff_alpha(0.50);
        assert!(out_mid < 0.05, "outgoing should be nearly gone at frac=0.5: {out_mid}");
        assert!(in_mid > 0.75 && in_mid < 0.85, "in_mid={in_mid}");

        // Exact window endpoints.
        assert_eq!(roller_handoff_alpha(0.14), (1.0, 0.0));
        assert_eq!(roller_handoff_alpha(0.56).0, 0.0);
        assert_eq!(roller_handoff_alpha(0.18).1, 0.0);
        assert_eq!(roller_handoff_alpha(0.66), (0.0, 1.0));

        // Monotonicity and continuous legibility (no blank trough) across [0.0, 1.0].
        let mut prev_out = 1.0_f32;
        let mut prev_in = 0.0_f32;
        for i in 0..=100 {
            let f = i as f32 / 100.0;
            let (o, inc) = roller_handoff_alpha(f);
            assert!((0.0..=1.0).contains(&o) && (0.0..=1.0).contains(&inc));
            assert!(o.max(inc) > 0.34, "opacity trough too dim at f={f}: out={o} in={inc}");
            assert!(o <= prev_out + 1e-6, "outgoing increased at f={f}: {prev_out} -> {o}");
            assert!(inc >= prev_in - 1e-6, "incoming decreased at f={f}: {prev_in} -> {inc}");
            prev_out = o;
            prev_in = inc;
        }
    }

    #[test]
    fn button_label_crossfade_is_monotonic_finite_guarded_and_cleanly_separated() {
        assert_eq!(button_label_crossfade(-0.5), (1.0, 0.0));
        assert_eq!(button_label_crossfade(0.0), (1.0, 0.0));
        assert_eq!(button_label_crossfade(1.0), (0.0, 1.0));
        assert_eq!(button_label_crossfade(1.5), (0.0, 1.0));
        assert_eq!(button_label_crossfade(f32::NAN), (1.0, 0.0));
        assert_eq!(button_label_crossfade(f32::INFINITY), (1.0, 0.0));
        assert_eq!(button_label_crossfade(f32::NEG_INFINITY), (1.0, 0.0));

        // Exact window endpoints and midpoint separation.
        assert_eq!(button_label_crossfade(0.08), (1.0, 0.0));
        assert_eq!(button_label_crossfade(0.30).1, 0.0);
        let (out_mid, in_mid) = button_label_crossfade(0.50);
        assert_eq!(out_mid, 0.0);
        assert!(in_mid > 0.20 && in_mid < 0.35, "in_mid={in_mid}");
        assert_eq!(button_label_crossfade(0.88), (0.0, 1.0));

        // Monotonicity across [0.0, 1.0].
        let mut prev_out = 1.0_f32;
        let mut prev_in = 0.0_f32;
        for i in 0..=100 {
            let t = i as f32 / 100.0;
            let (o, inc) = button_label_crossfade(t);
            assert!((0.0..=1.0).contains(&o) && (0.0..=1.0).contains(&inc));
            assert!(o <= prev_out + 1e-6, "outgoing increased at t={t}: {prev_out} -> {o}");
            assert!(inc >= prev_in - 1e-6, "incoming decreased at t={t}: {prev_in} -> {inc}");
            prev_out = o;
            prev_in = inc;
        }
    }

    #[test]
    fn hover_lift_px_is_uniform_bounded_and_finite_guarded() {
        assert_eq!(hover_lift_px(0.0, 0.0, 1.0), 0.0);
        assert_eq!(hover_lift_px(1.0, 0.0, 0.0), 0.0);
        assert_eq!(hover_lift_px(1.0, 0.0, -1.5), 0.0);
        assert_eq!(hover_lift_px(f32::NAN, 0.0, 1.0), 0.0);
        assert_eq!(hover_lift_px(1.0, f32::NAN, 1.0), 0.0);
        assert_eq!(hover_lift_px(1.0, 0.0, f32::NAN), 0.0);
        assert_eq!(hover_lift_px(f32::INFINITY, 0.0, 1.0), 0.0);
        assert_eq!(hover_lift_px(1.0, f32::NEG_INFINITY, 1.0), 0.0);
        assert_eq!(hover_lift_px(1.0, 0.0, f32::INFINITY), 0.0);

        // Rest, pure hover, pure press, combined hover+press, and DPI scale clamping.
        assert!((hover_lift_px(1.0, 0.0, 1.0) - 1.0).abs() < 1e-6);
        assert!((hover_lift_px(1.0, 0.0, 1.5) - 1.5).abs() < 1e-6);
        assert!((hover_lift_px(0.0, 1.0, 1.0) + 0.35).abs() < 1e-6);
        assert!((hover_lift_px(1.0, 1.0, 1.0) + 0.35).abs() < 1e-6);
        assert!((hover_lift_px(1.0, 0.0, 0.1) - 0.5).abs() < 1e-6);
        assert!((hover_lift_px(1.0, 0.0, 5.0) - 3.0).abs() < 1e-6);
        assert!((hover_lift_px(2.0, -1.0, 1.0) - 1.0).abs() < 1e-6);
        assert!((hover_lift_px(-1.0, 2.0, 1.0) + 0.35).abs() < 1e-6);

        // Monotonic in hover (increasing) and press (decreasing).
        let mut prev_h = hover_lift_px(0.0, 0.0, 1.5);
        for i in 1..=10 {
            let v = hover_lift_px(i as f32 * 0.1, 0.0, 1.5);
            assert!(v > prev_h);
            prev_h = v;
        }
        let mut prev_p = hover_lift_px(1.0, 0.0, 1.5);
        for i in 1..=10 {
            let v = hover_lift_px(1.0, i as f32 * 0.1, 1.5);
            assert!(v < prev_p);
            prev_p = v;
        }
    }
}
