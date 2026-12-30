use crate::{
    asset_dir,
    closed_loop::{
        effective_jump_distance, measure_closed_loop, JumpDir, OnlineCalibrator,
    },
    masks::Masks,
    options::Options,
    records::Records,
    residual_mlp::{build_features, ResidualAgent, ResidualFeatureInput, TinyResidualMlp},
    screen::Screen,
    vision::{
        axis_components, classify_white_block, ripple_ring_score, Block, Detection, Vision,
    },
    Config, Frame, Result,
};
use clap::Parser;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    fs,
    num::NonZeroUsize,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

/// Every executable that can open an OpenCL device must recognize its own disposable child.
pub(crate) fn opencl_preflight_command() -> Option<Result<()>> {
    let mut args = std::env::args().skip(1);
    if args.next().as_deref() != Some("--_opencl-check") {
        return None;
    }
    let selector = args.next()?;
    if args.next().is_some() {
        return Some(Err("OpenCL 设备检查参数无效".into()));
    }
    Some(if crate::masks::opencl_probe(&selector) {
        Ok(())
    } else {
        Err("OpenCL 设备检查失败".into())
    })
}

pub fn run() -> Result<()> {
    if let Some(result) = opencl_preflight_command() {
        return result;
    }
    let o = Options::parse();
    let root = asset_dir();
    let path = o.config.clone().unwrap_or_else(|| root.join("config.json"));
    let mut cfg = if o.config.is_some()
        || path
            .try_exists()
            .map_err(|e| format!("{}: {e}", path.display()))?
    {
        Config::load(&path)?
    } else {
        Config::default()
    };
    o.apply(&mut cfg)?;
    if o.harvest_score {
        return crate::harvest::run(
            &o.score_dir
                .clone()
                .unwrap_or_else(|| root.join("debug/score")),
            &root.join("templates"),
        );
    }
    // Single-threaded OpenCV needs no parallel plugin search on the DLL path.
    // Keep explicit plugin selections and multi-threaded configurations intact.
    if cfg.i("cv2_threads") <= 1 && !std::env::vars_os().any(|(key, _)| {
        let key = key.to_string_lossy().to_ascii_uppercase();
        key.starts_with("OPENCV_PARALLEL_") || key.starts_with("OPENCV_CORE_")
    }) {
        unsafe extern "C" {
            fn _putenv_s(name: *const i8, value: *const i8) -> i32;
        }
        for key in [
            c"OPENCV_PARALLEL_PRIORITY_ONETBB",
            c"OPENCV_PARALLEL_PRIORITY_TBB",
            c"OPENCV_PARALLEL_PRIORITY_OPENMP",
        ] {
            // OpenCV reads the Windows C runtime environment. Set it before starting workers.
            unsafe { _putenv_s(key.as_ptr(), c"0".as_ptr()) };
        }
    }
    if o.bench_sim {
        let report = run_offline_sim_benchmark(&cfg, cfg.s("masks_backend"))?;
        println!(
            "{}",
            serde_json::to_string(&report).map_err(|e| e.to_string())?
        );
        return Ok(());
    }
    let screen = Screen::new(&root.join("templates"), &cfg)?;
    let mut vision = Vision::new(&cfg, cfg.s("masks_backend"))?;
    screen.set_shared_pool(vision.shared_pool());
    if o.selftest {
        return selftest(&cfg, &mut vision);
    }
    if !o.image.is_empty() {
        let timing = JumpTiming::initial(&cfg, &o);
        let mut d = Detection::default();
        let mut normalized = Frame::default();
        for pattern in &o.image {
            let files: Vec<PathBuf> = if Path::new(pattern).is_file() {
                vec![PathBuf::from(pattern)]
            } else {
                glob::glob(pattern)
                    .map_err(|e| e.to_string())?
                    .collect::<std::result::Result<_, _>>()
                    .map_err(|e| e.to_string())?
            };
            if files.is_empty() {
                return Err(format!("未找到图片 {pattern}"));
            }
            for path in files {
                let capture = Frame::read(&path)?;
                let (resized, rows) = capture.resized_for_recognition_into(
                    &cfg, &mut Frame::default(), &mut normalized,
                )?;
                let f = if resized { &normalized } else { &capture };
                let cleaned = rows.outline_cleaned();
                let times = measure_image(o.bench_repeat, || {
                    vision.reset_prior();
                    let t = Instant::now();
                    vision.detect_into_with_outline_cleaned(f, cleaned, &mut d)?;
                    Ok(t.elapsed().as_secs_f64() * 1e6)
                })?;
                let mut row = timing.detection(&d, None);
                row["calibrated_dist_px"] = row["dist_px"].clone();
                if resized {
                    map_detection_to_capture(&mut d, capture.width as f64 / f.width as f64, rows);
                    row["piece"] = json!(d.piece);
                    row["target"] = json!(d.target);
                    row["dist_px"] = json!(distance_px(&d, &cfg));
                }
                row["capture_size"] = json!([capture.width, capture.height]);
                row["recognition_size"] = json!([f.width, f.height]);
                row["image"] = json!(path);
                row["backend"] = json!(vision.backend());
                row["score"] = json!(screen.score(f, &cfg));
                row["special_kind"] = json!(vision.last_target_diag().and_then(|diag| diag.special_kind));
                row["bonus_points"] = json!(vision.last_target_bonus_points());
                row["piece_mask_crc32"] = json!(crc32fast::hash(&d.piece_mask));
                row["block_mask_crc32"] = json!(crc32fast::hash(&d.block_mask));
                row["detect_us"] = json!(times);
                println!("{row}");
                if let Some(dir) = &o.out_dir {
                    fs::create_dir_all(dir).map_err(|e| e.to_string())?;
                    annotated(capture, &d).write_owned(&dir.join(format!(
                        "{}_annotated.png",
                        path.file_stem().unwrap_or_default().to_string_lossy()
                    )))?;
                }
            }
        }
        return Ok(());
    }
    crate::play::run(&o, &cfg, &screen, &mut vision, &path)
}

// An ordinary image keeps its first sample. An explicit benchmark discards it as warm-up.
fn measure_image(
    repeat: Option<NonZeroUsize>,
    mut detect: impl FnMut() -> Result<f64>,
) -> Result<Vec<f64>> {
    let first = detect()?;
    match repeat {
        None => Ok(vec![first]),
        Some(n) => (0..n.get()).map(|_| detect()).collect(),
    }
}

// The public image result and its annotation use the caller's pixel coordinates.
pub(crate) fn map_detection_to_capture(
    d: &mut Detection,
    sx: f64,
    rows: crate::screen::CaptureRows,
) {
    let sy = rows.board_scale();
    let area = |n: i32| (f64::from(n) * sx * sy).round() as i32;
    let bbox = |[x, y, w, h]: [i32; 4]| {
        let left = (f64::from(x) * sx).round() as i32;
        let top = rows.capture_y(f64::from(y)).round() as i32;
        [
            left,
            top,
            (f64::from(x + w) * sx).round() as i32 - left,
            rows.capture_y(f64::from(y + h)).round() as i32 - top,
        ]
    };
    if let Some(p) = &mut d.piece {
        p.x *= sx;
        p.y = rows.capture_y(p.y);
        p.bbox = bbox(p.bbox);
        p.area = area(p.area);
    }
    if let Some(t) = &mut d.target {
        t.x *= sx;
        t.y = rows.capture_y(t.y);
        t.bbox = bbox(t.bbox);
        t.area = area(t.area);
        t.top_y = rows.capture_y(t.top_y);
        t.top_width *= sx;
        t.dot = t.dot.map(|(x, y, n)| (x * sx, rows.capture_y(y), area(n)));
    }
}

fn distance_px(d: &Detection, c: &Config) -> Option<f64> {
    d.piece
        .as_ref()
        .zip(d.target.as_ref())
        .map(|(p, t)| axis_components(t.x - p.x, t.y - p.y, c.f("axis_slope")).1)
}

pub(crate) struct JumpTiming<'a> {
    cfg: &'a Config,
    calibrate: bool,
    pub k: f64,
    pub bias_pct: f64,
}

impl<'a> JumpTiming<'a> {
    pub(crate) fn initial(cfg: &'a Config, o: &Options) -> Self {
        Self::new(cfg, o, cfg.f("k"), 0, 0)
    }

    pub(crate) fn new(cfg: &'a Config, o: &Options, k: f64, band: usize, jump_index: u64) -> Self {
        Self {
            cfg,
            calibrate: o.calibrate,
            k: if o.calibrate {
                cfg.f("k") * o.calib_k_scales[band]
            } else {
                k
            },
            bias_pct: if o.bias_sweep {
                o.bias_levels[jump_index as usize / o.bias_per_level.max(1) % o.bias_levels.len()]
            } else {
                0.
            },
        }
    }

    fn clamp_ms(&self, ms: f64) -> f64 {
        ms.clamp(
            self.cfg.f("press_duration_min_ms"),
            self.cfg.f("press_duration_max_ms"),
        )
    }

    fn distance_and_hold(&self, t: &Block, distance: f64, ema: f64) -> (f64, f64) {
        self.with_prediction(t, distance, ema, |_| None)
    }

    pub(crate) fn with_prediction(
        &self,
        t: &Block,
        mut distance: f64,
        ema: f64,
        predict: impl FnOnce(f64) -> Option<f64>,
    ) -> (f64, f64) {
        let cfg = self.cfg;
        if cfg.f("low_ratio_trim_ratio") > 0.
            && t.top_width < cfg.f("low_ratio_gate") * f64::from(t.bbox[2])
        {
            distance *= 1. - cfg.f("low_ratio_trim_ratio");
        }
        distance *= 1. + self.bias_pct / 100.;
        // A learned estimate replaces the base formula, not the user's distance or time adjustments.
        let model = predict(distance);
        let mut hold = if let Some(prediction) = model {
            prediction
        } else if !self.calibrate && cfg.f("transfer_a") > 0.01 {
            (distance - cfg.f("transfer_c")) / cfg.f("transfer_a")
        } else {
            self.k * distance + cfg.f("b")
        };
        hold *= 1. + cfg.f("press_bias_ratio");
        if model.is_none() && !self.calibrate && cfg.f("gamma") > 0. {
            let trim = cfg.f("residual_trim_ratio");
            hold *= 1. + (-0.3 * ema).clamp(-trim, trim);
        }
        (distance, self.clamp_ms(hold))
    }

    pub(crate) fn detection(&self, d: &Detection, explicit_ms: Option<f64>) -> Value {
        let distances = d.aim().map(|aim| {
            effective_jump_distance(aim.piece, aim.target, self.cfg.f("axis_slope"))
        });
        let hold = distances
            .zip(d.target.as_ref())
            .map(|((effective, _, _), target)| match explicit_ms {
                Some(ms) => self.clamp_ms(ms),
                None => self.distance_and_hold(target, effective, 0.).1,
            });
        json!({"piece":d.piece,"target":d.target,"dist_px":distances.map(|(_, along, _)| along),"hold_ms":hold})
    }
}

pub(crate) fn annotated(mut f: Frame, d: &Detection) -> Frame {
    let mut mark = |x: i32, y: i32, color: [u8; 3]| {
        if x >= 0 && y >= 0 && (x as usize) < f.width && (y as usize) < f.height {
            let i = (y as usize * f.width + x as usize) * 3;
            f.bgr[i..i + 3].copy_from_slice(&color)
        }
    };
    let items = [
        d.piece.as_ref().map(|p| (p.x, p.y, p.bbox, [0, 0, 255])),
        d.target.as_ref().map(|p| (p.x, p.y, p.bbox, [0, 255, 0])),
    ];
    for (x, y, [l, t, w, h], color) in items.into_iter().flatten() {
        for px in l..l + w {
            mark(px, t, color);
            mark(px, t + h - 1, color)
        }
        for py in t..t + h {
            mark(l, py, color);
            mark(l + w - 1, py, color)
        }
        for i in -8..=8 {
            mark(x as i32 + i, y as i32, color);
            mark(x as i32, y as i32 + i, color)
        }
    }
    f
}
fn selftest(cfg: &Config, vision: &mut Vision) -> Result<()> {
    let f = Frame {
        width: 553,
        height: 1050,
        bgr: (0..553 * 1050 * 3)
            .map(|i| ((i / 553 + i % 251) % 256) as u8)
            .collect(),
    };
    Frame::read(&asset_dir().join("templates/piece.png"))?;
    let pool = vision.shared_pool();
    let make_masks = |name| {
        let mut masks = Masks::new(cfg, name);
        masks.set_shared_pool(pool.clone());
        masks
    };
    let reference = make_masks("cpu").compute(&f)?;
    let selected = match cfg.s("masks_backend") {
        "gpu" => "cuda",
        backend => backend,
    };
    for name in ["cpu", "simd", "cuda", "opencl", "auto"] {
        let mut masks = make_masks(name);
        let start = Instant::now();
        let pair = masks.compute(&f)?;
        if reference != pair {
            return Err(format!("{name} 掩码与 CPU 结果不同"));
        }
        println!(
            "{}",
            json!({"requested":name,"actual":masks.backend(),"mask_equal":true,"ms":start.elapsed().as_secs_f64()*1000.})
        );
        if name == selected {
            vision.masks = masks;
        }
    }
    drop(reference);
    vision.detect(&f)?;
    println!("原生自检通过");
    Ok(())
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SimCategoryStats {
    pub jumps: usize,
    pub landed: usize,
    pub hits: usize,
    pub hit_rate_pct: f64,
    pub landing_rate_pct: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SimBenchReport {
    pub backend: String,
    pub jumps: usize,
    pub landed: usize,
    pub hits: usize,
    pub misses: usize,
    pub deaths: usize,
    pub hit_rate_pct: f64,
    pub landing_rate_pct: f64,
    pub per_category_breakdown: BTreeMap<String, SimCategoryStats>,
    pub calibrator_left_promoted: bool,
    pub calibrator_right_promoted: bool,
    pub mlp_promoted: bool,
    pub mlp_holdout_evaluations: usize,
    pub mlp_infer_us_mean: f64,
}

pub fn bench_hold_precise_ms(durations_ms: &[f64]) -> Vec<(f64, f64)> {
    durations_ms
        .iter()
        .map(|&ms| {
            let dur = Duration::from_secs_f64((ms / 1000.0).max(0.0));
            let actual = crate::platform::hold_precise_timed(dur);
            (ms, actual)
        })
        .collect()
}

#[derive(Clone, Copy)]
enum SimShape {
    Diamond {
        bw: f64,
        side_h: f64,
        color: [u8; 3],
        with_dot: bool,
    },
    NarrowDot {
        bw: f64,
        side_h: f64,
        color: [u8; 3],
    },
    WhiteBlock {
        bw: f64,
        side_h: f64,
        patterned: bool,
    },
    GroundShadow {
        bw: f64,
        side_h: f64,
        color: [u8; 3],
        gray_bg: bool,
    },
    CylinderEllipse {
        bw: f64,
        bh: f64,
        color: [u8; 3],
    },
    MissingEdgeDiamond {
        bw: f64,
        side_h: f64,
        color: [u8; 3],
    },
    SpecialSilverPillar,
    SpecialVinylRecord,
    SpecialMedicineBottle,
    SpecialMusicBox,
    SpecialConvenienceStore,
    SpecialRubiksCube,
    SpecialWeChatPay,
}

#[derive(Clone, Copy)]
enum SimReward {
    AtLanding(i32),
    OnReread(i32),
}

#[derive(Clone, Copy)]
struct SimScenario {
    category: &'static str,
    dir_right: bool,
    dist: f64,
    cross_offset: f64,
    has_ripple: bool,
    shape: SimShape,
    expected_bonus: Option<SimReward>,
}

fn sim_set_px(frame: &mut Frame, x: i32, y: i32, bgr: [u8; 3]) {
    if x >= 0 && y >= 0 && (x as usize) < frame.width && (y as usize) < frame.height {
        let i = (y as usize * frame.width + x as usize) * 3;
        frame.bgr[i..i + 3].copy_from_slice(&bgr);
    }
}

fn sim_fill_rect(frame: &mut Frame, x: i32, y: i32, w: i32, h: i32, bgr: [u8; 3]) {
    for yy in y..y + h {
        for xx in x..x + w {
            sim_set_px(frame, xx, yy, bgr);
        }
    }
}

fn sim_fill_ellipse(frame: &mut Frame, cx: f64, cy: f64, rx: f64, ry: f64, bgr: [u8; 3]) {
    let x0 = (cx - rx - 1.0).floor() as i32;
    let x1 = (cx + rx + 1.0).ceil() as i32;
    let y0 = (cy - ry - 1.0).floor() as i32;
    let y1 = (cy + ry + 1.0).ceil() as i32;
    for y in y0..=y1 {
        let dy = (f64::from(y) - cy) / ry.max(0.5);
        for x in x0..=x1 {
            let dx = (f64::from(x) - cx) / rx.max(0.5);
            if dx * dx + dy * dy <= 1.0 {
                sim_set_px(frame, x, y, bgr);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn sim_draw_diamond(
    frame: &mut Frame,
    cx: f64,
    cy: f64,
    bw: f64,
    side_h: f64,
    slope: f64,
    top_bgr: [u8; 3],
    missing_left_notch: bool,
    bg_bgr: [u8; 3],
) {
    let hw = bw * 0.5;
    let hh = hw * slope;
    let side_bgr = [
        (f64::from(top_bgr[0]) * 0.78).round() as u8,
        (f64::from(top_bgr[1]) * 0.78).round() as u8,
        (f64::from(top_bgr[2]) * 0.78).round() as u8,
    ];
    let y_top = (cy - hh).round() as i32;
    let y_bot_side = (cy + hh + side_h).round() as i32;
    let x_left = (cx - hw).round() as i32;
    let x_right = (cx + hw).round() as i32;
    if side_h > 0.5 {
        // Lower side body
        for y in cy.round() as i32..=y_bot_side {
            let dy_eq = (f64::from(y) - cy).max(0.0);
            for x in x_left..=x_right {
                let dx = f64::from(x) - cx;
                let bot_y = cy + hh + side_h - dx.abs() * slope;
                if f64::from(y) <= bot_y && dy_eq >= 0.0 {
                    sim_set_px(frame, x, y, side_bgr);
                }
            }
        }
    }
    // Diamond top face
    for y in y_top..=(cy + hh).round() as i32 {
        let dy = (f64::from(y) - cy).abs();
        let half_span = (hw - dy / slope).max(0.0);
        let lx = (cx - half_span).round() as i32;
        let rx = (cx + half_span).round() as i32;
        for x in lx..=rx {
            sim_set_px(frame, x, y, top_bgr);
        }
    }
    if missing_left_notch {
        // Occlude the upper-left edge so the right contour (upper + lower diamond slopes) extrapolates the center.
        for y in y_top..=(cy.round() as i32 + 4) {
            let dy = (f64::from(y) - cy).abs();
            let half_span = (hw - dy / slope).max(0.0);
            let lx = (cx - half_span).round() as i32;
            let rx_cut = (cx - 2.0).round() as i32;
            for x in lx..=rx_cut {
                sim_set_px(frame, x, y, bg_bgr);
            }
        }
    }
}

fn sim_draw_bg_textures(frame: &mut Frame, bg: [u8; 3], shift: (f64, f64)) {
    let dark = [
        bg[0].saturating_sub(20),
        bg[1].saturating_sub(20),
        bg[2].saturating_sub(20),
    ];
    let light = [
        bg[0].saturating_add(16).min(230),
        bg[1].saturating_add(16).min(230),
        bg[2].saturating_add(16).min(230),
    ];
    let anchors = [
        (42.0, 290.0),
        (510.0, 290.0),
        (45.0, 390.0),
        (505.0, 390.0),
        (45.0, 810.0),
        (505.0, 810.0),
        (130.0, 890.0),
        (420.0, 890.0),
    ];
    for (ax, ay) in anchors {
        let x = (ax + shift.0).round() as i32;
        let y = (ay + shift.1).round() as i32;
        if x >= 12 && y >= 80 && x + 12 < frame.width as i32 && y + 12 < frame.height as i32 {
            sim_fill_rect(frame, x - 5, y - 5, 10, 10, dark);
            sim_fill_rect(frame, x - 2, y - 2, 5, 5, light);
        }
    }
}

fn sim_blit_pawn(frame: &mut Frame, tpl: &Frame, px: f64, foot_y: f64) {
    let x0 = (px - tpl.width as f64 * 0.5).round() as i32;
    let y0 = (foot_y - tpl.height as f64).round() as i32;
    let bg = [tpl.bgr[0], tpl.bgr[1], tpl.bgr[2]];
    let tpl_px = tpl.bgr.as_chunks::<3>().0;
    for r in 0..tpl.height {
        for c in 0..tpl.width {
            let p = tpl_px[r * tpl.width + c];
            let diff = p[0]
                .abs_diff(bg[0])
                .max(p[1].abs_diff(bg[1]))
                .max(p[2].abs_diff(bg[2]));
            let v = p[0].max(p[1]).max(p[2]);
            if diff > 14 && v <= 200 {
                sim_set_px(frame, x0 + c as i32, y0 + r as i32, p);
            }
        }
    }
}

fn sim_draw_target_shape(
    frame: &mut Frame,
    tx: f64,
    ty: f64,
    slope: f64,
    bg: [u8; 3],
    shape: SimShape,
) {
    match shape {
        SimShape::Diamond {
            bw,
            side_h,
            color,
            with_dot,
        } => {
            sim_draw_diamond(frame, tx, ty, bw, side_h, slope, color, false, bg);
            if with_dot {
                sim_fill_ellipse(frame, tx, ty, 8.5, 4.9, [248, 248, 248]);
            }
        }
        SimShape::NarrowDot { bw, side_h, color } => {
            sim_draw_diamond(frame, tx, ty, bw, side_h, slope, color, false, bg);
            sim_fill_ellipse(frame, tx, ty, 8.0, 4.6, [248, 248, 248]);
        }
        SimShape::WhiteBlock {
            bw,
            side_h,
            patterned,
        } => {
            sim_draw_diamond(frame, tx, ty, bw, side_h, slope, [248, 248, 248], false, bg);
            if patterned {
                // Dark border band inside top face plus a [245;3] central marker that must be denied.
                sim_fill_ellipse(frame, tx, ty, 8.0, 4.5, [245, 245, 245]);
                sim_fill_rect(
                    frame,
                    (tx - 0.12 * bw).round() as i32,
                    (ty - 12.0).round() as i32,
                    (0.24 * bw).round() as i32,
                    4,
                    [170, 170, 175],
                );
            }
        }
        SimShape::GroundShadow {
            bw,
            side_h,
            color,
            gray_bg,
        } => {
            let shadow = [
                (f64::from(bg[0]) * 0.70).round() as u8,
                (f64::from(bg[1]) * 0.70).round() as u8,
                (f64::from(bg[2]) * 0.70).round() as u8,
            ];
            let _ = gray_bg;
            let sy0 = (ty + 2.0).round() as i32;
            let sy1 = (ty + bw * 0.5 * slope + side_h).round() as i32;
            let sx0 = (tx - bw * 0.5 - 24.0).round() as i32;
            let sx1 = (tx - bw * 0.15).round() as i32;
            sim_fill_rect(frame, sx0, sy0, (sx1 - sx0).max(8), (sy1 - sy0).max(16), shadow);
            sim_draw_diamond(frame, tx, ty, bw, side_h, slope, color, false, bg);
        }
        SimShape::CylinderEllipse { bw, bh, color } => {
            let rx = bw * 0.5;
            let ry = rx * slope;
            let side = [
                (f64::from(color[0]) * 0.76).round() as u8,
                (f64::from(color[1]) * 0.76).round() as u8,
                (f64::from(color[2]) * 0.76).round() as u8,
            ];
            sim_fill_rect(
                frame,
                (tx - rx).round() as i32,
                ty.round() as i32,
                bw.round() as i32,
                (bh - ry).round().max(20.0) as i32,
                side,
            );
            sim_fill_ellipse(
                frame,
                tx,
                ty + (bh - ry).max(20.0),
                rx,
                ry,
                side,
            );
            sim_fill_ellipse(frame, tx, ty, rx, ry, color);
        }
        SimShape::MissingEdgeDiamond { bw, side_h, color } => {
            sim_draw_diamond(frame, tx, ty, bw, side_h, slope, color, true, bg);
        }
        SimShape::SpecialSilverPillar => {
            sim_fill_rect(
                frame,
                (tx - 50.0).round() as i32,
                ty.round() as i32,
                100,
                130,
                [150, 150, 150],
            );
            sim_fill_ellipse(frame, tx, ty, 50.0, 29.0, [226, 226, 226]);
            sim_fill_ellipse(frame, tx, ty, 36.0, 21.0, [118, 118, 118]);
            sim_fill_ellipse(frame, tx, ty, 22.0, 13.0, [224, 224, 224]);
        }
        SimShape::SpecialVinylRecord => {
            sim_fill_rect(
                frame,
                (tx - 58.0).round() as i32,
                ty.round() as i32,
                116,
                70,
                [52, 52, 56],
            );
            sim_fill_ellipse(frame, tx, ty, 58.0, 34.0, [36, 36, 39]);
            sim_fill_ellipse(frame, tx, ty, 18.0, 10.5, [30, 35, 220]);
        }
        SimShape::SpecialMedicineBottle => {
            sim_fill_rect(
                frame,
                (tx - 35.0).round() as i32,
                (ty + 13.0).round() as i32,
                70,
                120,
                [215, 190, 135],
            );
            sim_fill_ellipse(frame, tx, ty, 32.0, 16.0, [238, 236, 234]);
        }
        SimShape::SpecialMusicBox => {
            sim_draw_diamond(
                frame,
                tx,
                ty,
                130.0,
                65.0,
                slope,
                [185, 145, 235],
                false,
                bg,
            );
            sim_fill_ellipse(frame, tx, ty, 24.0, 14.0, [55, 190, 235]);
        }
        SimShape::SpecialConvenienceStore => {
            sim_draw_diamond(
                frame,
                tx,
                ty,
                140.0,
                75.0,
                slope,
                [210, 200, 195],
                false,
                bg,
            );
            let x0 = (tx - 52.0).round() as i32;
            let y0 = (ty - 14.0).round() as i32;
            for i in 0..6 {
                let c = if i % 2 == 0 {
                    [35, 35, 235]
                } else {
                    [35, 225, 245]
                };
                sim_fill_rect(frame, x0 + i * 18, y0, 14, 28, c);
            }
        }
        SimShape::SpecialRubiksCube => {
            sim_draw_diamond(
                frame,
                tx,
                ty,
                132.0,
                72.0,
                slope,
                [42, 42, 45],
                false,
                bg,
            );
            let colors = [
                [40, 40, 230],
                [35, 150, 240],
                [40, 225, 240],
                [50, 195, 60],
                [230, 130, 40],
                [240, 240, 240],
                [40, 40, 230],
                [40, 225, 240],
                [50, 195, 60],
            ];
            for iu in -1..=1 {
                for iv in -1..=1 {
                    let du = f64::from(iu) * 20.0;
                    let dv = f64::from(iv) * 20.0;
                    let sx = tx + (du - dv) / (2.0 * slope);
                    let sy = ty + (du + dv) * 0.5;
                    let idx = ((iu + 1) * 3 + (iv + 1)) as usize;
                    sim_fill_rect(
                        frame,
                        (sx - 5.0).round() as i32,
                        (sy - 3.0).round() as i32,
                        10,
                        7,
                        colors[idx],
                    );
                }
            }
        }
        SimShape::SpecialWeChatPay => {
            sim_draw_diamond(
                frame,
                tx,
                ty,
                130.0,
                65.0,
                slope,
                [244, 244, 244],
                false,
                bg,
            );
            sim_fill_ellipse(frame, tx, ty, 24.0, 14.5, [45, 195, 35]);
            sim_fill_ellipse(frame, tx, ty, 9.0, 5.5, [250, 250, 250]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_sim_frame(
    w: usize,
    h: usize,
    bg: [u8; 3],
    pawn_tpl: &Frame,
    px: f64,
    py_contact: f64,
    stand_center: (f64, f64),
    contact_offset_px: f64,
    stand_shape: SimShape,
    target_opt: Option<(f64, f64, SimShape)>,
    slope: f64,
    bg_shift: (f64, f64),
    draw_ripple: bool,
) -> Frame {
    let mut frame = Frame {
        width: w,
        height: h,
        bgr: Vec::with_capacity(w * h * 3),
    };
    for _ in 0..w * h {
        frame.bgr.extend_from_slice(&bg);
    }
    sim_draw_bg_textures(&mut frame, bg, bg_shift);
    sim_draw_target_shape(
        &mut frame, stand_center.0, stand_center.1, slope, bg, stand_shape,
    );
    if let Some((tx, ty, t_shape)) = target_opt {
        sim_draw_target_shape(&mut frame, tx, ty, slope, bg, t_shape);
    }
    if draw_ripple {
        let rx = 58.0;
        let ry = rx * slope;
        for deg in 0..360 {
            let th = (deg as f64).to_radians();
            let rx_p = (px + rx * th.cos()).round() as i32;
            let ry_p = (py_contact + ry * th.sin()).round() as i32;
            sim_fill_rect(&mut frame, rx_p - 1, ry_p - 1, 3, 3, [247, 247, 247]);
        }
    }
    sim_blit_pawn(&mut frame, pawn_tpl, px, py_contact + contact_offset_px);
    frame
}

fn sim_true_plant(
    dir: JumpDir,
    d: f64,
    f: &[f64; crate::residual_mlp::IN_DIM],
    cross_vec: f64,
) -> (f64, f64, f64) {
    // Realistic directional asymmetry + genuine non-linear / geometric residual.
    let (k_true, b_true) = match dir {
        JumpDir::Right => (2.66, 22.0),
        JumpDir::Left => (2.55, 14.0),
    };
    let is_ellipse = f[9] > 0.5;
    let shadow_stripped = f[10] > 0.5;
    let res_true = 6.0 * (f[0] * f[0] - 0.35)
        + if is_ellipse { 5.5 } else { -2.0 }
        + if shadow_stripped { 4.0 } else { 0.0 }
        + 0.25 * cross_vec;
    let ideal_hold = k_true * d + b_true + res_true;
    (k_true, b_true, ideal_hold)
}

fn judge_sim_landing(
    records: &mut Records,
    score: &mut i32,
    mut landed: bool,
    hit: bool,
    cap: i32,
    actual_bonus: Option<SimReward>,
    detected_bonus: Option<i32>,
) -> Result<(crate::records::Outcome, i32)> {
    let takeoff = *score;
    records.confirm_takeoff(takeoff)?;
    let mut result = if landed { "landed" } else { "dead" };
    let mut reading = landed.then(|| {
        let base = if hit {
            (records.streak + 1).saturating_mul(2).min(cap)
        } else {
            1
        };
        let (immediate, delayed) = match actual_bonus {
            Some(SimReward::AtLanding(points)) => (points, 0),
            Some(SimReward::OnReread(points)) => (0, points),
            None => (0, 0),
        };
        let first = takeoff + base + immediate;
        *score = first + delayed;
        first
    });
    // The corpus supplies one later HUD frame. Only a requested poll can see it.
    let frame_interval = Duration::from_millis(150);
    let (mid, _) = crate::play::run_bonus_dwell(
        detected_bonus, cap, &mut result, &mut landed, &mut reading, Some(takeoff),
        frame_interval, frame_interval, |_| crate::play::DwellPoll::Score(Some(*score)),
    );
    Ok(records.judge_live(result, reading, Some(takeoff), mid, cap, detected_bonus))
}

pub fn run_offline_sim_benchmark(cfg: &Config, backend: &str) -> Result<SimBenchReport> {
    let req_backend = if backend.is_empty() || backend == "pending" {
        cfg.s("masks_backend")
    } else {
        backend
    };
    let mut vision = Vision::new(cfg, req_backend)?;
    let pool = vision.shared_pool();
    let slope = cfg.f("axis_slope");
    let norm = (1.0 + slope * slope).sqrt();
    let min_ms = cfg.f("press_duration_min_ms");
    let max_ms = cfg.f("press_duration_max_ms");
    let tol_px = cfg.f("center_hit_tolerance_px");
    let score_cap = cfg.i("score_bonus_cap") as i32;
    let contact_offset_px = cfg.f("piece_anchor_dy_ratio").abs() * 1050.0;

    let root = asset_dir();
    let pawn_tpl = Frame::read(&root.join("templates/piece.png"))?;

    // Exercise real hold_precise_timed sub-ms timing path on representative durations.
    let _timer_samples = bench_hold_precise_ms(&[20.0, 40.0, 80.0, 120.0]);

    let tmp_dir = tempfile::tempdir().map_err(|e| e.to_string())?;
    let mut records = Records::new(tmp_dir.path().to_path_buf());
    records.resync(Some(0));
    let mut score_sim = 0i32;

    let mut calibrator = OnlineCalibrator::new(cfg.f("k"), cfg.f("b"), slope);
    let mut residual_agent = ResidualAgent::default();
    let mut mlp_holdout_evaluations = 0;

    struct CatAcc {
        jumps: usize,
        landed: usize,
        hits: usize,
    }
    let mut cats: BTreeMap<String, CatAcc> = BTreeMap::new();
    let mut total_jumps = 0usize;
    let mut total_landed = 0usize;
    let mut total_hits = 0usize;
    let mut total_misses = 0usize;
    let mut total_deaths = 0usize;

    let mut record_jump = |records: &mut Records,
                           cat: &str,
                           landed_ok: bool,
                           hit_ok: bool,
                           outcome: crate::records::Outcome,
                           k_b: f64,
                           k_a: f64,
                           dist: Option<f64>,
                           hold: f64,
                           actual_hold: f64,
                           jitter: f64,
                           (error, achieved): (f64, f64),
                           cross_err: Option<f64>,
                           dot_used: bool,
                           t_opt: Option<&Block>,
                           applied_bonus: i32,
                           backend_name: &str|
     -> Result<()> {
        total_jumps += 1;
        if landed_ok {
            total_landed += 1;
            if hit_ok {
                total_hits += 1;
            } else {
                total_misses += 1;
            }
        } else {
            total_deaths += 1;
        }
        let entry = cats.entry(cat.to_owned()).or_insert(CatAcc {
            jumps: 0,
            landed: 0,
            hits: 0,
        });
        entry.jumps += 1;
        if landed_ok {
            entry.landed += 1;
        }
        if hit_ok {
            entry.hits += 1;
        }
        records.emit_extended(
            outcome,
            k_b,
            k_a,
            dist,
            hold,
            Some((error, achieved, "closed_loop")),
            dot_used,
            0.0,
            backend_name,
            0.0,
            0.05,
            [5.0, 10.0, 2.0, 17.0],
            tol_px,
            t_opt,
            None,
            cat,
            Some(actual_hold),
            Some(jitter),
            cross_err,
            applied_bonus,
        )
    };

    // Part 1: Real fixtures from tests/fixtures/
    let fixtures_dir = root.join("tests/fixtures");
    if fixtures_dir.is_dir() {
        let mut fixture_paths = Vec::new();
        for entry in fs::read_dir(&fixtures_dir).map_err(|e| e.to_string())? {
            let p = entry.map_err(|e| e.to_string())?.path();
            if p.extension().is_some_and(|e| e.eq_ignore_ascii_case("png")) {
                fixture_paths.push(p);
            }
        }
        let bs_dir = fixtures_dir.join("bottle-shadow");
        if bs_dir.is_dir() {
            for entry in fs::read_dir(&bs_dir).map_err(|e| e.to_string())? {
                let p = entry.map_err(|e| e.to_string())?.path();
                if p.extension().is_some_and(|e| e.eq_ignore_ascii_case("png")) {
                    fixture_paths.push(p);
                }
            }
        }
        fixture_paths.sort();

        for (idx, path) in fixture_paths.iter().enumerate() {
            let raw = Frame::read(path)?;
            let (norm_opt, rows) = raw.resized_for_recognition(cfg)?;
            let f = norm_opt.as_ref().unwrap_or(&raw);
            vision.reset_prior();
            vision.set_streak(records.streak);
            let det = vision.detect_with_outline_cleaned(f, rows.outline_cleaned())?;
            let (Some(p0), Some(t0)) = (&det.piece, &det.target) else {
                continue;
            };
            let diag = vision.last_target_diag().cloned();
            let detected_bonus = vision.last_target_bonus_points();
            let (d_eff, along_true, cross_vec) =
                effective_jump_distance((p0.x, p0.y), (t0.x, t0.y), slope);
            if along_true <= 20.0 {
                continue;
            }
            let dir = JumpDir::from_points(p0.x, t0.x);
            let phys_hold = calibrator
                .predict_jump(dir, d_eff, cross_vec)
                .clamp(min_ms, max_ms);
            let sx = (f.width as f64 / 553.0).max(1e-6);
            let sy = (f.height as f64 / 1050.0).max(1e-6);
            let feat = build_features(&ResidualFeatureInput {
                d_eff,
                dir_right: dir == JumpDir::Right,
                top_width: t0.top_width,
                bbox_w: f64::from(t0.bbox[2]),
                bbox_h: f64::from(t0.bbox[3]),
                scale_x: sx,
                scale_y: sy,
                cross_vec,
                white_bg_dist: diag
                    .as_ref()
                    .and_then(|dg| dg.white_block.as_ref())
                    .map_or(0.0, |wb| wb.median_bg_dist),
                is_ellipse: diag
                    .as_ref()
                    .is_some_and(|dg| dg.top_face_model == "ellipse"),
                shadow_stripped: diag.as_ref().is_some_and(|dg| dg.shadow_stripped),
            });
            let res_ms = residual_agent.predict_residual_ms(&feat, phys_hold);
            let hold = (phys_hold + res_ms).clamp(min_ms, max_ms);
            let jitter = ((idx % 7) as f64 - 3.0) * 0.11;
            let actual_hold = hold + jitter;

            let (k_true, b_true, ideal_hold) = sim_true_plant(dir, along_true, &feat, cross_vec);
            let along_err = (actual_hold - ideal_hold) / k_true;
            let _ = b_true;
            let landed_ok = along_err.abs() <= (t0.top_width * 0.5).max(30.0);
            let hit_ok = landed_ok && along_err.abs() <= tol_px;

            // Closed-loop verification using shifted real-fixture crop/synth after frame
            let (u_hat, _, _) = axis_components(t0.x - p0.x, t0.y - p0.y, slope);
            let c1_x = if dir == JumpDir::Right { 170.0 } else { 383.0 };
            let c1_y = 635.0;
            let row = (t0.y.round() as usize).min(f.height - 1);
            let bg_sample = det.row_bg.as_chunks::<3>().0[row];
            let after_f = build_sim_frame(
                553,
                1050,
                bg_sample,
                &pawn_tpl,
                c1_x + along_err * u_hat.0,
                c1_y + along_err * u_hat.1,
                (c1_x, c1_y),
                contact_offset_px,
                SimShape::Diamond {
                    bw: f64::from(t0.bbox[2]).max(80.0),
                    side_h: 70.0,
                    color: [110, 145, 195],
                    with_dot: t0.dot.is_some(),
                },
                None,
                slope,
                (c1_x - t0.x, c1_y - t0.y),
                false,
            );
            vision.reset_prior();
            let d1 = vision.detect_with_outline_cleaned(&after_f, false)?;
            if let Some(p1) = &d1.piece {
                let cl = measure_closed_loop(f, &after_f, p0, t0, p1, &d1, cfg, pool.as_deref());
                if landed_ok {
                    let outcome =
                        residual_agent.observe_landing(&mut calibrator, dir, &cl, actual_hold, cross_vec, feat);
                    mlp_holdout_evaluations += usize::from(outcome.is_some_and(|o| o.evaluated));
                }
            }

            let (outcome, applied_bonus) = judge_sim_landing(
                &mut records,
                &mut score_sim,
                landed_ok,
                hit_ok,
                score_cap,
                None,
                detected_bonus,
            )?;
            record_jump(
                &mut records,
                "real_fixtures",
                landed_ok,
                hit_ok,
                outcome,
                cfg.f("k"),
                calibrator.params(dir).k,
                Some(d_eff),
                hold,
                actual_hold,
                jitter,
                (along_err, along_true + along_err),
                Some(0.0),
                t0.dot.is_some(),
                Some(t0),
                applied_bonus,
                vision.backend(),
            )?;
            if !landed_ok {
                score_sim = 0;
                records.resync(Some(0));
            }
        }
    }

    // Part 2: Deterministic synthesized corpus covering R2-R7 failure modes.
    let mut scenarios = Vec::with_capacity(176);
    // Warm up Left and Right calibration & MLP coverage first with 42 varied standard diamonds.
    for i in 0..42 {
        let dir_right = i % 2 == 0;
        let dist = 125.0 + ((i * 29) % 240) as f64;
        scenarios.push(SimScenario {
            category: "standard_diamond",
            dir_right,
            dist,
            cross_offset: 0.0,
            has_ripple: false,
            shape: SimShape::Diamond {
                bw: 135.0 + ((i * 17) % 65) as f64,
                side_h: 68.0,
                color: match i % 4 {
                    0 => [75, 130, 210],
                    1 => [85, 175, 115],
                    2 => [205, 140, 80],
                    _ => [145, 95, 195],
                },
                with_dot: i % 3 == 0,
            },
            expected_bonus: None,
        });
    }
    for i in 0..20 {
        scenarios.push(SimScenario {
            category: "narrow_dot",
            dir_right: i % 2 == 0,
            dist: 150.0 + ((i * 23) % 190) as f64,
            cross_offset: 0.0,
            has_ripple: false,
            shape: SimShape::NarrowDot {
                bw: 78.0 + ((i * 7) % 34) as f64,
                side_h: 72.0,
                color: [80, 145, 200],
            },
            expected_bonus: None,
        });
    }
    for i in 0..20 {
        scenarios.push(SimScenario {
            category: "white_block_denial",
            dir_right: i % 2 == 1,
            dist: 145.0 + ((i * 31) % 200) as f64,
            cross_offset: 0.0,
            has_ripple: false,
            shape: SimShape::WhiteBlock {
                bw: 135.0 + ((i * 11) % 55) as f64,
                side_h: 70.0,
                patterned: i % 2 == 1,
            },
            expected_bonus: None,
        });
    }
    for i in 0..16 {
        scenarios.push(SimScenario {
            category: "ripple_dissipation",
            dir_right: i % 2 == 0,
            dist: 160.0 + ((i * 27) % 180) as f64,
            cross_offset: 0.0,
            has_ripple: true,
            shape: SimShape::Diamond {
                bw: 150.0,
                side_h: 70.0,
                color: [90, 160, 210],
                with_dot: i % 2 == 0,
            },
            expected_bonus: None,
        });
    }
    for i in 0..16 {
        scenarios.push(SimScenario {
            category: "ground_shadow",
            dir_right: i % 2 == 0,
            dist: 155.0 + ((i * 37) % 185) as f64,
            cross_offset: 0.0,
            has_ripple: false,
            shape: SimShape::GroundShadow {
                bw: 145.0 + ((i * 9) % 40) as f64,
                side_h: 75.0,
                color: [85, 130, 195],
                gray_bg: i % 2 == 1,
            },
            expected_bonus: None,
        });
    }
    for i in 0..16 {
        let bw = 110.0 + ((i * 13) % 50) as f64;
        scenarios.push(SimScenario {
            category: "cylinder_ellipse",
            dir_right: i % 2 == 1,
            dist: 150.0 + ((i * 19) % 190) as f64,
            cross_offset: 0.0,
            has_ripple: false,
            shape: SimShape::CylinderEllipse {
                bw,
                bh: bw * 0.95,
                color: [95, 155, 190],
            },
            expected_bonus: None,
        });
    }
    for i in 0..12 {
        scenarios.push(SimScenario {
            category: "missing_edge_diamond",
            dir_right: i % 2 == 0,
            dist: 165.0 + ((i * 23) % 175) as f64,
            cross_offset: 0.0,
            has_ripple: false,
            shape: SimShape::MissingEdgeDiamond {
                bw: 150.0,
                side_h: 0.0,
                color: [105, 165, 130],
            },
            expected_bonus: None,
        });
    }
    let special_list = [
        (SimShape::SpecialSilverPillar, None),
        (SimShape::SpecialVinylRecord, None),
        (SimShape::SpecialMedicineBottle, None),
        (SimShape::SpecialMusicBox, Some(30)),
        (SimShape::SpecialConvenienceStore, Some(15)),
        (SimShape::SpecialRubiksCube, Some(10)),
        (SimShape::SpecialWeChatPay, Some(5)),
    ];
    for rep in 0..2 {
        for (j, &(shape, bonus)) in special_list.iter().enumerate() {
            scenarios.push(SimScenario {
                category: "special_platforms",
                dir_right: (rep + j).is_multiple_of(2),
                dist: 175.0 + ((j * 29 + rep * 17) % 140) as f64,
                cross_offset: 0.0,
                has_ripple: false,
                shape,
                expected_bonus: bonus.map(|points| {
                    if rep == 0 { SimReward::AtLanding(points) } else { SimReward::OnReread(points) }
                }),
            });
        }
    }
    for i in 0..12 {
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        scenarios.push(SimScenario {
            category: "off_center_drift",
            dir_right: i % 3 != 0,
            dist: 170.0 + ((i * 21) % 165) as f64,
            cross_offset: sign * (6.0 + (i % 5) as f64),
            has_ripple: false,
            shape: SimShape::Diamond {
                bw: 155.0,
                side_h: 70.0,
                color: [125, 150, 200],
                with_dot: false,
            },
            expected_bonus: None,
        });
    }

    // Deterministically interleave scenarios so both 2/3-train and 1/3-holdout splits
    // cover all block geometries, directions, shadows, and lateral offsets.
    let stride = 11usize;
    let mut interleaved = Vec::with_capacity(scenarios.len());
    let mut used = vec![false; scenarios.len()];
    for start in 0..stride {
        let mut idx = start;
        while idx < scenarios.len() {
            if !used[idx] {
                used[idx] = true;
                interleaved.push(scenarios[idx]);
            }
            idx += stride;
        }
    }
    let scenarios = interleaved;

    for (idx, sc) in scenarios.iter().enumerate() {
        let bg = match sc.shape {
            SimShape::GroundShadow { gray_bg: true, .. } => [195, 195, 195],
            SimShape::GroundShadow { gray_bg: false, .. } => [170, 205, 195],
            SimShape::WhiteBlock { .. } => [175, 185, 195],
            _ => [185, 195, 205],
        };
        let px = if sc.dir_right { 165.0 } else { 388.0 };
        let py = 655.0;
        let dir = if sc.dir_right {
            JumpDir::Right
        } else {
            JumpDir::Left
        };
        let ux = if sc.dir_right {
            1.0 / norm
        } else {
            -1.0 / norm
        };
        let uy = -slope / norm;
        let vx = -uy;
        let vy = ux;
        let tx = px + sc.dist * ux + sc.cross_offset * vx;
        let ty = py + sc.dist * uy + sc.cross_offset * vy;

        let stand_shape = SimShape::Diamond {
            bw: 145.0,
            side_h: 70.0,
            color: [110, 145, 185],
            with_dot: false,
        };
        if sc.has_ripple {
            let ripple_frame = build_sim_frame(
                553,
                1050,
                bg,
                &pawn_tpl,
                px,
                py,
                (px, py),
                contact_offset_px,
                stand_shape,
                Some((tx, ty, sc.shape)),
                slope,
                (0.0, 0.0),
                true,
            );
            vision.reset_prior();
            let dr = vision.detect_with_outline_cleaned(&ripple_frame, false)?;
            if let (Some(pr), Some(tr)) = (&dr.piece, &dr.target) {
                let r_score = ripple_ring_score(
                    None,
                    &ripple_frame,
                    pr,
                    Some(tr),
                    &dr.row_bg,
                    slope,
                );
                if r_score <= 0.18 {
                    return Err(format!(
                        "sim ripple scenario {idx} expected ripple score > 0.18, got {r_score:.3}"
                    ));
                }
            }
        }

        let before_frame = build_sim_frame(
            553,
            1050,
            bg,
            &pawn_tpl,
            px,
            py,
            (px, py),
            contact_offset_px,
            stand_shape,
            Some((tx, ty, sc.shape)),
            slope,
            (0.0, 0.0),
            false,
        );
        vision.reset_prior();
        vision.set_streak(records.streak);
        let det = vision.detect_with_outline_cleaned(&before_frame, false)?;
        let (Some(p0), Some(t0)) = (&det.piece, &det.target) else {
            return Err(format!(
                "sim scenario {idx} ({}) failed detection: piece={} target={}",
                sc.category,
                det.piece.is_some(),
                det.target.is_some()
            ));
        };
        if sc.has_ripple {
            let r_clean = ripple_ring_score(
                None,
                &before_frame,
                p0,
                Some(t0),
                &det.row_bg,
                slope,
            );
            if r_clean > 0.18 {
                return Err(format!(
                    "sim dissipated ripple scenario {idx} expected <= 0.18, got {r_clean:.3}"
                ));
            }
        }
        if matches!(sc.shape, SimShape::WhiteBlock { .. }) {
            let wb = classify_white_block(&before_frame, t0, &det.row_bg, cfg);
            if !wb.is_white_block || t0.dot.is_some() {
                return Err(format!(
                    "sim white_block_denial scenario {idx} failed denial: wb={wb:?} dot={:?}",
                    t0.dot
                ));
            }
        }
        if matches!(sc.shape, SimShape::NarrowDot { .. }) && t0.dot.is_none() {
            return Err(format!("sim narrow_dot scenario {idx} missed center dot"));
        }

        let diag = vision.last_target_diag().cloned();
        let (d_eff, _, cross_vec) = effective_jump_distance((p0.x, p0.y), (t0.x, t0.y), slope);
        let phys_hold = calibrator.predict_jump(dir, d_eff, cross_vec).clamp(min_ms, max_ms);
        let detected_bonus = vision.last_target_bonus_points();
        let feat_pred = build_features(&ResidualFeatureInput {
            d_eff,
            dir_right: dir == JumpDir::Right,
            top_width: t0.top_width,
            bbox_w: f64::from(t0.bbox[2]),
            bbox_h: f64::from(t0.bbox[3]),
            scale_x: 1.0,
            scale_y: 1.0,
            cross_vec,
            white_bg_dist: diag
                .as_ref()
                .and_then(|dg| dg.white_block.as_ref())
                .map_or(0.0, |wb| wb.median_bg_dist),
            is_ellipse: diag
                .as_ref()
                .is_some_and(|dg| dg.top_face_model == "ellipse"),
            shadow_stripped: diag.as_ref().is_some_and(|dg| dg.shadow_stripped),
        });
        let res_ms = residual_agent.predict_residual_ms(&feat_pred, phys_hold);
        let hold = (phys_hold + res_ms).clamp(min_ms, max_ms);
        let jitter = ((idx % 9) as f64 - 4.0) * 0.08;
        let actual_hold = hold + jitter;

        // Evaluate true physical landing against exact ground-truth target (tx, ty)
        let (_, true_along, true_cross_vec) =
            effective_jump_distance((px, py), (tx, ty), slope);
        let feat_true = build_features(&ResidualFeatureInput {
            d_eff: true_along,
            dir_right: dir == JumpDir::Right,
            top_width: t0.top_width,
            bbox_w: f64::from(t0.bbox[2]),
            bbox_h: f64::from(t0.bbox[3]),
            scale_x: 1.0,
            scale_y: 1.0,
            cross_vec: true_cross_vec,
            white_bg_dist: diag
                .as_ref()
                .and_then(|dg| dg.white_block.as_ref())
                .map_or(0.0, |wb| wb.median_bg_dist),
            is_ellipse: diag
                .as_ref()
                .is_some_and(|dg| dg.top_face_model == "ellipse"),
            shadow_stripped: diag.as_ref().is_some_and(|dg| dg.shadow_stripped),
        });
        let (k_true, _, ideal_hold) =
            sim_true_plant(dir, true_along, &feat_true, true_cross_vec);
        // The predicted target already affects actual_hold. The pawn travels along
        // its jump axis, so the lateral miss comes from the true target offset.
        let total_along_err = (actual_hold - ideal_hold) / k_true;
        let total_cross_err = -true_cross_vec;
        let total_radial_err = total_along_err.hypot(total_cross_err);

        let land_half = match sc.shape {
            SimShape::NarrowDot { bw, .. } => bw * 0.45,
            SimShape::CylinderEllipse { bw, .. } => bw * 0.48,
            _ => 52.0,
        };
        let landed_ok = total_radial_err <= land_half;
        let hit_ok = landed_ok && total_radial_err <= tol_px;

        let c1_x = if sc.dir_right { 165.0 } else { 388.0 };
        let c1_y = 655.0;
        let p1_x = c1_x + total_along_err * ux + total_cross_err * vx;
        let p1_y = c1_y + total_along_err * uy + total_cross_err * vy;
        let after_frame = build_sim_frame(
            553,
            1050,
            bg,
            &pawn_tpl,
            p1_x,
            p1_y,
            (c1_x, c1_y),
            contact_offset_px,
            sc.shape,
            None,
            slope,
            (c1_x - tx, c1_y - ty),
            false,
        );
        vision.reset_prior();
        let d1 = vision.detect_with_outline_cleaned(&after_frame, false)?;
        if let Some(p1) = &d1.piece {
            let cl = measure_closed_loop(
                &before_frame,
                &after_frame,
                p0,
                t0,
                p1,
                &d1,
                cfg,
                pool.as_deref(),
            );
            if landed_ok {
                let outcome =
                    residual_agent.observe_landing(&mut calibrator, dir, &cl, actual_hold, cross_vec, feat_pred);
                mlp_holdout_evaluations += usize::from(outcome.is_some_and(|o| o.evaluated));
            }
        }

        let (outcome, applied_bonus) = judge_sim_landing(
            &mut records, &mut score_sim, landed_ok, hit_ok, score_cap, sc.expected_bonus,
            detected_bonus,
        )?;
        record_jump(
            &mut records,
            sc.category,
            landed_ok,
            hit_ok,
            outcome,
            cfg.f("k"),
            calibrator.params(dir).k,
            Some(d_eff),
            hold,
            actual_hold,
            jitter,
            (total_along_err, true_along + total_along_err),
            Some(total_cross_err),
            t0.dot.is_some(),
            Some(t0),
            applied_bonus,
            vision.backend(),
        )?;
        if !landed_ok {
            score_sim = 0;
            records.resync(Some(0));
        }
    }

    // Benchmark TinyResidualMlp::predict_clamped over 10,000 iterations.
    let mlp = TinyResidualMlp::default();
    let sample_feat = [0.25, 1.0, -0.2, 0.1, 0.0, 0.3, -0.1, 0.2, 0.5, 1.0, 0.0, 1.0];
    let mut acc = 0.0f64;
    for _ in 0..256 {
        acc += mlp.predict_clamped(std::hint::black_box(&sample_feat), 680.0);
    }
    let t0_mlp = Instant::now();
    for _ in 0..10_000 {
        acc += mlp.predict_clamped(std::hint::black_box(&sample_feat), 680.0);
    }
    let mlp_infer_us_mean = t0_mlp.elapsed().as_secs_f64() * 1e6 / 10_000.0;
    std::hint::black_box(acc);

    let mut per_category_breakdown = BTreeMap::new();
    for (k, v) in cats {
        let hit_rate_pct = if v.landed > 0 {
            100.0 * v.hits as f64 / v.landed as f64
        } else {
            0.0
        };
        let landing_rate_pct = if v.jumps > 0 {
            100.0 * v.landed as f64 / v.jumps as f64
        } else {
            0.0
        };
        per_category_breakdown.insert(
            k,
            SimCategoryStats {
                jumps: v.jumps,
                landed: v.landed,
                hits: v.hits,
                hit_rate_pct,
                landing_rate_pct,
            },
        );
    }

    let hit_rate_pct = if total_landed > 0 {
        100.0 * total_hits as f64 / total_landed as f64
    } else {
        0.0
    };
    let landing_rate_pct = if total_jumps > 0 {
        100.0 * total_landed as f64 / total_jumps as f64
    } else {
        0.0
    };

    Ok(SimBenchReport {
        backend: vision.backend().to_owned(),
        jumps: total_jumps,
        landed: total_landed,
        hits: total_hits,
        misses: total_misses,
        deaths: total_deaths,
        hit_rate_pct,
        landing_rate_pct,
        per_category_breakdown,
        calibrator_left_promoted: calibrator.params(JumpDir::Left).promoted,
        calibrator_right_promoted: calibrator.params(JumpDir::Right).promoted,
        mlp_promoted: residual_agent.is_promoted(),
        mlp_holdout_evaluations,
        mlp_infer_us_mean,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simulated_bonus_requires_an_observed_hud_update() {
        for (actual, detected, visible, paid, total) in [
            (Some(SimReward::OnReread(10)), None, 102, 0, 112),
            (Some(SimReward::OnReread(10)), Some(10), 112, 10, 112),
            (Some(SimReward::AtLanding(15)), Some(15), 117, 15, 117),
            (None, Some(10), 102, 0, 102),
        ] {
            let mut records = Records::new(PathBuf::new());
            let mut score = 100;
            records.resync(Some(score));
            let (first, bonus) =
                judge_sim_landing(&mut records, &mut score, true, true, 32, actual, detected)
                    .unwrap();
            assert_eq!((first.score, bonus, score), (Some(visible), paid, total));
            let takeoff = score;
            let (next, bonus) =
                judge_sim_landing(&mut records, &mut score, true, false, 32, None, None).unwrap();
            assert_eq!(
                (next.score, next.hit, bonus),
                (Some(takeoff + 1), Some(false), 0)
            );
        }
    }

    #[test]
    fn image_benchmarks_discard_only_the_explicit_warmup() {
        for (args, samples) in [
            (vec!["jumpbot"], vec![1.]),
            (vec!["jumpbot", "--bench-repeat", "1"], vec![2.]),
            (vec!["jumpbot", "--bench-repeat", "3"], vec![2., 3., 4.]),
        ] {
            let repeat = Options::parse_from(args).bench_repeat;
            let mut calls = 0;
            let times = measure_image(repeat, || {
                calls += 1;
                Ok(f64::from(calls))
            })
            .unwrap();
            assert_eq!(times, samples);
            assert_eq!(f64::from(calls), *samples.last().unwrap());
        }
        assert!(Options::try_parse_from(["jumpbot", "--bench-repeat", "0"]).is_err());
    }

    #[test]
    fn live_uses_adjusted_distance_and_image_reports_geometry() {
        let mut cfg = Config::default();
        let mut o = Options::parse_from([
            "jumpbot",
            "--bias-sweep",
            "--bias-levels=25,0",
            "--bias-per-level=1",
            "--calib-k-scales=0.5,2",
            "--k=2",
            "--gamma=1",
        ]);
        o.apply(&mut cfg).unwrap();
        cfg.0["low_ratio_trim_ratio"] = json!(0.25);
        cfg.0["press_bias_ratio"] = json!(0.25);
        cfg.0["transfer_a"] = json!(0.5);
        cfg.0["transfer_c"] = json!(7.5);
        cfg.0["residual_trim_ratio"] = json!(0.125);
        cfg.0["b"] = json!(4.);
        cfg.0["axis_slope"] = json!(0.);
        let d = Detection {
            piece: Some(crate::vision::Piece {
                x: 100.,
                y: 500.,
                bbox: [80, 460, 40, 40],
                area: 800,
                tpl_score: 1.,
                source: "legacy",
                shape_score: 1.,
            }),
            target: Some(Block {
                x: 300.,
                y: 500.,
                bbox: [250, 490, 100, 40],
                area: 2000,
                top_y: 490.,
                top_width: 20.,
                dot: None,
            }),
            ..Detection::default()
        };
        let target = d.target.as_ref().unwrap();
        let timing = JumpTiming::initial(&cfg, &o);
        let row = timing.detection(&d, None);
        assert_eq!(row["dist_px"], 200.);
        // 200 * 0.75 * 1.25 = 187.5 timing pixels. Transfer and press bias give 450 ms.
        assert_eq!(row["hold_ms"], 450.);
        assert_eq!(timing.distance_and_hold(target, 200., 0.), (187.5, 450.));
        assert_eq!(timing.distance_and_hold(target, 200., 1.), (187.5, 393.75));
        assert_eq!(timing.distance_and_hold(target, 0., 0.).1, 60.);
        assert_eq!(timing.distance_and_hold(target, 10000., 0.).1, 1500.);
        for (manual, expected) in [(5., 60.), (123., 123.), (3000., 1500.)] {
            assert_eq!(timing.detection(&d, Some(manual))["hold_ms"], expected);
        }

        o.no_adaptive = true;
        o.apply(&mut cfg).unwrap();
        let fixed = JumpTiming::initial(&cfg, &o);
        assert_eq!(fixed.distance_and_hold(target, 200., 1.), (187.5, 450.));
        assert_eq!(fixed.with_prediction(target, 200., 1., |d| Some(2. * d)), (187.5, 468.75));
        o.no_adaptive = false;
        o.calibrate = true;
        o.apply(&mut cfg).unwrap();
        assert_eq!(
            JumpTiming::initial(&cfg, &o).detection(&d, None)["hold_ms"],
            239.375
        );
        let second = JumpTiming::new(&cfg, &o, 1., 1, 1);
        // Second calibration band uses k=4 and zero sweep bias, bypassing transfer and residual.
        assert_eq!(second.distance_and_hold(target, 200., 1.), (150., 755.));

        let mut off_axis = d;
        off_axis.target.as_mut().unwrap().y -= 100.;
        let projected = second.detection(&off_axis, None);
        assert_eq!(projected["dist_px"], 200.);
        let target = off_axis.target.as_ref().unwrap();
        assert_eq!(projected["hold_ms"], second.distance_and_hold(target, 208., 0.).1);
    }

    #[test]
    fn same_board_keeps_its_hold_after_window_scaling() {
        let cfg = Config::default();
        let timing = JumpTiming::initial(&cfg, &Options::parse_from(["jumpbot"]));
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("tests/fixtures");
        let mut vision = Vision::new(&cfg, "cpu").unwrap();
        for (name, width, height, fixed_bar) in [
            ("skin-gold-cardboard.png", 830, 1575, 0),
            ("purple-cup-before-death.png", 415, 788, 0),
            ("purple-horizontal-fall.png", 720, 900, 0),
            ("purple-cup-before-death.png", 415, 788, 66),
            ("skin-gold-cardboard.png", 830, 1575, 66),
        ] {
            let reference = Frame::read(&root.join(name)).unwrap();
            vision.reset_prior();
            let expected = timing.detection(&vision.detect(&reference).unwrap(), None);
            // Synthesize a different client resolution without the production resizer.
            let mut pixels = Vec::with_capacity(width * height * 3);
            for y in 0..height {
                let source_y = if y < fixed_bar {
                    y
                } else {
                    fixed_bar
                        + (y - fixed_bar) * (reference.height - fixed_bar) / (height - fixed_bar)
                };
                for x in 0..width {
                    let offset = 3 * (source_y * reference.width + x * reference.width / width);
                    pixels.extend_from_slice(&reference.bgr[offset..offset + 3]);
                }
            }
            let capture = Frame {
                width,
                height,
                bgr: pixels,
            };
            let (normalized, rows) = capture.mapped_for_recognition(&cfg).unwrap();
            assert_eq!((normalized.width, normalized.height), (553, 1050));
            for y in [0., 32., 66., 500., 910., 1050.] {
                let bar = fixed_bar as f64;
                let capture_y = if y < bar {
                    y
                } else {
                    bar + (y - bar) * (height as f64 - bar) / (1050. - bar)
                };
                assert!(
                    (rows.fraction(y) * height as f64 - capture_y).abs() < 1e-6,
                    "{name} at {width}x{height}, y={y}, fixed={fixed_bar}"
                );
            }
            vision.reset_prior();
            let mut d = vision.detect(&normalized).unwrap();
            let actual = timing.detection(&d, None);
            if let Some(ms) = expected["hold_ms"].as_f64() {
                assert!(
                    (actual["hold_ms"].as_f64().unwrap() - ms).abs() < 8.0,
                    "{name}: {actual}"
                );
                map_detection_to_capture(&mut d, width as f64 / 553., rows);
                let target = d.target.unwrap();
                assert!(
                    (target.x * 553. / width as f64 - expected["target"]["x"].as_f64().unwrap())
                        .abs()
                        < 3.0
                );
            } else {
                assert!(actual["hold_ms"].is_null(), "{name}: {actual}");
            }
        }
    }

    #[test]
    fn release_frames_match_center_decisions() {
        let cfg = Config::default();
        let timing = JumpTiming::initial(&cfg, &Options::parse_from(["jumpbot"]));
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let screen = Screen::new(&root.join("templates"), &cfg).unwrap();
        let expected_y_shift = cfg.f("piece_anchor_dy_ratio") * 1050.0;
        let mut cpu_rows: Option<Vec<Value>> = None;

        for backend in ["cpu", "simd"] {
            let mut vision = Vision::new(&cfg, backend).unwrap();
            let mut rows_for_backend = Vec::new();
            for line in include_str!("../../tests/fixtures/v1.3-decisions.jsonl").lines() {
                let original: Value = serde_json::from_str(line).unwrap();
                let name = original["file"].as_str().unwrap();
                let frame = Frame::read(&root.join("tests/fixtures").join(name)).unwrap();
                vision.reset_prior();
                let d = vision.detect(&frame).unwrap();
                let mut actual = timing.detection(&d, None);
                let score_val = json!(screen.score(&frame, &cfg));
                let piece_mask_crc32 = json!(crc32fast::hash(&d.piece_mask));
                let block_mask_crc32 = json!(crc32fast::hash(&d.block_mask));
                actual["score"] = score_val.clone();
                actual["piece_mask_crc32"] = piece_mask_crc32;
                actual["block_mask_crc32"] = block_mask_crc32;

                // Verify piece fields & calibrated piece.y shift.
                assert_eq!(
                    actual["piece"].is_null(),
                    original["piece"].is_null(),
                    "{name} piece nullability {backend}"
                );
                if let Some(orig_piece) = original["piece"].as_object() {
                    let act_piece = actual["piece"].as_object().unwrap();
                    // Independently measured torso centres where the old box
                    // included part of the platform or lost a shaded edge.
                    let mut bbox = orig_piece["bbox"].clone();
                    let mut foot_y = orig_piece["y"].as_f64().unwrap();
                    let expected_x = match name {
                        "skin-gold-cardboard.png" => {
                            // The last three rows of the old box were tape.
                            bbox = json!([371, 534, 41, 107]);
                            foot_y = 641.;
                            json!(390.5)
                        }
                        "skin-gold-narrow-pylon.png" => json!(164.5),
                        "skin-gold-yellow-badge.png" => json!(364.5),
                        "skin-gold-yellow-platform.png" => json!(357.0),
                        _ => orig_piece["x"].clone(),
                    };
                    assert_eq!(act_piece["x"], expected_x, "{name} piece.x {backend}");
                    assert_eq!(act_piece["bbox"], bbox, "{name} piece.bbox {backend}");
                    assert_eq!(
                        act_piece["source"], orig_piece["source"],
                        "{name} piece.source {backend}"
                    );
                    let expected_y = foot_y - expected_y_shift;
                    let actual_y = act_piece["y"].as_f64().unwrap();
                    assert!(
                        (actual_y - expected_y).abs() <= 0.05,
                        "{name} piece.y {backend}: got {actual_y}, expected {expected_y}"
                    );
                }

                // Verify target nullability matches (only falling frames remain null).
                assert_eq!(
                    actual["target"].is_null(),
                    original["target"].is_null(),
                    "{name} target nullability {backend}"
                );
                if name == "skin-gold-narrow-pylon.png" {
                    assert!(
                        !actual["target"]["dot"].is_null(),
                        "{name} should now detect white center dot ({backend})"
                    );
                }
                if let Some(target_obj) = actual["target"].as_object() {
                    let golden_xy = match name {
                        "purple-cup-before-death.png" => Some((387.5, 510.33989669386506)),
                        "purple-cylinder-stall.png" => Some((313.5, 549.5)),
                        "skin-gold-cardboard-bonus.png" => {
                            Some((377.66896551724136, 513.6275862068966))
                        }
                        "skin-gold-cardboard-seam.png" => Some((231.5, 532.5)),
                        "skin-gold-cardboard.png" => Some((183.0, 506.0)),
                        "skin-gold-green-platform.png" => Some((162.0, 495.0)),
                        "skin-gold-narrow-pylon.png" => {
                            Some((415.3021978021978, 492.41208791208794))
                        }
                        "skin-gold-play.png" => Some((404.5, 500.0)),
                        "skin-gold-red-platform.png" => {
                            Some((227.4563758389262, 530.5234899328859))
                        }
                        "skin-gold-round-platform.png" => {
                            Some((345.73648648648646, 532.2027027027027))
                        }
                        "skin-gold-start-texture.png" => Some((404.5, 500.0)),
                        "skin-gold-tan-background.png" => Some((403.7, 498.88666666666666)),
                        "skin-gold-white-book.png" => {
                            Some((420.71337579617835, 489.21656050955414))
                        }
                        "skin-gold-yellow-badge.png" => Some((209.0, 522.0)),
                        "skin-gold-yellow-platform.png" => {
                            Some((223.28187919463087, 528.0872483221476))
                        }
                        _ => None,
                    };
                    if let Some((gx, gy)) = golden_xy {
                        let tx = target_obj["x"].as_f64().unwrap();
                        let ty = target_obj["y"].as_f64().unwrap();
                        assert!(
                            (tx - gx).abs() <= 2.5 && (ty - gy).abs() <= 2.5,
                            "{name} target ({tx:.2}, {ty:.2}) vs golden ({gx:.2}, {gy:.2}) [{backend}]"
                        );
                    }
                }
                assert_eq!(score_val, original["score"], "{name} HUD");
                rows_for_backend.push(actual);
            }
            if let Some(ref cpu) = cpu_rows {
                assert_eq!(rows_for_backend.len(), cpu.len());
                for (i, (c, s)) in cpu.iter().zip(rows_for_backend.iter()).enumerate() {
                    for key in [
                        "piece",
                        "target",
                        "score",
                        "piece_mask_crc32",
                        "block_mask_crc32",
                        "hold_ms",
                    ] {
                        assert_eq!(c[key], s[key], "frame {i} cpu vs simd mismatch on {key}");
                    }
                }
            } else {
                cpu_rows = Some(rows_for_backend);
            }
        }
    }
}
