use crate::{Config, Frame};
use std::{
    mem::MaybeUninit,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, OnceLock,
    },
};
#[cfg(any(feature = "cuda", feature = "opencl"))]
use std::{
    env,
    time::{Duration, Instant},
};

fn cached_workers() -> usize {
    static WORKERS: OnceLock<usize> = OnceLock::new();
    *WORKERS.get_or_init(|| {
        std::thread::available_parallelism()
            .map_or(1, |n| n.get().min(4))
            .saturating_sub(1)
    })
}

#[cfg(target_arch = "x86_64")]
#[path = "../native/masks_avx2.rs"]
mod avx2;
#[cfg(any(feature = "cuda", feature = "opencl"))]
#[path = "../native/masks_gpu.rs"]
mod gpu;

type Pair = (Vec<u8>, Vec<u8>);
type Tables = [i32; 526]; // OpenCV saturation and hue divisors, then 14 mask thresholds.

fn tables(cfg: &Config) -> Tables {
    let mut table = [0; 526];
    for i in 1..256 {
        table[i] = ((255 << 12) as f64 / i as f64).round_ties_even() as i32;
        table[256 + i] = ((180 << 12) as f64 / (6 * i) as f64).round_ties_even() as i32;
    }
    let keys = [
        "block_color_delta",
        "block_dark_delta",
        "block_hue_delta",
        "block_hue_sat_min",
        "block_sat_delta",
        "block_pale_delta",
        "block_white_sat_max",
        "block_white_val_min",
        "block_bright_delta",
        "piece_sat_min",
        "piece_val_max",
        "piece_hue_min",
        "piece_hue_max",
    ];
    for (i, key) in keys.iter().enumerate() {
        let v = cfg.f(key);
        table[512 + i] = if matches!(i, 6 | 10 | 11) {
            v.ceil()
        } else {
            v.floor()
        } as i32;
    }
    table[525] = i32::from(cfg.f("block_bright_delta") > 0.);
    table
}

fn background_into_tb(
    frame: &Frame,
    tb_outline: [usize; 2],
    left: &mut Vec<f32>,
    right: &mut Vec<f32>,
    bg: &mut Vec<u8>,
) {
    let (w, h) = (frame.width, frame.height);
    let [top, bottom] = tb_outline;
    let band = frame.background_band();
    // NumPy's right slice starts at w-band; for w<band a negative start wraps.
    let right_start = if band <= w {
        w - band
    } else {
        (2 * w).saturating_sub(band)
    };
    left.resize(3 * h, 0.);
    right.resize(3 * h, 0.);
    jumpbot_vision::edge_medians(&frame.bgr, w, band.min(w), right_start, left, right);
    let agree = |l: &[f32], r: &[f32]| (0..3).map(|c| (l[c] - r[c]).abs()).sum::<f32>() < 36.;
    // A shaded margin can leave the fit with only toolbar and upper sky rows.
    // Widen the median bands only when most lower rows agree farther in.
    let inner = 2 * band;
    let pixels = frame.bgr.as_chunks::<3>().0;
    let source_row = |y: usize| y.clamp(top, h - 1 - bottom);
    let shaded = |&y: &usize| {
        let y = source_row(y);
        let row = &pixels[y * w..][..w];
        !agree(&left[y * 3..], &right[y * 3..])
            && agree(&row[inner].map(f32::from), &row[w - 1 - inner].map(f32::from))
    };
    if 2 * inner < w && (h / 2..h).filter(shaded).count() > (h - h / 2) / 2 {
        jumpbot_vision::edge_medians(&frame.bgr, w, inner, w - inner, left, right);
    }
    for y in (0..top).chain(h - bottom..h) {
        let src = source_row(y) * 3;
        left.copy_within(src..src + 3, y * 3);
        right.copy_within(src..src + 3, y * 3);
    }
    // A tinted header can agree at both margins yet skew the whole sky fit.
    // Between the score and the pawn, keep the sky below a step on both sides.
    let sky_start = (h / 8..h / 2).rev().find(|&y| {
        let i = y * 3;
        let j = y.saturating_sub(band) * 3;
        !agree(&left[i..], &left[j..]) && !agree(&right[i..], &right[j..])
            && agree(&left[i..], &right[i..]) && agree(&left[j..], &right[j..])
    }).unwrap_or(0);
    let mut count = 0.;
    let (mut sy, mut syy) = (0., 0.);
    let (mut sums, mut products) = ([0.; 3], [0.; 3]);
    for (y, (l, r)) in left
        .as_chunks_mut::<3>()
        .0
        .iter_mut()
        .zip(right.as_chunks::<3>().0)
        .enumerate()
    {
        let consistent = y >= sky_start && agree(l, r);
        let y = y as f64;
        for c in 0..3 {
            l[c] = (l[c] + r[c]) * 0.5;
        }
        if consistent {
            count += 1.;
            sy += y;
            syy += y * y;
            for c in 0..3 {
                sums[c] += l[c] as f64;
                products[c] += y * l[c] as f64;
            }
        }
    }
    let mut intercept = [0.; 3];
    let mut slope = [0.; 3];
    if count >= 20. {
        for c in 0..3 {
            slope[c] = (count * products[c] - sy * sums[c]) / (count * syy - sy * sy);
            intercept[c] = (sums[c] - slope[c] * sy) / count;
        }
    } else {
        for c in 0..3 {
            let mut values: Vec<_> = left.as_chunks::<3>().0.iter().map(|row| row[c]).collect();
            let mid = h / 2;
            let (lo, hi, _) = values.select_nth_unstable_by(mid, f32::total_cmp);
            intercept[c] = if h % 2 == 0 {
                (*hi + lo.iter().copied().fold(0., f32::max)) * 0.5
            } else {
                *hi
            } as f64;
        }
    }
    bg.resize(h * 3, 0);
    for (y, row) in bg.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        for c in 0..3 {
            row[c] = (intercept[c] + slope[c] * y as f64) as f32 as u8;
        }
    }
}

#[cfg(any(feature = "cuda", feature = "opencl", test))]
fn background_into(frame: &Frame, left: &mut Vec<f32>, right: &mut Vec<f32>, bg: &mut Vec<u8>) {
    background_into_tb(frame, [0, 0], left, right, bg);
}

#[cfg(any(feature = "cuda", feature = "opencl"))]
fn background(frame: &Frame) -> Vec<u8> {
    let (mut left, mut right, mut bg) = (Vec::new(), Vec::new(), Vec::new());
    background_into(frame, &mut left, &mut right, &mut bg);
    bg
}

fn hsv(p: &[u8], table: &Tables) -> [i32; 3] {
    let (b, g, r) = (i32::from(p[0]), i32::from(p[1]), i32::from(p[2]));
    let v = r.max(g).max(b);
    let d = v - r.min(g).min(b);
    let h = if v == r {
        g - b
    } else if v == g {
        b - r + 2 * d
    } else {
        r - g + 4 * d
    };
    let h = (h * table[256 + d as usize] + 2048) >> 12;
    [
        if h < 0 { h + 180 } else { h },
        (d * table[v as usize] + 2048) >> 12,
        v,
    ]
}

#[inline]
fn pixel_masks(
    [h, s, v]: [i32; 3],
    [bh, bs, bv]: [i32; 3],
    [db, dg, dr]: [u8; 3],
    table: &Tables,
) -> (u8, u8) {
    let dh = (h - bh).abs();
    let diff = i32::from(db) + i32::from(dg) + i32::from(dr);
    let t = &table[512..];
    let piece = ((s > t[9] && v < t[10]) || (v < 110 && s > 25)) && h >= t[11] && h <= t[12];
    let block = bv - v > t[1]
        || (dh.min(180 - dh) > t[2] && s > t[3])
        || s - bs > t[4]
        || bs - s > t[5]
        || (s < t[6] && v > t[7] && db.max(dg).max(dr) >= 12)
        || diff > t[0]
        || (t[13] != 0 && v - bv > t[8] && s <= bs);
    (255 * u8::from(piece), 255 * u8::from(block))
}

fn scalar_row_uninit(
    row: &[u8],
    bg: &[u8],
    base: [i32; 3],
    table: &Tables,
    piece: &mut [MaybeUninit<u8>],
    block: &mut [MaybeUninit<u8>],
) {
    for ((p, piece), block) in row.as_chunks::<3>().0.iter().zip(piece).zip(block) {
        let delta = std::array::from_fn(|c| p[c].abs_diff(bg[c]));
        let (p_mask, b_mask) = pixel_masks(hsv(p, table), base, delta, table);
        piece.write(p_mask);
        block.write(b_mask);
    }
}

#[allow(clippy::too_many_arguments)]
fn cpu_with_pool_into(
    frame: &Frame,
    tb_outline: [usize; 2],
    bg: &[u8],
    table: &Tables,
    rows: [usize; 2],
    simd: bool,
    pool: Option<&crate::screen::WorkPool>,
    piece_out: &mut Vec<u8>,
    block_out: &mut Vec<u8>,
) {
    let w = frame.width;
    let h = frame.height;
    let total = w * h;
    let [top_o, bot_o] = tb_outline;
    let min_src_y = top_o.min(h.saturating_sub(1));
    let max_src_y = h.saturating_sub(1 + bot_o);

    piece_out.clear();
    block_out.clear();
    if piece_out.capacity() < total {
        piece_out.reserve_exact(total);
    }
    if block_out.capacity() < total {
        block_out.reserve_exact(total);
    }
    let piece_buf = &mut piece_out.spare_capacity_mut()[..total];
    let block_buf = &mut block_out.spare_capacity_mut()[..total];

    if rows[1] <= rows[0] {
        piece_buf.fill(MaybeUninit::new(0));
        block_buf.fill(MaybeUninit::new(0));
        // SAFETY: all `total` elements initialized above.
        unsafe {
            piece_out.set_len(total);
            block_out.set_len(total);
        }
        return;
    }

    let head = rows[0] * w;
    let tail_start = rows[1] * w;
    piece_buf[..head].fill(MaybeUninit::new(0));
    block_buf[..head].fill(MaybeUninit::new(0));
    piece_buf[tail_start..].fill(MaybeUninit::new(0));
    block_buf[tail_start..].fill(MaybeUninit::new(0));

    let active_rows = rows[1] - rows[0];
    let n_threads = pool
        .filter(|_| w.saturating_mul(active_rows) >= 65_536)
        .map_or(1, |p| p.max_threads().min(active_rows))
        .max(1);
    if n_threads <= 1 {
        for y in rows[0]..rows[1] {
            let src_y = y.clamp(min_src_y, max_src_y);
            let row = &frame.bgr[3 * w * src_y..3 * w * (src_y + 1)];
            let color = &bg[3 * y..3 * y + 3];
            let base = hsv(color, table);
            let piece = &mut piece_buf[w * y..w * (y + 1)];
            let block = &mut block_buf[w * y..w * (y + 1)];
            #[cfg(target_arch = "x86_64")]
            if simd {
                // SAFETY: simd is only enabled after AVX2 runtime detection; row/mask lengths match `w`.
                unsafe {
                    avx2::row(row, color, base, table, piece, block);
                }
                continue;
            }
            scalar_row_uninit(row, color, base, table, piece, block);
        }
    } else {
        const STRIP: usize = 32;
        let n_strips = active_rows.div_ceil(STRIP);
        let run_threads = n_threads.min(n_strips).max(1);
        #[derive(Clone, Copy)]
        struct SendMutPtr(*mut MaybeUninit<u8>);
        // SAFETY: Each dynamically claimed strip `s` owns a strictly disjoint row range
        // `[s * STRIP .. min((s + 1) * STRIP, active_rows))`, and `for_each_mut` joins before return.
        unsafe impl Send for SendMutPtr {}
        unsafe impl Sync for SendMutPtr {}
        let piece_ptr = SendMutPtr(piece_buf.as_mut_ptr());
        let block_ptr = SendMutPtr(block_buf.as_mut_ptr());
        let next_strip = AtomicUsize::new(0);
        let bgr = &frame.bgr;
        let mut slots = [(); 8];
        let worker_slots = &mut slots[..run_threads.min(8)];
        pool.unwrap().for_each_mut(worker_slots, |_, _| {
            let p_base = piece_ptr;
            let b_base = block_ptr;
            loop {
                let s = next_strip.fetch_add(1, Ordering::Relaxed);
                if s >= n_strips {
                    break;
                }
                let y0 = rows[0] + s * STRIP;
                let y1 = (y0 + STRIP).min(rows[1]);
                for y in y0..y1 {
                    let src_y = y.clamp(min_src_y, max_src_y);
                    let row = &bgr[3 * w * src_y..3 * w * (src_y + 1)];
                    let color = &bg[3 * y..3 * y + 3];
                    let base = hsv(color, table);
                    // SAFETY: `y` lies in `rows[0]..rows[1] <= h` and is uniquely owned by this strip.
                    let (piece, block) = unsafe {
                        (
                            std::slice::from_raw_parts_mut(p_base.0.add(w * y), w),
                            std::slice::from_raw_parts_mut(b_base.0.add(w * y), w),
                        )
                    };
                    #[cfg(target_arch = "x86_64")]
                    if simd {
                        // SAFETY: simd is only enabled after AVX2 runtime detection; row/mask lengths match `w`.
                        unsafe {
                            avx2::row(row, color, base, table, piece, block);
                        }
                        continue;
                    }
                    scalar_row_uninit(row, color, base, table, piece, block);
                }
            }
        });
    }
    // SAFETY: `[..head]`, `[head..tail_start]`, and `[tail_start..total]` are all initialized.
    unsafe {
        piece_out.set_len(total);
        block_out.set_len(total);
    }
}

#[cfg(any(feature = "cuda", feature = "opencl", test))]
fn cpu_with_pool(
    frame: &Frame,
    bg: &[u8],
    table: &Tables,
    rows: [usize; 2],
    simd: bool,
    pool: Option<&crate::screen::WorkPool>,
) -> Pair {
    let mut pair = Pair::default();
    cpu_with_pool_into(frame, [0, 0], bg, table, rows, simd, pool, &mut pair.0, &mut pair.1);
    pair
}

#[derive(Copy, Clone, PartialEq)]
enum Mode {
    Auto,
    Cpu,
    Simd,
    Cuda,
    Opencl,
    Unknown,
}

#[cfg(any(feature = "cuda", feature = "opencl"))]
impl Mode {
    fn selects_gpu(self, known_devices: Option<usize>, calls: u64) -> bool {
        match known_devices {
            None => matches!(self, Self::Auto | Self::Cuda | Self::Opencl),
            Some(n) => n > 0 && self == Self::Auto && calls.is_multiple_of(300),
        }
    }
}

pub struct Masks {
    mode: Mode,
    simd: bool,
    ratios: [f64; 2],
    table: Tables,
    last: &'static str,
    left: Vec<f32>,
    right: Vec<f32>,
    pool: Option<Arc<crate::screen::WorkPool>>,
    #[cfg(any(feature = "cuda", feature = "opencl"))]
    gpu: GpuSelection,
}

#[cfg(any(feature = "cuda", feature = "opencl"))]
struct GpuSelection {
    cuda: bool,
    opencl: bool,
    selector: String,
    // None until the first real frame can be used for device validation.
    devices: Option<Vec<gpu::Device>>,
    chosen: Option<usize>,
    calls: u64,
    cpu_ms: f64,
    samples: Vec<f64>,
}

#[cfg(any(feature = "cuda", feature = "opencl"))]
fn fastest_device(devices: &[gpu::Device], mut limit_ms: f64) -> Option<usize> {
    let mut chosen = None;
    for (index, device) in devices.iter().enumerate() {
        if device.ms <= limit_ms {
            limit_ms = device.ms;
            chosen = Some(index);
        }
    }
    chosen
}

impl Masks {
    pub fn new(cfg: &Config, backend: &str) -> Self {
        let backend = if backend.is_empty() {
            cfg.s("masks_backend")
        } else {
            backend
        };
        let mode = match backend {
            "auto" => Mode::Auto,
            "cpu" => Mode::Cpu,
            "simd" => Mode::Simd,
            "gpu" | "cuda" => Mode::Cuda,
            "opencl" => Mode::Opencl,
            _ => Mode::Unknown,
        };
        #[cfg(target_arch = "x86_64")]
        let simd = mode != Mode::Cpu && cfg.b("masks_simd") && is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let simd = false;
        #[cfg(any(feature = "cuda", feature = "opencl"))]
        let enabled =
            |key: &str, disable: &str| cfg.b(key) && env::var(disable).as_deref() != Ok("1");
        Self {
            mode,
            simd,
            ratios: [cfg.f("top_bar_ratio"), 1. - cfg.f("bottom_bar_ratio")],
            table: tables(cfg),
            last: "pending",
            left: Vec::new(),
            right: Vec::new(),
            pool: None,
            #[cfg(any(feature = "cuda", feature = "opencl"))]
            gpu: GpuSelection {
                cuda: cfg!(feature = "cuda") && enabled("cuda_enabled", "JUMPBOT_DISABLE_CUDA"),
                opencl: cfg!(feature = "opencl")
                    && enabled("opencl_enabled", "JUMPBOT_DISABLE_OPENCL"),
                selector: if cfg.s("opencl_device").is_empty() {
                    env::var("JUMPBOT_OPENCL_DEVICE").unwrap_or_default()
                } else {
                    cfg.s("opencl_device").into()
                },
                devices: None,
                chosen: None,
                calls: 0,
                cpu_ms: 0.,
                samples: Vec::new(),
            },
        }
    }

    pub fn backend(&self) -> &str {
        self.last
    }

    pub(crate) fn shared_pool(&mut self) -> Option<Arc<crate::screen::WorkPool>> {
        let workers = cached_workers();
        if workers == 0 {
            return None;
        }
        Some(Arc::clone(
            self.pool
                .get_or_insert_with(|| Arc::new(crate::screen::WorkPool::new(workers))),
        ))
    }

    pub(crate) fn set_shared_pool(&mut self, pool: Option<Arc<crate::screen::WorkPool>>) {
        if self.pool.is_none() {
            self.pool = pool;
        }
    }

    pub(crate) fn is_cpu_only_path(&self) -> bool {
        #[cfg(any(feature = "cuda", feature = "opencl"))]
        {
            self.gpu.chosen.is_none() && !self.selects_gpu_this_frame()
        }
        #[cfg(not(any(feature = "cuda", feature = "opencl")))]
        {
            true
        }
    }

    #[cfg(any(feature = "cuda", feature = "opencl"))]
    fn selects_gpu_this_frame(&self) -> bool {
        self.mode.selects_gpu(self.gpu.devices.as_ref().map(Vec::len), self.gpu.calls)
    }

    #[cfg(any(feature = "cuda", feature = "opencl"))]
    fn select(
        &mut self,
        f: &Frame,
        rows: [usize; 2],
        bg: &mut Vec<u8>,
        piece: &mut Vec<u8>,
        block: &mut Vec<u8>,
    ) -> Option<Pair> {
        if self.gpu.devices.is_none() {
            let mut devices = Vec::new();
            if self.gpu.cuda && matches!(self.mode, Mode::Auto | Mode::Cuda) {
                match gpu::Device::cuda(&self.table) {
                    Ok(d) => devices.push(d),
                    Err(e) => eprintln!("CUDA: {e}"),
                }
            }
            if self.gpu.opencl && matches!(self.mode, Mode::Auto | Mode::Opencl) {
                devices.extend(gpu::opencl_devices(&self.gpu.selector, &self.table));
            }
            self.gpu.devices = Some(devices);
        }
        self.gpu.chosen = None;
        self.gpu.samples.clear();
        let devices = self.gpu.devices.as_mut().unwrap();
        if devices.is_empty() {
            return None;
        }
        background_into(f, &mut self.left, &mut self.right, bg);
        // Only the scalar reference may borrow the outputs. Each device validates into fresh masks.
        cpu_with_pool_into(f, [0, 0], bg, &self.table, rows, false, None, piece, block);
        let mut limit_ms = f64::INFINITY;
        if self.mode == Mode::Auto {
            let active_px = f.width.saturating_mul(rows[1].saturating_sub(rows[0]));
            let pool_min = 262_144;
            let workers = cached_workers();
            if workers > 0 && active_px >= pool_min && self.pool.is_none() {
                self.pool = Some(Arc::new(crate::screen::WorkPool::new(workers)));
            }
            let pool = if workers > 0 && active_px >= pool_min {
                self.pool.as_deref()
            } else {
                None
            };
            self.gpu.cpu_ms = benchmark(|| {
                Ok(cpu_with_pool(
                    f,
                    &background(f),
                    &self.table,
                    rows,
                    self.simd,
                    pool,
                ))
            })
            .unwrap();
            limit_ms = self.gpu.cpu_ms / 1.5;
            eprintln!(
                "{}: {:.3} ms",
                if self.simd { "SIMD" } else { "CPU" },
                self.gpu.cpu_ms
            );
        }
        // Only auto and competing adapters need end-to-end timing.
        let compare = self.mode == Mode::Auto || devices.len() > 1;
        let mut validated = None;
        devices.retain_mut(|device| {
            let result = device.compute(f, bg, rows).and_then(|got| {
                if got.0 != *piece || got.1 != *block {
                    return Err("mask mismatch against CPU".into());
                }
                validated = (!compare).then_some(got);
                if compare {
                    let ms = benchmark(|| device.compute(f, &background(f), rows))?;
                    device.ms = ms;
                    eprintln!("{}: {ms:.3} ms", device.name);
                }
                Ok(())
            });
            if let Err(e) = result {
                eprintln!("{}: {e}", device.name);
                return false;
            }
            true
        });
        if let Some(pair) = validated {
            self.gpu.chosen = Some(0);
            self.last = devices[0].kind();
            return Some(pair);
        }
        piece.clear();
        block.clear();
        self.gpu.chosen = fastest_device(devices, limit_ms);
        if self.mode == Mode::Auto {
            let selected = self
                .gpu
                .chosen
                .map(|i| devices[i].name.as_str())
                .unwrap_or(if self.simd { "SIMD" } else { "CPU" });
            eprintln!("Auto selected {selected}");
        }
        None
    }

    pub fn compute(&mut self, f: &Frame) -> Result<(Pair, Vec<u8>), String> {
        let (mut piece, mut block, mut bg) = (Vec::new(), Vec::new(), Vec::new());
        self.compute_into_tb(f, [0, 0], &mut piece, &mut block, &mut bg)?;
        Ok(((piece, block), bg))
    }

    pub(crate) fn compute_into_tb(
        &mut self,
        f: &Frame,
        tb_outline: [usize; 2],
        piece_out: &mut Vec<u8>,
        block_out: &mut Vec<u8>,
        bg: &mut Vec<u8>,
    ) -> Result<(), String> {
        if !f.valid() || f.width * f.height > (i32::MAX as usize) / 3 {
            return Err("Invalid packed BGR frame dimensions".into());
        }
        if self.mode == Mode::Unknown {
            return Err("Unknown mask backend".into());
        }
        let rows = self.ratios.map(|r| {
            let h = f.height as i64;
            let index = (r * f.height as f64).round_ties_even() as i64;
            (if index < 0 { h + index } else { index }).clamp(0, h) as usize
        });
        #[cfg(any(feature = "cuda", feature = "opencl"))]
        let selected = {
            let selecting = self.selects_gpu_this_frame();
            self.gpu.calls = self.gpu.calls.wrapping_add(1);
            if selecting {
                if let Some(pair) = self.select(f, rows, bg, piece_out, block_out) {
                    (*piece_out, *block_out) = pair;
                    return Ok(());
                }
            }
            self.gpu
                .chosen
                .map(|i| (i, (self.mode == Mode::Auto).then(Instant::now)))
        };
        background_into_tb(f, tb_outline, &mut self.left, &mut self.right, bg);
        #[cfg(any(feature = "cuda", feature = "opencl"))]
        if let Some((i, start)) = selected {
            let devices = self.gpu.devices.as_mut().unwrap();
            let d = &mut devices[i];
            match d.compute_into(f, bg, rows, piece_out, block_out) {
                Ok(()) => {
                    self.last = d.kind();
                    if let Some(start) = start {
                        if self.gpu.samples.len() == 20 {
                            self.gpu.samples.remove(0);
                        }
                        self.gpu.samples.push(start.elapsed().as_secs_f64() * 1000.);
                        if self.gpu.samples.len() >= 10 {
                            let mut sorted = self.gpu.samples.clone();
                            sorted.sort_unstable_by(f64::total_cmp);
                            if sorted[sorted.len() / 2] > (2. * self.gpu.cpu_ms).max(30.) {
                                self.gpu.chosen = None;
                                eprintln!("{} slowed down; switching to CPU", d.name);
                            }
                        }
                    }
                    return Ok(());
                }
                Err(e) => {
                    eprintln!("{} failed: {e}; retrying on CPU", d.name);
                    devices.remove(i);
                    // This frame still falls through to CPU. An explicit OpenCL request
                    // can use another already-validated adapter on the next frame.
                    self.gpu.chosen = if self.mode == Mode::Opencl {
                        fastest_device(devices, f64::INFINITY)
                    } else {
                        None
                    };
                }
            }
        }
        if matches!(self.mode, Mode::Cuda | Mode::Opencl) && !matches!(self.last, "cpu" | "simd") {
            let requested = if self.mode == Mode::Cuda {
                "CUDA"
            } else {
                "OpenCL"
            };
            eprintln!("{requested} 未能执行本帧，已回退到 CPU。");
        }
        self.last = if self.simd { "simd" } else { "cpu" };
        let active_px = f.width.saturating_mul(rows[1].saturating_sub(rows[0]));
        let pool_min = 262_144;
        let workers = cached_workers();
        if workers > 0 && active_px >= pool_min && self.pool.is_none() {
            self.pool = Some(Arc::new(crate::screen::WorkPool::new(workers)));
        }
        let pool = if workers > 0 && active_px >= pool_min {
            self.pool.as_deref()
        } else {
            None
        };
        cpu_with_pool_into(
            f,
            tb_outline,
            bg,
            &self.table,
            rows,
            self.simd,
            pool,
            piece_out,
            block_out,
        );
        Ok(())
    }
}

#[cfg(any(feature = "cuda", feature = "opencl"))]
fn benchmark(mut run: impl FnMut() -> Result<Pair, String>) -> Result<f64, String> {
    let mut samples = [Duration::ZERO; 5];
    for t in &mut samples {
        let start = Instant::now();
        std::hint::black_box(run()?);
        *t = start.elapsed();
    }
    samples.sort_unstable();
    Ok(samples[2].as_secs_f64() * 1000.)
}

/// Entry point for the driver's disposable preflight process, before game/UI initialization.
pub fn opencl_probe(selector: &str) -> bool {
    #[cfg(feature = "opencl")]
    {
        gpu::probe(selector, &tables(&Config::default()))
    }
    #[cfg(not(feature = "opencl"))]
    {
        let _ = selector;
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires an NVIDIA GPU and a working CUDA driver"]
    fn independent_cuda_contexts_restore_the_thread_and_resize_masks() {
        use libloading::os::windows::{Library, LOAD_LIBRARY_SEARCH_SYSTEM32};
        use std::{ffi::c_void, ptr};

        // Check the driver's thread-local state independently of the backend label.
        let driver =
            unsafe { Library::load_with_flags("nvcuda.dll", LOAD_LIBRARY_SEARCH_SYSTEM32) }
                .unwrap();
        let get_current = unsafe {
            driver.get::<unsafe extern "system" fn(*mut *mut c_void) -> i32>(b"cuCtxGetCurrent\0")
        }
        .unwrap();
        let assert_detached = || {
            let mut current = ptr::null_mut();
            assert_eq!(unsafe { get_current(&mut current) }, 0);
            assert!(current.is_null(), "private CUDA context left current");
        };
        std::thread::scope(|scope| {
            for seed in [13usize, 71] {
                scope.spawn(move || {
                    let cfg = Config::default();
                    let mut masks = Masks::new(&cfg, "cuda");
                    let mut scalar = Masks::new(&cfg, "cpu");
                    for (width, height) in [(15, 17), (1, 256), (257, 1), (553, 1050), (17, 15)] {
                        let frame = Frame {
                            width,
                            height,
                            bgr: (0..width * height * 3)
                                .map(|i| (i * seed + i / 7) as u8)
                                .collect(),
                        };
                        let actual = masks.compute(&frame).unwrap();
                        assert_eq!(masks.backend(), "cuda");
                        let expected = scalar.compute(&frame).unwrap();
                        assert!(actual == expected, "{width}x{height}");
                        assert_detached();
                    }
                    drop(masks);
                    assert_detached();
                });
            }
        });
    }

    #[cfg(any(feature = "cuda", feature = "opencl"))]
    #[test]
    fn auto_can_switch_from_cpu_on_the_reselection_frame() {
        assert!(!Mode::Auto.selects_gpu(Some(1), 299));
        assert!(Mode::Auto.selects_gpu(Some(1), 300));
        assert!(!Mode::Auto.selects_gpu(Some(0), 300));
    }

    #[test]
    fn cpu_and_simd_match_original_masks_at_lane_and_threshold_boundaries() {
        // Reference bytes from the original NumPy/OpenCV CPU backend. The edge
        // bands fix the background; 23 pixels exercise full AVX2 groups and a tail.
        let colors = [
            [80, 80, 80],
            [80, 80, 125],
            [125, 80, 80],
            [80, 125, 80],
            [56, 55, 80],
            [95, 51, 75],
            [120, 50, 70],
            [80, 80, 80],
            [96, 96, 96],
            [95, 95, 95],
            [160, 40, 40],
            [159, 40, 40],
            [110, 88, 160],
            [80, 80, 80],
            [30, 30, 90],
            [1, 0, 1],
            [100, 60, 60],
        ];
        let mut bgr = vec![80; 9];
        bgr.extend(colors.into_iter().flatten());
        bgr.extend([80; 9]);
        let frame = Frame {
            width: 23,
            height: 1,
            bgr,
        };
        let piece = [
            0, 0, 255, 0, 0, 255, 255, 0, 0, 0, 0, 255, 0, 0, 0, 255, 255,
        ];
        let block = [
            0, 255, 255, 255, 255, 255, 255, 0, 255, 0, 255, 255, 255, 0, 255, 255, 255,
        ];
        let cfg = Config::default();
        for backend in ["cpu", "simd"] {
            let ((p, b), _) = Masks::new(&cfg, backend).compute(&frame).unwrap();
            for (mask, expected) in [(p, piece), (b, block)] {
                assert_eq!(&mask[3..20], &expected);
                assert_eq!(&mask[..3], &[0; 3]);
                assert_eq!(&mask[20..], &[0; 3]);
            }
        }
    }

    #[test]
    fn bottom_border_breaks_a_tie_in_the_shaded_margin_vote() {
        // Ten of the lower twenty rows are shaded. Repeating the last visible row makes eleven.
        let mut frame = Frame {
            width: 16,
            height: 40,
            bgr: vec![120; 16 * 40 * 3],
        };
        for row in frame.bgr.chunks_exact_mut(16 * 3).skip(29).take(10) {
            row[..6].fill(121);
            row[6..].fill(190);
        }
        let mut clean = Frame::default();
        frame.clean_capture_outline_into([0, 0, 0, 1], &mut clean);
        let mut masks = Masks::new(&Config::default(), "cpu");
        let (mut pair, mut bg) = (Pair::default(), Vec::new());
        masks.compute_into_tb(&frame, [0, 1], &mut pair.0, &mut pair.1, &mut bg).unwrap();
        assert_eq!((pair, bg), masks.compute(&clean).unwrap());
    }

    #[test]
    fn cpu_with_pool_matches_scalar_cpu_across_sizes() {
        let cfg = Config::default();
        let pool = crate::screen::WorkPool::new(3);
        for (w, h) in [(257usize, 293usize), (553, 210)] {
            let frame = Frame {
                width: w,
                height: h,
                bgr: (0..w * h)
                    .flat_map(|i| {
                        let b = ((i * 23 + (i / w) * 7) % 240) as u8;
                        let g = ((i * 11 + 40) % 240) as u8;
                        let r = ((i * 17 + 85) % 240) as u8;
                        [b, g, r]
                    })
                    .collect(),
            };
            let mut masks = Masks::new(&cfg, "simd");
            let rows = [h / 10, h - h / 12];
            let mut left = Vec::new();
            let mut right = Vec::new();
            let mut bg = Vec::new();
            background_into(&frame, &mut left, &mut right, &mut bg);
            let tbl = tables(&cfg);
            let single = cpu_with_pool(&frame, &bg, &tbl, rows, false, None);
            let parallel = cpu_with_pool(&frame, &bg, &tbl, rows, masks.simd, Some(&pool));
            let (via_masks, _) = masks.compute(&frame).unwrap();
            assert_eq!(parallel, single, "{w}x{h} pool vs scalar");
            assert!(!via_masks.0.is_empty());
        }
    }

    #[test]
    fn circular_hue_wraparound_matches_across_backends() {
        // bg = [0, 8, 120] -> bh = 2, bs = 255, bv = 120.
        // p_wrap = [8, 0, 120] -> h = 178, dh = 176, circular hue_diff = 4 <= 15 -> 0.
        // p_far  = [34, 0, 60] with bg2 = [0, 2, 60] (bh = 1, h = 163) -> hue_diff = 18 > 15 -> 255.
        let cfg = Config::default();
        let w = 29;
        let bg_red = [0u8, 8, 120];
        let p_wrap = [8u8, 0, 120];
        let bg_dark_red = [0u8, 2, 60];
        let p_far = [34u8, 0, 60];

        let tbl = tables(&cfg);
        assert_eq!(hsv(&bg_red, &tbl)[0], 2);
        assert_eq!(hsv(&p_wrap, &tbl)[0], 178);
        assert_eq!(hsv(&bg_dark_red, &tbl)[0], 1);
        assert_eq!(hsv(&p_far, &tbl)[0], 163);

        type HueCase<'a> = (&'a str, [u8; 3], [u8; 3], &'a [usize], u8);
        let cases: [HueCase<'_>; 3] = [
            ("forward_wrap", bg_red, p_wrap, &[3, 10, 17, 24, 25], 0),
            ("reverse_wrap", p_wrap, bg_red, &[4, 11, 18, 25], 0),
            ("genuine_far", bg_dark_red, p_far, &[5, 12, 24], 255),
        ];

        for (name, bg_px, test_px, cols, expected_val) in cases {
            let mut bgr = Vec::with_capacity(w * 3);
            for x in 0..w {
                let px = if cols.contains(&x) { test_px } else { bg_px };
                bgr.extend_from_slice(&px);
            }
            let frame = Frame {
                width: w,
                height: 1,
                bgr,
            };
            let mut cpu_m = Masks::new(&cfg, "cpu");
            let cpu = cpu_m.compute(&frame).unwrap();
            let ((_, cpu_b), bg) = &cpu;
            assert_eq!(bg, &bg_px, "{name}");

            for (x, &got) in cpu_b.iter().enumerate() {
                let expected = if cols.contains(&x) { expected_val } else { 0 };
                assert_eq!(got, expected, "{name} col {x}");
            }

            let mut simd_m = Masks::new(&cfg, "simd");
            let simd_res = simd_m.compute(&frame).unwrap();
            assert_eq!(cpu, simd_res, "{name} simd");

            #[cfg(feature = "cuda")]
            {
                let mut cuda_m = Masks::new(&cfg, "cuda");
                let cuda_res = cuda_m.compute(&frame).unwrap();
                assert_eq!(cpu, cuda_res, "{name} cuda");
            }
            #[cfg(feature = "opencl")]
            {
                let mut cl_m = Masks::new(&cfg, "opencl");
                let cl_res = cl_m.compute(&frame).unwrap();
                assert_eq!(cpu, cl_res, "{name} opencl");
            }
        }
    }

    #[test]
    fn white_foreground_requires_min_bg_distance_12_across_backends() {
        let cfg = Config::default();
        let w = 40;
        // Case 0: pale cream background [240, 246, 250] (s < 20, v > 245) + 8-px bg fast-path runs.
        //   x=16,30: white_dist=11 ([240, 246, 239]) -> 0
        //   x=17,31: white_dist=12 ([240, 246, 238]) -> 255
        // Case 1: neutral light white background [242, 242, 242]
        //   x=16,30: [253, 253, 253] (white_dist=11) -> 0
        //   x=17,31: [254, 254, 254] (white_dist=12) -> 255
        let cases = [
            (
                "cream",
                [240u8, 246, 250],
                [240u8, 246, 239],
                [240u8, 246, 238],
            ),
            (
                "neutral_white",
                [242u8, 242, 242],
                [253u8, 253, 253],
                [254u8, 254, 254],
            ),
        ];

        for (name, bg_px, dist_11, dist_12) in cases {
            let mut bgr = Vec::with_capacity(w * 3);
            for x in 0..w {
                let px = match x {
                    16 | 30 => dist_11,
                    17 | 31 => dist_12,
                    _ => bg_px,
                };
                bgr.extend_from_slice(&px);
            }
            let frame = Frame {
                width: w,
                height: 1,
                bgr,
            };
            let mut cpu_m = Masks::new(&cfg, "cpu");
            let cpu = cpu_m.compute(&frame).unwrap();
            let ((_, cpu_b), bg) = &cpu;
            assert_eq!(bg, &bg_px, "{name}");

            for (x, &got) in cpu_b.iter().enumerate() {
                let expected = if matches!(x, 17 | 31) { 255 } else { 0 };
                assert_eq!(got, expected, "{name} col {x}");
            }

            let mut simd_m = Masks::new(&cfg, "simd");
            let simd_res = simd_m.compute(&frame).unwrap();
            assert_eq!(cpu, simd_res, "{name} simd");

            #[cfg(feature = "cuda")]
            {
                let mut cuda_m = Masks::new(&cfg, "cuda");
                let cuda_res = cuda_m.compute(&frame).unwrap();
                assert_eq!(cpu, cuda_res, "{name} cuda");
            }
            #[cfg(feature = "opencl")]
            {
                let mut cl_m = Masks::new(&cfg, "opencl");
                let cl_res = cl_m.compute(&frame).unwrap();
                assert_eq!(cpu, cl_res, "{name} opencl");
            }
        }
    }

    #[test]
    fn cpu_simd_and_gpu_match_bitwise_on_mixed_hue_and_white_frame() {
        let cfg = Config::default();
        let (w, h) = (67usize, 31usize);
        let mut bgr = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            let bg = [((y * 7 + 20) % 256) as u8, ((y * 11 + 60) % 256) as u8, ((y * 13 + 180) % 256) as u8];
            for x in 0..w {
                if x < 12 || x >= w - 12 {
                    // Clean edge bands + AVX2 8-pixel bg fast-path coverage.
                    bgr.extend_from_slice(&bg);
                } else {
                    let b = ((x * 37 + y * 19) % 256) as u8;
                    let g = ((x * 53 + y * 29) % 256) as u8;
                    let r = ((x * 71 + y * 41) % 256) as u8;
                    bgr.extend_from_slice(&[b, g, r]);
                }
            }
        }
        let frame = Frame {
            width: w,
            height: h,
            bgr,
        };
        let cpu_res = Masks::new(&cfg, "cpu").compute(&frame).unwrap();
        let simd_res = Masks::new(&cfg, "simd").compute(&frame).unwrap();
        assert_eq!(cpu_res, simd_res);

        #[cfg(feature = "cuda")]
        {
            let mut cuda_m = Masks::new(&cfg, "cuda");
            let cuda_res = cuda_m.compute(&frame).unwrap();
            assert_eq!(cpu_res, cuda_res);
        }
        #[cfg(feature = "opencl")]
        {
            let mut cl_m = Masks::new(&cfg, "opencl");
            let cl_res = cl_m.compute(&frame).unwrap();
            assert_eq!(cpu_res, cl_res);
        }
    }
}
